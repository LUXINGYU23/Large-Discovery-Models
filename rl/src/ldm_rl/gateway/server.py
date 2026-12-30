"""Single-process recording gateway for native provider HTTP protocols."""

import asyncio
import hmac
import json
import os
import random
import secrets
import time
from collections import defaultdict, deque
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import quote, unquote_plus

from aiohttp import ClientError, ClientSession, ClientTimeout, web
from multidict import CIMultiDict
from yarl import URL

from ldm_rl._util import read_jsonl

HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "transfer-encoding", "upgrade"}
STRIP = {"host", "content-length", "content-encoding", "authorization", "x-api-key", "x-goog-api-key", "api-key", "x-ldm-request-id"}
BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120)
_QUOTA_403_TOKENS = ("insufficient_user_quota", "insufficient_quota", "quota_exceeded", "用户额度不足", "billing", "credit")
def _quota_or_auth_reason(status, body_head: bytes):
    if status == 401:
        return "http_401_unauthorized"
    if status == 402:
        return "http_402_payment_required"
    if status == 403:
        text = body_head.decode("utf-8", errors="ignore").lower()
        for tok in _QUOTA_403_TOKENS:
            if tok in text:
                return f"http_403_{tok}"
    return None
now = lambda: datetime.now(UTC).isoformat()
headers_without = lambda headers, excluded=(): CIMultiDict((k, v) for k, v in headers.items() if k.lower() not in (HOP | set(excluded) | {x.strip().lower() for x in headers.get("Connection", "").split(",")}))
def append(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
def retry_after(headers):
    try:
        if "retry-after-ms" in headers:
            return max(0.0, float(headers["retry-after-ms"]) / 1000)
        if (val := headers.get("retry-after")) is not None:
            try:
                return max(0.0, float(val))
            except ValueError:
                return max(0.0, (parsedate_to_datetime(val) - datetime.now(UTC)).total_seconds())
    except (ValueError, TypeError, OverflowError):
        return None
class Limiter:
    def __init__(self, limits):
        self.maximum, self.rpm, self.tpm = limits.get("max_inflight"), limits.get("rpm"), limits.get("tpm")
        self.requests, self.tokens, self.updated, self.cooldown, self.inflight, self.waiters, self.changed = float(self.rpm or 0), float(self.tpm or 0), time.monotonic(), 0.0, 0, deque(), asyncio.Event()
        self.circuit_open_until, self.circuit_opened_at, self.circuit_reason, self.circuit_open_sec = 0.0, 0.0, None, float(limits.get("circuit_open_sec", 300.0))
    def refill(self):
        dt, self.updated = time.monotonic() - self.updated, time.monotonic()
        self.requests, self.tokens = (min(self.rpm, self.requests + dt * self.rpm / 60) if self.rpm else self.requests), (min(self.tpm, self.tokens + dt * self.tpm / 60) if self.tpm else self.tokens)
    async def acquire(self, cost, request, route):
        self.waiters.append(ticket := object())
        route.queued += 1
        try:
            while True:
                self.refill()
                if request.transport is None or request.transport.is_closing():
                    raise ConnectionError("client disconnected while queued")
                charge = min(cost, self.tpm) if self.tpm else 0
                mono = time.monotonic()
                delay = max(
                    0.0,
                    self.cooldown - mono,
                    self.circuit_open_until - mono,
                    (1 - self.requests) * 60 / self.rpm if self.rpm and self.requests < 1 else 0.0,
                    (charge - self.tokens) * 60 / self.tpm if self.tpm and self.tokens < charge else 0.0,
                )
                if self.waiters[0] is ticket and not delay and (not self.maximum or self.inflight < self.maximum):
                    self.waiters.popleft()
                    # Oversized requests wait for a full bucket, then incur their full token debt.
                    self.requests, self.tokens, self.inflight = self.requests - (1 if self.rpm else 0), self.tokens - (cost if self.tpm else 0), self.inflight + 1
                    return self.changed.set()
                self.changed.clear()
                try:
                    await asyncio.wait_for(self.changed.wait(), timeout=min(max(delay, 0.05), 0.25))
                except TimeoutError:
                    pass
        finally:
            route.queued -= 1
            ticket in self.waiters and (self.waiters.remove(ticket), self.changed.set())
    release = lambda self: (setattr(self, "inflight", self.inflight - 1), self.changed.set())[1]
    cool = lambda self, s: (setattr(self, "cooldown", max(self.cooldown, time.monotonic() + s)), self.changed.set())[1]
    def open_circuit(self, duration_sec, reason):
        mono = time.monotonic()
        self.circuit_opened_at = mono
        self.circuit_open_until = max(self.circuit_open_until, mono + max(0.0, float(duration_sec)))
        self.circuit_reason = reason
        self.changed.set()
    def close_circuit(self, *, if_opened_before=None):
        if if_opened_before is not None and self.circuit_opened_at > if_opened_before:
            return
        if self.circuit_open_until or self.circuit_reason is not None:
            self.circuit_open_until, self.circuit_reason = 0.0, None
            self.changed.set()
    def status(self):
        self.refill()
        mono = time.monotonic()
        rem = self.cooldown - mono
        crem = self.circuit_open_until - mono
        if crem <= 0 and self.circuit_reason is not None:
            self.circuit_open_until, self.circuit_reason = 0.0, None
        return {
            "inflight": self.inflight,
            "queued": len(self.waiters),
            "cooldown_until": time.time() + rem if rem > 0 else None,
            "circuit_open": crem > 0,
            "circuit_open_until": time.time() + crem if crem > 0 else None,
            "circuit_reason": self.circuit_reason if crem > 0 else None,
            "max_inflight": self.maximum,
            "rpm_left": self.requests if self.rpm else None,
            "tpm_left": self.tokens if self.tpm else None,
        }
class Route:
    def __init__(self, spec, directory, *, restored=False, route_token=None, route_gen=None):
        self.spec, self.directory, self.route_token, self.route_gen = spec, directory, route_token, route_gen
        directory.mkdir(parents=True, exist_ok=True)
        seqs = [int(p.name.split(".", 1)[0]) for p in directory.iterdir() if p.name.split(".", 1)[0].isdigit()] + [r["seq"] for r in read_jsonl(directory / "index.jsonl")]
        self.next_seq, self.calls, self.attempts, self.inflight, self.queued, self.active = max(max(seqs, default=0) + 1, spec["start_seq"]), 0, 0, 0, 0, 0
        self.queue_wait, self.closing, self.done, self.last_activity, self.revoked = 0.0, False, asyncio.Event(), float("-inf") if restored else time.monotonic(), False
        self.done.set()
    stats = lambda self: {"calls": self.calls, "attempts": self.attempts, "inflight": self.active, "queued": self.queued, "queue_wait_sec": self.queue_wait}
class Gateway:
    def __init__(self, providers, data_root, state_dir, url, storage=None, access_token=None):
        self.access_token, self.providers, self.root, self.state, self.url, self.storage, self.routes, self.session = access_token, providers, Path(data_root), Path(state_dir), url.rstrip("/"), storage, {}, None
        self.limiters, self.counters, self.histograms = {k: Limiter(p.limits) for k, p in providers.items()}, defaultdict(float), defaultdict(list)
        self.state.mkdir(parents=True, exist_ok=True)
        self._route_secrets_path = self.state / "route_secrets.json"
        self._route_secrets = self._load_route_secrets() if access_token else {}
        self._next_gen = 1
        for ev in read_jsonl(self.state / "routes.jsonl"):
            ev_gen = ev.get("route_gen")
            if isinstance(ev_gen, int) and not isinstance(ev_gen, bool) and ev_gen >= self._next_gen:
                self._next_gen = ev_gen + 1
            if ev["event"] == "open":
                rname = ev["spec"]["route"]
                self.routes[rname] = Route(
                    ev["spec"],
                    self.root / ev["spec"]["record_prefix"],
                    restored=True,
                    route_token=self._route_secrets.get(rname),
                    route_gen=ev_gen,
                )
            elif ev["event"] == "close":
                rname = ev["route"]
                cur = self.routes.get(rname)
                if cur is not None and (ev_gen is None or cur.route_gen is None or cur.route_gen == ev_gen):
                    self.routes.pop(rname, None)
        if access_token:
            stale = set(self._route_secrets) - set(self.routes)
            if stale:
                for k in stale:
                    self._route_secrets.pop(k, None)
                self._save_route_secrets()
    def _alloc_gen(self) -> int:
        gen = self._next_gen
        self._next_gen += 1
        return gen
    def _load_route_secrets(self) -> dict[str, str]:
        if not self._route_secrets_path.is_file():
            return {}
        try:
            data = json.loads(self._route_secrets_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return {str(k): str(v) for k, v in data.items() if isinstance(k, str) and isinstance(v, str) and v} if isinstance(data, dict) else {}
    def _save_route_secrets(self) -> None:
        tmp = self._route_secrets_path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(self._route_secrets, sort_keys=True) + "\n")
            os.chmod(tmp, 0o600)
            os.replace(tmp, self._route_secrets_path)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
    def _mint_route_token(self) -> str:
        while True:
            tok = secrets.token_urlsafe(24)
            if tok != self.access_token and tok not in self._route_secrets.values():
                return tok
    async def start(self, app):
        self.session = ClientSession(auto_decompress=False, timeout=ClientTimeout(total=None, sock_read=300))
    async def cleanup(self, app):
        await self.session.close()
    token_prefix = property(lambda self: "/k/" + quote(self.access_token, safe="") if self.access_token else "")
    def route_base_url(self, route_name: str, route_obj: Route) -> str:
        if self.access_token and route_obj.route_token:
            return f"{self.url}/k/{quote(route_obj.route_token, safe='')}/r/{route_name}"
        return f"{self.url}{self.token_prefix}/r/{route_name}"
    labels = lambda self, r: (r.spec["provider"], r.spec["model"], r.spec.get("tags", {}).get("run_id", ""), r.spec.get("tags", {}).get("kind", ""))
    forward_tail = lambda self, raw_path: raw_path.split("/", 5 if self.access_token else 3)[-1]
    def count(self, name, labels, value=1, **extra):
        self.counters[(name, labels, tuple(sorted(extra.items())))] += value
    async def register(self, request):
        (spec := await request.json()).setdefault("start_seq", 1)
        route, prefix, seq = spec.get("route"), spec.get("record_prefix", ""), spec.get("start_seq")
        if (not isinstance(route, str) or not route or "/" in route or not isinstance(prefix, str) or not prefix or Path(prefix).is_absolute() or ".." in Path(prefix).parts or spec.get("record") not in ("full", "index") or spec.get("provider") not in self.providers or spec.get("model") not in self.providers[spec["provider"]].models or isinstance(seq, bool) or not isinstance(seq, int) or seq < 1):
            raise web.HTTPBadRequest(text="Invalid route")
        if self.providers[spec["provider"]].auth_scheme == "session" and spec.get("output_cap") is not None:
            raise web.HTTPBadRequest(text="Session routes require a null output cap")
        now_mono = time.monotonic()
        def _is_busy(old):
            ttl = old.spec.get("lease_sec")
            return old.closing or old.inflight > 0 or old.active > 0 or old.queued > 0 or (ttl is not None and now_mono - old.last_activity < float(ttl))
        if route in self.routes:
            old = self.routes[route]
            if old.spec == spec and not old.closing:
                code = 200
                if self.access_token and not old.route_token:
                    old.route_token = self._mint_route_token()
                    self._route_secrets[route] = old.route_token
                    self._save_route_secrets()
            else:
                old_kind = (old.spec.get("tags") or {}).get("kind")
                if old_kind not in ("episode", "campaign") or _is_busy(old):
                    raise web.HTTPConflict()
                old.closing = old.revoked = True
                append(self.state / "routes.jsonl", {"event": "close", "route": route, "route_gen": old.route_gen})
                del self.routes[route]
                rtok = self._mint_route_token() if self.access_token else None
                new_gen = self._alloc_gen()
                self.routes[route], code = Route(spec, self.root / prefix, route_token=rtok, route_gen=new_gen), 201
                if rtok:
                    self._route_secrets[route] = rtok
                    self._save_route_secrets()
                append(self.state / "routes.jsonl", {"event": "open", "spec": spec, "route_gen": new_gen})
        else:
            tags = spec.get("tags") or {}
            if (kind := tags.get("kind")) in ("episode", "campaign") and (tid := tags.get("task_id")):
                run_id = tags.get("run_id")
                for old_name, old in list(self.routes.items()):
                    ot = old.spec.get("tags") or {}
                    if ot.get("kind") == kind and ot.get("task_id") == tid and ot.get("run_id") == run_id:
                        if _is_busy(old):
                            raise web.HTTPConflict(text="Task route already active")
                        old.closing = old.revoked = True
                        append(self.state / "routes.jsonl", {"event": "close", "route": old_name, "route_gen": old.route_gen})
                        del self.routes[old_name]
                        if self._route_secrets.pop(old_name, None) is not None:
                            self._save_route_secrets()
            target = self.root / prefix
            if spec.get("reset_prefix") and target.exists() and any(target.iterdir()):
                n = next(i for i in range(1, 10**6) if not (target.parent / f"{target.name}.interrupted-{i}").exists())
                target.rename(target.parent / f"{target.name}.interrupted-{n}")
            rtok = self._mint_route_token() if self.access_token else None
            new_gen = self._alloc_gen()
            self.routes[route], code = Route(spec, target, route_token=rtok, route_gen=new_gen), 201
            if rtok:
                self._route_secrets[route] = rtok
                self._save_route_secrets()
            append(self.state / "routes.jsonl", {"event": "open", "spec": spec, "route_gen": new_gen})
        return web.json_response({"route": route, "base_url": self.route_base_url(route, self.routes[route])}, status=code)
    async def get_route(self, request):
        if (route := self.routes.get(request.match_info["route"])) is None:
            raise web.HTTPNotFound()
        return web.json_response(route.stats())
    async def delete(self, request):
        if (route := self.routes.get(name := request.match_info["route"])) is None:
            raise web.HTTPNotFound()
        if expected_tok := route.spec.get("lease_token"):
            req_tok = request.query.get("lease_token") or request.headers.get("X-LDM-Lease-Token") or ""
            if req_tok != expected_tok:
                raise web.HTTPForbidden(text="Invalid lease token")
        route.closing = True
        if request.query.get("force") == "1":
            route.revoked = True
            append(self.state / "routes.jsonl", {"event": "close", "route": name, "route_gen": route.route_gen})
            self.routes.pop(name, None)
            if self._route_secrets.pop(name, None) is not None:
                self._save_route_secrets()
            return web.json_response({k: route.stats()[k] for k in ("calls", "attempts", "queue_wait_sec")})
        await route.done.wait()
        self.storage is not None and await asyncio.to_thread(self.storage.put_tree, route.spec["record_prefix"], route.directory)
        append(self.state / "routes.jsonl", {"event": "close", "route": name, "route_gen": route.route_gen})
        self.routes.pop(name, None)
        if self._route_secrets.pop(name, None) is not None:
            self._save_route_secrets()
        return web.json_response({k: route.stats()[k] for k in ("calls", "attempts", "queue_wait_sec")})
    async def status(self, request):
        return web.json_response({"providers": {k: v.status() for k, v in self.limiters.items()}})
    async def resume_provider(self, request):
        name = request.match_info["provider"]
        if (limiter := self.limiters.get(name)) is None:
            raise web.HTTPNotFound(text=f"Unknown provider: {name}")
        limiter.close_circuit()
        return web.json_response({"provider": name, "status": limiter.status()})
    async def metrics(self, request):
        lbl = lambda ls, ex=None: "{" + ",".join(f"{k}={json.dumps(str(v))}" for k, v in {**dict(zip(("provider", "model", "run_id", "kind"), ls)), **(ex or {})}.items()) + "}"
        groups = sorted({self.labels(r) for r in self.routes.values()} | {k[1] for k in self.counters} | {k[1] for k in self.histograms})
        lines = [ln for n in ("inflight", "queued", "routes_open") for ln in (f"# TYPE ldmrl_gateway_{n} gauge", *(f"ldmrl_gateway_{n}{lbl(ls)} {len(rs) if n == 'routes_open' else sum(getattr(r, 'active' if n == 'inflight' else n) for r in rs)}" for ls in groups for rs in ([r for r in self.routes.values() if self.labels(r) == ls],)))]
        lines += [ln for n in ("calls_total", "attempts_total", "retries_total", "bytes_total", "cooldown_seconds_total") for ln in (f"# TYPE ldmrl_gateway_{n} counter", *(f"ldmrl_gateway_{n}{lbl(ls, dict(ex))} {v}" for (m, ls, ex), v in sorted(self.counters.items()) if m == n))]
        for n in ("queue_wait_seconds", "ttfb_seconds"):
            lines += [f"# TYPE ldmrl_gateway_{n} histogram", *(ln for (m, ls), vals in sorted(self.histograms.items()) if m == n for ln in (*(f"ldmrl_gateway_{n}_bucket{lbl(ls, {'le': '+Inf' if b == float('inf') else str(b)})} {sum(v <= b for v in vals)}" for b in (*BUCKETS, float("inf"))), f"ldmrl_gateway_{n}_sum{lbl(ls)} {sum(vals)}", f"ldmrl_gateway_{n}_count{lbl(ls)} {len(vals)}"))]
        return web.Response(text="\n".join(lines) + "\n", content_type="text/plain")
    def _prepare(self, request, body, spec, provider):
        if spec.get("output_cap") is not None and provider.output_cap_field and request.method == "POST":
            try:
                obj = json.loads(body)
            except (ValueError, UnicodeDecodeError):
                obj = None
            if isinstance(obj, dict):
                parts, node = provider.output_cap_field.split("."), obj
                for part in parts[:-1]:
                    node = node[part] if isinstance(node.get(part), dict) else (node.__setitem__(part, {}) or node[part])
                node[parts[-1]] = spec["output_cap"]
                body = json.dumps(obj, ensure_ascii=False).encode()
        raw_path, _, raw_query = request.raw_path.partition("?")
        tail, query = self.forward_tail(raw_path), "&".join(p for p in raw_query.split("&") if p and unquote_plus(p.partition("=")[0]).lower() != "key")
        url, headers = URL(provider.base_url.rstrip("/") + "/" + tail + ("?" + query if query else ""), encoded=True), headers_without(request.headers, STRIP)
        if provider.auth_scheme == "session" and "Authorization" in request.headers:
            headers["Authorization"] = request.headers["Authorization"]
        elif provider.auth_scheme not in ("session", "none"):
            key = provider.key_file.read_text(encoding="utf-8").strip()
            if hdr := {"bearer": ("Authorization", f"Bearer {key}"), "x-api-key": ("x-api-key", key), "x-goog-api-key": ("x-goog-api-key", key)}.get(provider.auth_scheme):
                headers[hdr[0]] = hdr[1]
        headers["Accept-Encoding"] = "identity"
        return body, url, headers, tail
    async def forward(self, request):
        if (route := self.routes.get(request.match_info["route"])) is None or route.closing:
            raise web.HTTPNotFound()
        spec, labels, provider, limiter = route.spec, self.labels(route), self.providers[route.spec["provider"]], self.limiters[route.spec["provider"]]
        if expected_tok := spec.get("lease_token"):
            auth = request.headers.get("Authorization", "")
            presented = auth[7:].strip() if auth.lower().startswith("bearer ") else (request.headers.get("x-api-key") or request.headers.get("x-goog-api-key") or request.headers.get("api-key") or "")
            if presented != expected_tok:
                raise web.HTTPForbidden(text="Invalid lease token")
        route.inflight += 1
        route.last_activity = time.monotonic()
        route.done.clear()
        started, seq, route.next_seq, status, error, content_type, ttfb, response, bytes_out, attempts, wait_total, body, outcome, tail = now(), route.next_seq, route.next_seq + 1, None, None, None, None, None, 0, 0, 0.0, b"", "connect_error", self.forward_tail(request.raw_path.partition("?")[0])
        try:
            body, url, headers, tail = self._prepare(request, await request.read(), spec, provider)
            if route.revoked:
                return web.Response(status=404, text="Route revoked")
            spec["record"] == "full" and (route.directory / f"{seq}.request.json").write_bytes(body)
            retry, max_retries, max_delay, cost = provider.retry, provider.retry.get("max", 0), provider.retry.get("max_delay_sec", 60), len(body) / 3 + (spec.get("output_cap") or provider.models[spec["model"]].max_output_tokens)
            for attempt in range(1, max_retries + 2):
                if route.revoked:
                    break
                t0 = time.monotonic()
                await limiter.acquire(cost, request, route)
                if route.revoked:
                    limiter.release()
                    break
                wait_total, attempts, route.active, route.attempts = wait_total + time.monotonic() - t0, attempt, route.active + 1, route.attempts + 1
                sent, sent_mono, first, status, error, content_type, after, rfile, ffile, bytes_out, retrying = now(), time.monotonic(), None, None, None, None, None, None, None, 0, False
                try:
                    async with self.session.request(request.method, url, data=body, headers=headers, allow_redirects=False) as up:
                        if route.revoked:
                            break
                        status, content_type, after = up.status, up.headers.get("Content-Type"), retry_after(up.headers)
                        if status == 429 or (status == 503 and after is not None):
                            limiter.cool(cd := min(max_delay, after if after is not None else 5))
                            self.count("cooldown_seconds_total", labels, cd)
                        retrying = (status in (408, 409, 429) or 500 <= status <= 599) and attempt <= max_retries and (after is None or after <= max_delay)
                        if retrying:
                            if route.revoked:
                                break
                            with (route.directory / (rfile := f"{seq}.a{attempt}.response.bin")).open("wb") as rec:
                                async for chunk in up.content.iter_any():
                                    first, bytes_out = first or now(), bytes_out + len(chunk)
                                    rec.write(chunk)
                        else:
                            if route.revoked:
                                break
                            ffile = (route.directory / f"{seq}.response.bin").open("wb") if spec["record"] == "full" else None
                            err_head = bytearray() if status in (401, 402, 403) else None
                            if chunk := await up.content.readany():
                                first, ttfb = now(), time.monotonic() - sent_mono
                            response = web.StreamResponse(status=status, headers=headers_without(up.headers))
                            await response.prepare(request)
                            while chunk:
                                if err_head is not None and len(err_head) < 4096:
                                    err_head.extend(chunk[:4096 - len(err_head)])
                                ffile and ffile.write(chunk)
                                bytes_out += len(chunk)
                                await response.write(chunk)
                                chunk = await up.content.readany()
                            await response.write_eof()
                            if 200 <= status < 300:
                                limiter.close_circuit(if_opened_before=sent_mono)
                            elif err_head is not None and (reason := _quota_or_auth_reason(status, bytes(err_head))):
                                limiter.open_circuit(limiter.circuit_open_sec, reason)
                except (TimeoutError, ClientError, ConnectionError, OSError) as exc:
                    error, retrying = type(exc).__name__, response is None and attempt <= max_retries and not route.revoked
                    response is not None and request.transport is not None and request.transport.close()
                    if retrying and rfile is None and not route.revoked:
                        rfile = f"{seq}.a{attempt}.response.bin"
                        (ffile.close(), (route.directory / f"{seq}.response.bin").replace(route.directory / rfile)) if ffile else (route.directory / rfile).write_bytes(b"")
                        ffile = None
                finally:
                    ffile and ffile.close()
                    limiter.release()
                    route.active -= 1
                    if not route.revoked:
                        append(route.directory / "attempts.jsonl", {"seq": seq, "attempt": attempt, "t_send": sent, "t_first_byte": first, "t_end": now(), "status": status, "error": error, "retry_after_sec": after, "bytes_out": bytes_out, "response_file": rfile if retrying else None})
                    self.count("attempts_total", labels, status=str(status) if status is not None else "error")
                if not retrying or route.revoked:
                    break
                self.count("retries_total", labels)
                t1 = time.monotonic()
                await asyncio.sleep(after if after is not None else min(max_delay, retry.get("base_delay_sec", 1) * 2 ** (attempt - 1)) * random.uniform(1, 1.25))
                wait_total += time.monotonic() - t1
                if route.revoked:
                    break
            if route.revoked and response is None:
                return web.Response(status=404, text="Route revoked")
            outcome = "stream_broken" if error and response is not None else "connect_error" if error or status is None else "throttled" if status == 429 else "upstream_5xx" if status >= 500 else "upstream_4xx" if status >= 400 else "ok"
            return response or web.Response(status=502, text="Upstream connection failed")
        finally:
            route.calls, route.queue_wait, route.inflight, route.last_activity = route.calls + 1, route.queue_wait + wait_total, route.inflight - 1, time.monotonic()
            self.histograms[("queue_wait_seconds", labels)].append(wait_total)
            ttfb is not None and self.histograms[("ttfb_seconds", labels)].append(ttfb)
            self.count("calls_total", labels, outcome=outcome)
            self.count("bytes_total", labels, len(body), direction="in")
            self.count("bytes_total", labels, bytes_out, direction="out")
            if not route.revoked:
                append(route.directory / "index.jsonl", {"seq": seq, "t_start": started, "t_end": now(), "path": "/" + tail, "status": status, "bytes_in": len(body), "bytes_out": bytes_out, "error": error, "provider": spec["provider"], "model": spec["model"], "api": provider.api, "attempts": attempts, "queue_wait_sec": wait_total, "ttfb_sec": ttfb, "outcome": outcome, "response_content_type": content_type, "key_id": "k0", "client_request_id": request.headers.get("x-ldm-request-id")})
            route.inflight == 0 and route.done.set()
def create_app(providers, data_root, state_dir, url, storage=None, *, access_token_file=None):
    from .client import read_access_token
    gw = Gateway(providers, data_root, state_dir, url, storage, token := read_access_token({"gateway": {"access_token_file": access_token_file}}))
    @web.middleware
    async def authorize(request, handler):
        if not token:
            return await handler(request)
        presented = request.match_info.get("access_token") or ""
        if not presented:
            raise web.HTTPNotFound()
        canonical = getattr(getattr(request.match_info, "route", None), "resource", None)
        canonical_path = getattr(canonical, "canonical", "")
        is_inference = canonical_path in (
            "/k/{access_token}/r/{route}/{tail}",
            "/k/{access_token}/r/{route}/{tail:.*}",
        )
        if is_inference:
            # Inference proxy route: allow ONLY that exact route's route_token (never other routes;
            # never expose admin access_token in base_url).
            rname = request.match_info["route"]
            robj = gw.routes.get(rname)
            expected = robj.route_token if robj is not None else None
            if expected and hmac.compare_digest(presented.encode("utf-8"), expected.encode("utf-8")):
                return await handler(request)
            if hmac.compare_digest(presented.encode("utf-8"), token.encode("utf-8")):
                return await handler(request)
            if presented in gw._route_secrets.values():
                raise web.HTTPForbidden(text="Route token does not grant access to this route")
            raise web.HTTPNotFound()
        # Admin endpoints (/_routes, /_routes/{route}, /_status, /_providers/{provider}/resume, /metrics):
        # strictly require admin access_token; reject any per-route inference token with 403!
        if hmac.compare_digest(presented.encode("utf-8"), token.encode("utf-8")):
            return await handler(request)
        if presented in gw._route_secrets.values():
            raise web.HTTPForbidden(text="Route token cannot access administrative endpoints")
        raise web.HTTPNotFound()
    app = web.Application(client_max_size=0, middlewares=[authorize] if token else [])
    app["gateway"], p = gw, ("/k/{access_token}" if token else "")
    app.on_startup.append(gw.start)
    app.on_cleanup.append(gw.cleanup)
    for m, path, fn in (("POST", "/_routes", gw.register), ("GET", "/_routes/{route}", gw.get_route), ("DELETE", "/_routes/{route}", gw.delete), ("GET", "/_status", gw.status), ("POST", "/_providers/{provider}/resume", gw.resume_provider), ("GET", "/metrics", gw.metrics), ("*", "/r/{route}/{tail:.*}", gw.forward)):
        app.router.add_route(m, p + path, fn)
    return app
