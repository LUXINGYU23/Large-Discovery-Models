"""Single-process recording gateway for native provider HTTP protocols."""

import asyncio
import json
import random
import time
from collections import defaultdict, deque
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import quote, unquote_plus

from aiohttp import ClientError, ClientSession, ClientTimeout, web
from multidict import CIMultiDict
from yarl import URL

HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "transfer-encoding", "upgrade"}
STRIP = {"host", "content-length", "content-encoding", "authorization", "x-api-key", "x-goog-api-key", "api-key", "x-ldm-request-id"}
BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120)


def now():
    return datetime.now(UTC).isoformat()


def headers_without(headers, excluded=()):
    names = HOP | set(excluded) | {x.strip().lower() for x in headers.get("Connection", "").split(",")}
    return CIMultiDict((k, v) for k, v in headers.items() if k.lower() not in names)


def append(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def retry_after(headers):
    try:
        if "retry-after-ms" in headers:
            return max(0.0, float(headers["retry-after-ms"]) / 1000)
        value = headers.get("retry-after")
        if value is not None:
            try:
                return max(0.0, float(value))
            except ValueError:
                return max(0.0, (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds())
    except (ValueError, TypeError, OverflowError):
        pass
    return None


class Limiter:
    """FIFO admission with continuously refilling provider-wide buckets."""

    def __init__(self, limits):
        self.maximum = limits.get("max_inflight")
        self.rpm = limits.get("rpm")
        self.tpm = limits.get("tpm")
        self.requests = float(self.rpm or 0)
        self.tokens = float(self.tpm or 0)
        self.updated = time.monotonic()
        self.cooldown = 0.0
        self.inflight = 0
        self.waiters = deque()
        self.changed = asyncio.Event()

    def refill(self):
        current = time.monotonic()
        elapsed = current - self.updated
        self.updated = current
        if self.rpm:
            self.requests = min(self.rpm, self.requests + elapsed * self.rpm / 60)
        if self.tpm:
            self.tokens = min(self.tpm, self.tokens + elapsed * self.tpm / 60)

    async def acquire(self, cost, request, route):
        ticket = object()
        self.waiters.append(ticket)
        route.queued += 1
        try:
            while True:
                self.refill()
                if request.transport is None or request.transport.is_closing():
                    raise ConnectionError("client disconnected while queued")
                charge = min(cost, self.tpm) if self.tpm else 0
                delay = max(0.0, self.cooldown - time.monotonic())
                if self.rpm and self.requests < 1:
                    delay = max(delay, (1 - self.requests) * 60 / self.rpm)
                if self.tpm and self.tokens < charge:
                    delay = max(delay, (charge - self.tokens) * 60 / self.tpm)
                if self.waiters[0] is ticket and not delay and (not self.maximum or self.inflight < self.maximum):
                    self.waiters.popleft()
                    if self.rpm:
                        self.requests -= 1
                    if self.tpm:
                        self.tokens -= charge
                    self.inflight += 1
                    self.changed.set()
                    return
                self.changed.clear()
                try:
                    await asyncio.wait_for(self.changed.wait(), timeout=min(max(delay, 0.05), 0.25))
                except TimeoutError:
                    pass
        finally:
            route.queued -= 1
            if ticket in self.waiters:
                self.waiters.remove(ticket)
                self.changed.set()

    def release(self):
        self.inflight -= 1
        self.changed.set()

    def cool(self, seconds):
        self.cooldown = max(self.cooldown, time.monotonic() + seconds)
        self.changed.set()

    def status(self):
        self.refill()
        return {"inflight": self.inflight, "queued": len(self.waiters),
                "cooldown_until": time.time() + max(0, self.cooldown - time.monotonic()) if self.cooldown > time.monotonic() else None,
                "max_inflight": self.maximum, "rpm_left": self.requests if self.rpm else None,
                "tpm_left": self.tokens if self.tpm else None}


class Route:
    def __init__(self, spec, directory):
        self.spec = spec
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        seqs = [int(p.name.split('.', 1)[0]) for p in directory.iterdir() if p.name.split('.', 1)[0].isdigit()]
        index = directory / "index.jsonl"
        if index.exists():
            with index.open(encoding="utf-8") as f:
                seqs.extend(json.loads(line)["seq"] for line in f if line.strip())
        self.next_seq = max(max(seqs, default=0) + 1, spec["start_seq"])
        self.calls = self.attempts = self.inflight = self.queued = self.active = 0
        self.queue_wait = 0.0
        self.closing = False
        self.done = asyncio.Event()
        self.done.set()

    def stats(self):
        return {"calls": self.calls, "attempts": self.attempts, "inflight": self.active,
                "queued": self.queued, "queue_wait_sec": self.queue_wait}


class Gateway:
    def __init__(self, providers, data_root, state_dir, url, storage=None, access_token=None):
        self.access_token = access_token
        self.providers = providers
        self.root = Path(data_root)
        self.state = Path(state_dir)
        self.url = url.rstrip('/')
        self.storage = storage
        self.routes = {}
        self.limiters = {key: Limiter(p.limits) for key, p in providers.items()}
        self.counters = defaultdict(float)
        self.histograms = defaultdict(list)
        self.session = None
        self.state.mkdir(parents=True, exist_ok=True)
        events = self.state / "routes.jsonl"
        if events.exists():
            for line in events.read_text(encoding="utf-8").splitlines():
                event = json.loads(line)
                if event["event"] == "open":
                    spec = event["spec"]
                    self.routes[spec["route"]] = Route(spec, self.root / spec["record_prefix"])
                elif event["event"] == "close":
                    self.routes.pop(event["route"], None)

    async def start(self, app):
        self.session = ClientSession(auto_decompress=False, timeout=ClientTimeout(total=None, sock_read=300))

    async def cleanup(self, app):
        await self.session.close()

    async def register(self, request):
        spec = await request.json()
        spec.setdefault("start_seq", 1)
        route = spec.get("route")
        prefix = spec.get("record_prefix", "")
        if (not isinstance(route, str) or not route or '/' in route or
                not isinstance(prefix, str) or not prefix or Path(prefix).is_absolute() or '..' in Path(prefix).parts or
                spec.get("record") not in ("full", "index") or spec.get("provider") not in self.providers or
                spec.get("model") not in self.providers[spec["provider"]].models or
                not isinstance(spec.get("start_seq"), int) or spec["start_seq"] < 1):
            raise web.HTTPBadRequest(text="Invalid route")
        if self.providers[spec["provider"]].auth_scheme == "session" and spec.get("output_cap") is not None:
            raise web.HTTPBadRequest(text="Session routes require a null output cap")
        if route in self.routes:
            if self.routes[route].spec != spec or self.routes[route].closing:
                raise web.HTTPConflict()
            code = 200
        else:
            self.routes[route] = Route(spec, self.root / prefix)
            append(self.state / "routes.jsonl", {"event": "open", "spec": spec})
            code = 201
        return web.json_response({"route": route, "base_url": f"{self.url}{self.token_prefix}/r/{route}"}, status=code)

    @property
    def token_prefix(self):
        return "/k/" + quote(self.access_token, safe="") if self.access_token else ""

    async def get_route(self, request):
        route = self.routes.get(request.match_info["route"])
        if route is None:
            raise web.HTTPNotFound()
        return web.json_response(route.stats())

    async def delete(self, request):
        name = request.match_info["route"]
        route = self.routes.get(name)
        if route is None:
            raise web.HTTPNotFound()
        route.closing = True
        await route.done.wait()
        if self.storage is not None:
            await asyncio.to_thread(self.storage.put_tree, route.spec["record_prefix"], route.directory)
        append(self.state / "routes.jsonl", {"event": "close", "route": name})
        del self.routes[name]
        return web.json_response({k: route.stats()[k] for k in ("calls", "attempts", "queue_wait_sec")})

    async def status(self, request):
        return web.json_response({"providers": {k: v.status() for k, v in self.limiters.items()}})

    def labels(self, route):
        spec = route.spec
        tags = spec.get("tags", {})
        return (spec["provider"], spec["model"], tags.get("run_id", ""), tags.get("kind", ""))

    async def metrics(self, request):
        lines = []
        def label_text(labels, extra=None):
            values = dict(zip(("provider", "model", "run_id", "kind"), labels))
            if extra:
                values.update(extra)
            return '{' + ','.join(f'{k}={json.dumps(str(v))}' for k, v in values.items()) + '}'
        groups = set(self.labels(r) for r in self.routes.values()) | {k[1] for k in self.counters} | {k[1] for k in self.histograms}
        for name in ("inflight", "queued", "routes_open"):
            lines.append(f"# TYPE ldmrl_gateway_{name} gauge")
            for labels in sorted(groups):
                routes = [r for r in self.routes.values() if self.labels(r) == labels]
                value = len(routes) if name == "routes_open" else sum(getattr(r, "active" if name == "inflight" else name) for r in routes)
                lines.append(f"ldmrl_gateway_{name}{label_text(labels)} {value}")
        for name in ("calls_total", "attempts_total", "retries_total", "bytes_total", "cooldown_seconds_total"):
            lines.append(f"# TYPE ldmrl_gateway_{name} counter")
            for (metric, labels, extra), value in sorted(self.counters.items()):
                if metric == name:
                    lines.append(f"ldmrl_gateway_{name}{label_text(labels, dict(extra))} {value}")
        for name in ("queue_wait_seconds", "ttfb_seconds"):
            lines.append(f"# TYPE ldmrl_gateway_{name} histogram")
            for (metric, labels), values in sorted(self.histograms.items()):
                if metric != name:
                    continue
                for bound in (*BUCKETS, float('inf')):
                    le = "+Inf" if bound == float('inf') else str(bound)
                    lines.append(f"ldmrl_gateway_{name}_bucket{label_text(labels, {'le': le})} {sum(v <= bound for v in values)}")
                lines.append(f"ldmrl_gateway_{name}_sum{label_text(labels)} {sum(values)}")
                lines.append(f"ldmrl_gateway_{name}_count{label_text(labels)} {len(values)}")
        return web.Response(text='\n'.join(lines) + '\n', content_type="text/plain")

    def count(self, name, labels, value=1, **extra):
        self.counters[(name, labels, tuple(sorted(extra.items())))] += value

    def forward_tail(self, raw_path):
        # The router has already matched the credential and route segments.
        return raw_path.split('/', 5 if self.access_token else 3)[-1]

    async def forward(self, request):
        route = self.routes.get(request.match_info["route"])
        if route is None or route.closing:
            raise web.HTTPNotFound()
        spec = route.spec
        provider = self.providers[spec["provider"]]
        limiter = self.limiters[spec["provider"]]
        labels = self.labels(route)
        route.inflight += 1
        route.done.clear()
        started = now()
        seq = route.next_seq
        route.next_seq += 1
        status = error = content_type = ttfb = None
        bytes_out = attempts = 0
        wait_total = 0.0
        response = None
        body = b''
        outcome = "connect_error"
        try:
            body = await request.read()
            if spec.get("output_cap") is not None and provider.output_cap_field and request.method == "POST":
                try:
                    obj = json.loads(body)
                except (ValueError, UnicodeDecodeError):
                    obj = None
                if isinstance(obj, dict):
                    parts = provider.output_cap_field.split('.')
                    node = obj
                    for part in parts[:-1]:
                        if not isinstance(node.get(part), dict):
                            node[part] = {}
                        node = node[part]
                    node[parts[-1]] = spec["output_cap"]
                    body = json.dumps(obj, ensure_ascii=False).encode()
            if spec["record"] == "full":
                (route.directory / f"{seq}.request.json").write_bytes(body)
            raw_path, _, raw_query = request.raw_path.partition('?')
            tail = self.forward_tail(raw_path)
            query = '&'.join(part for part in raw_query.split('&')
                             if part and unquote_plus(part.partition('=')[0]).lower() != 'key')
            url = URL(provider.base_url.rstrip('/') + '/' + tail + ('?' + query if query else ''), encoded=True)
            headers = headers_without(request.headers, STRIP)
            scheme = provider.auth_scheme
            if scheme == 'session':
                if 'Authorization' in request.headers:
                    headers['Authorization'] = request.headers['Authorization']
            elif scheme != 'none':
                key = provider.key_file.read_text(encoding='utf-8').strip()
                if scheme == 'bearer':
                    headers['Authorization'] = f'Bearer {key}'
                elif scheme == 'x-api-key':
                    headers['x-api-key'] = key
                elif scheme == 'x-goog-api-key':
                    headers['x-goog-api-key'] = key
            headers['Accept-Encoding'] = 'identity'
            retry = provider.retry
            max_retries = retry.get('max', 0)
            maximum_delay = retry.get('max_delay_sec', 60)
            cost = len(body) / 3 + (spec.get('output_cap') or provider.models[spec['model']].max_output_tokens)
            for attempt in range(1, max_retries + 2):
                queued_at = time.monotonic()
                await limiter.acquire(cost, request, route)
                wait_total += time.monotonic() - queued_at
                attempts = attempt
                route.active += 1
                route.attempts += 1
                sent = now()
                sent_mono = time.monotonic()
                first = None
                status = error = content_type = None
                bytes_out = 0
                after = None
                retrying = False
                response_file = None
                final_file = None
                try:
                    async with self.session.request(request.method, url, data=body, headers=headers, allow_redirects=False) as upstream:
                        status = upstream.status
                        content_type = upstream.headers.get('Content-Type')
                        after = retry_after(upstream.headers)
                        if status == 429 or (status == 503 and after is not None):
                            cooldown = min(maximum_delay, after if after is not None else 5)
                            limiter.cool(cooldown)
                            self.count('cooldown_seconds_total', labels, cooldown)
                        retryable = status in (408, 409, 429) or 500 <= status <= 599
                        retrying = retryable and attempt <= max_retries and (after is None or after <= maximum_delay)
                        if retrying:
                            response_file = f'{seq}.a{attempt}.response.bin'
                            with (route.directory / response_file).open('wb') as recorded:
                                async for chunk in upstream.content.iter_any():
                                    if first is None:
                                        first = now()
                                    recorded.write(chunk)
                                    bytes_out += len(chunk)
                        else:
                            if spec['record'] == 'full':
                                final_file = (route.directory / f'{seq}.response.bin').open('wb')
                            chunk = await upstream.content.readany()
                            if chunk:
                                first = now()
                                ttfb = time.monotonic() - sent_mono
                            response = web.StreamResponse(status=status, headers=headers_without(upstream.headers))
                            await response.prepare(request)
                            while chunk:
                                if final_file:
                                    final_file.write(chunk)
                                bytes_out += len(chunk)
                                await response.write(chunk)
                                chunk = await upstream.content.readany()
                            await response.write_eof()
                except (TimeoutError, ClientError, ConnectionError, OSError) as exc:
                    error = type(exc).__name__
                    if response is None and attempt <= max_retries:
                        retrying = True
                    else:
                        retrying = False
                    if response is not None and request.transport is not None:
                        request.transport.close()
                    if retrying and response_file is None:
                        response_file = f'{seq}.a{attempt}.response.bin'
                        if final_file:
                            final_file.close()
                            final_file = None
                            (route.directory / f'{seq}.response.bin').replace(route.directory / response_file)
                        else:
                            (route.directory / response_file).write_bytes(b'')
                finally:
                    if final_file:
                        final_file.close()
                    limiter.release()
                    route.active -= 1
                    append(route.directory / 'attempts.jsonl', {
                        'seq': seq, 'attempt': attempt, 't_send': sent, 't_first_byte': first,
                        't_end': now(), 'status': status, 'error': error, 'retry_after_sec': after,
                        'bytes_out': bytes_out, 'response_file': response_file if retrying else None,
                    })
                    self.count('attempts_total', labels, status=str(status) if status is not None else 'error')
                if not retrying:
                    break
                self.count('retries_total', labels)
                delay = after if after is not None else min(maximum_delay, retry.get('base_delay_sec', 1) * 2 ** (attempt - 1)) * random.uniform(1, 1.25)
                before = time.monotonic()
                await asyncio.sleep(delay)
                wait_total += time.monotonic() - before
            if error and response is not None:
                outcome = 'stream_broken'
            elif error or status is None:
                outcome = 'connect_error'
            elif status == 429:
                outcome = 'throttled'
            elif status >= 500:
                outcome = 'upstream_5xx'
            elif status >= 400:
                outcome = 'upstream_4xx'
            else:
                outcome = 'ok'
            if response is None:
                response = web.Response(status=502, text='Upstream connection failed')
            return response
        finally:
            route.calls += 1
            route.queue_wait += wait_total
            self.histograms[('queue_wait_seconds', labels)].append(wait_total)
            if ttfb is not None:
                self.histograms[('ttfb_seconds', labels)].append(ttfb)
            self.count('calls_total', labels, outcome=outcome)
            self.count('bytes_total', labels, len(body), direction='in')
            self.count('bytes_total', labels, bytes_out, direction='out')
            append(route.directory / 'index.jsonl', {
                'seq': seq, 't_start': started, 't_end': now(), 'path': '/' + self.forward_tail(request.raw_path.partition('?')[0]),
                'status': status, 'bytes_in': len(body), 'bytes_out': bytes_out, 'error': error,
                'provider': spec['provider'], 'model': spec['model'], 'api': provider.api,
                'attempts': attempts, 'queue_wait_sec': wait_total, 'ttfb_sec': ttfb,
                'outcome': outcome, 'response_content_type': content_type, 'key_id': 'k0',
                'client_request_id': request.headers.get('x-ldm-request-id'),
            })
            route.inflight -= 1
            if route.inflight == 0:
                route.done.set()


def create_app(providers, data_root, state_dir, url, storage=None, *, access_token_file=None):
    from .client import read_access_token

    token = read_access_token({'gateway': {'access_token_file': access_token_file}})
    gateway = Gateway(providers, data_root, state_dir, url, storage, token)

    @web.middleware
    async def authorize(request, handler):
        if token and request.match_info.get('access_token') != token:
            raise web.HTTPNotFound()
        return await handler(request)

    app = web.Application(client_max_size=0, middlewares=[authorize] if token else [])
    app['gateway'] = gateway
    app.on_startup.append(gateway.start)
    app.on_cleanup.append(gateway.cleanup)
    prefix = '/k/{access_token}' if token else ''
    app.router.add_post(prefix + '/_routes', gateway.register)
    app.router.add_get(prefix + '/_routes/{route}', gateway.get_route)
    app.router.add_delete(prefix + '/_routes/{route}', gateway.delete)
    app.router.add_get(prefix + '/_status', gateway.status)
    app.router.add_get(prefix + '/metrics', gateway.metrics)
    app.router.add_route('*', prefix + '/r/{route}/{tail:.*}', gateway.forward)
    return app
