"""Run one episode trial and preserve its raw model and agent records."""

import contextlib
import contextvars
import fcntl
import json
import os
import subprocess
import threading
import uuid
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

import yaml

from ldm_rl._util import read_json, read_jsonl, write_json
from ldm_rl.gateway.client import assert_no_gateway_credential, resolve_local_gateway_url
from ldm_rl.index.schema import columns
from ldm_rl.normalize import classify_call, normalize_responses, request_view
from ldm_rl.providers.config import resolve
from ldm_rl.tools.calls import build_call_row, next_dialogue_request

from .runners import _TASK_LOCK, build_episode_runner
from .spec import EpisodeRecord, EpisodeSpec, ModelEndpoint, episode_dir
from .status import classify

__all__ = ["EpisodeBusyError", "EpisodeCancelledError", "_TASK_LOCK", "run_episode"]


class EpisodeBusyError(RuntimeError):
    """Raised when another active worker already holds this episode attempt."""


class EpisodeCancelledError(RuntimeError):
    """Raised when the scheduler detaches/cancels a running episode after lease loss."""


class EpisodeCancelToken:
    """Thread-safe cooperative cancel token for detaching a lost episode lease."""

    def __init__(self):
        self._event, self._lock, self._hooks = threading.Event(), threading.Lock(), []

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def add_hook(self, fn) -> None:
        run_now = False
        with self._lock:
            if self._event.is_set():
                run_now = True
            else:
                self._hooks.append(fn)
        if run_now:
            with contextlib.suppress(Exception):
                fn()

    def cancel(self) -> None:
        with self._lock:
            if self._event.is_set():
                return
            self._event.set()
            hooks, self._hooks = list(self._hooks), []
        if hooks:
            def _run():
                for fn in hooks:
                    with contextlib.suppress(Exception):
                        fn()
            threading.Thread(target=_run, daemon=True).start()


_CANCEL_TOKEN: contextvars.ContextVar[EpisodeCancelToken | None] = contextvars.ContextVar("ldm_rl_episode_cancel", default=None)
_THREAD_KEYS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TORCH_NUM_THREADS", "NUMEXPR_NUM_THREADS")
_TOKEN_KEYS = ("input_tokens", "output_tokens", "cached_tokens", "cache_write_tokens", "total_tokens")
_sec = lambda a, b: (datetime.fromisoformat(b) - datetime.fromisoformat(a)).total_seconds()
_jsonl = lambda rows: "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
def _gw_req(url, body=None, method=None, timeout=None):
    req = Request(url, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"} if body is not None else {}, method=method)
    opener = build_opener(ProxyHandler({}))
    with (opener.open(req, timeout=timeout) if timeout is not None else opener.open(req)) as resp:
        return json.load(resp)
def _register(spec, provider, model, proxy, data_root, gateway_url=None, lease_sec=None):
    ep, route = spec.endpoint, "episode-" + uuid.uuid4().hex
    seqs = [int(p.name.split(".")[0]) for p in (Path(ep.capture_store_path) / ep.api_key).glob("*.request.json")] if ep.capture_store_path else []
    body = {"route": route, "provider": provider.id, "model": model.id, "record_prefix": proxy.relative_to(data_root).as_posix(), "record": "full",
            "output_cap": None if provider.auth_scheme == "session" else model.max_output_tokens, "start_seq": max(seqs, default=0) + 1,
            "tags": {"run_id": spec.run_id, "kind": "episode", "task_id": f"episode:{proxy.parent.parent.relative_to(data_root / 'episodes')}"}}
    if provider.auth_scheme != "session":
        body["reset_prefix"] = True
    if lease_sec is not None:
        body["lease_sec"] = float(lease_sec)
    try:
        resp = _gw_req((gateway_url or ep.gateway_url).rstrip("/") + "/_routes", body)
    except HTTPError as exc:
        if exc.code == 409:
            raise EpisodeBusyError(f"episode route already active on gateway: {body['tags']['task_id']}") from exc
        raise
    return route, (base_url := resp["base_url"]), urlsplit(base_url).hostname
_close = lambda endpoint, route, gateway_url=None: _gw_req((gateway_url or endpoint.gateway_url).rstrip("/") + "/_routes/" + route, method="DELETE")
def _tool_time(agent_dir):
    if not (sessions := list((agent_dir / "pi/sessions").glob("*.jsonl"))):
        return None
    total = 0.0
    for path in sessions:
        start = end = None
        for e in (x for x in read_jsonl(path) if x.get("type") == "message"):
            if (m := e["message"])["role"] == "assistant":
                total, start, end = total + (_sec(start, end) if end else 0.0), (e["timestamp"] if any(p.get("type") == "toolCall" for p in m.get("content", [])) else None), None
            elif m["role"] == "toolResult" and start is not None:
                end = e["timestamp"]
        total += _sec(start, end) if end else 0.0
    return total
def _code_commit():
    if commit := os.environ.get("LDM_RL_COMMIT") or os.environ.get("LDMRL_CODE_COMMIT"):
        return commit
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip() or None
    except FileNotFoundError:
        return None
def _call_rows(proxy, episode_id, rollout_id, provider, model, data_root):
    entries = sorted(read_jsonl(proxy / "index.jsonl"), key=lambda r: r["seq"])
    replayed = normalize_responses([{"id": e["seq"], "api": provider.api, "model": model.id, "context_window": model.context_window, "status": e["status"], "content_type": e.get("response_content_type"), "response_path": str((proxy / f"{e['seq']}.response.bin").resolve())}
                                    for e in entries if e.get("status") is not None and (e.get("outcome") == "ok" or (proxy / f"{e['seq']}.response.bin").is_file())])
    outcomes = {e["seq"]: classify_call(e, replayed.get(e["seq"], {}).get("message"), replayed.get(e["seq"], {}).get("overflow", False), replay_error=replayed.get(e["seq"], {}).get("replay_error")) for e in entries}
    rows = [build_call_row(call_id=f"{episode_id}:{e['seq']}", node_id=episode_id, seq=e["seq"], request_path=proxy / f"{e['seq']}.request.json", response_path=proxy / f"{e['seq']}.response.bin",
                           next_request_path=next_dialogue_request([proxy / f"{x['seq']}.request.json" for x in entries[i + 1:]], provider.api), extra={"rollout_id": rollout_id}, api=provider.api,
                           provider=provider.id, model=model.id, reasoning_visibility=model.reasoning_visibility, data_root=data_root, index_row=e, normalized=replayed[e["seq"]], context_window=model.context_window)
            for i, e in enumerate(entries) if outcomes[e["seq"]] in ("completed", "truncated")]
    return entries, rows, outcomes
def _publish(ctx, out, spec, record):
    ctx.storage.put_tree(record.episode_id, out, plain=("spec.json", "record.json", "calls.jsonl"))
    vals = {**asdict(spec), **record.versions, **record.usage, "episode_id": record.episode_id, "snapshot_id": spec.snapshot, "case_id": spec.snapshot.split("/")[0], "status": record.status, "failure": record.failure}
    ctx.index.upsert("episodes", [{k: vals[k] for k in columns("episodes") if k in vals}])
def run_episode(spec, case, profile, ctx) -> EpisodeRecord:
    out = episode_dir(Path(ctx.data_root), spec)
    out.parent.mkdir(parents=True, exist_ok=True)
    with (out.parent / f"{out.name}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise EpisodeBusyError(f"episode already running: {out}") from exc
        return _run_episode_locked(spec, case, profile, ctx)


def _run_episode_locked(spec, case, profile, ctx) -> EpisodeRecord:
    from ldm_rl.cases.adapter import CaseAdapter
    data_root, profile = Path(ctx.data_root), Path(profile)
    provider, model = resolve(ctx.providers, f"{spec.endpoint.provider}/{spec.endpoint.model}")
    out = episode_dir(data_root, spec)
    if (rec_path := out / "record.json").is_file():
        raw = {k: v for k, v in read_json(rec_path).items() if k not in {"request_overrides", "seed", "thread_env", "failure_detail"}}
        result, saved = EpisodeRecord(**{**raw, "calls": Path(raw["calls"])}), read_json(out / "spec.json")
        assert_no_gateway_credential(saved["endpoint"]["gateway_url"], label="existing spec.json endpoint.gateway_url")
        return _publish(ctx, out, EpisodeSpec(**{**saved, "endpoint": ModelEndpoint(**saved["endpoint"])}), result) or result
    runner, interrupted = build_episode_runner(getattr(getattr(ctx, "execution", None), "episode", "harbor")), sorted(p.name for p in out.parent.glob(out.name + ".interrupted-*") if p.is_dir())
    if out.exists():
        n = next(i for i in range(1, 10**6) if not (out.parent / f"{out.name}.interrupted-{i}").exists())
        out.rename(archived := out.parent / f"{out.name}.interrupted-{n}")
        interrupted.append(archived.name)
    (proxy := out / "raw/proxy").mkdir(parents=True, exist_ok=True)
    if provider.auth_scheme == "session":
        ident = spec.endpoint.api_key if spec.endpoint.api_key != "unused" else (spec.rollout_id or "-".join([spec.run_id, *spec.snapshot.split("/"), spec.group_id, f"p{spec.path_idx}", f"a{spec.attempt}", uuid.uuid4().hex]))
        if spec.rollout_id is not None and spec.rollout_id != ident:
            raise ValueError("session ID must match rollout_id")
        spec = replace(spec, rollout_id=ident, endpoint=replace(spec.endpoint, api_key=ident))
    assert_no_gateway_credential(spec.endpoint.gateway_url, label="episode spec.endpoint.gateway_url")
    write_json(out / "spec.json", asdict(spec))
    gw_url = resolve_local_gateway_url(ctx.deploy, fallback=getattr(ctx, "gateway_url", None) or spec.endpoint.gateway_url)
    snapshot = data_root / "snapshots" / spec.snapshot
    lease_sec = (ctx.deploy or {}).get("scheduler", {}).get("lease_sec")
    route, base_url, host = _register(spec, provider, model, proxy, data_root, gw_url, lease_sec) if lease_sec is not None else _register(spec, provider, model, proxy, data_root, gw_url)
    token, closed, close_stats = _CANCEL_TOKEN.get(), threading.Event(), {}
    def _close_once(force=False):
        if not closed.is_set():
            closed.set()
            try:
                if force:
                    _gw_req((gw_url or spec.endpoint.gateway_url).rstrip("/") + "/_routes/" + route + "?force=1", method="DELETE", timeout=5.0)
                else:
                    res = _close(spec.endpoint, route, gw_url)
                    if isinstance(res, dict):
                        close_stats.update(res)
            except HTTPError as exc:
                if exc.code != 404:
                    raise
    if token is not None:
        token.add_hook(lambda: _close_once(force=True))
    try:
        ex = runner.run(out=out, snapshot=snapshot, case=case, profile=profile, spec=spec, provider=provider, model=model, base_url=base_url, gateway_host=host, ctx=ctx)
    finally:
        _close_once()
    if token is not None and token.cancelled:
        raise EpisodeCancelledError(f"episode lease lost before completion: {out}")
    if not (proxy / "index.jsonl").is_file() and hasattr(ctx.storage, "exists") and hasattr(ctx.storage, "get_tree"):
        proxy_prefix = proxy.relative_to(data_root).as_posix()
        if ctx.storage.exists(f"{proxy_prefix}/_tree.tar.zst") or ctx.storage.exists(f"{proxy_prefix}/index.jsonl"):
            ctx.storage.get_tree(proxy_prefix, proxy)
    entries, rows, outcomes = _call_rows(proxy, ep_id := str(out.relative_to(data_root)), spec.rollout_id, provider, model, data_root)
    expected_calls = close_stats.get("calls") if "calls" in close_stats else None
    status, failure = classify(out, call_results=outcomes, wall_sec=ex.wall_sec, throttle_ratio=ctx.deploy.get("scheduler", {}).get("throttle_ratio", 0.2), context_window=model.context_window, expected_calls=expected_calls)
    sub_file, submission, admission = out / "raw/agent/submission/submission.json", None, []
    if status == "ok":
        submitted = read_json(sub_file)
        submission, admission = [x["relative_path"] for x in submitted], CaseAdapter(case).admit([sub_file.parent / x["file"] for x in submitted], read_json(snapshot / "visible/history.json")["observations"])
        (out / "submission").mkdir(exist_ok=True)
        (out / "submission/admission.jsonl").write_text(_jsonl(admission))
    (calls_path := out / "calls.jsonl").write_text(_jsonl(rows))
    usage = {"calls": len(entries), "truncated": sum(r["stop_reason"] == "length" for r in rows), **{k: sum(r["usage"].get(k, 0) for r in rows) for k in _TOKEN_KEYS},
             "attempts": sum(r.get("attempts", 1) for r in entries), "queue_wait_sec": sum(r.get("queue_wait_sec", 0) for r in entries),
             "model_wait_sec": sum(_sec(r["t_start"], r["t_end"]) for r in entries), "tool_sec": _tool_time(out / "raw/agent"), "wall_sec": ex.wall_sec}
    reqs = [request_view(provider.api, read_json(p)) for e in entries if (p := proxy / f"{e['seq']}.request.json").is_file()]
    versions = {"case_version": case.version, "profile_version": yaml.safe_load((profile / "profile.yaml").read_text())["version"], "pi_version": ex.pi_version,
                "code_commit": _code_commit(), "provider": provider.id, "api": provider.api, "model": model.id, "served_model": next((r["served_model"] for r in reversed(rows) if r["served_model"]), None),
                "reasoning_visibility": model.reasoning_visibility, "thinking_effective": reqs[-1].thinking_effective if reqs else None, "max_output_tokens_effective": reqs[-1].max_output_tokens_effective if reqs else None}
    store = str(Path(spec.endpoint.capture_store_path) / spec.endpoint.api_key) if spec.endpoint.capture_store_path else None
    capture = {"session_id": spec.endpoint.api_key, "base_url": provider.base_url, "store_path": store} if provider.auth_scheme == "session" else None
    record = EpisodeRecord(ep_id, status, failure, submission, admission, calls_path.relative_to(data_root), usage, versions, capture, interrupted, {"runner": ex.runner, "environment": ex.environment})
    if token is not None and token.cancelled:
        raise EpisodeCancelledError(f"episode lease lost before publish: {out}")
    write_json(rec_path, {**asdict(record), "calls": str(record.calls), "seed": spec.seed, "thread_env": {k: os.environ.get(k) for k in _THREAD_KEYS}, **({"failure_detail": ex.failure_detail} if ex.failure_detail is not None else {})})
    return _publish(ctx, out, spec, record) or record
