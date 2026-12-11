"""Run one episode trial and preserve its raw model and agent records."""

import gzip
import json
import os
import subprocess
import uuid
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

import yaml

from ldm_rl.index.schema import columns
from ldm_rl.normalize import classify_call, normalize_responses, request_view
from ldm_rl.providers.config import resolve
from ldm_rl.tools.calls import build_call_row, next_dialogue_request

from .runners import _TASK_LOCK, build_episode_runner
from .spec import EpisodeRecord, EpisodeSpec, ModelEndpoint, episode_dir
from .status import classify

__all__ = ["_TASK_LOCK", "run_episode"]


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _register(spec, provider, model, proxy, data_root, gateway_url=None):
    endpoint = spec.endpoint
    url = (gateway_url or endpoint.gateway_url).rstrip("/")
    route = "episode-" + uuid.uuid4().hex
    capture = Path(endpoint.capture_store_path) / endpoint.api_key if endpoint.capture_store_path else None
    existing = [int(path.name.split(".")[0]) for path in capture.glob("*.request.json")] if capture else []
    body = {"route": route, "provider": provider.id, "model": model.id,
            "record_prefix": proxy.relative_to(data_root).as_posix(), "record": "full",
            "output_cap": None if provider.auth_scheme == "session" else model.max_output_tokens,
            "start_seq": max(existing, default=0) + 1,
            "tags": {"run_id": spec.run_id, "kind": "episode", "task_id": f"episode:{proxy.parent.parent.relative_to(data_root / 'episodes')}"}}
    request = Request(url + "/_routes", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(request) as response:
        base_url = json.load(response)["base_url"]
    return route, base_url, urlsplit(base_url).hostname


def _close(endpoint, route, gateway_url=None):
    url = (gateway_url or endpoint.gateway_url).rstrip("/")
    request = Request(url + "/_routes/" + route, method="DELETE")
    with build_opener(ProxyHandler({})).open(request) as response:
        return json.load(response)


def _seconds(start, end):
    return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()


def _served_model(raw):
    if raw.startswith(b"\x1f\x8b"):
        raw = gzip.decompress(raw)
    payload = raw.decode("utf-8")
    if payload.lstrip().startswith("{"):
        return json.loads(payload).get("model")
    model = None
    for line in payload.splitlines():
        if line.startswith("data:") and line[5:].strip() not in ("", "[DONE]"):
            event = json.loads(line[5:].strip())
            model = (event.get("response") or {}).get("model") or event.get("model") or model
    return model


def _tool_time(agent_dir):
    sessions = list((agent_dir / "pi/sessions").glob("*.jsonl"))
    if not sessions:
        return None
    total = 0.0
    for session in sessions:
        start, end = None, None
        for line in session.read_text().splitlines():
            entry = json.loads(line)
            if entry.get("type") != "message":
                continue
            message = entry["message"]
            if message["role"] == "assistant":
                if end is not None:
                    total += _seconds(start, end)
                start = entry["timestamp"] if any(
                    part.get("type") == "toolCall" for part in message.get("content", [])
                ) else None
                end = None
            elif message["role"] == "toolResult" and start is not None:
                end = entry["timestamp"]
        if end is not None:
            total += _seconds(start, end)
    return total


def _code_commit():
    if commit := os.environ.get("LDM_RL_COMMIT") or os.environ.get("LDMRL_CODE_COMMIT"):
        return commit
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return None
    return result.stdout.strip() or None


def _call_rows(proxy, episode_id, rollout_id, provider, model, data_root):
    index = proxy / "index.jsonl"
    entries = sorted((json.loads(line) for line in index.read_text().splitlines()), key=lambda row: row["seq"]) if index.is_file() else []
    items = [{"id": e["seq"], "api": provider.api, "model": model.id,
              "context_window": model.context_window, "status": e["status"],
              "content_type": e.get("response_content_type"),
              "response_path": str((proxy / f"{e['seq']}.response.bin").resolve())}
             for e in entries if e.get("status") is not None and (proxy / f"{e['seq']}.response.bin").is_file()]
    replayed = normalize_responses(items)
    outcomes = {e["seq"]: classify_call(e, replayed.get(e["seq"], {}).get("message"),
                                        replayed.get(e["seq"], {}).get("overflow", False)) for e in entries}
    rows = []
    for i, entry in enumerate(entries):
        seq = entry["seq"]
        if outcomes[seq] not in ("completed", "truncated"):
            continue
        next_request = next_dialogue_request([proxy / f"{later['seq']}.request.json" for later in entries[i + 1:]], provider.api)
        rows.append(build_call_row(call_id=f"{episode_id}:{seq}", node_id=episode_id, seq=seq,
            request_path=proxy / f"{seq}.request.json", response_path=proxy / f"{seq}.response.bin",
            next_request_path=next_request, extra={"rollout_id": rollout_id}, api=provider.api,
            provider=provider.id, model=model.id, reasoning_visibility=model.reasoning_visibility,
            data_root=data_root, index_row=entry, normalized=replayed[seq], context_window=model.context_window))
    return entries, rows, outcomes


def _publish(ctx, out, spec, record):
    ctx.storage.put_tree(record.episode_id, out, plain=("spec.json", "record.json", "calls.jsonl"))
    values = {**asdict(spec), **record.versions, **record.usage, "episode_id": record.episode_id,
              "snapshot_id": spec.snapshot, "case_id": spec.snapshot.split("/")[0],
              "status": record.status, "failure": record.failure}
    ctx.index.upsert("episodes", [{key: values[key] for key in columns("episodes") if key in values}])


def run_episode(spec, case, profile, ctx) -> EpisodeRecord:
    from ldm_rl.cases.adapter import CaseAdapter

    data_root, profile = Path(ctx.data_root), Path(profile)
    provider, model = resolve(ctx.providers, f"{spec.endpoint.provider}/{spec.endpoint.model}")
    out = episode_dir(data_root, spec)
    record_path = out / "record.json"
    if record_path.is_file():
        record = json.loads(record_path.read_text())
        record.pop("request_overrides", None)
        record.pop("seed", None)
        record.pop("thread_env", None)
        record.pop("failure_detail", None)
        record["calls"] = Path(record["calls"])
        result = EpisodeRecord(**record)
        saved_spec = json.loads((out / "spec.json").read_text())
        saved_spec["endpoint"] = ModelEndpoint(**saved_spec["endpoint"])
        _publish(ctx, out, EpisodeSpec(**saved_spec), result)
        return result
    execution_cfg = getattr(ctx, "execution", None)
    runner_kind = getattr(execution_cfg, "episode", "harbor") if execution_cfg is not None else "harbor"
    runner = build_episode_runner(runner_kind)
    interrupted = sorted(path.name for path in out.parent.glob(out.name + ".interrupted-*") if path.is_dir())
    if out.exists():
        number = 1
        while (out.parent / f"{out.name}.interrupted-{number}").exists():
            number += 1
        archived = out.parent / f"{out.name}.interrupted-{number}"
        out.rename(archived)
        interrupted.append(archived.name)
    out.mkdir(parents=True, exist_ok=True)
    if provider.auth_scheme == "session":
        identity = spec.endpoint.api_key
        if identity == "unused":
            identity = spec.rollout_id or "-".join([spec.run_id, *spec.snapshot.split("/"), spec.group_id,
                                                     f"p{spec.path_idx}", f"a{spec.attempt}", uuid.uuid4().hex])
        if spec.rollout_id is not None and spec.rollout_id != identity:
            raise ValueError("session ID must match rollout_id")
        spec = replace(spec, rollout_id=identity, endpoint=replace(spec.endpoint, api_key=identity))
    _write_json(out / "spec.json", asdict(spec))
    config = yaml.safe_load((profile / "profile.yaml").read_text())
    proxy = out / "raw/proxy"
    proxy.mkdir(parents=True, exist_ok=True)
    gateway_url = getattr(ctx, "gateway_url", None) or spec.endpoint.gateway_url
    route, base_url, host = _register(spec, provider, model, proxy, data_root, gateway_url)
    snapshot = data_root / "snapshots" / spec.snapshot
    try:
        execution = runner.run(
            out=out,
            snapshot=snapshot,
            case=case,
            profile=profile,
            spec=spec,
            provider=provider,
            model=model,
            base_url=base_url,
            gateway_host=host,
            ctx=ctx,
        )
    finally:
        _close(spec.endpoint, route, gateway_url)
    wall_time = execution.wall_sec
    failure_detail = execution.failure_detail
    episode_id = str(out.relative_to(data_root))
    entries, rows, outcomes = _call_rows(proxy, episode_id, spec.rollout_id, provider, model, data_root)
    status, failure = classify(out, call_results=outcomes, wall_sec=wall_time,
                               throttle_ratio=ctx.deploy.get("scheduler", {}).get("throttle_ratio", 0.2),
                               context_window=model.context_window)

    submission_file = out / "raw/agent/submission/submission.json"
    submission, admission = None, []
    if status == "ok":
        try:
            submitted = json.loads(submission_file.read_text())
            submission = [item["relative_path"] for item in submitted]
            files = [submission_file.parent / item["file"] for item in submitted]
            history = json.loads((snapshot / "visible/history.json").read_text())["observations"]
            admission = CaseAdapter(case).admit(files, history)
            (out / "submission").mkdir(exist_ok=True)
            (out / "submission/admission.jsonl").write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in admission)
            )
        except OSError as exc:
            status = "infra_failure"
            failure = "env_error"
            submission = None
            admission = []
            admit_error = f"{type(exc).__name__}: {exc}"
            failure_detail = (
                {"error": admit_error}
                if failure_detail is None
                else {**failure_detail, "admit_error": admit_error}
            )

    token_usage = {key: sum(row["usage"].get(key, 0) for row in rows)
                   for key in ("input_tokens", "output_tokens", "cached_tokens", "cache_write_tokens", "total_tokens")}
    served_model = next((row["served_model"] for row in reversed(rows) if row["served_model"]), None)
    calls_path = out / "calls.jsonl"
    calls_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    usage = {"calls": len(entries), "truncated": sum(row["stop_reason"] == "length" for row in rows), **token_usage,
             "attempts": sum(row.get("attempts", 1) for row in entries),
             "queue_wait_sec": sum(row.get("queue_wait_sec", 0) for row in entries),
             "model_wait_sec": sum(_seconds(row["t_start"], row["t_end"]) for row in entries),
             "tool_sec": _tool_time(out / "raw/agent"), "wall_sec": wall_time}
    requests = [request_view(provider.api, json.loads((proxy / f"{entry['seq']}.request.json").read_text()))
                for entry in entries if (proxy / f"{entry['seq']}.request.json").is_file()]
    versions = {"case_version": case.version, "profile_version": config["version"],
                "pi_version": execution.pi_version,
                "code_commit": _code_commit(),
                "provider": provider.id, "api": provider.api, "model": model.id, "served_model": served_model,
                "reasoning_visibility": model.reasoning_visibility,
                "thinking_effective": requests[-1].thinking_effective if requests else None,
                "max_output_tokens_effective": requests[-1].max_output_tokens_effective if requests else None}
    store = (str(Path(spec.endpoint.capture_store_path) / spec.endpoint.api_key)
             if spec.endpoint.capture_store_path else None)
    capture = ({"session_id": spec.endpoint.api_key, "base_url": provider.base_url,
                "store_path": store} if provider.auth_scheme == "session" else None)
    record = EpisodeRecord(
        episode_id, status, failure, submission, admission, calls_path.relative_to(data_root),
        usage, versions, capture, interrupted,
        {"runner": execution.runner, "environment": execution.environment},
    )
    data = asdict(record)
    if failure_detail is not None:
        data["failure_detail"] = failure_detail
    data["calls"] = str(record.calls)
    data["seed"] = spec.seed
    data["thread_env"] = {key: os.environ.get(key) for key in
                          ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TORCH_NUM_THREADS",
                           "NUMEXPR_NUM_THREADS")}
    _write_json(record_path, data)
    _publish(ctx, out, spec, record)
    return record
