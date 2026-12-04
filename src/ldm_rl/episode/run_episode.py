"""Run one Harbor trial and preserve its raw model and agent records."""

import gzip
import json
import os
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from urllib.request import ProxyHandler, Request, build_opener

import yaml

from ldm_rl.tools.calls import build_call_row, next_dialogue_request, parse_response, successful_response

from .spec import EpisodeRecord, episode_dir
from .status import classify

_TASK_LOCK = threading.Lock()


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _register(endpoint, out_dir, request_overrides):
    url = urlsplit(endpoint.base_url)
    route = "episode-" + uuid.uuid4().hex
    root = urlunsplit((url.scheme, url.netloc, "", "", ""))
    capture = Path(endpoint.capture_store_path) / endpoint.api_key if endpoint.capture_store_path else None
    existing = [int(path.name.split(".")[0]) for path in capture.glob("*.request.json")] if capture else []
    body = json.dumps({"route": route, "out_dir": str(out_dir.resolve()),
                       "request_overrides": request_overrides,
                       "forward_key": endpoint.capture_base_url is not None,
                       "start_seq": max(existing, default=0) + 1}).encode()
    request = Request(root + "/_routes", data=body, headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(request) as response:
        response.read()
    return f"{root}/{route}/v1", url.hostname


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
    result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return result.stdout.strip() or os.environ.get("LDMRL_CODE_COMMIT")


def _call_rows(proxy, episode_id, rollout_id):
    index = proxy / "index.jsonl"
    entries = sorted((json.loads(line) for line in index.read_text().splitlines()), key=lambda row: row["seq"]) \
        if index.is_file() else []
    rows = []
    for i, entry in enumerate(entries):
        seq = entry["seq"]
        response = proxy / f"{seq}.response.bin"
        if not successful_response(entry.get("status"), entry.get("error"), response):
            continue
        next_request = next_dialogue_request([proxy / f"{later['seq']}.request.json" for later in entries[i + 1:]])
        rows.append(build_call_row(
            call_id=f"{episode_id}:{seq}", node_id=episode_id, seq=seq,
            request_path=proxy / f"{seq}.request.json", response_path=response,
            next_request_path=next_request,
            extra={"rollout_id": rollout_id},
        ))
    return entries, rows


def run_episode(spec, case, profile, data_root) -> EpisodeRecord:
    from ldm_rl.cases.adapter import CaseAdapter
    from ldm_rl.episode.make_task import make_task

    data_root, profile = Path(data_root), Path(profile)
    out = episode_dir(data_root, spec)
    record_path = out / "record.json"
    if record_path.is_file():
        record = json.loads(record_path.read_text())
        record.pop("request_overrides", None)
        record.pop("seed", None)
        record.pop("thread_env", None)
        record["calls"] = Path(record["calls"])
        return EpisodeRecord(**record)
    interrupted = sorted(path.name for path in out.parent.glob(out.name + ".interrupted-*") if path.is_dir())
    if out.exists():
        number = 1
        while (out.parent / f"{out.name}.interrupted-{number}").exists():
            number += 1
        archived = out.parent / f"{out.name}.interrupted-{number}"
        out.rename(archived)
        interrupted.append(archived.name)
    out.mkdir(parents=True, exist_ok=True)
    if not spec.endpoint.record and os.environ.get("LDM_ALLOW_DIRECT_CAPTURE") != "1":
        raise ValueError("direct capture is for tests only; use a recording proxy in series")
    if spec.endpoint.capture_base_url and spec.endpoint.record:
        identity = "-".join([spec.run_id, *spec.snapshot.split("/"), spec.group_id,
                             f"p{spec.path_idx}", f"a{spec.attempt}", uuid.uuid4().hex])
        spec = replace(spec, endpoint=replace(spec.endpoint, api_key=identity))
    _write_json(out / "spec.json", asdict(spec))
    config = yaml.safe_load((profile / "profile.yaml").read_text())
    request_overrides = spec.endpoint.request_overrides or (
        {"max_output_tokens": config["model"]["max_output_tokens"]}
        if spec.endpoint.api == "openai-responses" else {}
    )
    proxy = out / "raw/proxy"
    proxy.mkdir(parents=True, exist_ok=True)
    if spec.endpoint.record:
        base_url, host = _register(spec.endpoint, proxy, request_overrides)
    else:
        base_url = spec.endpoint.base_url
        host = urlsplit(base_url).hostname
    snapshot = data_root / "snapshots" / spec.snapshot
    with _TASK_LOCK:
        task = make_task(snapshot, case, profile, data_root / "tasks", allowed_hosts=[host])
    jobs = out / "harbor"
    jobs.mkdir(exist_ok=True)
    before = set(jobs.iterdir())
    started = time.monotonic()
    env = {**os.environ, "LDM_MODEL_KEY": spec.endpoint.api_key,
           "LDM_PROFILE_CONTEXT_WINDOW": str(config["model"]["context_window"]),
           "LDM_PROFILE_MAX_TOKENS": str(config["model"]["max_output_tokens"])}
    subprocess.run([
        "harbor", "run", "-p", str(task), "-a", "ldm_rl.episode.harbor_pi:LdmPi",
        "-m", f"harbor-endpoint/{spec.endpoint.model}", "--base-url", base_url,
        "--api-key-name", "LDM_MODEL_KEY", "--ak", f"model_api={spec.endpoint.api}",
        "--ak", f"thinking={config['model']['thinking']}", "--jobs-dir", str(jobs),
        "--n-attempts", "1", "--max-retries", "0", "--n-concurrent", "1",
    ], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    wall_time = time.monotonic() - started
    new_jobs = [path for path in set(jobs.iterdir()) - before if path.is_dir()]
    trials = list(new_jobs[0].glob("*/result.json")) if len(new_jobs) == 1 else []
    result = json.loads(trials[0].read_text()) if len(trials) == 1 else {}
    if len(trials) == 1 and (trials[0].parent / "agent").is_dir():
        shutil.copytree(trials[0].parent / "agent", out / "raw/agent", dirs_exist_ok=True)
    status, failure = classify(out)

    submission_file = out / "raw/agent/submission/submission.json"
    submission, admission = None, []
    if status == "ok":
        submitted = json.loads(submission_file.read_text())
        submission = [item["relative_path"] for item in submitted]
        files = [submission_file.parent / item["file"] for item in submitted]
        history = json.loads((snapshot / "visible/history.json").read_text())["observations"]
        admission = CaseAdapter(case).admit(files, history)
        (out / "submission").mkdir(exist_ok=True)
        (out / "submission/admission.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in admission)
        )

    episode_id = str(out.relative_to(data_root))
    entries, rows = _call_rows(proxy, episode_id, spec.rollout_id)
    token_usage, truncated, served_model = {}, 0, None
    for row in rows:
        response = Path(row["response_path"])
        parsed = parse_response(response.read_bytes())
        served_model = _served_model(response.read_bytes()) or served_model
        truncated += parsed["status"] == "incomplete"
        for key in ("input_tokens", "output_tokens", "total_tokens"):
            token_usage[key] = token_usage.get(key, 0) + parsed["usage"].get(key, 0)
        token_usage["cached_tokens"] = token_usage.get("cached_tokens", 0) + (
            parsed["usage"].get("input_tokens_details") or {}
        ).get("cached_tokens", 0)
    calls_path = out / "calls.jsonl"
    calls_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    usage = {"calls": len(entries), "truncated": truncated, **token_usage,
             "model_wait_sec": sum(_seconds(row["t_start"], row["t_end"]) for row in entries),
             "tool_sec": _tool_time(out / "raw/agent"), "wall_sec": wall_time}
    requests = [json.loads((proxy / f"{entry['seq']}.request.json").read_text())
                for entry in entries if (proxy / f"{entry['seq']}.request.json").is_file()]
    thinking = [(request.get("reasoning") or {}).get("effort", request.get("reasoning_effort"))
                for request in requests]
    max_tokens = [request.get("max_completion_tokens", request.get("max_output_tokens")) for request in requests]
    versions = {"case_version": case.version, "profile_version": config["version"],
                "pi_version": (result.get("agent_info") or {}).get("version"),
                "code_commit": _code_commit(),
                "model": spec.endpoint.model, "served_model": served_model,
                "thinking_effective": thinking[-1] if thinking else None,
                "max_output_tokens_effective": max_tokens[-1] if max_tokens else None}
    store = (str(Path(spec.endpoint.capture_store_path) / spec.endpoint.api_key)
             if spec.endpoint.capture_store_path else None)
    capture = ({"session_id": spec.endpoint.api_key, "base_url": spec.endpoint.capture_base_url,
                "store_path": store} if spec.endpoint.capture_base_url else None)
    record = EpisodeRecord(episode_id, status, failure, submission, admission, calls_path, usage, versions, capture, interrupted)
    data = asdict(record)
    data["calls"] = str(calls_path)
    data["request_overrides"] = request_overrides
    data["seed"] = spec.seed
    data["thread_env"] = {key: os.environ.get(key) for key in
                          ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TORCH_NUM_THREADS",
                           "NUMEXPR_NUM_THREADS")}
    _write_json(record_path, data)
    return record
