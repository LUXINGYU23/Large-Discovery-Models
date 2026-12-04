#!/usr/bin/env bash
set -euo pipefail
# The deployment file supplies the data root, scheduler, sidecar and guest settings.
exec python - "$@" <<'PY'
import argparse
import json
import multiprocessing
import os
import shutil
import socket
import subprocess
import sys
import time
import uuid
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit, urlunsplit
from urllib.request import ProxyHandler, Request, build_opener

import yaml

from ldm_rl.cases.config import load_case
from ldm_rl.normalize import request_view
from ldm_rl.providers import load_deploy, load_providers, resolve
from ldm_rl.providers.config import _read_yaml
from ldm_rl.scheduler.runtime import open_deployment
from ldm_rl.testing.fake_upstream.wire import encode
from ldm_rl.tts.campaign import run_tts_campaign


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def ready(port):
    for _ in range(200):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError(f"server on port {port} did not start")


def has_call(value, name):
    if isinstance(value, list):
        return any(has_call(item, name) for item in value)
    if isinstance(value, dict):
        if value.get("type") in ("function_call", "tool_use") and value.get("name") == name:
            return True
        if isinstance(value.get("function"), dict) and value["function"].get("name") == name:
            return True
        if isinstance(value.get("functionCall"), dict) and value["functionCall"].get("name") == name:
            return True
        return any(has_call(item, name) for item in value.values())
    return False


def fake_server(api, port):
    """Scripted native responses; every new leaf receives a different candidate."""
    from aiohttp import web

    serial = 0
    count = 0

    async def handle(request):
        nonlocal serial, count
        count += 1
        if count > 500:
            return web.json_response({"error": "script exhausted"}, status=500)
        body = await request.json()
        tools = json.dumps(body.get("tools", []))
        content = json.dumps(body, ensure_ascii=False)
        if "onboard-probe:overflow" in content:
            return web.json_response({"error": {"message": "context_overflow", "code": "context_length_exceeded"}},
                                     status=400)
        if "onboard-probe:truncate" in content:
            content_type, chunks = encode(api, {"text": "truncated", "status": "incomplete",
                                                "usage": {"input": 10, "output": 16}},
                                          body.get("model", "fake"), True)
            return web.Response(body=b"".join(chunks), headers={"Content-Type": content_type})
        key = "input" if api == "openai-responses" else "contents" if api == "google-generative-ai" else "messages"
        messages = body.get(key, [])
        if "submit_research" in tools:
            latest_user = max((i for i, item in enumerate(messages) if item.get("role") == "user" and
                               request_view(api, {key: [item]}).last_user), default=-1)
            turn = ({"text": "Done."} if has_call(messages[latest_user + 1:], "submit_research") else
                    {"function_calls": [{"name": "submit_research", "arguments": {"brief": "Start."}}]})
        else:
            start = next((i for i, item in enumerate(messages) if item.get("role") == "user" and
                          "## Current state" in json.dumps(item)), 0)
            leaf = {**body, key: messages[start:]}
            results = request_view(api, leaf).tool_results
            if not results:
                serial += 1
                candidate = {"model_weights": [1, 1, 1], "model_share": 1, "memory": 1, "penetration": 1,
                             "surface_share": 0, "mix": 1, "wind_power": 1, "strat": 1,
                             "mix_depth": 1, "weather": 0}
                candidate["memory"] = 1 + serial / 100
                turn = {"function_calls": [{"name": "write", "arguments": {
                    "path": "candidate.json", "content": json.dumps(candidate)}}]}
            elif len(results) == 1:
                turn = {"function_calls": [{"name": "submit_candidates", "arguments": {
                    "candidates": ["candidate.json"]}}]}
            else:
                turn = {"text": "Done."}
        turn["reasoning"] = {"text": "Consider the task and the next action."}
        turn["usage"] = {"input": 80, "output": 20, "cached": 10}
        content_type, chunks = encode(api, turn, body.get("model", "fake"), True)
        response = web.StreamResponse(headers={"Content-Type": content_type})
        await response.prepare(request)
        call_id = uuid.uuid4().hex
        for chunk in chunks:
            chunk = chunk.replace(b"call_0", ("call_" + call_id).encode())
            chunk = chunk.replace(b"toolu_0", ("toolu_" + call_id).encode())
            await response.write(chunk)
        return response

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handle)
    web.run_app(app, host="127.0.0.1", port=port, print=None, access_log=None)


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def reasoning_replay(root, rows, api):
    checked = matched = no_next = 0
    for row in rows:
        thoughts = row.get("output", {}).get("reasoning", [])
        if not thoughts:
            continue
        current = root / row["request_path"]
        suffix = ".request.bin" if current.name.endswith(".request.bin") else ".request.json"
        if current.parent.name == "provider" and current.parent.parent.parent.name == "turns":
            siblings = sorted(current.parent.parent.parent.glob("*/provider/*" + suffix),
                              key=lambda p: (p.parent.parent.name, int(p.name.removesuffix(suffix).split("-")[-1])))
        else:
            siblings = sorted(current.parent.glob("*" + suffix),
                              key=lambda p: int(p.name.removesuffix(suffix).split("-")[-1]))
        try:
            following = siblings[siblings.index(current) + 1]
        except (ValueError, IndexError):
            no_next += 1
            continue
        body = json.loads(following.read_bytes())
        if api == "openai-responses":
            source = [item for item in body.get("input", []) if item.get("type") == "reasoning"]
        elif api == "openai-completions":
            source = [item.get("reasoning_content", "") for item in body.get("messages", [])
                      if item.get("role") == "assistant"]
        elif api == "anthropic-messages":
            source = [part for item in body.get("messages", []) for part in
                      (item.get("content") if isinstance(item.get("content"), list) else [])
                      if part.get("type") in ("thinking", "redacted_thinking")]
        else:
            source = [part for item in body.get("contents", []) for part in item.get("parts", [])
                      if part.get("thought")]
        encoded = json.dumps(source, ensure_ascii=False)
        checked += 1
        matched += int(all(json.dumps(text, ensure_ascii=False)[1:-1] in encoded for text in thoughts))
    return checked, matched, no_next


def native_tool_shape(path, api):
    raw = path.read_text(encoding="utf-8")
    if raw.lstrip().startswith("{"):
        events = [json.loads(raw)]
    else:
        events = [json.loads(line[5:].strip()) for line in raw.splitlines()
                  if line.startswith("data:") and line[5:].strip() not in ("", "[DONE]")]
    for event in events:
        if api == "openai-responses":
            item = event.get("item") or {}
            if item.get("type") == "function_call":
                return {"event": event.get("type"), "item_type": item["type"], "fields": sorted(item)}
        elif api == "openai-completions":
            for choice in event.get("choices", []):
                for item in (choice.get("delta") or choice.get("message") or {}).get("tool_calls", []):
                    return {"fields": sorted(item), "function_fields": sorted(item.get("function", {}))}
        elif api == "anthropic-messages":
            item = event.get("content_block") or {}
            if item.get("type") == "tool_use":
                return {"event": event.get("type"), "item_type": item["type"], "fields": sorted(item)}
        else:
            for candidate in event.get("candidates", []):
                for part in (candidate.get("content") or {}).get("parts", []):
                    if "functionCall" in part:
                        return {"part": "functionCall", "fields": sorted(part["functionCall"])}
    return "unknown"


def probe(gateway_url, provider, model, run_id, api, real):
    opener = build_opener(ProxyHandler({}))
    route = "probe-" + uuid.uuid4().hex
    spec = {"route": route, "provider": provider, "model": model,
            "record_prefix": f"onboarding/{run_id}/probes", "record": "full", "output_cap": None,
            "tags": {"run_id": run_id, "kind": "episode", "task_id": "provider-probe"}}
    def send(url, body=None, method="POST"):
        payload = json.dumps(body).encode() if body is not None else None
        request = Request(url, data=payload, method=method, headers={"Content-Type": "application/json"})
        try:
            with opener.open(request, timeout=600) as response:
                return response.status, dict(response.headers), response.read()
        except HTTPError as error:
            return error.code, dict(error.headers), error.read()
    status, _, _ = send(gateway_url + "/_routes", spec)
    if status != 201:
        raise RuntimeError(f"probe route registration failed: {status}")
    observed = []
    try:
        for kind in ("truncate", "overflow"):
            prompt = "x " * 1300000 if real and kind == "overflow" else f"onboard-probe:{kind}"
            if real and kind == "truncate":
                prompt = "Write a long numbered list of one hundred distinct animals."
            if api == "openai-responses":
                path = "responses"
                body = {"model": model, "input": [{"role": "user", "content": prompt}],
                        "max_output_tokens": 16, "stream": True}
            elif api == "openai-completions":
                path = "chat/completions"
                body = {"model": model, "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 16, "stream": True, "stream_options": {"include_usage": True}}
            elif api == "anthropic-messages":
                path = "v1/messages"
                body = {"model": model, "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 16, "stream": True}
            else:
                path = "models/" + quote(model, safe="") + ":streamGenerateContent?alt=sse"
                body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                        "generationConfig": {"maxOutputTokens": 16}}
            status, headers, raw = send(gateway_url + "/r/" + route + "/" + path, body)
            content_type = headers.get("Content-Type", "")
            events = []
            if "json" in content_type and "event-stream" not in content_type:
                events = [json.loads(raw)]
            else:
                for line in raw.decode("utf-8", errors="replace").splitlines():
                    if line.startswith("data:") and line[5:].strip() not in ("", "[DONE]"):
                        events.append(json.loads(line[5:]))
            shapes = []
            for event in events:
                if event.get("type") in ("response.incomplete", "message_delta"):
                    shapes.append({"type": event.get("type"), "details":
                                   (event.get("response") or {}).get("incomplete_details", event.get("delta"))})
                for choice in event.get("choices", []):
                    if choice.get("finish_reason"):
                        shapes.append({"finish_reason": choice["finish_reason"]})
                for candidate in event.get("candidates", []):
                    if candidate.get("finishReason"):
                        shapes.append({"finishReason": candidate["finishReason"]})
                if "error" in event:
                    shapes.append({"error": event["error"]})
            usage = next((event.get("usage") or (event.get("response") or {}).get("usage") or
                          event.get("usageMetadata") for event in reversed(events)
                          if event.get("usage") or (event.get("response") or {}).get("usage") or
                          event.get("usageMetadata")), None)
            observed.append({"kind": kind, "status": status, "content_type": content_type,
                             "shapes": shapes, "usage": usage})
    finally:
        send(gateway_url + "/_routes/" + route, method="DELETE")
    return observed


def main():
    parser = argparse.ArgumentParser(description="Run a three-round provider onboarding through the gateway")
    parser.add_argument("model_ref")
    parser.add_argument("--deploy", default=os.environ.get("LDM_ONBOARD_DEPLOY"), required=not os.environ.get("LDM_ONBOARD_DEPLOY"))
    parser.add_argument("--replay", action="store_true", help="use a scripted protocol-native upstream")
    parser.add_argument("--case", type=Path, default=Path("src/ldm_rl/cases/dev_d085/case.yaml"))
    parser.add_argument("--report", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    deploy = load_deploy(Path(args.deploy).resolve())
    providers_path = Path(deploy["providers"]).resolve()
    providers = load_providers(providers_path)
    provider, model = resolve(providers, args.model_ref)
    allowed = deploy.get("verify", {}).get("real_providers", [])
    if not args.replay and (args.model_ref not in allowed or provider.key_file is None or not provider.key_file.is_file()):
        args.replay = True
    if not args.replay and provider.base_url.rstrip("/") != "https://api.deepseek.com/v1":
        raise ValueError("real verification is limited to the configured official DeepSeek model")
    root = Path(deploy["data_root"]).resolve()
    run_id = "onboard-" + uuid.uuid4().hex[:12]
    work = root / "onboarding" / run_id
    work.mkdir(parents=True)
    case_dir = work / "case"
    shutil.copytree(args.case.resolve().parent, case_dir)
    case_path = case_dir / args.case.name
    case_data = yaml.safe_load(case_path.read_text())
    case_data["campaign"]["rounds"] = 3
    case_path.write_text(yaml.safe_dump(case_data, sort_keys=False))
    # A private configuration copy changes only the replay upstream when requested.
    raw_providers = _read_yaml(providers_path)
    fake = None
    if args.replay:
        fake_port = free_port()
        fake = multiprocessing.Process(target=fake_server, args=(provider.api, fake_port))
        fake.start()
        ready(fake_port)
        entry = raw_providers["providers"][provider.id]
        entry["base_url"] = f"http://127.0.0.1:{fake_port}"
        entry["auth"] = {"scheme": "none"}
        entry["retry"] = {"max": 0}
    config_path = work / "providers.yaml"
    config_path.write_text(yaml.safe_dump(raw_providers, sort_keys=False))
    gateway_port = free_port()
    original_url = urlsplit(deploy["gateway"]["url"])
    host = original_url.hostname
    deploy["providers"] = str(config_path)
    deploy["gateway"] = {"listen": f"0.0.0.0:{gateway_port}",
                         "url": urlunsplit((original_url.scheme, f"{host}:{gateway_port}", "", "", "")),
                         "state_dir": str(work / "gateway")}
    deploy_path = work / "deploy.yaml"
    deploy_path.write_text(yaml.safe_dump(deploy, sort_keys=False))
    gateway = subprocess.Popen([sys.executable, "-m", "ldm_rl.gateway", "--deploy", str(deploy_path)])
    try:
        ready(gateway_port)
        ctx, _ = open_deployment(deploy_path)
        case = load_case(case_path, m=4)
        run_dir = root / "campaigns" / case.case_id / run_id
        campaign = run_tts_campaign(case, args.model_ref, run_dir, ctx, seed=args.seed)
        completed_rounds = campaign.engine.state.next_round
        if completed_rounds != 3:
            raise RuntimeError(f"campaign completed {completed_rounds} rounds, expected 3")
        leaf_files = sorted((run_dir / "harness/branches").glob("round_*/leaves.json"))
        leaf_statuses = Counter(leaf["status"] for path in leaf_files for leaf in json.loads(path.read_text())["leaves"])
        if len(leaf_files) != 3:
            raise RuntimeError(f"campaign has {len(leaf_files)} durable leaf batches, expected 3")
        export = root / "tts_export" / case.case_id / run_id
        def cli(*arguments):
            subprocess.run([sys.executable, "-m", "ldm_rl.cli", *map(str, arguments)], check=True)
        cli("export-tree", "--deploy", deploy_path, "--run-dir", run_dir, "--output", export)
        snapshot = f"{case.case_id}/{run_id}/r0"
        cli("sample", "--deploy", deploy_path, "--case", case_path, "--run-id", run_id,
            "--snapshot", snapshot, "--model-ref", args.model_ref, "--m", "4", "--seed", str(args.seed))
        episode_root = root / "episodes" / run_id
        record_paths = list(episode_root.rglob("record.json"))
        records = [json.loads(path.read_text()) for path in record_paths]
        latest = {}
        for path, record in zip(record_paths, records, strict=True):
            spec = json.loads((path.parent / "spec.json").read_text())
            position, attempt = spec["path_idx"], spec.get("attempt", 0)
            if position not in latest or attempt > latest[position][0]:
                latest[position] = (attempt, record)
        tts_rows = lines(export / "calls.jsonl")
        episode_rows = []
        for record in records:
            episode_rows.extend(lines(root / record["calls"]))
        rows = tts_rows + episode_rows
        probes = probe(ctx.gateway_url, provider.id, model.id, run_id, provider.api, not args.replay)
        if probes[0]["status"] != 200 or probes[1]["status"] != 400:
            raise RuntimeError(f"unexpected probe results: {probes}")
        gateway_rows = lines(work / "probes/index.jsonl") + lines(run_dir / "gateway/index.jsonl")
        for path in episode_root.rglob("raw/proxy/index.jsonl"):
            gateway_rows.extend(lines(path))
        attempts = lines(work / "probes/attempts.jsonl") + lines(run_dir / "gateway/attempts.jsonl")
        for path in episode_root.rglob("raw/proxy/attempts.jsonl"):
            attempts.extend(lines(path))
        checked, matched, no_next = reasoning_replay(root, rows, provider.api)
        tts_f = reasoning_replay(root, tts_rows, provider.api)
        episode_f = reasoning_replay(root, episode_rows, provider.api)
        usage = Counter()
        for row in rows:
            usage.update(row.get("usage", {}))
        probe_tokens = Counter()
        for observation in probes:
            counts = observation.get("usage") or {}
            probe_tokens["input_tokens"] += counts.get("input_tokens", counts.get("prompt_tokens", counts.get("promptTokenCount", 0)))
            probe_tokens["output_tokens"] += counts.get("output_tokens", counts.get("completion_tokens", counts.get("candidatesTokenCount", 0)))
        cache_rate = (f"{usage['cached_tokens'] / usage['input_tokens']:.2%}"
                      if usage.get("input_tokens") else "unknown")
        stops = Counter(row.get("stop_reason") for row in rows)
        failures = sum(bool(row.get("tool_results_missing")) for row in rows)
        tool_rows = [row for row in rows if row.get("output", {}).get("tool_calls")]
        tool_shape = "unknown"
        if tool_rows:
            sample = tool_rows[0]["output"]["tool_calls"][0]
            native_request = json.loads((root / tool_rows[0]["request_path"]).read_bytes())
            tool_shape = {"normalized_fields": sorted(sample), "first_tool_name": sample.get("name"),
                          "argument_json_type": type(json.loads(sample["arguments"])).__name__,
                          "native_request_fields": sorted(native_request),
                          "native_response": native_tool_shape(root / tool_rows[0]["response_path"], provider.api)}
        rates = sum(row.get("status") == 429 for row in attempts)
        retry_after = sum(row.get("status") == 429 and row.get("retry_after_sec") is not None for row in attempts)
        if set(latest) != set(range(4)) or any(record["status"] == "infra_failure" for _, record in latest.values()) or failures:
            raise RuntimeError(f"episode paths={sorted(latest)}, missing tool results={failures}")
        visible = sum(bool(row.get("output", {}).get("reasoning")) for row in rows)
        opaque = sum(bool(row.get("output", {}).get("reasoning_opaque")) for row in rows)
        reasoning_forms = set()
        for row in rows:
            if not row.get("output", {}).get("reasoning"):
                continue
            raw = (root / row["response_path"]).read_bytes()
            for marker in ("reasoning_text", "reasoning_content", "encrypted_content", "thinking", "thought"):
                if json.dumps(marker).encode() in raw:
                    reasoning_forms.add(marker)
        if model.reasoning_visibility == "plaintext" and not visible:
            raise RuntimeError("registered plaintext reasoning was not observed")
        label = "Replay, not verified against the real provider" if args.replay else "Measured against the official DeepSeek provider"
        text = f'''# {provider.id} onboarding: {model.id}

**{label}.** API: `{provider.api}`. Commit: `{os.environ.get("LDM_RL_COMMIT", "unknown")}`. Run: `{run_id}`. Seed: {args.seed}.

- TTS: {completed_rounds} rounds, leaf statuses: {dict(leaf_statuses)}. Episode group: m=4, {len(records)} total attempt records; latest statuses: {dict(Counter(record["status"] for _, record in latest.values()))}.
- Served models: {sorted({row.get("served_model") for row in rows if row.get("served_model")})}. Registered context window: {model.context_window}; output limit: {model.max_output_tokens}; thinking: `{model.thinking}`.
- Registered reasoning visibility: `{model.reasoning_visibility}`. Calls with visible reasoning: {visible}; calls with opaque reasoning: {opaque}; observed wire markers: {sorted(reasoning_forms)}. Diff F: {matched}/{checked} reasoning-bearing calls replayed verbatim in the next request; {no_next} had no following recorded request in that session. TTS checked/matched/no-next: {tts_f}; episode checked/matched/no-next: {episode_f}.
- Campaign and episode token usage: {dict(usage)}; probe usage: {dict(probe_tokens)} (errors may omit usage). Cache hit rate: {usage.get("cached_tokens", 0)}/{usage.get("input_tokens", 0)} input tokens ({cache_rate}).
- Stop reasons: {dict(stops)}. Truncation and overflow probe results (including usage where returned): `{json.dumps(probes, ensure_ascii=False)}`.
- Tool calls: {sum(len(r.get("output", {}).get("tool_calls", [])) for r in rows)}; missing tool results: {failures}. Observed shape: `{tool_shape}`. The native request and response bytes are retained in the run records.
- Gateway: {len(gateway_rows)} logical calls, {len(attempts)} attempts, {rates} HTTP 429 responses ({rates / len(attempts) if attempts else 0:.2%} of attempts); {retry_after} of those included a retry delay. This is an observation of this run, not a limit estimate.

Data root: `{root}`; campaign: `{run_dir}`; episodes: `{episode_root}`. Cross-turn reasoning replay and unobserved errors are unknown.
'''
        report = args.report or Path("docs/providers") / f"{provider.id}.md"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(text)
        print(text, flush=True)
        print(f"ONBOARD_REPORT={report}", flush=True)
    finally:
        gateway.terminate()
        gateway.wait(timeout=30)
        if fake:
            fake.terminate()
            fake.join(timeout=30)


if __name__ == "__main__":
    main()
PY
