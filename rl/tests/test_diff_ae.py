"""H20 end-to-end comparison of the two Pi harnesses (design section 13.3)."""

import json
import multiprocessing
import os
import shutil
import socket
import subprocess
import sys
import time
import uuid
from dataclasses import replace
from pathlib import Path
from urllib.parse import quote

import pytest
import yaml

from ldm_rl.cases.adapter import CaseAdapter
from ldm_rl.cases.config import load_case
from ldm_rl.episode.run_episode import run_episode
from ldm_rl.episode.spec import EpisodeSpec, ModelEndpoint, episode_dir
from ldm_rl.gateway.client import resolve_gateway_url
from ldm_rl.index import SqliteIndex
from ldm_rl.normalize import normalize_responses, request_view
from ldm_rl.profile import PROFILE_DIR
from ldm_rl.providers.config import load_deploy, load_providers
from ldm_rl.sandbox.config import Execution
from ldm_rl.scheduler.backend import CompositeBackend, RunContext, build_backend
from ldm_rl.storage import LocalStorage
from ldm_rl.testing.fake_upstream.server import _compaction
from ldm_rl.testing.fake_upstream.wire import encode
from ldm_rl.tools.calls import classify_kind, parse_response
from ldm_rl.tools.diff_requests import diff_requests, diff_sessions
from ldm_rl.tts.campaign import run_tts_campaign

CANDIDATE = {"model_weights": [1, 1, 1], "model_share": 1, "memory": 1, "penetration": 1,
             "surface_share": 0, "mix": 1, "wind_power": 1, "strat": 1,
             "mix_depth": 1, "weather": 0}


def call(name, arguments):
    return {"function_calls": [{"name": name, "arguments": arguments}]}


def turns(scenario):
    good = [call("write", {"path": "candidate.json", "content": json.dumps(CANDIDATE)}),
            call("submit_candidates", {"candidates": ["candidate.json"]}), {"text": "Done."}]
    if scenario == "A":
        return good
    if scenario.startswith("B-"):
        # Pi chooses a cut using actual message size, not the provider's token usage.
        history = [call("bash", {"command": "head -c 45000 /dev/zero | tr \"\\0\" x"}) for _ in range(3)]
        trigger = ({"text": "Continue.", "usage": {"input": 200000, "output": 10}}
                   if scenario == "B-usage" else
                   {"text": "Truncated.", "status": "incomplete", "usage": {"input": 1000, "output": 1000}})
        return [*history, trigger, *good]
    if scenario == "C":
        probe = ("echo $0; echo $BASH_VERSION; a=(one two); echo ${a[1]}; "
                 "env | LC_ALL=C sort | sed -E '/^(HOSTNAME|AI_AGENT|LDM_[^=]*|PI_[^=]*|TERM)=/d; "
                 "s@^PATH=/tmp/harbor-pi-agent/bin:@PATH=@'; pwd; echo USER_BEGIN; whoami; echo USER_END; id -u; python -V; "
                 "PIP_DISABLE_PIP_VERSION_CHECK=1 python -m pip list --format=freeze; "
                 "python -c 'import numpy, scipy; print(\"imports ok\")'; "
                 "echo LISTING_BEGIN; ls -la /workspace/inputs; echo LISTING_END; "
                 "cat /workspace/inputs/task.md; "
                 "{ if echo test > /workspace/inputs/denied; then echo PROBE_WRITE_UNEXPECTED; "
                 "else echo PROBE_WRITE_FAILED; fi; } 2>&1; "
                 "echo NPROC_BEGIN; nproc; echo NPROC_END; echo MEMORY_BEGIN; free -m 2>&1; echo MEMORY_END; "
                 "for p in /opt/bench/evaluate.py /opt/bench/reference.json; do test -e $p && echo $p=present || echo $p=absent; done")
        return [call("bash", {"command": probe}), call("read", {"path": "/workspace/inputs/state.json"}),
                call("write", {"path": "edit.txt", "content": "before"}),
                call("edit", {"path": "edit.txt", "edits": [{"oldText": "before", "newText": "after"}]}),
                call("write", {"path": "/workspace/inputs/denied", "content": "no"}), *good]
    if scenario == "D":
        return [call("bash", {"command": "head -c 8193 /dev/zero > large.json"}),
                *[call("submit_candidates", {"candidates": paths}) for paths in
                  (["../escape.json"], ["wrong.txt"], ["large.json"], [], ["a.json"] * 5)], *good]
    return [{"text": "No submission."}] * 3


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


def serve(port, scenario, api):
    from aiohttp import web

    cursors = {}
    count = 0
    async def response(request):
        nonlocal count
        count += 1
        if count > 200:
            return web.json_response({"error": "script exhausted"}, status=500)
        body = await request.json()
        main = "submit_research" in json.dumps(body.get("tools", []))
        if main:
            messages = body.get("input", body.get("messages", body.get("contents", [])))
            submitted = has_call(messages, "submit_research")
            turn = {"text": "Done."} if submitted else call("submit_research", {"brief": "Start."})
        elif _compaction(body):
            turn = {"text": "Summary of the conversation."}
        else:
            if api == "openai-responses":
                key = body.get("prompt_cache_key", "episode")
                index = cursors.get(key, 0)
                cursors[key] = index + 1
            else:
                leaf = leaf_body(body, api)
                outputs = request_view(api, leaf).tool_results
                if scenario == "E":
                    key = "contents" if api == "google-generative-ai" else "messages"
                    index = sum(item.get("role") == "user" and bool(request_view(api, {key: [item]}).last_user)
                                for item in leaf.get(key, [])) - 1
                elif scenario.startswith("B-") and "Summary of the conversation." in json.dumps(leaf):
                    contents = json.dumps(outputs, ensure_ascii=False)
                    index = 4 + int("candidate.json" in contents) + int("Submission accepted" in contents)
                else:
                    index = len(outputs)
            script = turns(scenario)
            turn = script[min(max(index, 0), len(script) - 1)]
        content_type, chunks = encode(api, turn, body.get("model", "fake"), True)
        stream = web.StreamResponse(headers={"Content-Type": content_type})
        await stream.prepare(request)
        call_id = uuid.uuid4().hex
        for chunk in chunks:
            chunk = chunk.replace(b"call_0", ("call_" + call_id).encode())
            chunk = chunk.replace(b"toolu_0", ("toolu_" + call_id).encode())
            await stream.write(chunk)
        return stream

    app = web.Application()
    app.router.add_post("/{tail:.*}", response)
    web.run_app(app, host="0.0.0.0", port=port, print=None, access_log=None)


def port():
    with socket.socket() as sock:
        sock.bind(("0.0.0.0", 0))
        return sock.getsockname()[1]


def ready(number):
    for _ in range(100):
        try:
            with socket.create_connection(("127.0.0.1", number), timeout=0.2):
                return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError(f"server on port {number} did not start")


def requests(path, pattern):
    return sorted(path.glob(pattern), key=lambda p: int(p.name.split(".request")[0].split("-")[-1]))


def result_slots(request, api):
    if api == "openai-responses":
        return [(item, "output") for item in request["input"] if item.get("type") == "function_call_output"]
    if api == "openai-completions":
        return [(item, "content") for item in request["messages"] if item.get("role") == "tool"]
    if api == "anthropic-messages":
        return [(part, "content") for item in request["messages"] for part in
                (item.get("content") if isinstance(item.get("content"), list) else [])
                if part.get("type") == "tool_result"]
    return [(part["functionResponse"], "response") for item in request["contents"]
            for part in item.get("parts", []) if "functionResponse" in part]


def output_text(slot):
    def text(value):
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            return "".join(text(part) for part in value)
        if isinstance(value, dict):
            for key in ("output", "result", "content", "text", "error"):
                if key in value:
                    return text(value[key])
        return str(value)
    return text(slot[0][slot[1]])


def set_output(slot, text):
    def replace(value):
        if isinstance(value, str):
            return text
        if isinstance(value, list):
            assert len(value) == 1
            value[0] = replace(value[0])
        elif isinstance(value, dict):
            key = next(key for key in ("output", "result", "content", "text", "error") if key in value)
            value[key] = replace(value[key])
        else:
            raise TypeError(f"unsupported tool output: {type(value).__name__}")
        return value
    slot[0][slot[1]] = replace(slot[0][slot[1]])


def normalize_probe(request, api, permissions=False):
    outputs = result_slots(request, api)
    probe = output_text(outputs[0])
    before, listing = probe.split("LISTING_BEGIN\n", 1)
    listing, after = listing.split("LISTING_END\n", 1)
    # D031 / ADDENDUM 1: compare file names and sizes, not VFS metadata.
    entries = []
    for line in listing.splitlines():
        fields = line.split()
        if fields and fields[0] != "total" and fields[-1] not in (".", ".."):
            entries.append((fields[-1], int(fields[4])))
    before_memory, memory = after.split("MEMORY_BEGIN\n", 1)
    memory, rest = memory.split("MEMORY_END\n", 1)
    if "Mem:" in memory and "Swap:" in memory:
        normalized_memory = "<memory>\n"
    else:
        assert "free" in memory and ("not found" in memory or "No such file or directory" in memory)
        normalized_memory = "<memory:unavailable>\n"
    assert "PROBE_WRITE_FAILED" in before_memory and "PROBE_WRITE_UNEXPECTED" not in before_memory
    print("PROBE_WHOAMI:", before.split("USER_BEGIN\n", 1)[1].split("USER_END\n", 1)[0].strip())
    print("PROBE_NPROC:", before_memory.split("NPROC_BEGIN\n", 1)[1].split("NPROC_END\n", 1)[0].strip())
    print("PROBE_MEMORY:\n" + memory.rstrip())
    print("PROBE_INPUT_ENTRIES:", sorted(entries))
    set_output(outputs[0], before + repr(sorted(entries)) + before_memory + normalized_memory + rest)
    denied = output_text(outputs[4])
    assert ("ERRNO_30" in denied or "EROFS" in denied or
            (permissions and ("EACCES" in denied or "Permission denied" in denied))), denied
    print("PROBE_READ_ONLY:", denied)
    set_output(outputs[4], "<read-only filesystem>")
    return request


def safe_failure_detail(record, deploy):
    detail = record.get("failure_detail")
    token_file = deploy.get("gateway", {}).get("access_token_file")
    if detail is None or not token_file:
        return detail
    token = Path(token_file).read_text().strip()
    serialized = json.dumps(detail, ensure_ascii=False)
    return serialized.replace(quote(token, safe=""), "[redacted]").replace(token, "[redacted]") if token else serialized


def first_user_message(path, api):
    body = json.loads(path.read_bytes())
    key = "input" if api == "openai-responses" else "contents" if api == "google-generative-ai" else "messages"
    users = [item for item in body.get(key, []) if item.get("role") == "user"]
    assert users, f"missing user message in {path}"
    return request_view(api, {key: [users[0]]}).last_user


def backend_execution(backend, kind):
    return backend.by_kind[kind].execution if isinstance(backend, CompositeBackend) else backend.execution


def leaf_body(request, api):
    request = json.loads(json.dumps(request))
    key = "input" if api == "openai-responses" else "contents" if api == "google-generative-ai" else "messages"
    items = request.get(key, [])
    for index, item in enumerate(items):
        if item.get("role") == "user" and "## Current state" in json.dumps(item):
            request[key] = items[index:]
            return request
    # Requests after compaction may no longer include the original leaf prompt.
    return request


def leaf_turn(path, api):
    request = json.loads(path.read_bytes())
    leaf = leaf_body(request, api)
    key = "input" if api == "openai-responses" else "contents" if api == "google-generative-ai" else "messages"
    if not any(item.get("role") == "user" and "## Current state" in json.dumps(item)
               for item in leaf.get(key, [])):
        raise AssertionError(f"leaf user message not found in {path}")
    return leaf


@pytest.mark.skipif(os.environ.get("LDM_DIFF_AE") != "1", reason="H20 integration only")
@pytest.mark.parametrize("scenario", ["A", "B-usage", "B-truncation", "C", "D", "E"])
def test_diff_ae(tmp_path, monkeypatch, scenario):
    api = os.environ.get("LDM_DIFF_API", "openai-responses")
    case = load_case(Path("src/ldm_rl/cases/dev_d085/case.yaml"))
    assert case.images["task_image"] == "ldmrl-blackbox:d085"
    case = replace(case, campaign={**case.campaign, "rounds": 1})
    root = tmp_path / scenario
    root.mkdir()
    fake_port, proxy_port = port(), port()
    server = multiprocessing.Process(target=serve, args=(fake_port, scenario, api))
    server.start()
    proxy = None
    try:
        ready(fake_port)
        provider_path = root / "providers.yaml"
        provider_path.write_text(yaml.safe_dump({"providers": {"fake": {
            "api": api, "base_url": f"http://127.0.0.1:{fake_port}",
            "auth": {"scheme": "none"}, "models": {"fake": {
                "context_window": 262144, "max_output_tokens": 32768, "thinking": "high",
                "reasoning_visibility": "plaintext", "capabilities": {},
                "pi": {"reasoning": True, "input": ["text"], "compat": {"supportsStrictMode": True}},
            }}}}}))
        template = os.environ.get("LDM_DIFF_DEPLOY")
        if template:
            deploy = yaml.safe_load(Path(template).read_text())
            deploy["data_root"] = str(root)
            deploy["providers"] = str(provider_path)
            gateway_cfg = deploy.setdefault("gateway", {})
            expose = gateway_cfg.get("advertise", {}).get("mode") == "sandbox_expose"
            if not expose and gateway_cfg.get("listen") and gateway_cfg.get("url"):
                proxy_port = int(gateway_cfg["listen"].rsplit(":", 1)[1])
            else:
                gateway_cfg["listen"] = f"0.0.0.0:{proxy_port}"
            gateway_cfg["state_dir"] = str(root / "gateway")
            if gateway_cfg.get("url_file"):
                gateway_cfg["url_file"] = str(root / "gateway-url")
            if gateway_cfg.get("local_url"):
                gateway_cfg["local_url"] = f"http://127.0.0.1:{proxy_port}"
            if expose:
                gateway_cfg["advertise"]["port"] = proxy_port
            elif not gateway_cfg.get("url"):
                gateway = subprocess.check_output(["docker", "network", "inspect", "bridge", "--format",
                                                   "{{range .IPAM.Config}}{{.Gateway}}{{end}}"], text=True).strip()
                gateway_cfg["url"] = f"http://{gateway}:{proxy_port}"
        else:
            gateway = subprocess.check_output(["docker", "network", "inspect", "bridge", "--format",
                                               "{{range .IPAM.Config}}{{.Gateway}}{{end}}"], text=True).strip()
            deploy = {"data_root": str(root), "providers": str(provider_path), "storage": {"backend": "local"},
                      "gateway": {"listen": f"0.0.0.0:{proxy_port}", "url": f"http://{gateway}:{proxy_port}",
                                  "state_dir": str(root / "gateway")},
                      "tts": {"sidecar_image": os.environ["LDM_TTS_SIDECAR_IMAGE"],
                              "guest_dir": os.environ["LDM_TTS_GUEST_DIR"],
                              "guest_cache": os.environ["LDM_TTS_GUEST_CACHE"], "guest_task_id": "dev_d085"}}
        deploy.setdefault("scheduler", {}).setdefault("slots", {"episode": 2, "campaign": 1, "scorer": 1})
        deploy_path = root / "deploy.yaml"
        deploy_path.write_text(yaml.safe_dump(deploy))
        deploy = load_deploy(deploy_path)
        proxy = subprocess.Popen([sys.executable, "-m", "ldm_rl.gateway", "--deploy", str(deploy_path)],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        ready(proxy_port)
        gateway_url = resolve_gateway_url(deploy, wait_sec=60)
        backend = build_backend(deploy)
        execution = backend_execution(backend, "campaign")
        episode_execution = backend_execution(backend, "episode")
        ctx = RunContext(root, LocalStorage(root), SqliteIndex(root / "index.sqlite"),
                         load_providers(provider_path), gateway_url, deploy, execution)
        snapshot = root / "snapshots/dev_d085/diff/r0"
        CaseAdapter(case).r0_snapshot(snapshot)
        spec = EpisodeSpec("diff", "dev_d085/diff/r0", ModelEndpoint("fake", "fake", gateway_url),
                           42, "single", 0)
        campaign = root / "campaign"
        run_tts_campaign(case, "fake/fake", campaign, ctx)
        visible = campaign / "inputs/r0"
        for name in ("state.json", "history.json"):
            assert json.loads((visible / name).read_text()) == json.loads((snapshot / "visible" / name).read_text())
        assert (visible / "task.md").read_bytes() == (snapshot / "visible/task.md").read_bytes()
        # Both sides must see byte-identical inputs, including JSON key order.
        shutil.rmtree(snapshot / "visible")
        shutil.copytree(visible, snapshot / "visible")
        record = run_episode(spec, case, PROFILE_DIR, replace(ctx, execution=episode_execution))
        record_data = json.loads((episode_dir(root, spec) / "record.json").read_text())
        assert record_data["execution"]["runner"] == episode_execution.episode
        assert json.loads((campaign / "run.json").read_text())["tool_backend"] == (
            execution.tts_tools or deploy.get("tts", {}).get("tool_backend", "gondolin"))
        leaves = json.loads((campaign / "harness/branches/round_0001/leaves.json").read_text())["leaves"]
        expected = "policy_failure" if scenario == "E" else "ok"
        assert record.status == expected, (record.status, record.failure, safe_failure_detail(record_data, deploy))
        assert leaves[0]["status"] == expected, leaves[0]
        tts = requests(campaign / "harness/branches/round_0001/sessions/research_01/turns/round_0001_research_01/provider", "*.request.bin")
        episode = requests(episode_dir(root, spec) / "raw/proxy", "*.request.json")
        assert tts and episode, (tts, episode)
        if os.environ.get("LDM_DIFF_EPISODE_ONLY_LC") == "1":
            assert episode_execution.episode == "sandbox", "LC requires a sandbox episode deployment"
            local_spec = replace(spec, run_id="diff-local")
            local_ctx = replace(ctx, execution=Execution())
            local_record = run_episode(local_spec, case, PROFILE_DIR, local_ctx)
            assert local_record.status == expected, (local_record.status, local_record.failure)
            local_requests = requests(episode_dir(root, local_spec) / "raw/proxy", "*.request.json")
            assert local_requests
            first = diff_requests(local_requests[0], episode[0], mode="first", api=api)
            print(f"DIFF LC FIRST {scenario}: {first}")
            assert first.ok, str(first)
            assert first_user_message(local_requests[0], api) == first_user_message(episode[0], api)
            if scenario in ("C", "D"):
                mode = "tool_result" if scenario == "C" else "submission"
                cross = diff_requests(leaf_turn(local_requests[-1], api), leaf_turn(episode[-1], api),
                                      mode=mode, api=api)
                print(f"DIFF LC {scenario}: {cross}")
            elif scenario == "E":
                print(f"DIFF LC E: {diff_sessions(local_requests, episode, mode='nudge', api=api)}")
        if scenario == "A":
            for path in (tts[0], episode[0]):
                assert "Current working directory: /workspace" in path.read_text()
            report = diff_requests(tts[0], episode[0], mode="first", api=api)
        elif scenario.startswith("B-"):
            # The inherited main turn produces a separate history summary. Compare
            # the common turn-prefix summary without dropping any normal calls.
            history = [path for path in tts if classify_kind(json.loads(path.read_bytes()), api) == "compaction_history"]
            assert len(history) == 1
            assert all(classify_kind(json.loads(path.read_bytes()), api) != "compaction_history" for path in episode)
            tts_without_history = [path for path in tts if path not in history]
            for sequence in (tts_without_history, episode):
                summary = next(i for i, path in enumerate(sequence)
                               if classify_kind(json.loads(path.read_bytes()), api).startswith("compaction_"))
                previous = sequence[summary - 1]
                response_name = previous.name.replace(".request.bin", ".response.bin").replace(
                    ".request.json", ".response.bin")
                response_path = previous.with_name(response_name)
                if api == "openai-responses":
                    response = parse_response(response_path.read_bytes())
                    if scenario == "B-usage":
                        assert response["usage"]["input_tokens"] == 200000
                    else:
                        assert response["status"] == "incomplete"
                else:
                    item = {"id": 0, "api": api, "model": "fake", "context_window": 262144,
                            "status": 200, "content_type": "text/event-stream", "response_path": str(response_path)}
                    response = normalize_responses([item])[0]["message"]
                    if scenario == "B-usage":
                        assert response["usage"]["input"] == 200000
                    else:
                        assert response["stopReason"] == "length"
            report = diff_sessions(tts_without_history, episode, mode="compaction", api=api)
        elif scenario == "E":
            report = diff_sessions(tts, episode, mode="nudge", api=api)
            assert len(tts) == len(episode) == 3
        else:
            left, right = leaf_turn(tts[-1], api), leaf_turn(episode[-1], api)
            left_outputs = [output_text(slot) for slot in result_slots(left, api)]
            right_outputs = [output_text(slot) for slot in result_slots(right, api)]
            if scenario == "C":
                assert len(left_outputs) == len(right_outputs) == 7
                sandbox = deploy.get("sandbox", {})
                layout = {**sandbox.get("layout", {}),
                          **sandbox.get("profiles", {}).get(episode_execution.profile, {}).get("layout", {})}
                permissions = layout.get("readonly") == "permissions"
                left, right = normalize_probe(left, api, permissions), normalize_probe(right, api, permissions)
            else:
                for outputs in (left_outputs, right_outputs):
                    assert len(outputs) == 8
                    assert all(expected in output for expected, output in zip(
                        ("unsafe_artifact_path", "invalid_artifact_suffix", "artifact_too_large",
                         "fewer than 1", "more than 4"), outputs[1:6], strict=True))
                    assert "Submission accepted" in outputs[-1]
            report = diff_requests(left, right, mode="tool_result" if scenario == "C" else "submission", api=api)
        print(f"DIFF {scenario}: {report}")
        assert report.ok, str(report)
    finally:
        if proxy:
            proxy.terminate()
            proxy.wait(timeout=10)
        server.terminate()
        server.join(timeout=10)


@pytest.mark.skipif(os.environ.get("LDM_DIFF_LC_ROLE") not in ("local", "sandbox"),
                    reason="explicit cross-host LC comparison only")
@pytest.mark.parametrize("scenario", ["A", "C", "D", "E"])
def test_diff_lc(tmp_path, scenario):
    """Compare episodes from the same synthetic snapshot across hosts."""
    role = os.environ["LDM_DIFF_LC_ROLE"]
    reference = Path(os.environ["LDM_DIFF_LC_DIR"]) / scenario
    api = "openai-responses"
    case = load_case(Path("src/ldm_rl/cases/dev_d085/case.yaml"))
    case = replace(case, campaign={**case.campaign, "rounds": 1})
    root = tmp_path / scenario
    root.mkdir()
    fake_port, proxy_port = port(), port()
    server = multiprocessing.Process(target=serve, args=(fake_port, scenario, api))
    server.start()
    proxy = None
    try:
        ready(fake_port)
        provider_path = root / "providers.yaml"
        provider_path.write_text(yaml.safe_dump({"providers": {"fake": {
            "api": api, "base_url": f"http://127.0.0.1:{fake_port}", "auth": {"scheme": "none"},
            "models": {"fake": {"context_window": 262144, "max_output_tokens": 32768,
                                "thinking": "high", "reasoning_visibility": "plaintext",
                                "capabilities": {}, "pi": {"reasoning": True, "input": ["text"],
                                                            "compat": {"supportsStrictMode": True}}}},
        }}}))
        if role == "local":
            host = subprocess.check_output(["docker", "network", "inspect", "bridge", "--format",
                                            "{{range .IPAM.Config}}{{.Gateway}}{{end}}"], text=True).strip()
            deploy = {"storage": {"backend": "local"}, "gateway": {
                "url": f"http://{host}:{proxy_port}", "listen": f"0.0.0.0:{proxy_port}"}}
        else:
            deploy = yaml.safe_load(Path(os.environ["LDM_DIFF_DEPLOY"]).read_text())
            gateway = deploy["gateway"]
            gateway["listen"] = f"0.0.0.0:{proxy_port}"
            gateway["local_url"] = f"http://127.0.0.1:{proxy_port}"
            gateway["url_file"] = str(root / "gateway-url")
            if gateway.get("advertise", {}).get("mode") == "sandbox_expose":
                gateway["advertise"]["port"] = proxy_port
        deploy["data_root"] = str(root)
        deploy["providers"] = str(provider_path)
        deploy["gateway"]["state_dir"] = str(root / "gateway")
        deploy.setdefault("scheduler", {}).setdefault("slots", {"episode": 2, "campaign": 1, "scorer": 1})
        deploy_path = root / "deploy.yaml"
        deploy_path.write_text(yaml.safe_dump(deploy))
        deploy = load_deploy(deploy_path)
        proxy = subprocess.Popen([sys.executable, "-m", "ldm_rl.gateway", "--deploy", str(deploy_path)],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        ready(proxy_port)
        gateway_url = resolve_gateway_url(deploy, wait_sec=60)
        execution = backend_execution(build_backend(deploy), "episode")
        assert execution.episode == ("harbor" if role == "local" else "sandbox")
        ctx = RunContext(root, LocalStorage(root), SqliteIndex(root / "index.sqlite"),
                         load_providers(provider_path), gateway_url, deploy, execution)
        snapshot = root / "snapshots/dev_d085/lc/r0"
        if role == "local":
            CaseAdapter(case).r0_snapshot(snapshot)
        else:
            shutil.copytree(reference / "snapshot", snapshot)
        spec = EpisodeSpec("lc", "dev_d085/lc/r0", ModelEndpoint("fake", "fake", gateway_url),
                           42, "single", 0)
        record = run_episode(spec, case, PROFILE_DIR, ctx)
        expected = "policy_failure" if scenario == "E" else "ok"
        record_data = json.loads((episode_dir(root, spec) / "record.json").read_text())
        assert record.status == expected, (record.status, record.failure, safe_failure_detail(record_data, deploy))
        assert record_data["execution"]["runner"] == execution.episode
        episode = requests(episode_dir(root, spec) / "raw/proxy", "*.request.json")
        assert episode
        if role == "local":
            reference.mkdir(parents=True)
            shutil.copytree(snapshot, reference / "snapshot")
            (reference / "requests").mkdir()
            for path in episode:
                shutil.copy2(path, reference / "requests" / path.name)
            print(f"LC_REFERENCE {scenario}: {len(episode)} requests")
        else:
            local = requests(reference / "requests", "*.request.json")
            assert local
            first = diff_requests(local[0], episode[0], mode="first", api=api)
            print(f"LC_FIRST {scenario}: {first}")
            assert first.ok, str(first)
            assert first_user_message(local[0], api) == first_user_message(episode[0], api)
            if scenario in ("C", "D"):
                mode = "tool_result" if scenario == "C" else "submission"
                report = diff_requests(leaf_turn(local[-1], api), leaf_turn(episode[-1], api), mode=mode, api=api)
                print(f"LC_DIFFERENCES {scenario}: {report}")
            elif scenario == "E":
                print(f"LC_DIFFERENCES E: {diff_sessions(local, episode, mode='nudge', api=api)}")
    finally:
        if proxy:
            proxy.terminate()
            proxy.wait(timeout=10)
        server.terminate()
        server.join(timeout=10)
