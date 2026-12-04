import gzip
import importlib
import json
import shutil
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from ldm_rl.episode.spec import EpisodeRecord, EpisodeSpec, ModelEndpoint, episode_dir

run_module = importlib.import_module("ldm_rl.episode.run_episode")
group_module = importlib.import_module("ldm_rl.episode.run_group")


def test_served_model_from_stream_and_compressed_json():
    stream = b'data: {"type":"response.completed","response":{"model":"served"}}\n\ndata: [DONE]\n\n'
    assert run_module._served_model(stream) == "served"
    assert run_module._served_model(b'data: {"model":"chat-served","choices":[]}\n\n') == "chat-served"
    assert run_module._served_model(gzip.compress(b'{"model":"served"}')) == "served"


def test_tool_time_counts_overlapping_tool_calls_once(tmp_path):
    sessions = tmp_path / "pi/sessions"
    sessions.mkdir(parents=True)
    entries = [
        {"type": "message", "timestamp": "2026-01-01T00:00:00Z",
         "message": {"role": "assistant", "content": [{"type": "toolCall"}, {"type": "toolCall"}]}},
        {"type": "message", "timestamp": "2026-01-01T00:00:01Z", "message": {"role": "toolResult"}},
        {"type": "message", "timestamp": "2026-01-01T00:00:03Z", "message": {"role": "toolResult"}},
        {"type": "message", "timestamp": "2026-01-01T00:00:06Z",
         "message": {"role": "assistant", "content": [{"type": "toolCall"}]}},
        {"type": "message", "timestamp": "2026-01-01T00:00:08Z", "message": {"role": "toolResult"}},
    ]
    (sessions / "session.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in entries))
    assert run_module._tool_time(tmp_path) == 5.0
    assert run_module._tool_time(tmp_path / "missing") is None


def test_code_commit_from_archive_environment(monkeypatch):
    monkeypatch.setattr(run_module.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=""))
    monkeypatch.setenv("LDMRL_CODE_COMMIT", "commit-from-runner")
    assert run_module._code_commit() == "commit-from-runner"


def test_capture_retry_continues_session_sequence(tmp_path, monkeypatch):
    session = tmp_path / "capture" / "rollout"
    session.mkdir(parents=True)
    (session / "1.request.json").write_text("{}")
    (session / "2.request.json").write_text("{}")
    registered = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return b"{}"

    class Opener:
        def open(self, request):
            registered.append(json.loads(request.data))
            return Response()

    monkeypatch.setattr(run_module, "build_opener", lambda *_: Opener())
    endpoint = ModelEndpoint("http://recorder/v1", "fake", "openai-responses", "rollout",
                             capture_base_url="http://capture/v1", capture_store_path=str(session.parent))
    run_module._register(endpoint, tmp_path / "record", {})
    assert registered[0]["forward_key"] is True and registered[0]["start_seq"] == 3


def test_episode_records_calls_submission_and_run_isolation(tmp_path, monkeypatch):
    calls = []
    registrations = []
    case_module = ModuleType("ldm_rl.cases.adapter")

    class Adapter:
        def __init__(self, case):
            pass

        def admit(self, files, history):
            assert [path.read_text() for path in files] == ['{"value":1}', '{"value":1}']
            assert history == []
            return [{"canonical_id": "same", "reason": None} for _ in files]

    case_module.CaseAdapter = Adapter
    task_module = ModuleType("ldm_rl.episode.make_task")
    task_module.make_task = lambda *args, **kwargs: tmp_path / "task"
    monkeypatch.setitem(sys.modules, case_module.__name__, case_module)
    monkeypatch.setitem(sys.modules, task_module.__name__, task_module)
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return b"{}"

    class Opener:
        def open(self, request):
            registrations.append(json.loads(request.data))
            return Response()

    monkeypatch.setattr(run_module, "build_opener", lambda *_: Opener())
    fixture = Path("tests/fixtures/calls")

    def run(command, **kwargs):
        if command[0] == "git":
            return SimpleNamespace(stdout="commit\n")
        calls.append(command)
        jobs = Path(command[command.index("--jobs-dir") + 1])
        root = jobs.parent
        proxy = root / "raw/proxy"
        request = json.loads((fixture / "tool.request.bin").read_text())
        if "harbor-endpoint/chat" in command:
            request.update(reasoning_effort="high", max_completion_tokens=1234)
            request.pop("reasoning", None)
        (proxy / "1.request.json").write_text(json.dumps(request))
        response = (fixture / "tool.response.bin").read_bytes().replace(b'"cached_tokens": 0',
                                                                        b'"cached_tokens": 7')
        (proxy / "1.response.bin").write_bytes(response)
        (proxy / "index.jsonl").write_text(json.dumps({
            "seq": 1, "status": 200, "error": None,
            "t_start": "2026-01-01T00:00:00+00:00", "t_end": "2026-01-01T00:00:01+00:00",
        }) + "\n")
        trial = jobs / "job/trial"
        submission = trial / "agent/submission"
        (submission / "files").mkdir(parents=True)
        (submission / "files/0.json").write_text('{"value":1}')
        (submission / "files/1.json").write_text('{"value":1}')
        (submission / "submission.json").write_text(json.dumps([
            {"relative_path": "candidate.json", "file": "files/0.json"},
            {"relative_path": "candidate.json", "file": "files/1.json"},
        ]))
        (trial / "result.json").write_text(json.dumps({"exception_info": None, "agent_info": {"version": "0.85.1"}}))
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(run_module.subprocess, "run", run)
    profile = tmp_path / "profile"
    profile.mkdir()
    (profile / "profile.yaml").write_text('version: v1\nmodel: {thinking: high, max_output_tokens: 32768, context_window: 123456}\n')
    snapshot = tmp_path / "snapshots/case/source/r0/visible"
    snapshot.mkdir(parents=True)
    (snapshot / "history.json").write_text('{"observations": []}')
    case = SimpleNamespace(version="1")
    spec = EpisodeSpec("one", "case/source/r0", ModelEndpoint("http://proxy/v1", "fake", "openai-responses"),
                       42, "g", 0)
    old_proxy = episode_dir(tmp_path, spec) / "raw/proxy"
    old_proxy.mkdir(parents=True)
    (old_proxy / "index.jsonl").write_text('{"seq": 99}\n')
    record = run_module.run_episode(spec, case, profile, tmp_path)
    assert record.interrupted == ["p0-a0.interrupted-1"]
    assert (old_proxy.parent.parent.parent / "p0-a0.interrupted-1/raw/proxy/index.jsonl").exists()
    assert len(record.calls.read_text().splitlines()) == 1
    assert record.status == "ok" and record.submission == ["candidate.json", "candidate.json"]
    assert len(record.admission) == 2 and record.usage["calls"] == 1 and record.usage["cached_tokens"] == 7
    assert json.loads(record.calls.read_text())["kind"] == "normal"
    assert (episode_dir(tmp_path, spec) / "record.json").exists()
    assert registrations[0]["request_overrides"] == {"max_output_tokens": 32768}
    assert json.loads((episode_dir(tmp_path, spec) / "record.json").read_text())["request_overrides"] == {
        "max_output_tokens": 32768
    }
    saved = json.loads((episode_dir(tmp_path, spec) / "record.json").read_text())
    request = json.loads((fixture / "tool.request.bin").read_text())
    assert saved["seed"] == 42 and "OMP_NUM_THREADS" in saved["thread_env"]
    assert saved["versions"]["thinking_effective"] == (request.get("reasoning") or {}).get("effort")
    assert spec.endpoint.request_overrides == {}
    assert run_module.run_episode(spec, case, profile, tmp_path) == record
    endpoint = replace(spec.endpoint, request_overrides={"max_output_tokens": 1024})
    second = replace(spec, run_id="two", endpoint=endpoint)
    run_module.run_episode(second, case, profile, tmp_path)
    assert registrations[1]["request_overrides"] == {"max_output_tokens": 1024}
    assert json.loads((episode_dir(tmp_path, second) / "record.json").read_text())["request_overrides"] == {
        "max_output_tokens": 1024
    }
    assert len(calls) == 2

    chat_endpoint = ModelEndpoint("http://recorder/v1", "chat", "openai-completions",
                                  capture_base_url="http://capture/v1")
    chat = replace(spec, run_id="captured", endpoint=chat_endpoint, rollout_id="rollout")
    first = run_module.run_episode(chat, case, profile, tmp_path)
    assert first.versions["thinking_effective"] == "high"
    assert first.versions["max_output_tokens_effective"] == 1234
    retry = run_module.run_episode(replace(chat, attempt=1), case, profile, tmp_path)
    other_visible = tmp_path / "snapshots/other/source/r0/visible"
    other_visible.mkdir(parents=True)
    (other_visible / "history.json").write_text('{"observations": []}')
    other = run_module.run_episode(replace(chat, snapshot="other/source/r0"), case, profile, tmp_path)
    assert len({first.capture["session_id"], retry.capture["session_id"], other.capture["session_id"]}) == 3
    assert "case-source-r0-g-p0-a0" in first.capture["session_id"]
    assert "-a1-" in retry.capture["session_id"]
    assert "other-source-r0" in other.capture["session_id"]

    direct_endpoint = ModelEndpoint("http://capture/v1", "fake", "openai-responses", api_key="session-1",
                                    capture_base_url="http://capture/v1", record=False)
    direct = replace(spec, run_id="direct", endpoint=direct_endpoint, rollout_id="session-1")
    with pytest.raises(ValueError, match="recording proxy"):
        run_module.run_episode(direct, case, profile, tmp_path)
    monkeypatch.setenv("LDM_ALLOW_DIRECT_CAPTURE", "1")
    direct_record = run_module.run_episode(direct, case, profile, tmp_path)
    assert direct_record.capture == {"session_id": "session-1", "base_url": "http://capture/v1",
                                     "store_path": None}
    assert len(registrations) == 5
    assert calls[-1][calls[-1].index("--base-url") + 1] == "http://capture/v1"


def test_rebuild_skips_reset_and_matches_next_attempt(tmp_path):
    proxy = tmp_path / "proxy"
    proxy.mkdir()
    fixture = Path("tests/fixtures/calls")
    for seq, name in [(1, "tool"), (2, "tool-result"), (3, "tool-result")]:
        shutil.copyfile(fixture / f"{name}.request.bin", proxy / f"{seq}.request.json")
        shutil.copyfile(fixture / f"{name}.response.bin", proxy / f"{seq}.response.bin")
    entries = [{"seq": 1, "status": 200}, {"seq": 2, "status": None, "error": "reset"},
               {"seq": 3, "status": 200}]
    (proxy / "index.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in entries))
    _, rows = run_module._call_rows(proxy, "episode", None)
    assert [row["seq"] for row in rows] == [1, 3]
    assert len(rows[0]["tool_results"]) == 1 and not rows[0]["tool_results_missing"]


def test_group_retries_only_retryable_infra_and_keeps_order(monkeypatch, tmp_path):
    calls = []
    lock = threading.Lock()
    active = 0
    peak = 0

    def run(spec, *_):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(active, peak)
            calls.append((spec.path_idx, spec.attempt))
        time.sleep(0.03)
        with lock:
            active -= 1
        failure = {0: "provider_error", 1: "prompt_too_long", 2: "unknown"}[spec.path_idx]
        if spec.path_idx == 0 and spec.attempt == 1:
            return EpisodeRecord("retry", "ok", None, [], [], tmp_path / "calls", {}, {})
        return EpisodeRecord(str(spec.path_idx), "infra_failure", failure, None, [], tmp_path / "calls", {}, {})

    monkeypatch.setattr(group_module, "run_episode", run)
    endpoint = ModelEndpoint("http://proxy/v1", "fake", "openai-responses")
    specs = [EpisodeSpec("r", "s", endpoint, 1, "g", i) for i in range(3)]
    records = group_module.run_group(specs, None, None, tmp_path, max_parallel=2)
    assert [record.episode_id for record in records] == ["retry", "1", "2"]
    assert sorted(calls) == [(0, 0), (0, 1), (1, 0), (2, 0)]
    assert peak == 2


def test_harbor_episode_smoke(tmp_path):
    """Opt-in H20 integration; the real mode uses only the recording proxy's key file."""
    import os
    import socket
    import subprocess
    import sys
    import uuid

    import pytest

    from ldm_rl.cases.adapter import CaseAdapter
    from ldm_rl.cases.config import load_case
    from ldm_rl.profile import PROFILE_DIR

    mode = os.environ.get("LDM_EPISODE_SMOKE")
    if mode not in ("fake", "real"):
        pytest.skip("set LDM_EPISODE_SMOKE=fake or real on H20")

    def port():
        with socket.socket() as sock:
            sock.bind(("0.0.0.0", 0))
            return sock.getsockname()[1]

    def ready(port_number):
        for _ in range(100):
            try:
                with socket.create_connection(("127.0.0.1", port_number), timeout=0.2):
                    return
            except OSError:
                time.sleep(0.1)
        pytest.fail("test server did not start")

    case = load_case(Path("src/ldm_rl/cases/dev_d085/case.yaml"))
    assert case.images["task_image"] == "ldmrl-blackbox:d085", "TT0 black-box case image is required"
    processes = []
    try:
        gateway = subprocess.check_output([
            "docker", "network", "inspect", "bridge", "--format", "{{range .IPAM.Config}}{{.Gateway}}{{end}}"
        ], text=True).strip()
        def start_proxy(upstream, key_file):
            proxy_port = port()
            processes.append(subprocess.Popen([
                sys.executable, "-m", "ldm_rl.proxy.record_proxy", "--listen", f"0.0.0.0:{proxy_port}",
                "--upstream", upstream, "--key-file", str(key_file),
            ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            ready(proxy_port)
            return ModelEndpoint(f"http://{gateway}:{proxy_port}/v1",
                                 "fake" if mode == "fake" else "deepseek-v4-flash", "openai-responses")

        if mode == "fake":
            script = {"turns": [
                {"function_calls": [{"name": "bash", "arguments": {
                    "command": "echo '{\"model_weights\":[1,1,1],\"model_share\":1,\"memory\":1,"
                               "\"penetration\":1,\"surface_share\":0,\"mix\":1,\"wind_power\":1,"
                               "\"strat\":1,\"mix_depth\":1,\"weather\":0}' > /workspace/candidate.json"
                }}]},
                {"function_calls": [{"name": "submit_candidates", "arguments": {"candidates": ["candidate.json"]}}]},
                {"text": "Done."},
            ]}
            script_path = tmp_path / "fake.json"
            script_path.write_text(json.dumps(script))
            key_file = tmp_path / "fake-key"
            key_file.write_text("unused")
            endpoints = []
            for _ in range(3):
                fake_port = port()
                processes.append(subprocess.Popen([
                    sys.executable, "-m", "ldm_rl.testing.fake_model", "--listen", f"127.0.0.1:{fake_port}",
                    "--script", str(script_path),
                ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
                ready(fake_port)
                endpoints.append(start_proxy(f"http://127.0.0.1:{fake_port}", key_file))
        else:
            key_file = Path("/Aidata/shared/xingyulu/ldm-rl/secrets/deepseek_api_key")
            endpoints = [start_proxy("https://api.deepseek.com", key_file)]
        data_root = (tmp_path / "data" if mode == "fake" else
                     Path("/Aidata/shared/xingyulu/ldm-rl/runs") / f"b27-smoke-{uuid.uuid4().hex}")
        snapshot = data_root / "snapshots/dev_d085/smoke/r0"
        CaseAdapter(case).r0_snapshot(snapshot)
        meta = json.loads((snapshot / "meta.json").read_text())
        meta["source_run"] = "smoke"
        (snapshot / "meta.json").write_text(json.dumps(meta))
        spec = EpisodeSpec("smoke", "dev_d085/smoke/r0", endpoints[0], 42, "single", 0)
        record = run_module.run_episode(spec, case, PROFILE_DIR, data_root)
        print(f"EPISODE_DATA={data_root}")
        print(f"EPISODE_SMOKE mode={mode} status={record.status} failure={record.failure} usage={record.usage}")
        if os.environ.get("LDMRL_CODE_COMMIT"):
            assert record.versions["code_commit"] == os.environ["LDMRL_CODE_COMMIT"]
        assert record.status == "ok", f"{record.status}/{record.failure}"
        assert record.calls.is_file() and record.calls.stat().st_size > 0
        assert (episode_dir(data_root, spec) / "raw/agent/submission/submission.json").is_file()
        proxy = episode_dir(data_root, spec) / "raw/proxy"
        requests = sorted(proxy.glob("*.request.json"), key=lambda path: int(path.name.split(".")[0]))
        assert requests and all(json.loads(path.read_text())["model"] == spec.endpoint.model for path in requests)
        assert "private evaluator inputs, hidden labels, benchmark answers or credentials" in requests[0].read_text()
        expected_max = 32768
        assert all(json.loads(path.read_text())["max_output_tokens"] == expected_max for path in requests)
        stored = json.loads((episode_dir(data_root, spec) / "record.json").read_text())
        assert stored["versions"]["profile_version"] == "v1.1"
        assert stored["request_overrides"] == {"max_output_tokens": expected_max}
        responses = [path.read_bytes() for path in proxy.glob("*.response.bin")]
        has_reasoning_text = any(b"reasoning_text" in (gzip.decompress(raw) if raw.startswith(b"\x1f\x8b")
                                                        else raw) for raw in responses)
        second_reasoning = None
        if len(requests) >= 2:
            second_input = json.loads(requests[1].read_text())["input"]
            second_reasoning = any(item.get("type") == "reasoning" and
                                   any(part.get("type") == "reasoning_text" and part.get("text")
                                       for part in item.get("content", [])) for item in second_input)
        print(f"EPISODE_REASONING response_reasoning_text={has_reasoning_text} "
              f"second_request_reasoning_text={second_reasoning} served_model={record.versions['served_model']}")
        if mode == "fake":
            specs = [replace(spec, group_id="group", path_idx=i, endpoint=endpoints[i + 1]) for i in range(2)]
            records = group_module.run_group(specs, case, PROFILE_DIR, data_root, max_parallel=2)
            assert [record.status for record in records] == ["ok", "ok"]
            assert all(record.calls.is_file() and record.calls.stat().st_size for record in records)
            for group_spec in specs:
                group_proxy = episode_dir(data_root, group_spec) / "raw/proxy"
                assert all(json.loads(path.read_text())["model"] == group_spec.endpoint.model
                           for path in group_proxy.glob("*.request.json"))
    finally:
        for process in reversed(processes):
            process.terminate()
            process.wait(timeout=10)


def test_group_records_exceptions_and_retries(tmp_path, monkeypatch):
    def run(spec, *args):
        if spec.attempt == 0:
            raise ConnectionRefusedError("proxy unavailable")
        return EpisodeRecord("recovered", "ok", None, [], [], tmp_path / "calls", {}, {})

    monkeypatch.setattr(group_module, "run_episode", run)
    spec = EpisodeSpec("run", "case/source/r1", ModelEndpoint("url", "model", "openai-responses"), 0, "g", 0)
    assert group_module.run_group([spec], None, None, tmp_path, max_parallel=1)[0].episode_id == "recovered"
    saved = json.loads((episode_dir(tmp_path, spec) / "record.json").read_text())
    assert saved["status"] == "infra_failure" and saved["failure"] == "env_error"


def test_identity_is_required():
    endpoint = ModelEndpoint("url", "model", "openai-responses")
    with pytest.raises(ValueError, match="group_id and path_idx"):
        EpisodeSpec("run", "case/source/r1", endpoint, 0)
