import gzip
import json

import pytest

from ldm_rl.episode.spec import EpisodeSpec, ModelEndpoint, episode_dir
from ldm_rl.episode.status import classify


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def result(root, exception=None, finished=True):
    write_json(root / "harbor/job/trial/result.json", {
        "exception_info": {"exception_type": exception} if exception else None,
        "agent_execution": {"finished_at": "2026-01-01T00:00:00Z" if finished else None},
    })


def calls(root, *statuses):
    proxy = root / "raw/proxy"
    proxy.mkdir(parents=True, exist_ok=True)
    entries = []
    for seq, status in enumerate(statuses, 1):
        entries.append({"seq": seq, "status": status, "error": None})
        if status == 400:
            write_json(proxy / f"{seq}.response.bin", {
                "error": {"code": "context_length_exceeded", "type": "invalid_request_error",
                          "message": "This model's maximum context length has been exceeded.", "param": None},
            })
        elif status == 200:
            write_json(proxy / f"{seq}.response.bin", {"status": "completed", "output": []})
    (proxy / "index.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in entries))


@pytest.mark.parametrize(("scenario", "expected"), [
    ("ok", ("ok", None)),
    ("env", ("infra_failure", "env_error")),
    ("prompt", ("infra_failure", "prompt_too_long")),
    ("provider", ("infra_failure", "provider_error")),
    ("timeout", ("policy_failure", "timeout")),
    ("overflow", ("policy_failure", "context_overflow")),
    ("rejected", ("policy_failure", "rejected")),
    ("no_submission", ("policy_failure", "no_submission")),
    ("unknown", ("infra_failure", "unknown")),
])
def test_nine_statuses(tmp_path, scenario, expected):
    if scenario != "env":
        result(tmp_path, exception="AgentTimeoutError" if scenario == "timeout" else None,
               finished=scenario != "unknown")
        calls(tmp_path, *({"prompt": [400], "provider": [200, 500], "overflow": [200, 400]}
                          .get(scenario, [200])))
    if scenario == "ok":
        write_json(tmp_path / "raw/agent/submission/submission.json", [{"file": "files/0.json"}])
        write_json(tmp_path / "raw/agent/submission/files/0.json", {"value": 1})
    if scenario == "rejected":
        write_json(tmp_path / "raw/agent/submission/attempts/0001/validation.json", {"valid": False})
    assert classify(tmp_path) == expected


def test_precedence_and_missing_artifacts(tmp_path):
    result(tmp_path, "RuntimeError")
    calls(tmp_path, 400)
    assert classify(tmp_path) == ("infra_failure", "env_error")
    write_json(tmp_path / "raw/agent/submission/submission.json", [{"file": "files/0.json"}])
    assert classify(tmp_path) == ("infra_failure", "env_error")
    write_json(tmp_path / "raw/agent/submission/files/0.json", {})
    assert classify(tmp_path) == ("ok", None)


@pytest.mark.parametrize("status", [None, 401, 403, 408, 409, 429, 499, 503])
def test_last_provider_failure_takes_precedence_over_timeout(tmp_path, status):
    result(tmp_path, "AgentTimeoutError")
    calls(tmp_path, 200, status)
    assert classify(tmp_path) == ("infra_failure", "provider_error")


def test_verifier_exception_is_unknown(tmp_path):
    result(tmp_path, "VerifierTimeoutError")
    calls(tmp_path, 200)
    assert classify(tmp_path) == ("infra_failure", "unknown")


def test_compressed_context_overflow(tmp_path):
    result(tmp_path)
    calls(tmp_path, 200, 400)
    response = tmp_path / "raw/proxy/2.response.bin"
    response.write_bytes(gzip.compress(response.read_bytes()))
    assert classify(tmp_path) == ("policy_failure", "context_overflow")


@pytest.mark.parametrize("stream", [
    b'data: {"type":"response.failed","response":{"status":"failed"}}\n\n',
    b'data: {"type":"error","message":"bad"}\n\n',
    b'data: [DONE]\n\n',
])
def test_stream_failure_is_provider_error(tmp_path, stream):
    result(tmp_path)
    calls(tmp_path, 200, 200)
    (tmp_path / "raw/proxy/2.response.bin").write_bytes(stream)
    assert classify(tmp_path) == ("infra_failure", "provider_error")
    calls(tmp_path, 200)
    (tmp_path / "raw/proxy/1.response.bin").write_bytes(stream)
    assert classify(tmp_path) == ("infra_failure", "provider_error")


def test_run_id_isolates_episode_paths(tmp_path):
    endpoint = ModelEndpoint("http://localhost:8000/v1", "fake", "openai-responses")
    spec = EpisodeSpec("first", "case/source/r0", endpoint, 1, "group", 2)
    second = EpisodeSpec("second", "case/source/r0", endpoint, 1, "group", 2)
    assert episode_dir(tmp_path, spec) == tmp_path / "episodes/first/case/source/r0/group/p2-a0"
    assert episode_dir(tmp_path, spec) != episode_dir(tmp_path, second)


def test_gateway_throttled_last_call(tmp_path):
    result(tmp_path)
    calls(tmp_path, 200, 429)
    index = tmp_path / "raw/proxy/index.jsonl"
    rows = [json.loads(line) for line in index.read_text().splitlines()]
    rows[-1]["outcome"] = "throttled"
    index.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert classify(tmp_path) == ("infra_failure", "throttled")


def test_timeout_queue_wait_classified_as_throttled(tmp_path):
    result(tmp_path, "AgentTimeoutError")
    calls(tmp_path, 200)
    index = tmp_path / "raw/proxy/index.jsonl"
    entry = json.loads(index.read_text())
    entry["queue_wait_sec"] = 2
    index.write_text(json.dumps(entry) + "\n")
    assert classify(tmp_path, wall_sec=10, throttle_ratio=0.2) == ("infra_failure", "throttled")
    assert classify(tmp_path, wall_sec=11, throttle_ratio=0.2) == ("policy_failure", "timeout")


def test_gateway_status_uses_replay_results(tmp_path, monkeypatch):
    result(tmp_path)
    calls(tmp_path, 200, 400)
    index = tmp_path / "raw/proxy/index.jsonl"
    rows = [json.loads(line) for line in index.read_text().splitlines()]
    for row in rows:
        row.update({"api": "anthropic-messages", "model": "m",
                    "outcome": "ok" if row["status"] == 200 else "upstream_4xx"})
    index.write_text("".join(json.dumps(row) + "\n" for row in rows))
    seen = []

    def replay(items):
        seen.extend(items)
        return {1: {"message": {"stopReason": "stop"}, "overflow": False},
                2: {"message": {"stopReason": "error"}, "overflow": True}}

    monkeypatch.setattr("ldm_rl.episode.status.normalize_responses", replay)
    assert classify(tmp_path, context_window=1000) == ("policy_failure", "context_overflow")
    assert [item["id"] for item in seen] == [1, 2]
    assert all(item["context_window"] == 1000 for item in seen)


def exec_json(root, *, runner="sandbox", exception_type=None, finished=True):
    write_json(root / "raw/exec.json", {
        "runner": runner,
        "exception_type": exception_type,
        "finished": finished,
        "pi_version": "0.85.1",
        "wall_sec": 10.0,
        "failure_detail": None,
        "environment": None,
    })


@pytest.mark.parametrize(("scenario", "expected"), [
    ("ok", ("ok", None)),
    ("timeout", ("policy_failure", "timeout")),
    ("throttled", ("infra_failure", "throttled")),
    ("sandbox_error", ("infra_failure", "env_error")),
    ("missing_trial", ("infra_failure", "env_error")),
    ("no_submission", ("policy_failure", "no_submission")),
    ("rejected", ("policy_failure", "rejected")),
    ("prompt_too_long", ("infra_failure", "prompt_too_long")),
    ("unknown", ("infra_failure", "unknown")),
    ("missing_both", ("infra_failure", "env_error")),
])
def test_classify_from_exec_json_only(tmp_path, scenario, expected):
    if scenario == "missing_both":
        calls(tmp_path, 200)
        assert classify(tmp_path) == expected
        return
    if scenario == "ok":
        exec_json(tmp_path)
        calls(tmp_path, 200)
        write_json(tmp_path / "raw/agent/submission/submission.json", [{"file": "files/0.json"}])
        write_json(tmp_path / "raw/agent/submission/files/0.json", {"value": 1})
    elif scenario in ("timeout", "throttled"):
        exec_json(tmp_path, exception_type="AgentTimeoutError", finished=False)
        calls(tmp_path, 200)
        if scenario == "throttled":
            index = tmp_path / "raw/proxy/index.jsonl"
            entry = json.loads(index.read_text())
            entry["queue_wait_sec"] = 3.0
            index.write_text(json.dumps(entry) + "\n")
    elif scenario == "sandbox_error":
        exec_json(tmp_path, exception_type="SandboxError", finished=False)
        calls(tmp_path, 200)
    elif scenario == "missing_trial":
        exec_json(tmp_path, runner="harbor", exception_type="MissingTrialError", finished=False)
        calls(tmp_path, 200)
    elif scenario == "no_submission":
        exec_json(tmp_path, exception_type=None, finished=True)
        calls(tmp_path, 200)
    elif scenario == "rejected":
        exec_json(tmp_path, exception_type=None, finished=True)
        calls(tmp_path, 200)
        write_json(tmp_path / "raw/agent/submission/attempts/0001/validation.json", {"valid": False})
    elif scenario == "prompt_too_long":
        exec_json(tmp_path, exception_type=None, finished=True)
        calls(tmp_path, 400)
    elif scenario == "unknown":
        exec_json(tmp_path, exception_type=None, finished=False)
        calls(tmp_path, 200)
    assert classify(tmp_path, wall_sec=10.0, throttle_ratio=0.2) == expected


def test_exec_json_takes_precedence_over_harbor_result(tmp_path):
    result(tmp_path, exception=None, finished=True)
    exec_json(tmp_path, runner="harbor", exception_type="MissingTrialError", finished=False)
    calls(tmp_path, 200)
    assert classify(tmp_path) == ("infra_failure", "env_error")
