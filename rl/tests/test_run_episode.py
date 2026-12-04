import importlib
import json
import multiprocessing
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from ldm_rl.episode.spec import EpisodeSpec, ModelEndpoint, episode_dir
from ldm_rl.providers.config import ModelSpec, ProviderConfig

run_module = importlib.import_module("ldm_rl.episode.run_episode")


def test_episode_gateway_records_and_idempotent_resume(tmp_path, monkeypatch):
    from ldm_rl.cases.adapter import CaseAdapter
    from ldm_rl.episode import make_task

    model = ModelSpec("fake", 1000, 128, "high", "plaintext", {}, {"reasoning": True})
    provider = ProviderConfig("test", "openai-responses", "http://upstream/v1", "none", None, {}, {},
                              "max_output_tokens", {"fake": model})
    stored, indexed, calls = [], [], []
    ctx = SimpleNamespace(data_root=tmp_path, providers={"test": provider}, deploy={},
                          storage=SimpleNamespace(put_tree=lambda *a, **kw: stored.append((a, kw))),
                          index=SimpleNamespace(upsert=lambda *a: indexed.append(a)))
    profile = tmp_path / "profile"
    profile.mkdir()
    (profile / "profile.yaml").write_text('version: "v1.2"\n')
    visible = tmp_path / "snapshots/case/source/r0/visible"
    visible.mkdir(parents=True)
    (visible / "history.json").write_text('{"observations": []}')
    spec = EpisodeSpec("run", "case/source/r0", ModelEndpoint("test", "fake", "http://gateway"), 42, "g", 0)
    out = episode_dir(tmp_path, spec)
    (out / "raw/proxy").mkdir(parents=True)
    (out / "raw/proxy/old").write_text("old")
    monkeypatch.setattr(run_module, "_register", lambda *args: ("route", "http://gateway/r/route", "gateway"))
    monkeypatch.setattr(run_module, "_close", lambda *args: calls.append("closed"))
    monkeypatch.setattr(make_task, "make_task", lambda *a, **kw: tmp_path / "task")
    monkeypatch.setattr(CaseAdapter, "__init__", lambda self, case: None)
    monkeypatch.setattr(CaseAdapter, "admit", lambda *args: [{"canonical_id": "candidate"}])
    monkeypatch.setattr(run_module, "_code_commit", lambda: "commit")
    def execute(command, **kwargs):
        assert json.loads(kwargs["env"]["LDM_PI_MODEL_ENTRY"])["maxTokens"] == 128
        jobs = Path(command[command.index("--jobs-dir") + 1])
        submission = jobs / "job/trial/agent/submission"
        (submission / "files").mkdir(parents=True)
        (submission / "files/0.json").write_text('{}')
        (submission / "submission.json").write_text('[{"relative_path":"candidate.json","file":"files/0.json"}]')
        (submission.parent.parent / "result.json").write_text('{"agent_info":{"version":"0.85.1"}}')
        proxy = out / "raw/proxy"
        (proxy / "1.request.json").write_text('{"max_output_tokens":128,"reasoning":{"effort":"high"}}')
        (proxy / "1.response.bin").write_bytes(b'response')
        (proxy / "index.jsonl").write_text(json.dumps({"seq": 1, "status": 200, "outcome": "ok", "attempts": 2,
            "queue_wait_sec": 0.5, "t_start": "2026-01-01T00:00:00+00:00", "t_end": "2026-01-01T00:00:01+00:00"}) + '\n')
        return SimpleNamespace(returncode=0, stderr="")
    entered = multiprocessing.Event()
    def interrupted(*args, **kwargs):
        entered.set()
        time.sleep(60)
    monkeypatch.setattr(run_module.subprocess, "run", interrupted)
    child = multiprocessing.Process(target=run_module.run_episode,
        args=(spec, SimpleNamespace(version="1", case_id="dev_d085"), profile, ctx))
    child.start()
    try:
        assert entered.wait(15)
    finally:
        child.kill()
        child.join(10)
    assert child.exitcode is not None
    monkeypatch.setattr(run_module.subprocess, "run", execute)
    monkeypatch.setattr(run_module, "normalize_responses", lambda items: {1: {"message": {"stopReason": "stop", "model": "served", "content": [], "usage": {"input": 2, "output": 1, "totalTokens": 3}}, "overflow": False}})
    record = run_module.run_episode(spec, SimpleNamespace(version="1", case_id="dev_d085"), profile, ctx)
    assert record.status == "ok" and record.interrupted == ["p0-a0.interrupted-1", "p0-a0.interrupted-2"]
    assert (out.parent / "p0-a0.interrupted-2/spec.json").is_file()
    assert (out.parent / "p0-a0.interrupted-1/raw/proxy/old").exists()
    assert not record.calls.is_absolute() and (tmp_path / record.calls).is_file()
    row = json.loads((tmp_path / record.calls).read_text())
    assert row["attempts"] == 2 and row["provider"] == "test" and not Path(row["request_path"]).is_absolute()
    assert record.usage["queue_wait_sec"] == 0.5 and record.versions["max_output_tokens_effective"] == 128
    assert stored and indexed[0][1][0]["episode_id"] == record.episode_id and calls == ["closed"]
    assert run_module.run_episode(spec, SimpleNamespace(version="1", case_id="dev_d085"), profile, ctx) == record
    assert calls == ["closed"]


@pytest.mark.parametrize(("exit_code", "has_result"), [(1, False), (1, True), (0, False)])
def test_harbor_failure_details_and_resume(tmp_path, monkeypatch, exit_code, has_result):
    from ldm_rl.episode import make_task

    model = ModelSpec("fake", 1000, 128, "off", "none", {}, {})
    provider = ProviderConfig("test", "openai-responses", "http://upstream/v1", "none", None, {}, {},
                              "max_output_tokens", {"fake": model})
    ctx = SimpleNamespace(data_root=tmp_path, providers={"test": provider}, deploy={},
                          storage=SimpleNamespace(put_tree=lambda *a, **kw: None),
                          index=SimpleNamespace(upsert=lambda *a: None))
    profile = tmp_path / "profile"
    profile.mkdir()
    (profile / "profile.yaml").write_text('version: "v1.2"\n')
    spec = EpisodeSpec("run", "case/source/r0", ModelEndpoint("test", "fake", "http://gateway"), 42, "g", 0)
    monkeypatch.setattr(run_module, "_register", lambda *args: ("route", "http://gateway/r/route", "gateway"))
    monkeypatch.setattr(run_module, "_close", lambda *args: None)
    monkeypatch.setattr(make_task, "make_task", lambda *a, **kw: tmp_path / "task")
    monkeypatch.setattr(run_module, "_code_commit", lambda: "commit")
    stderr = "\n".join(f"line {i}" for i in range(60))
    def execute(command, **kwargs):
        if has_result:
            result = Path(command[command.index("--jobs-dir") + 1]) / "job/trial/result.json"
            result.parent.mkdir(parents=True)
            result.write_text('{"exception_info":{"exception_type":"RuntimeError"}}')
        return SimpleNamespace(returncode=exit_code, stderr=stderr)
    monkeypatch.setattr(run_module.subprocess, "run", execute)
    monkeypatch.setattr(run_module, "normalize_responses", lambda items: {})
    case = SimpleNamespace(version="1", case_id="case")
    record = run_module.run_episode(spec, case, profile, ctx)
    out = episode_dir(tmp_path, spec)
    data = json.loads((out / "record.json").read_text())
    assert (record.status, record.failure) == ("infra_failure", "env_error")
    assert data["failure_detail"] == {"harbor_exit_code": exit_code,
                                      "harbor_log": (out / "harbor/harbor.log").relative_to(tmp_path).as_posix()}
    log = (tmp_path / data["failure_detail"]["harbor_log"]).read_text()
    assert f"exit_code: {exit_code}" in log and "line 59" in log and "line 9\n" not in log
    assert run_module.run_episode(spec, case, profile, ctx) == record
    assert json.loads((out / "record.json").read_text())["failure_detail"] == data["failure_detail"]


def test_register_session_preserves_request_and_sequence(tmp_path, monkeypatch):
    model = ModelSpec("m", 100, 32, "off", "none", {}, {})
    provider = ProviderConfig("student", "openai-completions", "http://capture/v1", "session", None, {}, {}, None, {"m": model})
    capture = tmp_path / "capture/session"
    capture.mkdir(parents=True)
    (capture / "1.request.json").write_text('{}')
    sent = []
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self, *args): return b'{"base_url":"http://gateway/r/route"}'
    class Opener:
        def open(self, request):
            sent.append(json.loads(request.data))
            return Response()
    monkeypatch.setattr(run_module, "build_opener", lambda *_: Opener())
    spec = EpisodeSpec("run", "case/source/r0", ModelEndpoint("student", "m", "http://gateway", "session", str(capture.parent)), 1, "g", 0)
    proxy = episode_dir(tmp_path, spec) / "raw/proxy"
    run_module._register(spec, provider, model, proxy, tmp_path)
    assert sent[0]["output_cap"] is None and sent[0]["start_seq"] == 2
    assert sent[0]["record_prefix"] == str(proxy.relative_to(tmp_path))
    assert replace(spec, attempt=1).endpoint.api_key == "session"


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
