import importlib
import json
import shutil
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

from ldm_rl.episode.spec import EpisodeRecord, EpisodeSpec, ModelEndpoint, episode_dir

run_module = importlib.import_module("ldm_rl.episode.run_episode")
group_module = importlib.import_module("ldm_rl.episode.run_group")


def test_episode_records_calls_submission_and_run_isolation(tmp_path, monkeypatch):
    calls = []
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
    monkeypatch.setattr(run_module, "_register", lambda endpoint, path: ("http://proxy/route/v1", "proxy"))
    fixture = Path("tests/fixtures/calls")

    def run(command, **kwargs):
        if command[0] == "git":
            return SimpleNamespace(stdout="commit\n")
        calls.append(command)
        jobs = Path(command[command.index("--jobs-dir") + 1])
        root = jobs.parent
        proxy = root / "raw/proxy"
        shutil.copyfile(fixture / "tool.request.bin", proxy / "1.request.json")
        shutil.copyfile(fixture / "tool.response.bin", proxy / "1.response.bin")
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
    (profile / "profile.yaml").write_text('version: v1\nmodel: {thinking: high}\n')
    snapshot = tmp_path / "snapshots/case/source/r0/visible"
    snapshot.mkdir(parents=True)
    (snapshot / "history.json").write_text('{"observations": []}')
    case = SimpleNamespace(version="1")
    spec = EpisodeSpec("one", "case/source/r0", ModelEndpoint("http://proxy/v1", "fake", "openai-responses"),
                       42, "g", 0)
    record = run_module.run_episode(spec, case, profile, tmp_path)
    assert record.status == "ok" and record.submission == ["candidate.json", "candidate.json"]
    assert len(record.admission) == 2 and record.usage["calls"] == 1
    assert json.loads(record.calls.read_text())["kind"] == "normal"
    assert (episode_dir(tmp_path, spec) / "record.json").exists()
    assert run_module.run_episode(spec, case, profile, tmp_path) == record
    run_module.run_episode(replace(spec, run_id="two"), case, profile, tmp_path)
    assert len(calls) == 2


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
