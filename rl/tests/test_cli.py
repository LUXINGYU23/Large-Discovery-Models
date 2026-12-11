import json
from types import SimpleNamespace

import pytest

from ldm_rl import cli
from ldm_rl.index import SqliteIndex, SqliteQueue, Task
from ldm_rl.storage import LocalStorage


def test_collect_is_rebuilt_and_keeps_group_rows(tmp_path):
    rows = [{"episode_id": "a", "type": "qei_single", "value": 1},
            {"episode_id": "b", "type": "measured_attribution", "value": 2}]
    for index, row in enumerate(rows):
        folder = tmp_path / "groups" / "run" / "case" / "r1" / str(index)
        folder.mkdir(parents=True)
        (folder / "rewards.jsonl").write_text(json.dumps(row) + "\n")
    storage = LocalStorage(tmp_path)
    assert cli.collect_rewards(tmp_path, "run", storage)["rows"] == 2
    output = tmp_path / "rewards/run.jsonl"
    assert [json.loads(line) for line in output.read_text().splitlines()] == rows
    assert cli.collect_rewards(tmp_path, "run", storage)["rows"] == 2
    assert len(output.read_text().splitlines()) == 2


def test_queue_rebuild_reuses_episode_completion(tmp_path):
    index = SqliteIndex(tmp_path / "index/db.sqlite")
    queue = SqliteQueue(index)
    storage = LocalStorage(tmp_path)
    task = Task("episode:run/case/r1/g0/p0-a0", "episode", "run", "p", {"spec": {"attempt": 0}})
    payload = {"snapshot": "case/r1", "group_id": "g0", "reward_types": ["qei_single"]}
    folder = tmp_path / "groups/run/case/r1/g0"
    folder.mkdir(parents=True)
    from dataclasses import asdict
    (folder / "group.json").write_text(json.dumps({"tasks": [asdict(task)], "close_payload": payload}))
    record = tmp_path / "episodes/run/case/r1/g0/p0-a0/record.json"
    record.parent.mkdir(parents=True)
    record.write_text('{"status":"ok", "failure":null}')
    queue.put([Task("obsolete", "episode", "run", "p", {})])
    rebuilt = cli.rebuild_tasks(SimpleNamespace(storage=storage, index=index, data_root=tmp_path), queue, "run")
    assert len(rebuilt) == 1
    assert queue.list("run")[0].state == "done"
    assert queue.list("run")[0].result == {"status": "ok", "failure": None}


def test_group_sync_indexes_string_utility(tmp_path):
    index = SqliteIndex(tmp_path / "index/db.sqlite")
    folder = tmp_path / "groups/run/case/r1/g"
    folder.mkdir(parents=True)
    (folder / "group.json").write_text('{"m":1,"failure_reward":0}')
    row = {"episode_id": "ep", "type": "qei_single", "snapshot_id": "case/r1", "group_id": "g",
           "utility": "improvement_over_incumbent", "value": 1.0, "status": "ok", "n_mc": 1, "seed": 1}
    (folder / "rewards.jsonl").write_text(json.dumps(row) + "\n")
    ctx = SimpleNamespace(data_root=tmp_path, storage=LocalStorage(tmp_path), index=index)
    args = SimpleNamespace(ctx=ctx, data_root=tmp_path, run_id="run", snapshot="case/r1", group_id="g")
    cli._sync_group(args)
    assert index.query("rewards", {"episode_id": "ep"})[0]["utility"] == "improvement_over_incumbent"


def test_group_reward_rows_match_run_collection(tmp_path, monkeypatch):
    from dataclasses import asdict

    from ldm_rl.reward.types import Reward

    snapshots = ("case/source/r1", "case/source/r2")
    expected = []
    monkeypatch.setattr(cli, "_snapshot_info", lambda root, snapshot, group, case: {
        "snapshot_id": snapshot, "group_id": group, "utility": "improvement_over_incumbent",
        "incumbent": {"I_t": 1.0}, "gp": {"available": False}})
    monkeypatch.setattr(cli, "_episodes", lambda root, run, snapshot, group, adapter, m: (
        [{"episode_id": f"{snapshot}/p{i}", "rollout_id": None, "status": "policy_failure"} for i in range(m)], {}, True))
    for snapshot in snapshots:
        args = SimpleNamespace(data_root=tmp_path, run_id="run", snapshot=snapshot, group_id="g", m=2,
                               failure_reward=-2.0, n_mc=16, seed=11, type="qei_single")
        for kind in ("qei_single", "qei_marginal"):
            args.type = kind
            rows = cli.reward(args, SimpleNamespace(), None)
            expected.extend({**asdict(Reward(**row)), "failure_reward": -2.0} for row in rows)
    cli.collect_rewards(tmp_path, "run")
    actual = cli._lines(tmp_path / "rewards/run.jsonl")
    assert sorted(actual, key=lambda row: (row["episode_id"], row["type"])) == sorted(
        expected, key=lambda row: (row["episode_id"], row["type"]))
    assert len(actual) == 8 and all(row["value"] == -2.0 for row in actual)


def test_index_rebuild_removes_stale_rows(tmp_path, monkeypatch):
    from ldm_rl.scheduler import runtime

    index = SqliteIndex(tmp_path / "index/db.sqlite")
    storage = LocalStorage(tmp_path)
    index.upsert("episodes", [{"episode_id": "stale", "run_id": "run", "status": "ok"},
                              {"episode_id": "other", "run_id": "other", "status": "ok"}])
    index.upsert("snapshots", [{"snapshot_id": "stale-snapshot"}])
    storage.write_bytes("snapshots/case/source/r1/meta.json", b'{"case_id":"case","round":1}')
    ctx = SimpleNamespace(data_root=tmp_path, index=index, storage=storage)
    monkeypatch.setattr(runtime, "open_deployment", lambda path: (ctx, SqliteQueue(index)))
    assert cli.main(["index", "rebuild", "--deploy", "deploy.yaml", "--run-id", "run"]) == 0
    assert not index.query("episodes", {"episode_id": "stale"})
    assert index.query("episodes", {"episode_id": "other"})
    assert [row["snapshot_id"] for row in index.query("snapshots")] == ["case/source/r1"]


def test_warmup_group_has_no_reward_barrier(tmp_path, monkeypatch):
    from ldm_rl.scheduler import planning

    snapshot = "case/run/r0"
    folder = tmp_path / "snapshots" / snapshot
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text("{}")
    captured = {}
    monkeypatch.setattr(planning, "save_group", lambda *args, **kwargs: captured.update(kwargs))
    monkeypatch.setattr(cli, "CaseAdapter", lambda case: None)
    ctx = SimpleNamespace(storage=LocalStorage(tmp_path))
    args = SimpleNamespace(ctx=ctx, queue=None, data_root=tmp_path, group_id="g", reward="all",
                           run_id="run", m=2, seed=0, profile=tmp_path, failure_reward=0,
                           n_mc=16, scorer_parallel=1)
    cli._plan_group(args, tmp_path / "case.yaml", object(), snapshot, "p/model", "warmup")
    assert captured["reward_types"] == []


def test_pipeline_tts_resume_and_training(tmp_path, monkeypatch):
    events = []
    case = SimpleNamespace(case_id="case")
    snapshot = "case/run/r1"
    rewards = [{"episode_id": episode, "snapshot_id": snapshot, "group_id": "g",
                "type": "measured_attribution", "status": "ok", "value": 1}
               for episode in ("a", "b")]
    group = tmp_path / "groups/run" / snapshot / "g"
    group.mkdir(parents=True)
    (group / "rewards.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rewards))
    output = tmp_path / "rewards/run.jsonl"
    output.parent.mkdir()
    output.write_text("".join(json.dumps(row) + "\n" for row in rewards))
    index = SimpleNamespace(query=lambda *args, **kwargs: [{"state": "closed"}])
    ctx = SimpleNamespace(data_root=tmp_path, index=index, storage=LocalStorage(tmp_path))
    monkeypatch.setattr(cli, "load_case", lambda *args, **kwargs: case)
    monkeypatch.setattr(cli, "CaseAdapter", lambda case: None)
    monkeypatch.setattr(cli, "_eligible", lambda *args: [snapshot])
    monkeypatch.setattr(cli, "_plan_campaign", lambda *args: events.append("campaign"))
    monkeypatch.setattr(cli, "export_tts_tree", lambda *args, **kwargs: events.append("export"))
    monkeypatch.setattr(cli, "export_snapshots", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "_plan_group", lambda *args, **kwargs: events.append("plan"))
    monkeypatch.setattr(cli, "_run_queue", lambda *args, **kwargs: events.append("execute"))
    monkeypatch.setattr(cli, "_episodes", lambda *args: ([{"episode_id": "a", "status": "ok"},
                                                          {"episode_id": "b", "status": "ok"}], {}, True))
    monkeypatch.setattr(cli, "collect_rewards", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli.subprocess, "run", lambda *args, **kwargs: events.append("train")
                        or SimpleNamespace(returncode=0))
    expected = {"campaign": ["campaign", "execute", "export", "plan", "execute", "train"],
                "export": ["export", "plan", "execute", "train"],
                "sample": ["plan", "execute", "train"],
                "reward": ["plan", "execute", "train"], "train": ["train"]}
    for start, sequence in expected.items():
        events.clear()
        args = SimpleNamespace(ctx=ctx, queue=None, cases=[tmp_path / "case.yaml"], sampling="tts", teacher="p/m",
                               student="p/m", reward="measured", run_id="run", group_id="g", m=2, seed=0,
                               n_mc=16, student_rounds=1, from_stage=start, through_stage="train", gpus="",
                               train_cmd="train")
        assert cli.pipeline(args) == 0
        assert events == sequence


def test_train_stage_rejects_missing_episode_reward(tmp_path, monkeypatch):
    import pytest

    snapshot = "case/run/r1"
    reward_file = tmp_path / "rewards/run.jsonl"
    reward_file.parent.mkdir()
    reward_file.write_text(json.dumps({"episode_id": "a", "snapshot_id": snapshot, "group_id": "g",
                                       "type": "measured_attribution", "status": "ok"}) + "\n")
    ctx = SimpleNamespace(data_root=tmp_path, storage=LocalStorage(tmp_path))
    monkeypatch.setattr(cli, "load_case", lambda *args, **kwargs: SimpleNamespace(case_id="case"))
    monkeypatch.setattr(cli, "CaseAdapter", lambda case: None)
    monkeypatch.setattr(cli, "_eligible", lambda *args: [snapshot])
    monkeypatch.setattr(cli, "collect_rewards", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "_episodes", lambda *args: ([{"episode_id": "a", "status": "ok"},
                                                          {"episode_id": "b", "status": "ok"}], {}, True))
    args = SimpleNamespace(ctx=ctx, queue=None, cases=[tmp_path / "case.yaml"], sampling="tts", teacher="p/m",
                           student="p/m", reward="measured", run_id="run", group_id="g", m=2, seed=0,
                           n_mc=16, student_rounds=1, from_stage="train", through_stage="train", gpus="",
                           train_cmd="train")
    with pytest.raises(ValueError, match="training group incomplete"):
        cli.pipeline(args)


def test_queue_rebuild_recognizes_measured_reward_alias(tmp_path):
    from dataclasses import asdict

    index = SqliteIndex(tmp_path / "index/db.sqlite")
    queue = SqliteQueue(index)
    storage = LocalStorage(tmp_path)
    task = Task("episode:run/case/r1/g/p0-a0", "episode", "run", "p", {"spec": {"attempt": 0}})
    folder = tmp_path / "groups/run/case/r1/g"
    folder.mkdir(parents=True)
    payload = {"snapshot": "case/r1", "group_id": "g", "reward_types": ["measured"]}
    (folder / "group.json").write_text(json.dumps({"tasks": [asdict(task)], "close_payload": payload}))
    (folder / "close.json").write_text('{"status":"complete"}')
    (folder / "rewards.jsonl").write_text('{"type":"measured_attribution"}\n')
    ctx = SimpleNamespace(storage=storage, index=index, data_root=tmp_path)
    cli.rebuild_tasks(ctx, queue, "run")
    close = queue.list("run", kind="close")
    assert len(close) == 1 and close[0].state == "done"


def test_collect_filters_similar_storage_prefixes(tmp_path):
    class Storage:
        def list(self, prefix):
            return ["groups/run/case/g/rewards.jsonl", "groups/run2/case/g/rewards.jsonl"]

        def read_bytes(self, key):
            return (json.dumps({"episode_id": key.split("/")[1]}) + "\n").encode()

        def write_bytes(self, key, data):
            pass

    assert cli.collect_rewards(tmp_path, "run", Storage())["rows"] == 1
    assert cli._lines(tmp_path / "rewards/run.jsonl") == [{"episode_id": "run"}]


@pytest.mark.parametrize("retry_status", ["ok", "infra_failure"])
def test_pipeline_failure_paths_and_retry(tmp_path, monkeypatch, retry_status):
    from ldm_rl.scheduler import runtime
    from ldm_rl.scheduler.backend import TaskResult
    from ldm_rl.scheduler.loop import Scheduler

    queue = SqliteQueue(tmp_path / "index/db.sqlite")
    initial = Task("episode:run/case/r1/g/p0-a0", "episode", "run", "p", {"spec": {"attempt": 0}})
    queue.put([initial])
    attempts = []

    class Backend:
        def slots(self):
            return {"episode": 2, "campaign": 0, "close": 0}

        def run(self, task, context):
            attempts.append(task.attempt)
            status = "infra_failure" if task.attempt == 0 else retry_status
            return TaskResult(task.task_id, "done", {"status": status,
                              "failure": "provider_error" if status == "infra_failure" else None})

    ctx = SimpleNamespace(data_root=tmp_path, deploy={"scheduler": {
        "retry_backoff_sec": 0, "duty_cycle": 1, "lease_sec": 30, "heartbeat_sec": 5}},
        providers={"p": SimpleNamespace(limits={"max_inflight": 2})})
    monkeypatch.setattr("ldm_rl.scheduler.loop.time.sleep", lambda _: None)
    monkeypatch.setattr(runtime, "scheduler", lambda context, tasks: Scheduler(
        tasks, Backend(), context, lambda: {"providers": {}}))
    cli._run_queue(ctx, queue, "run", close_groups=False)
    assert attempts == [0, 1]
    retry = next(task for task in queue.list("run") if task.attempt == 1)
    assert retry.result["status"] == retry_status
    assert len(queue.list("run")) == 2


def test_rebuild_calls_uses_raw_without_changing_it(tmp_path, monkeypatch):
    from ldm_rl import providers
    from ldm_rl.scheduler import runtime

    data_root = tmp_path / "data"
    folder = data_root / "episodes/run/case/r1/g/p0-a0"
    proxy = folder / "raw/proxy"
    proxy.mkdir(parents=True)
    raw = proxy / "1.response.bin"
    raw.write_bytes(b"unaltered provider response")
    (folder / "record.json").write_text(json.dumps({"episode_id": folder.relative_to(data_root).as_posix()}))
    (folder / "spec.json").write_text(json.dumps({"endpoint": {"provider": "p", "model": "m"}, "rollout_id": "r"}))
    ctx = SimpleNamespace(data_root=data_root, storage=LocalStorage(data_root), providers={})
    monkeypatch.setattr(runtime, "open_deployment", lambda path: (ctx, None))
    monkeypatch.setattr(providers, "resolve", lambda *args: ("provider", "model"))
    def replay(raw_dir, episode_id, rollout_id, provider, model, root):
        assert raw_dir == proxy and rollout_id == "r" and root == data_root
        assert raw.read_bytes() == b"unaltered provider response"
        return [], [{"episode_id": episode_id, "call_id": "1"}], {}
    monkeypatch.setattr(cli, "_call_rows", replay)
    assert cli.main(["rebuild-calls", "--deploy", "deploy.yaml", str(data_root / "episodes")]) == 0
    assert raw.read_bytes() == b"unaltered provider response"
    assert cli._lines(folder / "calls.jsonl")[0]["call_id"] == "1"


def test_episode_cli_resumes_each_stage(tmp_path, monkeypatch):
    from ldm_rl.profile import PROFILE_DIR

    snapshot = "case/source/r1"
    source = tmp_path / "snapshots" / snapshot
    (source / "visible").mkdir(parents=True)
    (source / "private").mkdir()
    (source / "meta.json").write_text('{"gp_available":true}')
    (source / "visible/history.json").write_text('{"observations":[]}')
    (source / "visible/state.json").write_text('{"round":1,"rounds_total":3,"remaining_evaluations":2}')
    (source / "private/gp.json").write_text('{"available":false}')
    (source / "private/incumbent.json").write_text('{"I_t":1}')
    (source / "private/receipts.jsonl").write_text("")
    provider = SimpleNamespace(id="p", auth_scheme="none", models={"m": SimpleNamespace(id="m")})
    index = SqliteIndex(tmp_path / "index/db.sqlite")
    queue = SqliteQueue(index)
    ctx = SimpleNamespace(data_root=tmp_path, storage=LocalStorage(tmp_path), index=index,
                          providers={"p": provider}, gateway_url="http://gateway")
    args = SimpleNamespace(ctx=ctx, queue=queue, data_root=tmp_path, case=tmp_path / "case.yaml",
                           run_id="run", snapshot=snapshot, group_id="g", m=2, seed=7,
                           model_ref="p/m", profile=PROFILE_DIR, reward="all", failure_reward=-1.0,
                           n_mc=16, scorer_parallel=1)
    case = SimpleNamespace(campaign={"rounds": 3}, bo={"selector": {"k": 2}},
                           reward={"utility": "improvement_over_incumbent"}, images={"scorer": "image"})
    monkeypatch.setattr(cli, "CaseAdapter", lambda case: None)
    created = []

    def run_queue(context, tasks, run_id, **kwargs):
        for task in tasks.list(run_id, kind="episode"):
            spec = task.payload["spec"]
            episode_id = f"episodes/{run_id}/{snapshot}/g/p{spec['path_idx']}-a0"
            folder = tmp_path / episode_id
            if (folder / "record.json").exists():
                continue
            folder.mkdir(parents=True)
            (folder / "spec.json").write_text(json.dumps(spec))
            (folder / "record.json").write_text(json.dumps({"episode_id": episode_id,
                "status": "policy_failure", "failure": "no_submission", "admission": []}))
            created.append(episode_id)

    monkeypatch.setattr(cli, "_run_queue", run_queue)
    first = cli.sample(args, case, None)
    assert first == cli.sample(args, case, None)
    assert all("features_by_canonical_id" not in record for record in first)
    assert len(created) == 2
    adapter = SimpleNamespace(scorer=SimpleNamespace(descriptor=lambda image: {"image": image}))
    assert cli.close(args, case, adapter)["status"] == cli.close(args, case, adapter)["status"] == "complete"
    for kind in ("qei_single", "qei_marginal", "measured"):
        args.type = kind
        assert cli.reward(args, case, None) == cli.reward(args, case, None)
    cli.collect_rewards(tmp_path, "run", ctx.storage)
    assert len(cli._lines(tmp_path / "rewards/run.jsonl")) == 6

    def make_snapshot(adapter, history, round, rounds_total, folder, **kwargs):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "meta.json").write_text('{"gp_available":true}')

    monkeypatch.setattr(cli, "make_snapshot", make_snapshot)
    case.case_id = "case"
    args.from_snapshot = snapshot
    assert cli.next_snapshot(args, case, None) == cli.next_snapshot(args, case, None)


@pytest.mark.parametrize("parallel", [1, 3])
def test_close_resumes_infra_error_with_scorer_descriptor(tmp_path, monkeypatch, parallel):
    from ldm_rl.cases.scorer import ScorerInfraError

    folder = tmp_path / "snapshots/case/r0"
    (folder / "visible").mkdir(parents=True)
    (folder / "private").mkdir()
    (folder / "visible/history.json").write_text('{"observations": []}')
    (folder / "visible/state.json").write_text('{"round": 0, "remaining_evaluations": 2}')
    (folder / "private/gp.json").write_text('{}')
    files = {}
    for candidate in ("a", "b"):
        files[candidate] = tmp_path / f"{candidate}.json"
        files[candidate].write_text('{}')
    episodes = [{"status": "ok", "admission": [{"canonical_id": c, "reason": None} for c in files]}]
    monkeypatch.setattr(cli, "_episodes", lambda *a: (episodes, files, True))
    seen = []
    class Adapter:
        scorer = SimpleNamespace(descriptor=lambda image: {"runner": "sandbox", "image": image})
        def select(self, values, history, round_idx):
            return [SimpleNamespace(canonical_key=c) for c in files]
        def evaluate(self, path):
            seen.append(path.stem)
            if path.stem == "a" and seen.count("a") == 1:
                raise ScorerInfraError("temporary")
            return {"status": "succeeded", "metrics": {"score": 2}}, {}
    case = SimpleNamespace(bo={"selector": {"k": 2}}, images={"scorer": "logical"},
                           direction="maximize", metric="score")
    args = SimpleNamespace(data_root=tmp_path, run_id="run", snapshot="case/r0", group_id="g",
                           m=1, failure_reward=0, scorer_parallel=parallel)
    with pytest.raises(ScorerInfraError):
        cli.close(args, case, Adapter())
    assert cli.close(args, case, Adapter())["status"] == "complete"
    assert seen.count("a") == 2 and seen.count("b") == 1
    result = json.loads((tmp_path / "groups/run/case/r0/g/close.json").read_text())
    assert result["scorer"] == {"runner": "sandbox", "image": "logical"}
    assert all(row["status"] == "succeeded" for row in result["receipts"].values())


def test_sandbox_reap_without_deployment_resources(tmp_path, monkeypatch, capsys):
    import os

    import yaml

    from ldm_rl.sandbox import ledger
    from ldm_rl.scheduler import backend

    path = tmp_path / "deploy.yaml"
    path.write_text(yaml.safe_dump({"data_root": str(tmp_path), "sandbox": {"providers": {"fake": {"type": "fake"}}}}))
    log = tmp_path / "sandbox/ledger.jsonl"
    ledger.append(log, "create", "orphan", "fake", pid=99999999)
    ledger.append(log, "create", "live", "fake", pid=os.getpid())
    killed = []
    monkeypatch.setattr(backend, "build_provider", lambda name, deploy: SimpleNamespace(kill=killed.append))
    assert cli.main(["sandbox", "reap", "--deploy", str(path)]) == 0
    assert json.loads(capsys.readouterr().out) == {"killed": ["orphan"], "count": 1}
    assert killed == ["orphan"]


def test_close_adapter_uses_composite_close_execution(tmp_path, monkeypatch):
    from ldm_rl.sandbox.config import Execution

    deploy = {"data_root": str(tmp_path), "sandbox": {"default_profile": "cpu"},
              "scheduler": {"slots": {"close": 1}, "backend": {"type": "composite",
                  "backends": {"remote": {"type": "sandbox"}}, "by_kind": {"close": "remote"}}}}
    marker = object()
    monkeypatch.setattr(cli, "build_scorer_runner", lambda execution, config:
                        marker if execution == Execution("sandbox", "sandbox", "process", "remote", "cpu") else None)
    monkeypatch.setattr(cli, "CaseAdapter", lambda case, scorer: scorer)
    assert cli._close_adapter(object(), SimpleNamespace(deploy=deploy)) is marker


def test_main_close_injects_configured_runner(tmp_path, monkeypatch, capsys):
    from ldm_rl.scheduler import runtime

    marker = object()
    ctx = SimpleNamespace(data_root=tmp_path, deploy={})
    monkeypatch.setattr(runtime, "open_deployment", lambda path: (ctx, object()))
    monkeypatch.setattr(cli, "load_case", lambda *args, **kwargs: object())
    monkeypatch.setattr(cli, "_close_adapter", lambda case, context: marker if context is ctx else None)
    monkeypatch.setattr(cli, "close", lambda args, case, adapter: {"status": "complete", "injected": adapter is marker})
    assert cli.main(["close", "--deploy", "deploy.yaml", "--case", "case.yaml", "--run-id", "run",
                     "--snapshot", "case/r0"]) == 0
    assert json.loads(capsys.readouterr().out) == {"status": "complete", "injected": True}


def test_sandbox_reap_all_hosts_option(tmp_path, monkeypatch, capsys):
    import yaml

    from ldm_rl.sandbox import ledger
    from ldm_rl.scheduler import backend

    path = tmp_path / "deploy.yaml"
    path.write_text(yaml.safe_dump({"data_root": str(tmp_path), "sandbox": {"providers": {"p": {"type": "fake"}}}}))
    log = tmp_path / "sandbox/ledger.jsonl"
    monkeypatch.setenv("OPENSANDBOX_ID", "remote")
    ledger.append(log, "create", "other", "p", pid=99999999)
    monkeypatch.setenv("OPENSANDBOX_ID", "local")
    killed = []
    monkeypatch.setattr(backend, "build_provider", lambda *args: SimpleNamespace(kill=killed.append))
    assert cli.main(["sandbox", "reap", "--deploy", str(path)]) == 0
    assert json.loads(capsys.readouterr().out) == {"killed": [], "count": 0}
    assert cli.main(["sandbox", "reap", "--deploy", str(path), "--all-hosts"]) == 0
    assert json.loads(capsys.readouterr().out) == {"killed": ["other"], "count": 1}
    assert killed == ["other"]
