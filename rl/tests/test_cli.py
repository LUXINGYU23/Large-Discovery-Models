import json
from types import SimpleNamespace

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


def test_pipeline_all_stage_entry_points(tmp_path, monkeypatch):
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
