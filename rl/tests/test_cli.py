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
