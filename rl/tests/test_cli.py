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
