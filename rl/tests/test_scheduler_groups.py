import json
from dataclasses import asdict
from types import SimpleNamespace

from ldm_rl.index import SqliteIndex, SqliteQueue, Task
from ldm_rl.scheduler.planning import reconcile_groups


def test_group_barrier_waits_for_retry_and_enqueues_close_once(tmp_path):
    index = SqliteIndex(tmp_path / "index/db.sqlite")
    queue = SqliteQueue(index)
    ctx = SimpleNamespace(data_root=tmp_path, index=index)
    task0 = Task("episode:run/case/r1/g/p0-a0", "episode", "run", "p", {"spec": {"attempt": 0}},
                 state="done", result={"status": "infra_failure", "failure": "provider_error"})
    task1 = Task("episode:run/case/r1/g/p1-a0", "episode", "run", "p", {"spec": {"attempt": 0}},
                 state="done", result={"status": "ok", "failure": None})
    path = tmp_path / "groups/run/case/r1/g/group.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"m": 2, "failure_reward": 0, "tasks": [asdict(task0), asdict(task1)],
                                "close_payload": {"snapshot": "case/r1", "group_id": "g"}}))
    queue.put([task0, task1])
    reconcile_groups(ctx, queue, "run")
    assert queue.list("run", kind="close") == []
    retry = Task("episode:run/case/r1/g/p0-a1", "episode", "run", "p", {"spec": {"attempt": 1}},
                 state="done", attempt=1, result={"status": "ok", "failure": None})
    queue.put([retry])
    reconcile_groups(ctx, queue, "run")
    reconcile_groups(ctx, queue, "run")
    closes = queue.list("run", kind="close")
    assert len(closes) == 1 and closes[0].task_id == "close:run/case/r1/g"
    assert index.query("groups")[0]["state"] == "ready"


def test_all_infrastructure_never_enqueues_close(tmp_path):
    index = SqliteIndex(tmp_path / "index/db.sqlite")
    queue = SqliteQueue(index)
    ctx = SimpleNamespace(data_root=tmp_path, index=index)
    task = Task("episode:run/case/r1/g/p0-a0", "episode", "run", "p", {}, state="done",
                result={"status": "infra_failure", "failure": "prompt_too_long"})
    path = tmp_path / "groups/run/case/r1/g/group.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"m": 1, "failure_reward": 0, "tasks": [asdict(task)],
                                "close_payload": {"snapshot": "case/r1", "group_id": "g"}}))
    queue.put([task])
    reconcile_groups(ctx, queue, "run")
    assert not queue.list("run", kind="close")
    assert index.query("groups")[0]["state"] == "all_infra"
