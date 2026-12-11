import json
import os
import uuid

import pytest

from ldm_rl.index import PostgresIndex, SqliteIndex, SqliteQueue, Task, rebuild_index, rebuild_queue
from ldm_rl.storage import LocalStorage


@pytest.fixture(params=["sqlite", "postgres"])
def index(request, tmp_path):
    if request.param == "sqlite":
        return SqliteIndex(tmp_path / "db.sqlite")
    url = os.environ.get("LDMRL_TEST_POSTGRES")
    if not url:
        pytest.skip("LDMRL_TEST_POSTGRES is not configured")
    pytest.importorskip("psycopg")
    return PostgresIndex(url)


def test_upsert_query_delete(index):
    run = uuid.uuid4().hex
    index.upsert("episodes", [{"episode_id": run + "/1", "run_id": run, "status": "ok"},
                              {"episode_id": run + "/2", "run_id": run, "status": "ok"}])
    index.upsert("episodes", [{"episode_id": run + "/1", "status": "infra_failure"}])
    assert len(index.query("episodes", {"run_id": run}, order_by="episode_id", limit=1)) == 1
    assert index.query("episodes", {"episode_id": run + "/1"})[0]["status"] == "infra_failure"
    assert index.delete("episodes", {"run_id": run}) == 2


def test_rebuild_from_records_and_plan(tmp_path):
    store = LocalStorage(tmp_path / "data")
    index = SqliteIndex(tmp_path / "index.sqlite")
    queue = SqliteQueue(index)
    base = "episodes/run/case/source/r0/g/p0-a0"
    def write(key, value):
        store.write_bytes(key, json.dumps(value).encode())
    write(base + "/record.json", {"episode_id": base, "status": "ok", "failure": None,
                                  "usage": {"calls": 2}, "versions": {"model": "m"}})
    write(base + "/spec.json", {"run_id": "run", "snapshot": "case/source/r0", "group_id": "g",
                                "path_idx": 0, "attempt": 0, "endpoint": {"provider": "p"}})
    write("snapshots/case/source/r0/meta.json", {"case_id": "case", "round": 0})
    for _ in range(2):
        counts = rebuild_index(store, index, "run")
        assert counts["episodes"] == 1
        rows = index.query("episodes", {"run_id": "run"})
        assert len(rows) == 1 and rows[0]["calls"] == 2 and rows[0]["provider"] == "p"
    tasks = [Task("episode:run/case/source/r0/g/p0-a0", "episode", "run", "p", {}),
             Task("episode:run/case/source/r0/g/p1-a0", "episode", "run", "p", {})]
    rebuild_queue(store, queue, "run", tasks)
    assert len(queue.list("run", state="done")) == 1
    assert len(queue.list("run", state="pending")) == 1


def test_flow2_rebuild_when_available(tmp_path):
    root = os.environ.get("LDMRL_TEST_FLOW2")
    if not root:
        pytest.skip("LDMRL_TEST_FLOW2 is not configured")
    from pathlib import Path

    root = Path(root)
    records = [p for p in (root / "episodes" / "flow").rglob("record.json")
               if ".interrupted-" not in p.parent.name]
    assert records
    idx = SqliteIndex(tmp_path / "flow.sqlite")
    for _ in range(2):
        counts = rebuild_index(LocalStorage(root), idx, "flow")
        assert counts["episodes"] == len(records)
        assert len(idx.query("episodes", {"run_id": "flow"})) == len(records)


def test_100k_query_benchmark(index):
    import time

    if not os.environ.get("LDMRL_TEST_BENCH"):
        pytest.skip("LDMRL_TEST_BENCH is not configured")
    run = "benchmark-" + uuid.uuid4().hex
    index.upsert("episodes", [{"episode_id": f"{run}/{i}", "run_id": run,
                                "snapshot_id": f"{run}/{i % 1000}"} for i in range(100000)])
    start = time.perf_counter()
    rows = index.query("episodes", {"snapshot_id": f"{run}/1"})
    elapsed = time.perf_counter() - start
    print(f"{type(index).__name__} 100k equality query: {elapsed:.6f}s ({len(rows)} rows)")
    assert len(rows) == 100
    index.delete("episodes", {"run_id": run})


def test_boolean_integer_columns(index):
    key = uuid.uuid4().hex
    index.upsert("snapshots", [{"snapshot_id": key, "gp_available": True}])
    index.upsert("episodes", [{"episode_id": key, "truncated": False}])
    assert index.query("snapshots", {"snapshot_id": key})[0]["gp_available"] == 1
    assert index.query("episodes", {"episode_id": key})[0]["truncated"] == 0
    index.delete("snapshots", {"snapshot_id": key})
    index.delete("episodes", {"episode_id": key})


def test_closed_group_rebuild_preserves_derived_fields(index, tmp_path):
    from ldm_rl.index.rebuild import group_close_fields

    run = uuid.uuid4().hex
    store = LocalStorage(tmp_path / "artifacts")
    base = f"groups/{run}/case/source/r1/g0/"
    plan = {"m": 2, "failure_reward": -1}
    close = {"status": "complete", "C_t": ["a", "b", "c"], "X_t": ["a", "c"],
             "receipts": {"a": {"status": "succeeded"}, "c": {"status": "failed"}}}
    for name, value in (("group.json", plan), ("close.json", close)):
        store.write_bytes(base + name, json.dumps(value).encode())
    index.upsert("groups", [{"run_id": run, "snapshot_id": "case/source/r1", "group_id": "g0",
                              "case_id": "case", **plan, **group_close_fields(close)}])
    before = index.query("groups", {"run_id": run})
    index.delete("groups", {"run_id": run})
    rebuild_index(store, index, run)
    assert index.query("groups", {"run_id": run}) == before
    index.delete("groups", {"run_id": run})


def test_rebuild_queue_maps_measured_reward_type_to_measured_attribution(tmp_path):
    store = LocalStorage(tmp_path / "data")
    index = SqliteIndex(tmp_path / "index.sqlite")
    queue = SqliteQueue(index)
    base = "groups/run/case/source/r0/g0"
    store.write_bytes(base + "/close.json", json.dumps({"status": "complete"}).encode())
    store.write_bytes(
        base + "/rewards.jsonl",
        (json.dumps({"type": "measured_attribution", "value": 1.0}) + "\n").encode(),
    )

    done_task = Task("close:run/case/source/r0/g0", "close", "run", None, {"reward_types": ["measured"]})
    rebuild_queue(store, queue, "run", [done_task])
    done = queue.list("run", state="done")
    assert len(done) == 1 and done[0].task_id == done_task.task_id
    assert done[0].result == {"status": "complete", "failure": None}
    assert queue.list("run", state="pending") == []

    # Missing another required reward type keeps the close task pending.
    queue2 = SqliteQueue(SqliteIndex(tmp_path / "index2.sqlite"))
    partial_task = Task(
        "close:run/case/source/r0/g0",
        "close",
        "run",
        None,
        {"reward_types": ["measured", "qei_single"]},
    )
    rebuild_queue(store, queue2, "run", [partial_task])
    assert len(queue2.list("run", state="pending")) == 1
    assert queue2.list("run", state="done") == []
