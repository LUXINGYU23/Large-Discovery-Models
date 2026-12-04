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
