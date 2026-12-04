import multiprocessing
import os
import time
import uuid

import pytest

from ldm_rl.index import PostgresQueue, SqliteQueue, Task


def worker(backend, config, run_id, out):
    queue = SqliteQueue(config) if backend == "sqlite" else PostgresQueue(config)
    seen = []
    while True:
        tasks = queue.lease(str(os.getpid()), {"episode": 1}, {"p": 1}, 120)
        if not tasks:
            break
        task = tasks[0]
        seen.append(task.task_id)
        queue.finish(task.task_id, str(os.getpid()), "done", {"status": "ok"})
    out.put(seen)


@pytest.fixture(params=["sqlite", "postgres"])
def queue(request, tmp_path):
    if request.param == "sqlite":
        config = str(tmp_path / "index.sqlite")
        obj = SqliteQueue(config)
    else:
        config = os.environ.get("LDMRL_TEST_POSTGRES")
        if not config:
            pytest.skip("LDMRL_TEST_POSTGRES is not configured")
        pytest.importorskip("psycopg")
        obj = PostgresQueue(config)
    return request.param, config, obj, uuid.uuid4().hex


def test_multiprocess_leases(queue):
    backend, config, obj, run_id = queue
    tasks = [Task(f"{run_id}:{i}", "episode", run_id, "p", {}) for i in range(200)]
    obj.put(tasks + tasks)
    assert len(obj.list(run_id)) == 200
    ctx = multiprocessing.get_context("spawn")
    out = ctx.Queue()
    processes = [ctx.Process(target=worker, args=(backend, config, run_id, out)) for _ in range(8)]
    for process in processes:
        process.start()
    seen = sum((out.get(timeout=90) for _ in processes), [])
    for process in processes:
        process.join(90)
        assert process.exitcode == 0
    assert len(seen) == len(set(seen)) == 200
    assert len(obj.list(run_id, state="done")) == 200


def test_expiry_owner_and_provider_capacity(queue):
    _, _, obj, run_id = queue
    obj.put([Task(run_id, "episode", run_id, "p", {})])
    assert obj.lease("a", {"episode": 1}, {"p": 0}, 1) == []
    assert len(obj.lease("a", {"episode": 1}, {"p": 1}, 0.05)) == 1
    time.sleep(0.12)
    assert len(obj.lease("b", {"episode": 1}, {"p": 1}, 5)) == 1
    assert obj.heartbeat(run_id, "a", 5) is False
    with pytest.raises(ValueError):
        obj.finish(run_id, "a", "done", {})
    assert obj.heartbeat(run_id, "b", 5)
    obj.release(run_id, "b", time.time() + 60)
    assert not obj.lease("c", {"episode": 1}, {"p": 1}, 5)


def test_campaign_uses_leaf_capacity(queue):
    _, _, obj, run_id = queue
    obj.put([Task(run_id, "campaign", run_id, "p", {"leaves": 3})])
    assert not obj.lease("a", {"campaign": 1}, {"p": 2}, 5)
    assert len(obj.lease("a", {"campaign": 1}, {"p": 3}, 5)) == 1
    assert obj.inflight()["p"] == 3
    obj.finish(run_id, "a", "done", {"status": "completed"})
