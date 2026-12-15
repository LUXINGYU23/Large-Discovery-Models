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
    assert index.query("groups")[0]["state"] == "closing"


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


def test_two_processes_share_seventy_six_paths(tmp_path):
    import multiprocessing
    import time
    from pathlib import Path

    from ldm_rl.scheduler.backend import TaskResult
    from ldm_rl.scheduler.loop import Scheduler

    db = tmp_path / "queue.sqlite"
    queue = SqliteQueue(db)
    queue.put([Task(f"episode:run/case/r{group}/g/p{path}-a0", "episode", "run", "p",
                    {"spec": {"attempt": 0}, "output": str(tmp_path / f"{group}-{path}.json")})
               for group in range(19) for path in range(4)])
    config = {"retry_backoff_sec": 0, "duty_cycle": 1, "lease_sec": 30, "heartbeat_sec": 2}
    context = multiprocessing.get_context("fork")
    start = context.Event()
    active = context.Value("i", 0)
    peak = context.Value("i", 0)

    def worker(worker_id):
        class Backend:
            def slots(self):
                return {"episode": 4, "campaign": 0, "close": 0}

            def run(self, task, ctx):
                with active.get_lock():
                    active.value += 1
                    peak.value = max(peak.value, active.value)
                try:
                    time.sleep(0.02)
                    with Path(task.payload["output"]).open("x") as stream:
                        stream.write(json.dumps({"task_id": task.task_id}))
                    return TaskResult(task.task_id, "done", {"status": "ok", "failure": None})
                finally:
                    with active.get_lock():
                        active.value -= 1

        ctx = SimpleNamespace(data_root=tmp_path, deploy={"scheduler": config},
                              providers={"p": SimpleNamespace(limits={"max_inflight": 4})})
        scheduler = Scheduler(SqliteQueue(db), Backend(), ctx, lambda: {"providers": {}}, worker_id=worker_id)
        start.wait()
        scheduler.run("run", allow_close=False)

    workers = [context.Process(target=worker, args=(str(i),)) for i in range(2)]
    for process in workers:
        process.start()
    start.set()
    for process in workers:
        process.join(90)
        if process.is_alive():
            process.terminate()
            process.join()
            raise AssertionError("scheduler process did not finish")
        assert process.exitcode == 0
    records = list(tmp_path.glob("[0-9]*-*.json"))
    assert len(records) == 76
    assert len({json.loads(path.read_text())["task_id"] for path in records}) == 76
    assert len(queue.list("run", state="done")) == 76
    assert 1 <= peak.value <= 4


def test_expired_lease_reuses_record_after_worker_killed(tmp_path):
    import multiprocessing
    import time

    from ldm_rl.scheduler.backend import TaskResult
    from ldm_rl.scheduler.loop import Scheduler

    db = tmp_path / "queue.sqlite"
    queue = SqliteQueue(db)
    task = Task("episode:run/case/r1/g/p0-a0", "episode", "run", "p", {"spec": {"attempt": 0}})
    queue.put([task])
    mp = multiprocessing.get_context("fork")
    recorded = mp.Event()
    config = {"retry_backoff_sec": 0, "duty_cycle": 1, "lease_sec": 3, "heartbeat_sec": 1}
    ctx = SimpleNamespace(data_root=tmp_path, deploy={"scheduler": config},
                          providers={"p": SimpleNamespace(limits={"max_inflight": 1})})
    record = tmp_path / "record.json"
    requests = tmp_path / "requests.jsonl"

    class Backend:
        def __init__(self, hang):
            self.hang = hang

        def slots(self):
            return {"episode": 1, "campaign": 0, "close": 0}

        def run(self, item, context):
            if not record.exists():
                with requests.open("a") as stream:
                    stream.write('{"request":1}\n')
                record.write_text('{"status":"ok"}')
            recorded.set()
            if self.hang:
                time.sleep(60)
            return TaskResult(item.task_id, "done", {"status": "ok", "failure": None})

    def run_first():
        Scheduler(SqliteQueue(db), Backend(True), ctx, lambda: {"providers": {}}, worker_id="first").run("run")

    process = mp.Process(target=run_first)
    process.start()
    try:
        assert recorded.wait(15)
    finally:
        if process.is_alive():
            process.kill()
        process.join(10)
    assert process.exitcode is not None
    time.sleep(3.2)
    Scheduler(queue, Backend(False), ctx, lambda: {"providers": {}}, worker_id="second").run("run")
    assert len(requests.read_text().splitlines()) == 1
    assert queue.list("run")[0].state == "done"
    assert json.loads(record.read_text())["status"] == "ok"


def test_legacy_db50_and_db87_group_plan_can_replan_against_db36(tmp_path):
    import pytest

    from ldm_rl.cases.config import load_case, resolve_case_config_path
    from ldm_rl.providers.config import ModelSpec, ProviderConfig
    from ldm_rl.scheduler.paths import plan_path, resolve_path
    from ldm_rl.scheduler.planning import save_group
    from ldm_rl.storage import LocalStorage

    d305_path = resolve_case_config_path("d305")
    d525_path = resolve_case_config_path("d525")
    d305 = load_case(d305_path)
    d525 = load_case(d525_path)
    profile = tmp_path / "profile.yaml"
    profile.write_text("version: v1\n", encoding="utf-8")

    index = SqliteIndex(tmp_path / "index/db.sqlite")
    queue = SqliteQueue(index)
    model = ModelSpec(id="m1", context_window=32000, max_output_tokens=1024, thinking="off",
                      reasoning_visibility="none", capabilities={}, pi={})
    provider = ProviderConfig(id="p", api="openai-completions", base_url="http://127.0.0.1:9/v1", auth_scheme="bearer",
                              key_file=None, limits={"max_inflight": 2}, retry={}, output_cap_field=None,
                              models={"m1": model})
    ctx = SimpleNamespace(data_root=tmp_path, storage=LocalStorage(tmp_path / "store"), index=index,
                          providers={"p": provider}, gateway_url="http://127.0.0.1:9")
    for legacy_suite in ("db50", "db87"):
        run_id = f"run-{legacy_suite}"
        legacy_case = f"@rl/src/ldm_rl/cases/{legacy_suite}/D305/case.yaml"
        saved_task = Task(f"episode:{run_id}/d305/r1/g/p0-a0", "episode", run_id, "p", {
            "spec": {"run_id": run_id, "snapshot": "d305/r1", "endpoint": {"provider": "p", "model": "m1", "gateway_url": "http://127.0.0.1:9"},
                     "seed": 0, "group_id": "g", "path_idx": 0},
            "case": legacy_case, "profile": plan_path(profile), "m": 1,
        })
        group_file = tmp_path / f"groups/{run_id}/d305/r1/g/group.json"
        group_file.parent.mkdir(parents=True)
        group_file.write_text(json.dumps({
            "m": 1, "failure_reward": 0.0, "tasks": [asdict(saved_task)],
            "close_payload": {"case": legacy_case, "snapshot": "d305/r1", "group_id": "g", "m": 1,
                              "failure_reward": 0.0, "reward_types": ["measured"], "n_mc": 8, "seed": 0, "scorer_parallel": 1},
        }), encoding="utf-8")

        assert load_case(resolve_path(legacy_case)).case_id == "d305"
        tasks = save_group(ctx, queue, case_path=d305_path, case=d305, run_id=run_id, snapshot="d305/r1", group_id="g",
                           model_ref="p/m1", m=1, seed=0, profile=profile, failure_reward=0.0, reward_types=["measured"],
                           n_mc=8, scorer_parallel=1)
        assert len(tasks) == 1 and tasks[0].payload["case"] == legacy_case
        with pytest.raises(ValueError, match="differs from the existing plan"):
            save_group(ctx, queue, case_path=d525_path, case=d525, run_id=run_id, snapshot="d305/r1", group_id="g",
                       model_ref="p/m1", m=1, seed=0, profile=profile, failure_reward=0.0, reward_types=["measured"],
                       n_mc=8, scorer_parallel=1)
