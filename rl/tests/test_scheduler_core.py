import json
from types import SimpleNamespace

from ldm_rl.cli import collect_rewards
from ldm_rl.index import SqliteQueue, Task
from ldm_rl.scheduler.loop import Scheduler


def test_collect_rewards_rebuilds_from_group_files(tmp_path):
    rows = [{"episode_id": "episode-a", "type": "qei_single", "value": 1},
            {"episode_id": "episode-b", "type": "measured_attribution", "value": 2}]
    for name, row in zip(("a", "b"), rows, strict=True):
        path = tmp_path / "groups" / "run" / "snapshot" / name / "rewards.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(row) + "\n")
    output = tmp_path / "rewards" / "run.jsonl"
    output.parent.mkdir()
    output.write_text('{"stale": true}\n')
    assert collect_rewards(tmp_path, "run")["rows"] == 2
    assert [json.loads(line) for line in output.read_text().splitlines()] == rows
    assert collect_rewards(tmp_path, "run")["rows"] == 2
    assert len(output.read_text().splitlines()) == 2


def test_retry_is_deterministic_and_only_for_infrastructure(tmp_path):
    queue = SqliteQueue(tmp_path / "queue.sqlite")
    failures = ["provider_error", "throttled", "prompt_too_long"]
    for index, failure in enumerate(failures):
        task = Task(f"episode:run/s/g/p{index}-a0", "episode", "run", "p",
                    {"spec": {"attempt": 0}}, state="done",
                    result={"status": "infra_failure", "failure": failure})
        queue.put([task])
    backend = SimpleNamespace(slots=lambda: {"episode": 2, "campaign": 0, "close": 0})
    context = SimpleNamespace(data_root=tmp_path, deploy={"scheduler": {"retry_backoff_sec": 30}}, providers={})
    scheduler = Scheduler(queue, backend, context, lambda: {"providers": {"p": {"cooldown_until": 10**12}}})
    scheduler.retry_completed("run")
    scheduler.retry_completed("run")
    retries = [task for task in queue.list("run") if task.attempt == 1]
    assert {task.task_id for task in retries} == {"episode:run/s/g/p0-a1", "episode:run/s/g/p1-a1"}
    assert all(task.payload["spec"]["attempt"] == 1 for task in retries)
    assert next(task for task in retries if "/p1-" in task.task_id).not_before >= 10**12


def test_scheduler_executes_retry_and_skips_prompt_overflow(tmp_path, monkeypatch):
    from ldm_rl.scheduler.backend import TaskResult

    queue = SqliteQueue(tmp_path / "queue.sqlite")
    for index in range(2):
        queue.put([Task(f"episode:run/s/g/p{index}-a0", "episode", "run", "p",
                        {"spec": {"attempt": 0}})])

    class Backend:
        def __init__(self):
            self.seen = []

        def slots(self):
            return {"episode": 2, "campaign": 0, "close": 0}

        def run(self, task, ctx):
            self.seen.append(task.task_id)
            failure = "provider_error" if "/p0-" in task.task_id else "prompt_too_long"
            return TaskResult(task.task_id, "done", {
                "status": "ok" if task.attempt else "infra_failure",
                "failure": None if task.attempt else failure,
            })

    backend = Backend()
    context = SimpleNamespace(
        data_root=tmp_path, deploy={"scheduler": {"retry_backoff_sec": 0, "duty_cycle": 1, "lease_sec": 30,
                              "heartbeat_sec": 5}},
        providers={"p": SimpleNamespace(limits={"max_inflight": 2})},
    )
    monkeypatch.setattr("ldm_rl.scheduler.loop.time.sleep", lambda _: None)
    scheduler = Scheduler(queue, backend, context, lambda: {"providers": {"p": {}}})
    scheduler.run("run")
    assert sorted(backend.seen) == ["episode:run/s/g/p0-a0", "episode:run/s/g/p0-a1",
                                    "episode:run/s/g/p1-a0"]
    assert all(task.state == "done" for task in queue.list("run"))


def test_campaign_terminal_stop_is_not_restarted(tmp_path, monkeypatch):
    from ldm_rl.scheduler.backend import LocalDockerBackend, RunContext

    run_dir = tmp_path / "campaigns" / "case" / "run"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text('{"state":"stopped_main_no_brief"}')
    monkeypatch.setattr("ldm_rl.cases.config.load_case", lambda *args, **kwargs: SimpleNamespace(case_id="case"))
    task = Task("campaign:case/run", "campaign", "run", "p",
                {"case": "case.yaml", "run_dir": str(run_dir), "teacher": "p/model"})
    from ldm_rl.storage import LocalStorage

    result = LocalDockerBackend({"campaign": 1}).run(
        task, RunContext(tmp_path, LocalStorage(tmp_path), SqliteQueue(tmp_path / "index.sqlite").index,
                         {}, "", {"scheduler": {}}))
    assert result.state == "done"
    assert result.result["status"] == "stopped_main_no_brief"


def test_sampling_stage_leaves_close_tasks_pending(tmp_path):
    queue = SqliteQueue(tmp_path / "queue.sqlite")
    queue.put([Task("close:run/s/g", "close", "run", None, {})])
    backend = SimpleNamespace(slots=lambda: {"episode": 1, "campaign": 0, "close": 1})
    context = SimpleNamespace(data_root=tmp_path, deploy={"scheduler": {
        "retry_backoff_sec": 0, "duty_cycle": 1, "lease_sec": 30, "heartbeat_sec": 5}}, providers={})
    scheduler = Scheduler(queue, backend, context, lambda: {"providers": {}})
    scheduler.run("run", allow_close=False)
    assert queue.list("run", kind="close")[0].state == "pending"


def test_deployment_bypasses_proxy_for_gateway(tmp_path, monkeypatch):
    import os

    import yaml

    from ldm_rl.scheduler.runtime import open_deployment

    providers = tmp_path / "providers.yaml"
    providers.write_text("providers: {}\n")
    deploy = tmp_path / "deploy.yaml"
    deploy.write_text(yaml.safe_dump({"data_root": str(tmp_path / "data"), "providers": str(providers),
                                     "storage": {"backend": "local"},
                                     "database": {"url": f"sqlite:///{tmp_path}/data/index/db.sqlite"},
                                     "gateway": {"url": "http://172.30.0.1:8900"}, "scheduler": {}}))
    monkeypatch.setenv("NO_PROXY", "example.org")
    monkeypatch.setenv("no_proxy", "localhost")
    monkeypatch.setenv("LDM_RL_COMMIT", "commit-id")
    monkeypatch.setenv("LDMRL_CODE_COMMIT", "stale-commit")
    ctx, _ = open_deployment(deploy)
    assert ctx.gateway_url == "http://172.30.0.1:8900"
    assert os.environ["NO_PROXY"] == "example.org,localhost,172.30.0.1"
    assert os.environ["no_proxy"] == "example.org,localhost,172.30.0.1"
    assert os.environ["LDMRL_CODE_COMMIT"] == "commit-id"


def test_provider_budget_accounts_for_leaves_and_gateway_backpressure(tmp_path):
    import time

    queue = SqliteQueue(tmp_path / "queue.sqlite")
    queue.put([Task("campaign:c/r", "campaign", "run", "p", {"leaves": 3})])
    assert len(queue.lease("other", {"campaign": 1}, {"p": 10}, 30)) == 1
    backend = SimpleNamespace(slots=lambda: {"episode": 4, "campaign": 1, "close": 1})
    providers = {name: SimpleNamespace(limits={"max_inflight": 8}) for name in ("p", "queued", "cooling")}
    ctx = SimpleNamespace(data_root=tmp_path, deploy={"scheduler": {"duty_cycle": 0.5}}, providers=providers)
    status = {"providers": {"queued": {"queued": 1}, "cooling": {"cooldown_until": time.time() + 60}}}
    scheduler = Scheduler(queue, backend, ctx, lambda: status)
    assert scheduler.provider_free() == {"p": 13, "queued": 0, "cooling": 0}


def test_scheduled_close_consumes_one_scorer_slot(tmp_path, monkeypatch):
    from ldm_rl import cli
    from ldm_rl.scheduler.backend import LocalDockerBackend, RunContext

    seen = []
    monkeypatch.setattr("ldm_rl.cases.config.load_case", lambda *args, **kwargs: object())
    monkeypatch.setattr("ldm_rl.cases.adapter.CaseAdapter", lambda case, scorer: None)
    monkeypatch.setattr(cli, "close", lambda args, *rest: seen.append(args.scorer_parallel) or {"status": "complete"})
    monkeypatch.setattr(cli, "reward", lambda *args: None)
    task = Task("close:run/s/g", "close", "run", None,
                {"case": "case.yaml", "scorer_parallel": 4, "reward_types": ["measured"]})
    result = LocalDockerBackend({"scorer": 2}).run(task, RunContext(tmp_path, None, None, {}, "", {"scheduler": {}}))
    assert result.state == "done"
    assert seen == [1]


def test_idle_queue_leases_oversized_campaign_without_deadlock(tmp_path, monkeypatch):
    import threading
    import time

    from ldm_rl.scheduler.backend import TaskResult

    queue = SqliteQueue(tmp_path / "queue.sqlite")
    queue.put([
        Task("campaign:dev_d085/run-1", "campaign", "run", "p", {"leaves": 4}),
        Task("campaign:dev_d085/run-2", "campaign", "run", "p", {"leaves": 4}),
    ])
    lock = threading.Lock()
    active = 0
    peak = 0
    seen = []

    class Backend:
        def slots(self):
            return {"episode": 0, "campaign": 2, "close": 0}

        def run(self, task, ctx):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
                seen.append(task.task_id)
            try:
                time.sleep(0.05)
                return TaskResult(task.task_id, "done", {"status": "completed", "failure": None})
            finally:
                with lock:
                    active -= 1

    # max_inflight=2 < leaves=4 with duty_cycle=1: idle queue must still lease 1 at a time.
    ctx = SimpleNamespace(
        data_root=tmp_path,
        deploy={"scheduler": {"retry_backoff_sec": 0, "duty_cycle": 1.0, "lease_sec": 30, "heartbeat_sec": 5}},
        providers={"p": SimpleNamespace(limits={"max_inflight": 2})},
    )
    monkeypatch.setattr("ldm_rl.scheduler.loop.time.sleep", lambda _: None)
    scheduler = Scheduler(queue, Backend(), ctx, lambda: {"providers": {"p": {}}})
    scheduler.run("run")
    assert sorted(seen) == ["campaign:dev_d085/run-1", "campaign:dev_d085/run-2"]
    assert all(task.state == "done" for task in queue.list("run"))
    assert peak == 1

    # Gateway backpressure still suppresses leasing even when idle.
    queue.put([Task("campaign:dev_d085/run-3", "campaign", "run", "p", {"leaves": 4})])
    bp_scheduler = Scheduler(queue, Backend(), ctx, lambda: {"providers": {"p": {"queued": 1}}})
    assert bp_scheduler._effective_provider_free("run", {"campaign": 1}) == {"p": 0}


def test_scheduler_run_only_leases_target_run_id(tmp_path, monkeypatch):
    from ldm_rl.scheduler.backend import TaskResult

    queue = SqliteQueue(tmp_path / "queue.sqlite")
    # Enqueue run B before run A on the shared queue.
    queue.put([
        Task("episode:B/s/g/p0-a0", "episode", "B", "p", {"spec": {"attempt": 0}}),
        Task("episode:A/s/g/p0-a0", "episode", "A", "p", {"spec": {"attempt": 0}}),
    ])
    seen = []

    class Backend:
        def slots(self):
            return {"episode": 1, "campaign": 0, "close": 0}

        def run(self, task, ctx):
            seen.append((task.run_id, task.task_id))
            return TaskResult(task.task_id, "done", {"status": "ok", "failure": None})

    ctx = SimpleNamespace(
        data_root=tmp_path,
        deploy={"scheduler": {"retry_backoff_sec": 0, "duty_cycle": 1, "lease_sec": 30, "heartbeat_sec": 5}},
        providers={"p": SimpleNamespace(limits={"max_inflight": 2})},
    )
    monkeypatch.setattr("ldm_rl.scheduler.loop.time.sleep", lambda _: None)
    Scheduler(queue, Backend(), ctx, lambda: {"providers": {"p": {}}}).run("A")

    assert seen == [("A", "episode:A/s/g/p0-a0")]
    assert queue.list("A")[0].state == "done"
    assert queue.list("B")[0].state == "pending"
