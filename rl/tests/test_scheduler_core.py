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


def test_scheduled_close_honors_scorer_parallel_within_cap(tmp_path, monkeypatch):
    from ldm_rl import cli
    from ldm_rl.scheduler.backend import LocalDockerBackend, RunContext

    seen = []
    monkeypatch.setattr("ldm_rl.cases.config.load_case", lambda *args, **kwargs: object())
    monkeypatch.setattr("ldm_rl.cases.adapter.CaseAdapter", lambda case, scorer: None)
    monkeypatch.setattr(cli, "close", lambda args, *rest: seen.append(args.scorer_parallel) or {"status": "complete"})
    monkeypatch.setattr(cli, "reward", lambda *args: None)
    task = Task("close:run/s/g", "close", "run", None,
                {"case": "case.yaml", "scorer_parallel": 4, "reward_types": ["measured"]})
    # Without an explicit slots.scorer cap, payload scorer_parallel=4 is honored.
    result = LocalDockerBackend({"scorer": 2}).run(task, RunContext(tmp_path, None, None, {}, "", {"scheduler": {}}))
    assert result.state == "done"
    # With slots.scorer=2 configured in deploy, scorer_parallel is capped to 2.
    result2 = LocalDockerBackend({"scorer": 2}).run(
        task, RunContext(tmp_path, None, None, {}, "", {"scheduler": {"slots": {"scorer": 2}}})
    )
    assert result2.state == "done"
    assert seen == [4, 2]


def test_scheduler_status_prefers_local_gateway_url(tmp_path, monkeypatch):
    from io import BytesIO

    from ldm_rl.scheduler import runtime as rt

    seen_urls = []

    class FakeOpener:
        def open(self, url, timeout=None):
            seen_urls.append(url)
            return BytesIO(b'{"providers": {}}')

    monkeypatch.setattr(rt, "build_opener", lambda *a, **kw: FakeOpener())
    token = tmp_path / "tok"
    token.write_text("secret-tok\n")
    ctx = SimpleNamespace(
        data_root=tmp_path,
        gateway_url="http://public-frp:18900/k/secret-tok",
        deploy={"gateway": {"url": "http://public-frp:18900", "local_url": "http://127.0.0.1:8900", "access_token_file": str(token)},
                "scheduler": {"slots": {"campaign": 1}}},
        providers={},
    )
    sched = rt.scheduler(ctx, SqliteQueue(tmp_path / "queue.sqlite"))
    assert sched.gateway_status() == {"providers": {}}
    assert seen_urls == ["http://127.0.0.1:8900/k/secret-tok/_status"]


def test_provider_free_blocks_open_circuit_and_run_respects_not_before(tmp_path, monkeypatch):
    import time

    from ldm_rl.scheduler.backend import TaskResult

    queue = SqliteQueue(tmp_path / "queue.sqlite")
    backend = SimpleNamespace(slots=lambda: {"episode": 1, "campaign": 1, "close": 0})
    providers = {name: SimpleNamespace(limits={"max_inflight": 4}) for name in ("ok", "open_flag", "open_until")}
    ctx = SimpleNamespace(data_root=tmp_path, deploy={"scheduler": {"duty_cycle": 1, "retry_backoff_sec": 0, "lease_sec": 30, "heartbeat_sec": 5}}, providers=providers)
    status = {"providers": {"open_flag": {"circuit_open": True}, "open_until": {"circuit_open_until": time.time() + 60}}}
    scheduler = Scheduler(queue, backend, ctx, lambda: status)
    assert scheduler.provider_free() == {"ok": 4, "open_flag": 0, "open_until": 0}

    # Verify Scheduler.run() honors result["not_before"] when releasing a pending task.
    queue.put([Task("campaign:c1/r1", "campaign", "r1", "ok", {})])
    future_nb = time.time() + 300.0
    released = []
    orig_release = queue.release

    def capture_release(tid, owner, nb):
        released.append((tid, nb))
        return orig_release(tid, owner, nb)

    monkeypatch.setattr(queue, "release", capture_release)
    attempts = [0]

    class _Backend:
        def slots(self):
            return {"episode": 0, "campaign": 1, "close": 0}

        def run(self, task, ctx):
            attempts[0] += 1
            if attempts[0] == 1:
                return TaskResult(task.task_id, "done", {"status": "pending", "failure": "paused_quota", "not_before": future_nb})
            return TaskResult(task.task_id, "done", {"status": "completed", "failure": None})

    sched2 = Scheduler(queue, _Backend(), ctx, lambda: {"providers": {"ok": {}}})
    # Force non-blocking wait on release by stopping after first release via direct check.
    orig_list = queue.list

    def stop_after_release(run_id, *a, **kw):
        res = orig_list(run_id, *a, **kw)
        if released:
            return [SimpleNamespace(state="done", kind=t.kind, attempt=t.attempt, result=t.result) for t in res]
        return res

    monkeypatch.setattr(queue, "list", stop_after_release)
    sched2.run("r1")
    assert len(released) == 1
    assert released[0][1] >= future_nb


def _make_signal_scheduler(tmp_path, backend, *, slots=None, grace_sec=0.1):
    queue = SqliteQueue(tmp_path / "queue.sqlite")
    ctx = SimpleNamespace(
        data_root=tmp_path,
        deploy={"scheduler": {
            "retry_backoff_sec": 0, "duty_cycle": 1, "lease_sec": 300,
            "heartbeat_sec": 30, "poll_sec": 0.02, "shutdown_grace_sec": grace_sec,
        }},
        providers={"p": SimpleNamespace(limits={"max_inflight": 4})},
    )
    return queue, Scheduler(queue, backend, ctx, lambda: {"providers": {"p": {}}})


def test_scheduler_sigterm_cancels_and_releases_exited_lease_immediately(tmp_path):
    import os
    import signal
    import threading

    import pytest

    started = threading.Event()
    cancel_ev = threading.Event()
    cancelled = []

    class CancellableBackend:
        def slots(self):
            return {"episode": 1, "campaign": 0, "close": 0}

        def cancel(self, task_id):
            cancelled.append(task_id)
            cancel_ev.set()

        def run(self, task, ctx):
            started.set()
            cancel_ev.wait(timeout=5.0)
            raise RuntimeError("cancelled")

    prev_handler = signal.getsignal(signal.SIGTERM)
    queue, scheduler = _make_signal_scheduler(tmp_path, CancellableBackend(), grace_sec=1.0)
    queue.put([Task("episode:run/s/g/p0-a0", "episode", "run", "p", {"spec": {"attempt": 0}})])
    abort = threading.Event()

    def send_sigterm():
        if started.wait(timeout=5.0) and not abort.is_set():
            os.kill(os.getpid(), signal.SIGTERM)

    sender = threading.Thread(target=send_sigterm, daemon=True)
    sender.start()
    try:
        with pytest.raises(SystemExit) as exc:
            scheduler.run("run")
        assert exc.value.code == 128 + signal.SIGTERM
    finally:
        abort.set()
        cancel_ev.set()
        sender.join(timeout=5.0)

    assert signal.getsignal(signal.SIGTERM) is prev_handler
    assert cancelled == ["episode:run/s/g/p0-a0"]
    tasks = queue.list("run")
    assert len(tasks) == 1
    assert tasks[0].state == "pending"
    assert tasks[0].lease_owner is None
    assert tasks[0].lease_until is None
    assert tasks[0].not_before == 0.0
    leased = queue.lease("new-worker", {"episode": 1}, {"p": 1}, 30)
    assert [t.task_id for t in leased] == ["episode:run/s/g/p0-a0"]


def test_scheduler_sigterm_keeps_lease_when_worker_still_running_after_grace(tmp_path):
    import os
    import signal
    import threading

    import pytest

    started = threading.Event()
    release_worker = threading.Event()
    cancelled = []

    class StubbornBackend:
        def slots(self):
            return {"episode": 0, "campaign": 0, "close": 1}

        def cancel(self, task_id):
            cancelled.append(task_id)

        def run(self, task, ctx):
            started.set()
            release_worker.wait(timeout=5.0)
            from ldm_rl.scheduler.backend import TaskResult
            return TaskResult(task.task_id, "done", {"status": "ok"})

    prev_handler = signal.getsignal(signal.SIGTERM)
    queue, scheduler = _make_signal_scheduler(tmp_path, StubbornBackend(), grace_sec=0.1)
    queue.put([Task("close:run/s/g", "close", "run", None, {})])
    abort = threading.Event()

    def send_sigterm():
        if started.wait(timeout=5.0) and not abort.is_set():
            os.kill(os.getpid(), signal.SIGTERM)

    sender = threading.Thread(target=send_sigterm, daemon=True)
    sender.start()
    try:
        with pytest.raises(SystemExit) as exc:
            scheduler.run("run")
        assert exc.value.code == 128 + signal.SIGTERM
        assert cancelled == ["close:run/s/g"]
        task = queue.list("run")[0]
        assert task.state == "leased"
        assert task.lease_owner is not None
        assert queue.lease("other-worker", {"close": 1}, {}, 30) == []
    finally:
        abort.set()
        release_worker.set()
        sender.join(timeout=5.0)

    assert signal.getsignal(signal.SIGTERM) is prev_handler


def test_scheduler_sigterm_preserves_completion_during_grace(tmp_path):
    import os
    import signal
    import threading
    import time

    import pytest

    from ldm_rl.scheduler.backend import TaskResult

    started = threading.Event()
    cancel_ev = threading.Event()
    cancelled = []

    class FinishingDuringGraceBackend:
        def slots(self):
            return {"episode": 1, "campaign": 0, "close": 0}

        def cancel(self, task_id):
            cancelled.append(task_id)
            cancel_ev.set()

        def run(self, task, ctx):
            started.set()
            cancel_ev.wait(timeout=5.0)
            time.sleep(0.05)
            return TaskResult(task.task_id, "done", {"status": "ok"})

    queue, scheduler = _make_signal_scheduler(tmp_path, FinishingDuringGraceBackend(), grace_sec=1.0)
    queue.put([Task("episode:run/s/g/p0-a0", "episode", "run", "p", {"spec": {"attempt": 0}})])
    abort = threading.Event()

    def send_sigterm():
        if started.wait(timeout=5.0) and not abort.is_set():
            os.kill(os.getpid(), signal.SIGTERM)

    sender = threading.Thread(target=send_sigterm, daemon=True)
    sender.start()
    try:
        with pytest.raises(SystemExit) as exc:
            scheduler.run("run")
        assert exc.value.code == 128 + signal.SIGTERM
    finally:
        abort.set()
        cancel_ev.set()
        sender.join(timeout=5.0)

    assert cancelled == ["episode:run/s/g/p0-a0"]
    task = queue.list("run")[0]
    assert task.state == "done"
    assert task.result == {"status": "ok"}


def test_scheduler_sigterm_preserves_already_completed_task_and_releases_inflight(tmp_path):
    import os
    import signal
    import threading
    import time

    import pytest

    from ldm_rl.scheduler.backend import TaskResult

    cancel_ev = threading.Event()
    cancelled = []

    class MixedBackend:
        def slots(self):
            return {"episode": 2, "campaign": 0, "close": 0}

        def cancel(self, task_id):
            cancelled.append(task_id)
            cancel_ev.set()

        def run(self, task, ctx):
            if task.task_id.endswith("p0-a0"):
                return TaskResult(task.task_id, "done", {"status": "ok"})
            cancel_ev.wait(timeout=5.0)
            raise RuntimeError("cancelled")

    queue, scheduler = _make_signal_scheduler(tmp_path, MixedBackend(), grace_sec=1.0)
    queue.put([
        Task("episode:run/s/g/p0-a0", "episode", "run", "p", {"spec": {"attempt": 0}}),
        Task("episode:run/s/g/p1-a0", "episode", "run", "p", {"spec": {"attempt": 0}}),
    ])
    abort = threading.Event()

    def wait_and_terminate():
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not abort.is_set():
            by_id = {t.task_id: t for t in queue.list("run")}
            if by_id["episode:run/s/g/p0-a0"].state == "done" and by_id["episode:run/s/g/p1-a0"].state == "leased":
                if not abort.is_set():
                    os.kill(os.getpid(), signal.SIGTERM)
                return
            time.sleep(0.01)

    sender = threading.Thread(target=wait_and_terminate, daemon=True)
    sender.start()
    try:
        with pytest.raises(SystemExit) as exc:
            scheduler.run("run")
        assert exc.value.code == 128 + signal.SIGTERM
    finally:
        abort.set()
        cancel_ev.set()
        sender.join(timeout=5.0)

    by_id = {t.task_id: t for t in queue.list("run")}
    assert by_id["episode:run/s/g/p0-a0"].state == "done"
    assert by_id["episode:run/s/g/p1-a0"].state == "pending"
    assert by_id["episode:run/s/g/p1-a0"].lease_owner is None
    assert by_id["episode:run/s/g/p1-a0"].lease_until is None
    assert cancelled == ["episode:run/s/g/p1-a0"]


def test_scheduler_sigint_releases_lease_and_second_sigint_escalates(tmp_path):
    import os
    import signal
    import threading
    import time

    import pytest

    # 1. Single SIGINT releases an exited worker's lease and restores handler.
    started = threading.Event()
    cancel_ev = threading.Event()
    cancelled = []

    class CancellableBackend:
        def slots(self):
            return {"episode": 1, "campaign": 0, "close": 0}

        def cancel(self, task_id):
            cancelled.append(task_id)
            cancel_ev.set()

        def run(self, task, ctx):
            started.set()
            cancel_ev.wait(timeout=5.0)
            raise RuntimeError("cancelled")

    prev_handler = signal.getsignal(signal.SIGINT)
    queue, scheduler = _make_signal_scheduler(tmp_path, CancellableBackend(), grace_sec=1.0)
    queue.put([Task("episode:run/s/g/p0-a0", "episode", "run", "p", {"spec": {"attempt": 0}})])
    abort1 = threading.Event()

    def send_sigint():
        if started.wait(timeout=5.0) and not abort1.is_set():
            os.kill(os.getpid(), signal.SIGINT)

    sender = threading.Thread(target=send_sigint, daemon=True)
    sender.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            scheduler.run("run")
    finally:
        abort1.set()
        cancel_ev.set()
        sender.join(timeout=5.0)

    assert signal.getsignal(signal.SIGINT) is prev_handler
    assert cancelled == ["episode:run/s/g/p0-a0"]
    task = queue.list("run")[0]
    assert task.state == "pending"
    assert task.lease_owner is None
    assert task.lease_until is None
    assert task.not_before == 0.0

    # 2. Second SIGINT during shutdown grace escalates immediately and restores handler.
    started2 = threading.Event()
    cancel_ev2 = threading.Event()
    release_worker2 = threading.Event()

    class SlowCancelBackend:
        def slots(self):
            return {"episode": 1, "campaign": 0, "close": 0}

        def cancel(self, task_id):
            cancel_ev2.set()

        def run(self, task, ctx):
            started2.set()
            release_worker2.wait(timeout=5.0)
            raise RuntimeError("cancelled")

    queue2, scheduler2 = _make_signal_scheduler(tmp_path / "escalate", SlowCancelBackend(), grace_sec=5.0)
    queue2.put([Task("episode:run2/s/g/p0-a0", "episode", "run2", "p", {"spec": {"attempt": 0}})])
    abort2 = threading.Event()

    def send_double_sigint():
        if not started2.wait(timeout=5.0) or abort2.is_set():
            return
        os.kill(os.getpid(), signal.SIGINT)
        if not cancel_ev2.wait(timeout=5.0) or abort2.is_set():
            return
        time.sleep(0.05)
        if not abort2.is_set():
            os.kill(os.getpid(), signal.SIGINT)

    t0 = time.monotonic()
    sender2 = threading.Thread(target=send_double_sigint, daemon=True)
    sender2.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            scheduler2.run("run2")
    finally:
        abort2.set()
        release_worker2.set()
        sender2.join(timeout=5.0)

    assert time.monotonic() - t0 < 2.0
    assert signal.getsignal(signal.SIGINT) is prev_handler


def test_scheduler_sigterm_unblocks_lock_contention(tmp_path):
    import fcntl
    import os
    import signal
    import threading
    import time

    import pytest

    from ldm_rl.scheduler.backend import TaskResult

    class FastBackend:
        def slots(self):
            return {"episode": 1, "campaign": 0, "close": 0}

        def run(self, task, ctx):
            return TaskResult(task.task_id, "done", {"status": "ok"})

    prev_handler = signal.getsignal(signal.SIGTERM)
    queue, scheduler = _make_signal_scheduler(tmp_path, FastBackend(), grace_sec=0.5)
    queue.put([Task("episode:run/s/g/p0-a0", "episode", "run", "p", {"spec": {"attempt": 0}})])
    abort = threading.Event()

    with scheduler.lock_path.open("a") as held_lock:
        fcntl.flock(held_lock, fcntl.LOCK_EX)

        def send_sigterm():
            if not abort.wait(timeout=0.1):
                os.kill(os.getpid(), signal.SIGTERM)

        t0 = time.monotonic()
        sender = threading.Thread(target=send_sigterm, daemon=True)
        sender.start()
        try:
            with pytest.raises(SystemExit) as exc:
                scheduler.run("run")
            assert exc.value.code == 128 + signal.SIGTERM
        finally:
            abort.set()
            sender.join(timeout=5.0)
        elapsed = time.monotonic() - t0

    assert elapsed < 2.0
    assert signal.getsignal(signal.SIGTERM) is prev_handler
    assert queue.list("run")[0].state == "pending"


def test_scheduler_sigterm_during_provider_status_does_not_start_worker(tmp_path):
    import os
    import signal

    import pytest

    from ldm_rl.scheduler.backend import TaskResult

    seen = []

    class RecordingBackend:
        def slots(self):
            return {"episode": 1, "campaign": 0, "close": 0}

        def run(self, task, ctx):
            seen.append(task.task_id)
            return TaskResult(task.task_id, "done", {"status": "ok"})

    prev_handler = signal.getsignal(signal.SIGTERM)
    queue = SqliteQueue(tmp_path / "queue.sqlite")
    queue.put([Task("episode:run/s/g/p0-a0", "episode", "run", "p", {"spec": {"attempt": 0}})])
    ctx = SimpleNamespace(
        data_root=tmp_path,
        deploy={"scheduler": {
            "retry_backoff_sec": 0, "duty_cycle": 1, "lease_sec": 300,
            "heartbeat_sec": 30, "poll_sec": 0.02, "shutdown_grace_sec": 0.5,
        }},
        providers={"p": SimpleNamespace(limits={"max_inflight": 4})},
    )

    def sigterm_status():
        os.kill(os.getpid(), signal.SIGTERM)
        return {"providers": {"p": {}}}

    scheduler = Scheduler(queue, RecordingBackend(), ctx, sigterm_status)
    with pytest.raises(SystemExit) as exc:
        scheduler.run("run")
    assert exc.value.code == 128 + signal.SIGTERM
    assert seen == []
    assert signal.getsignal(signal.SIGTERM) is prev_handler
    assert queue.list("run")[0].state == "pending"


def test_scheduler_sigterm_during_final_reconcile_is_not_swallowed(tmp_path):
    import os
    import signal

    import pytest

    prev_handler = signal.getsignal(signal.SIGTERM)
    queue = SqliteQueue(tmp_path / "queue.sqlite")
    ctx = SimpleNamespace(
        data_root=tmp_path,
        deploy={"scheduler": {
            "retry_backoff_sec": 0, "duty_cycle": 1, "lease_sec": 300,
            "heartbeat_sec": 30, "poll_sec": 0.02, "shutdown_grace_sec": 0.5,
        }},
        providers={},
    )
    backend = SimpleNamespace(slots=lambda: {"episode": 1, "campaign": 0, "close": 0})
    scheduler = Scheduler(queue, backend, ctx, lambda: {"providers": {}})
    calls = [0]

    def reconcile():
        calls[0] += 1
        if calls[0] == 2:
            os.kill(os.getpid(), signal.SIGTERM)

    with pytest.raises(SystemExit) as exc:
        scheduler.run("run", reconcile=reconcile)
    assert exc.value.code == 128 + signal.SIGTERM
    assert calls[0] == 2
    assert signal.getsignal(signal.SIGTERM) is prev_handler


def test_scheduler_sigterm_not_masked_by_callback_exception(tmp_path):
    import os
    import signal

    import pytest

    prev_handler = signal.getsignal(signal.SIGTERM)
    queue = SqliteQueue(tmp_path / "queue.sqlite")
    ctx = SimpleNamespace(
        data_root=tmp_path,
        deploy={"scheduler": {
            "retry_backoff_sec": 0, "duty_cycle": 1, "lease_sec": 300,
            "heartbeat_sec": 30, "poll_sec": 0.02, "shutdown_grace_sec": 0.5,
        }},
        providers={},
    )
    backend = SimpleNamespace(slots=lambda: {"episode": 1, "campaign": 0, "close": 0})
    scheduler = Scheduler(queue, backend, ctx, lambda: {"providers": {}})

    def failing_reconcile():
        os.kill(os.getpid(), signal.SIGTERM)
        raise RuntimeError("interrupted callback failure")

    with pytest.raises(SystemExit) as exc:
        scheduler.run("run", reconcile=failing_reconcile)
    assert exc.value.code == 128 + signal.SIGTERM
    assert signal.getsignal(signal.SIGTERM) is prev_handler


def test_scheduler_non_main_thread_runs_without_touching_signals(tmp_path):
    import signal
    import threading

    from ldm_rl.scheduler.backend import TaskResult

    class FastBackend:
        def slots(self):
            return {"episode": 1, "campaign": 0, "close": 0}

        def run(self, task, ctx):
            return TaskResult(task.task_id, "done", {"status": "ok"})

    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM)
    queue, scheduler = _make_signal_scheduler(tmp_path, FastBackend())
    queue.put([Task("episode:run/s/g/p0-a0", "episode", "run", "p", {"spec": {"attempt": 0}})])

    errors = []

    def worker():
        try:
            scheduler.run("run")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t = threading.Thread(target=worker)
    t.start()
    t.join(timeout=5.0)
    assert not t.is_alive()
    assert errors == []
    assert signal.getsignal(signal.SIGINT) is prev_int
    assert signal.getsignal(signal.SIGTERM) is prev_term
    assert queue.list("run")[0].state == "done"
