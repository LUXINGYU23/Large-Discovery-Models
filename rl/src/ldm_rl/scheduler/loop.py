"""Lease individual tasks, maintain heartbeats and schedule one infrastructure retry."""
import fcntl
import logging
import math
import signal
import sys
import threading
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, Future, wait
from copy import deepcopy

from ldm_rl.index import Task

from .backend import TaskResult

logger = logging.getLogger(__name__)


class Scheduler:
    def __init__(self, queue, backend, ctx, gateway_status, *, worker_id=None):
        self.queue, self.backend, self.ctx, self.gateway_status = queue, backend, ctx, gateway_status
        self.worker_id, self.config, self.capacity = worker_id or uuid.uuid4().hex, ctx.deploy["scheduler"], backend.slots()
        self.lock_path = ctx.data_root / "index" / "scheduler.lock"
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
    def _gateway_providers(self):
        try:
            return (self.gateway_status() or {}).get("providers", {})
        except Exception as exc:  # noqa: BLE001
            logger.warning("gateway_status check failed, pausing new provider leases: %s", exc)
            return None
    def provider_free(self):
        if (status := self._gateway_providers()) is None:
            return dict.fromkeys(self.ctx.providers, 0)
        inflight, free, now_wall = self.queue.inflight(), {}, time.time()
        for name, prov in self.ctx.providers.items():
            cap = math.floor(c / self.config["duty_cycle"]) if (c := prov.limits.get("max_inflight")) is not None else 2**31
            st = status.get(name, {})
            blocked = bool(
                st.get("queued", 0)
                or (st.get("cooldown_until") or 0) > now_wall
                or st.get("circuit_open")
                or (st.get("circuit_open_until") or 0) > now_wall
            )
            free[name] = 0 if blocked else max(0, cap - inflight.get(name, 0))
        return free
    def retry_completed(self, run_id):
        retries, status, fetched = [], None, False
        for task in self.queue.list(run_id, kind="episode", state="done"):
            res = task.result or {}
            if task.attempt or res.get("status") != "infra_failure" or res.get("failure") not in {"env_error", "provider_error", "throttled"}:
                continue
            payload = deepcopy(task.payload)
            payload["spec"]["attempt"], not_before = 1, time.time() + self.config["retry_backoff_sec"]
            if res["failure"] == "throttled":
                if not fetched:
                    status, fetched = self._gateway_providers(), True
                if status is not None:
                    not_before = max(not_before, status.get(task.provider, {}).get("cooldown_until") or 0)
            retries.append(Task(task.task_id.rsplit("-a", 1)[0] + "-a1", "episode", task.run_id, task.provider, payload, attempt=1, not_before=not_before))
        if retries:
            self.queue.put(retries)
    def run(self, run_id, reconcile=lambda: None, *, allow_close=True, allow_advance=True, allow_episode=True):
        running, threads, lost, heartbeat = {}, {}, set(), time.monotonic()
        poll_sec = float(self.config.get("poll_sec", 0.05))
        stop_event, stop_signals, prev_handlers = threading.Event(), [], {}

        def _spawn_worker(fn, *args):
            future = Future()

            def _target():
                if not future.set_running_or_notify_cancel():
                    return
                try:
                    res = fn(*args)
                except BaseException as exc:  # noqa: BLE001
                    future.set_exception(exc)
                else:
                    future.set_result(res)

            thread = threading.Thread(target=_target, daemon=True)
            thread.start()
            return future, thread

        def _acquire_lock(lock) -> bool:
            while not stop_event.is_set():
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return True
                except BlockingIOError:
                    time.sleep(0.01)
            return False

        def _restore_signals():
            for sig, prev in prev_handlers.items():
                if signal.getsignal(sig) is _handle_signal:
                    signal.signal(sig, prev)

        def _handle_signal(signum, frame):
            if not stop_signals:
                stop_signals.append(signum)
                stop_event.set()
                logger.warning("received signal %s; draining completed tasks and releasing exited leases", signum)
                return
            _restore_signals()
            if signum == signal.SIGINT:
                raise KeyboardInterrupt()
            signal.signal(signum, signal.SIG_DFL)
            signal.raise_signal(signum)

        def _kind_allowed(kind):
            if kind == "close" and not allow_close:
                return False
            if kind == "advance" and not allow_advance:
                return False
            if kind == "episode" and not allow_episode:
                return False
            return True

        def _drain_completed():
            for future, task in list(running.items()):
                if not future.done():
                    continue
                try:
                    result = future.result()
                except Exception as exc:  # noqa: BLE001
                    result = TaskResult(task.task_id, "failed", {"error": str(exc)})
                try:
                    if future in lost:
                        continue
                    if result.state == "done" and result.result.get("status") == "pending":
                        delay = max(float(self.config["retry_backoff_sec"]), 0.05 if task.kind == "episode" else 0.0)
                        not_before = time.time() + delay
                        if isinstance(nb := result.result.get("not_before"), (int, float)):
                            not_before = max(not_before, float(nb))
                        self.queue.release(task.task_id, task.lease_owner, not_before)
                    else:
                        self.queue.finish(task.task_id, task.lease_owner, result.state, result.result)
                except ValueError as exc:
                    if "lease is no longer held" not in str(exc):
                        raise
                    logger.warning("skipping completion for detached task %s: %s", task.task_id, exc)
                finally:
                    lost.discard(future)
                    del running[future]
                    if (t := threads.pop(future, None)) is not None:
                        t.join(timeout=0.05)

        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _handle_signal)
        try:
            try:
                while True:
                    if stop_event.is_set():
                        break
                    self.retry_completed(run_id)
                    reconcile()
                    if stop_event.is_set():
                        break
                    _drain_completed()
                    if stop_event.is_set():
                        break
                    if (now := time.monotonic()) - heartbeat >= self.config["heartbeat_sec"]:
                        for future, task in list(running.items()):
                            if not future.done() and future not in lost and not self.queue.heartbeat(task.task_id, task.lease_owner, self.config["lease_sec"]):
                                logger.warning("lost lease for %s; detaching from local worker", task.task_id)
                                lost.add(future)
                                if callable(cancel := getattr(self.backend, "cancel", None)):
                                    try:
                                        cancel(task.task_id)
                                    except Exception as exc:  # noqa: BLE001
                                        logger.warning("cancel failed for %s: %s", task.task_id, exc)
                        heartbeat = now
                    free = {k: v - sum(t.kind == k for t in running.values()) for k, v in self.capacity.items()}
                    if not allow_close and "close" in free:
                        free["close"] = 0
                    if not allow_advance and "advance" in free:
                        free["advance"] = 0
                    if not allow_episode and "episode" in free:
                        free["episode"] = 0
                    if not stop_event.is_set() and any(v > 0 for v in free.values()):
                        leased = []
                        with self.lock_path.open("a") as lock:
                            if _acquire_lock(lock):
                                if (index := getattr(self.queue, "index", None)) is not None:
                                    active_counts, now_wall = dict.fromkeys(free, 0), time.time()
                                    for row in index.query("tasks", {"state": "leased"}):
                                        if row["lease_until"] and row["lease_until"] > now_wall and row["kind"] in active_counts:
                                            active_counts[row["kind"]] += 1
                                    free = {k: min(free[k], max(0, self.capacity[k] - active_counts[k])) for k in free}
                                pfree = self.provider_free()
                                if not stop_event.is_set():
                                    leased = self.queue.lease(f"{self.worker_id}:{uuid.uuid4().hex}", free, pfree, self.config["lease_sec"], exclude_task_ids={t.task_id for t in running.values()})
                        for idx, task in enumerate(leased):
                            if stop_event.is_set():
                                for rem in leased[idx:]:
                                    try:
                                        self.queue.release(rem.task_id, rem.lease_owner, 0.0)
                                    except ValueError as exc:
                                        if "lease is no longer held" not in str(exc):
                                            logger.warning("lease release failed for %s during shutdown: %s", rem.task_id, exc)
                                    except Exception as exc:  # noqa: BLE001
                                        logger.warning("lease release failed for %s during shutdown: %s", rem.task_id, exc)
                                break
                            future, thread = _spawn_worker(self.backend.run, task, self.ctx)
                            running[future] = task
                            threads[future] = thread
                    if stop_event.is_set():
                        break
                    if not running and all(t.state in {"done", "failed"} for t in self.queue.list(run_id) if _kind_allowed(t.kind)):
                        self.retry_completed(run_id)
                        reconcile()
                        if stop_event.is_set():
                            break
                        if all(t.state in {"done", "failed"} for t in self.queue.list(run_id) if _kind_allowed(t.kind)):
                            break
                    if stop_event.is_set():
                        break
                    timeout = min(poll_sec, max(0.01, self.config["heartbeat_sec"] - (time.monotonic() - heartbeat)))
                    wait(running, timeout=timeout, return_when=FIRST_COMPLETED) if running else time.sleep(timeout)
            finally:
                def _heartbeat_active(pairs):
                    for future, task in pairs:
                        if future.done() or future in lost:
                            continue
                        try:
                            if not self.queue.heartbeat(task.task_id, task.lease_owner, self.config["lease_sec"]):
                                logger.warning("lost lease for %s during shutdown; detaching", task.task_id)
                                lost.add(future)
                        except Exception as exc:  # noqa: BLE001
                            logger.warning("heartbeat failed for %s during shutdown: %s", task.task_id, exc)

                def _finalize_exited_on_shutdown(future, task):
                    if (thread := threads.get(future)) is not None:
                        thread.join(timeout=0.05)
                    try:
                        result = future.result()
                    except BaseException:  # noqa: BLE001
                        result = None
                    if result is not None and result.state == "done" and result.result.get("status") != "pending":
                        try:
                            self.queue.finish(task.task_id, task.lease_owner, result.state, result.result)
                        except ValueError as exc:
                            if "lease is no longer held" not in str(exc):
                                logger.warning("lease finish failed for %s during shutdown: %s", task.task_id, exc)
                        except Exception as exc:  # noqa: BLE001
                            logger.warning("lease finish failed for %s during shutdown: %s", task.task_id, exc)
                    else:
                        try:
                            self.queue.release(task.task_id, task.lease_owner, 0.0)
                        except ValueError as exc:
                            if "lease is no longer held" not in str(exc):
                                logger.warning("lease release failed for %s during shutdown: %s", task.task_id, exc)
                        except Exception as exc:  # noqa: BLE001
                            logger.warning("lease release failed for %s during shutdown: %s", task.task_id, exc)
                    lost.discard(future)
                    running.pop(future, None)
                    threads.pop(future, None)

                if running:
                    active = []
                    if stop_signals:
                        for future, task in list(running.items()):
                            if future in lost:
                                if future.done():
                                    lost.discard(future)
                                    running.pop(future, None)
                                    if (t := threads.pop(future, None)) is not None:
                                        t.join(timeout=0.05)
                            elif future.done():
                                _finalize_exited_on_shutdown(future, task)
                            else:
                                active.append((future, task))
                    else:
                        _drain_completed()
                        for future, task in list(running.items()):
                            if future in lost:
                                if future.done():
                                    lost.discard(future)
                                    running.pop(future, None)
                                    if (t := threads.pop(future, None)) is not None:
                                        t.join(timeout=0.05)
                            elif future.done():
                                _finalize_exited_on_shutdown(future, task)
                            else:
                                active.append((future, task))
                    for _, task in active:
                        if callable(cancel := getattr(self.backend, "cancel", None)):
                            try:
                                cancel(task.task_id)
                            except Exception as exc:  # noqa: BLE001
                                logger.warning("cancel failed for %s during shutdown: %s", task.task_id, exc)
                    if stop_signals:
                        def _cleanup_bg():
                            try:
                                from ldm_rl.sandbox.base import cleanup as cleanup_sandboxes

                                cleanup_sandboxes(parallel=False)
                            except Exception as exc:  # noqa: BLE001
                                logger.warning("sandbox cleanup failed during shutdown: %s", exc)

                        threading.Thread(target=_cleanup_bg, daemon=True).start()
                    _heartbeat_active(active)
                    grace = max(0.0, float(self.config.get("shutdown_grace_sec", 5.0)))
                    if active and grace > 0:
                        deadline = time.monotonic() + grace
                        hb_interval = max(0.05, float(self.config["heartbeat_sec"]))
                        while (remaining := deadline - time.monotonic()) > 0:
                            pending_futs = [f for f, _ in active if not f.done()]
                            if not pending_futs:
                                break
                            wait(pending_futs, timeout=min(remaining, hb_interval))
                            _heartbeat_active(active)
                    still_running = []
                    for future, task in active:
                        if future in lost:
                            if future.done():
                                lost.discard(future)
                                running.pop(future, None)
                                if (t := threads.pop(future, None)) is not None:
                                    t.join(timeout=0.05)
                        elif future.done():
                            _finalize_exited_on_shutdown(future, task)
                        else:
                            still_running.append((future, task))
                    _heartbeat_active(still_running)
                    for future, task in still_running:
                        if future in lost:
                            if future.done():
                                lost.discard(future)
                                running.pop(future, None)
                                if (t := threads.pop(future, None)) is not None:
                                    t.join(timeout=0.05)
                        elif future.done():
                            _finalize_exited_on_shutdown(future, task)
                        else:
                            logger.warning(
                                "leaving lease held for still-running task %s after %.2fs shutdown grace",
                                task.task_id,
                                grace,
                            )
                    for future in [f for f in list(running) if f.done() and f in lost]:
                        lost.discard(future)
                        running.pop(future, None)
                        if (t := threads.pop(future, None)) is not None:
                            t.join(timeout=0.05)
        finally:
            _restore_signals()
            if stop_signals:
                sig = stop_signals[0]
                cur_exc = sys.exc_info()[1]
                if cur_exc is not None and not isinstance(cur_exc, (KeyboardInterrupt, SystemExit)):
                    logger.warning("suppressing %s after signal %s during shutdown", type(cur_exc).__name__, sig)
                if sig == signal.SIGINT:
                    raise KeyboardInterrupt()
                raise SystemExit(128 + sig)
