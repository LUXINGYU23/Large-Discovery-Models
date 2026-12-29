"""Lease individual tasks, maintain heartbeats and schedule one infrastructure retry."""
import fcntl
import logging
import math
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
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
        running, lost, heartbeat = {}, set(), time.monotonic()
        poll_sec, max_workers = float(self.config.get("poll_sec", 0.05)), max(1, sum(self.backend.slots().values()))
        def _kind_allowed(kind):
            if kind == "close" and not allow_close:
                return False
            if kind == "advance" and not allow_advance:
                return False
            if kind == "episode" and not allow_episode:
                return False
            return True
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            while True:
                self.retry_completed(run_id)
                reconcile()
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
                if any(v > 0 for v in free.values()):
                    with self.lock_path.open("a") as lock:
                        fcntl.flock(lock, fcntl.LOCK_EX)
                        if (index := getattr(self.queue, "index", None)) is not None:
                            active, now_wall = dict.fromkeys(free, 0), time.time()
                            for row in index.query("tasks", {"state": "leased"}):
                                if row["lease_until"] and row["lease_until"] > now_wall and row["kind"] in active:
                                    active[row["kind"]] += 1
                            free = {k: min(free[k], max(0, self.capacity[k] - active[k])) for k in free}
                        leased = self.queue.lease(f"{self.worker_id}:{uuid.uuid4().hex}", free, self.provider_free(), self.config["lease_sec"], exclude_task_ids={t.task_id for t in running.values()})
                    for task in leased:
                        running[pool.submit(self.backend.run, task, self.ctx)] = task
                if not running and all(t.state in {"done", "failed"} for t in self.queue.list(run_id) if _kind_allowed(t.kind)):
                    self.retry_completed(run_id)
                    reconcile()
                    if all(t.state in {"done", "failed"} for t in self.queue.list(run_id) if _kind_allowed(t.kind)):
                        return
                timeout = min(poll_sec, max(0.01, self.config["heartbeat_sec"] - (time.monotonic() - heartbeat)))
                wait(running, timeout=timeout, return_when=FIRST_COMPLETED) if running else time.sleep(timeout)
