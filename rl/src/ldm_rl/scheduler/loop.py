"""Lease individual tasks, maintain heartbeats and schedule one infrastructure retry."""

import fcntl
import math
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

from ldm_rl.index import Task

from .backend import TaskResult


class Scheduler:
    def __init__(self, queue, backend, ctx, gateway_status, *, worker_id=None):
        self.queue, self.backend, self.ctx = queue, backend, ctx
        self.gateway_status = gateway_status
        self.worker_id = worker_id or uuid.uuid4().hex
        self.config = ctx.deploy["scheduler"]
        self.capacity = backend.slots()
        self.lock_path = ctx.data_root / "index" / "scheduler.lock"
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)

    def provider_free(self):
        inflight = self.queue.inflight()
        status = self.gateway_status().get("providers", {})
        free = {}
        for name, provider in self.ctx.providers.items():
            cap = provider.limits.get("max_inflight")
            cap = math.floor(cap / self.config["duty_cycle"]) if cap is not None else 2**31
            state = status.get(name, {})
            free[name] = max(0, cap - inflight.get(name, 0))
            if state.get("queued", 0) or (state.get("cooldown_until") or 0) > time.time():
                free[name] = 0
        return free

    def retry_completed(self, run_id):
        for task in self.queue.list(run_id, kind="episode", state="done"):
            if task.attempt or task.result.get("status") != "infra_failure" or task.result.get("failure") not in {
                "env_error", "provider_error", "throttled"
            }:
                continue
            payload = deepcopy(task.payload)
            payload["spec"]["attempt"] = 1
            retry_id = task.task_id.rsplit("-a", 1)[0] + "-a1"
            not_before = time.time() + self.config["retry_backoff_sec"]
            if task.result["failure"] == "throttled":
                state = self.gateway_status().get("providers", {}).get(task.provider, {})
                not_before = max(not_before, state.get("cooldown_until") or 0)
            self.queue.put([Task(retry_id, "episode", task.run_id, task.provider, payload,
                                 attempt=1, not_before=not_before)])

    def run(self, run_id, reconcile=lambda: None, *, allow_close=True):
        running = {}
        heartbeat = time.monotonic()
        max_workers = sum(self.backend.slots().values())
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            while True:
                self.retry_completed(run_id)
                reconcile()
                for future, task in list(running.items()):
                    if not future.done():
                        continue
                    try:
                        result = future.result()
                    except Exception as exc:
                        result = TaskResult(task.task_id, "failed", {"error": str(exc)})
                    if task.kind in ("close", "campaign") and result.state == "done" and result.result.get("status") == "pending":
                        self.queue.release(task.task_id, self.worker_id,
                                           time.time() + self.config["retry_backoff_sec"])
                    else:
                        self.queue.finish(task.task_id, self.worker_id, result.state, result.result)
                    del running[future]
                now = time.monotonic()
                if now - heartbeat >= self.config["heartbeat_sec"]:
                    for task in running.values():
                        if not self.queue.heartbeat(task.task_id, self.worker_id, self.config["lease_sec"]):
                            raise RuntimeError(f"lost lease for {task.task_id}")
                    heartbeat = now
                # Subtract submitted work: the backend may not have started its thread yet.
                free = dict(self.capacity)
                for task in running.values():
                    free[task.kind] -= 1
                if not allow_close:
                    free["close"] = 0
                # Serialize admission across local schedulers so the inflight snapshot is fresh.
                with self.lock_path.open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    index = getattr(self.queue, "index", None)
                    if index is not None:
                        active = {kind: 0 for kind in free}
                        for row in index.query("tasks", {"state": "leased"}):
                            if row["lease_until"] and row["lease_until"] > time.time() and row["kind"] in active:
                                active[row["kind"]] += 1
                        for kind in free:
                            free[kind] = min(free[kind], max(0, self.capacity[kind] - active[kind]))
                    leased = self.queue.lease(self.worker_id, free, self.provider_free(), self.config["lease_sec"])
                for task in leased:
                    running[pool.submit(self.backend.run, task, self.ctx)] = task
                tasks = [task for task in self.queue.list(run_id) if allow_close or task.kind != "close"]
                if not running and all(task.state in {"done", "failed"} for task in tasks):
                    self.retry_completed(run_id)
                    reconcile()
                    if all(task.state in {"done", "failed"} for task in self.queue.list(run_id)
                           if allow_close or task.kind != "close"):
                        return
                time.sleep(1)
