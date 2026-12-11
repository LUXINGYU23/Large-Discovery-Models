"""Lease individual tasks, maintain heartbeats and schedule one infrastructure retry."""

import fcntl
import math
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

from ldm_tts.harness import HarnessInfraError

from ldm_rl.cases.scorer import ScorerInfraError
from ldm_rl.index import Task
from ldm_rl.sandbox.base import SandboxError

from .backend import TaskResult

_RETRYABLE_INFRA_ERRORS = (HarnessInfraError, ScorerInfraError, SandboxError)


class Scheduler:
    def __init__(self, queue, backend, ctx, gateway_status, *, worker_id=None):
        self.queue, self.backend, self.ctx = queue, backend, ctx
        self.gateway_status = gateway_status
        self.worker_id = worker_id or uuid.uuid4().hex
        self.config = ctx.deploy["scheduler"]
        self.capacity = backend.slots()
        self._infra_failures: dict[str, int] = {}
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

    def _effective_provider_free(self, run_id, free):
        inflight = self.queue.inflight()
        status = self.gateway_status().get("providers", {})
        now = time.time()
        pfree = {}
        backpressured = set()
        for name, provider in self.ctx.providers.items():
            cap = provider.limits.get("max_inflight")
            cap = math.floor(cap / self.config["duty_cycle"]) if cap is not None else 2**31
            state = status.get(name, {})
            pfree[name] = max(0, cap - inflight.get(name, 0))
            if state.get("queued", 0) or (state.get("cooldown_until") or 0) > now:
                pfree[name] = 0
                backpressured.add(name)
        weights_by_provider: dict[str, list[int]] = defaultdict(list)
        for task in self.queue.list(run_id):
            if free.get(task.kind, 0) <= 0 or task.kind == "close" or task.provider not in pfree:
                continue
            ready = (
                (task.state == "pending" and task.not_before <= now)
                or (task.state == "leased" and (task.lease_until or 0) <= now)
            )
            if not ready:
                continue
            weight = task.payload.get("leaves", 1) if task.kind == "campaign" else 1
            weights_by_provider[task.provider].append(weight)
        for name, weights in weights_by_provider.items():
            if name in backpressured or inflight.get(name, 0) > 0:
                continue
            limit = self.ctx.providers[name].limits.get("max_inflight")
            if limit is not None and limit <= 0:
                continue
            min_weight = min(weights)
            if pfree[name] < min_weight:
                pfree[name] = min_weight
        return pfree

    def _lease_for_run(self, run_id, free, provider_free, lease_sec):
        from ldm_rl.index.database import decode
        from ldm_rl.index.queue import SqlQueue
        from ldm_rl.index.schema import columns

        if (
            isinstance(self.queue, SqlQueue)
            and type(self.queue).lease is SqlQueue.lease
            and "lease" not in self.queue.__dict__
        ):
            index = self.queue.index
            p = index.placeholder
            now = time.time()
            free, provider_free = dict(free), dict(provider_free)
            names = columns("tasks")
            leased = []
            with index.connect() as conn:
                if not index.postgres:
                    conn.execute("BEGIN IMMEDIATE")
                lock = " FOR UPDATE SKIP LOCKED" if index.postgres else ""
                query = (
                    f'SELECT {", ".join(names)} FROM tasks WHERE run_id = {p} AND '
                    f'((state = \'pending\' AND not_before <= {p}) OR '
                    f'(state = \'leased\' AND lease_until <= {p})) ORDER BY queue_order{lock}'
                )
                for raw in conn.execute(query, (run_id, now, now)).fetchall():
                    row = decode(dict(zip(names, raw, strict=True)))
                    kind, provider = row["kind"], row["provider"]
                    if free.get(kind, 0) <= 0:
                        continue
                    weight = row["payload"].get("leaves", 1) if kind == "campaign" else 1
                    if kind != "close" and provider is not None and provider_free.get(provider, 0) < weight:
                        continue
                    free[kind] -= 1
                    if kind != "close" and provider is not None:
                        provider_free[provider] -= weight
                    conn.execute(
                        f"UPDATE tasks SET state='leased', lease_owner={p}, lease_until={p} "
                        f"WHERE task_id={p}",
                        (self.worker_id, now + lease_sec, row["task_id"]),
                    )
                    row.update(state="leased", lease_owner=self.worker_id, lease_until=now + lease_sec)
                    leased.append(Task(**row))
                conn.commit()
            return leased
        leased = self.queue.lease(self.worker_id, free, provider_free, lease_sec)
        matched = []
        for task in leased:
            if task.run_id == run_id:
                matched.append(task)
            else:
                self.queue.release(task.task_id, self.worker_id, task.not_before)
        return matched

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
                    except _RETRYABLE_INFRA_ERRORS as exc:
                        count = self._infra_failures.get(task.task_id, 0) + 1
                        self._infra_failures[task.task_id] = count
                        limit_key = (
                            "campaign_infra_retries"
                            if task.kind == "campaign"
                            else "close_infra_retries"
                            if task.kind == "close"
                            else "infra_retries"
                        )
                        if count <= self.config.get(limit_key, 3):
                            self.queue.release(task.task_id, self.worker_id,
                                               time.time() + self.config["retry_backoff_sec"])
                            del running[future]
                            continue
                        result = TaskResult(task.task_id, "failed", {"error": str(exc)})
                    except Exception as exc:
                        result = TaskResult(task.task_id, "failed", {"error": str(exc)})
                    if task.kind in ("close", "campaign") and result.state == "done" and result.result.get("status") == "pending":
                        self.queue.release(task.task_id, self.worker_id,
                                           time.time() + self.config["retry_backoff_sec"])
                    else:
                        self._infra_failures.pop(task.task_id, None)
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
                    leased = self._lease_for_run(
                        run_id, free, self._effective_provider_free(run_id, free), self.config["lease_sec"]
                    )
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
