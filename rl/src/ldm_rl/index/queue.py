"""Transactional task leasing for SQLite and PostgreSQL."""
import time
from dataclasses import asdict, make_dataclass
from typing import Protocol

from .database import PostgresIndex, SqliteIndex, decode, encode
from .schema import columns

Task = make_dataclass("Task", [
    ("task_id", str), ("kind", str), ("run_id", str), ("provider", str | None), ("payload", dict),
    ("state", str, "pending"), ("attempt", int, 0), ("not_before", float, 0.0),
    ("lease_owner", str | None, None), ("lease_until", float | None, None), ("result", dict | None, None),
], namespace={"__module__": __name__})


class TaskQueue(Protocol):
    def put(self, tasks: list[Task]) -> None: ...
    def lease(self, worker_id: str, free: dict[str, int], provider_free: dict[str, int], lease_sec: float, exclude_task_ids: set[str] | None = None) -> list[Task]: ...
    def heartbeat(self, task_id: str, worker_id: str, lease_sec: float) -> bool: ...
    def finish(self, task_id: str, worker_id: str, state: str, result: dict) -> None: ...
    def release(self, task_id: str, worker_id: str, not_before: float) -> None: ...
    def list(self, run_id: str, kind: str | None = None, state: str | None = None) -> list[Task]: ...
    def inflight(self) -> dict[str, int]: ...

class SqlQueue:
    def __init__(self, index):
        self.index, self.p = index, index.placeholder
    def put(self, tasks):
        if not tasks:
            return
        with self.index.connect() as conn:
            if not self.index.postgres:
                conn.execute("BEGIN IMMEDIATE")
                next_order = conn.execute("SELECT COALESCE(MAX(queue_order), 0) + 1 FROM tasks").fetchone()[0]
            cols = list(asdict(tasks[0])) + ([] if self.index.postgres else ["queue_order"])
            sql = f'INSERT INTO tasks ({", ".join(cols)}) VALUES ({", ".join([self.p] * len(cols))}) ON CONFLICT (task_id) DO NOTHING'
            batch = []
            for task in tasks:
                row = asdict(task)
                if not self.index.postgres:
                    row["queue_order"], next_order = next_order, next_order + 1
                batch.append([encode(n, row[n]) for n in cols])
            self.index.exec_many(conn, sql, batch)
            conn.commit()
    def lease(self, worker_id, free, provider_free, lease_sec, exclude_task_ids: set[str] | None = None):
        now, free, pfree, names, leased, updates = time.time(), dict(free), dict(provider_free), columns("tasks"), [], []
        with self.index.connect() as conn:
            if not self.index.postgres:
                conn.execute("BEGIN IMMEDIATE")
            lock = " FOR UPDATE SKIP LOCKED" if self.index.postgres else ""
            q = f'SELECT {", ".join(names)} FROM tasks WHERE ((state = \'pending\' AND not_before <= {self.p}) OR (state = \'leased\' AND lease_until <= {self.p})) ORDER BY queue_order{lock}'
            for raw in conn.execute(q, (now, now)).fetchall():
                row = decode(dict(zip(names, raw, strict=True)))
                if row["task_id"] in (exclude_task_ids or set()):
                    continue
                kind, prov = row["kind"], row["provider"]
                w = row["payload"].get("leaves", 1) if kind == "campaign" else 1
                if free.get(kind, 0) <= 0 or (kind != "close" and prov is not None and pfree.get(prov, 0) < w):
                    continue
                free[kind] -= 1
                if kind != "close" and prov is not None:
                    pfree[prov] -= w
                updates.append((worker_id, now + lease_sec, row["task_id"]))
                leased.append(Task(**{**row, "state": "leased", "lease_owner": worker_id, "lease_until": now + lease_sec}))
            if updates:
                self.index.exec_many(conn, f"UPDATE tasks SET state='leased', lease_owner={self.p}, lease_until={self.p} WHERE task_id={self.p}", updates)
            conn.commit()
        return leased
    def heartbeat(self, task_id, worker_id, lease_sec):
        now = time.time()
        with self.index.connect() as conn:
            cur = conn.execute(f"UPDATE tasks SET lease_until={self.p} WHERE task_id={self.p} AND state='leased' AND lease_owner={self.p} AND lease_until>{self.p}", (now + lease_sec, task_id, worker_id, now))
            conn.commit()
            return cur.rowcount == 1
    def finish(self, task_id, worker_id, state, result):
        if state not in ("done", "failed"):
            raise ValueError("state must be done or failed")
        self._end(task_id, worker_id, state, result, None)
    release = lambda self, task_id, worker_id, not_before: self._end(task_id, worker_id, "pending", None, not_before)
    def _end(self, task_id, worker_id, state, result, not_before):
        with self.index.connect() as conn:
            cur = conn.execute(f"UPDATE tasks SET state={self.p}, result={self.p}, not_before={self.p}, lease_owner=NULL, lease_until=NULL WHERE task_id={self.p} AND state='leased' AND lease_owner={self.p} AND lease_until>{self.p}",
                               (state, encode("result", result), not_before or 0.0, task_id, worker_id, time.time()))
            if cur.rowcount != 1:
                raise ValueError("task lease is no longer held by worker")
            conn.commit()
    list = lambda self, run_id, kind=None, state=None: [Task(**r) for r in self.index.query("tasks", {"run_id": run_id, **({"kind": kind} if kind is not None else {}), **({"state": state} if state is not None else {})})]
    def inflight(self):
        with self.index.connect() as conn:
            rows = conn.execute(f"SELECT provider, kind, payload FROM tasks WHERE state='leased' AND lease_until>{self.p} AND kind IN ('episode', 'campaign') AND provider IS NOT NULL", (time.time(),)).fetchall()
            counts = {}
            for prov, kind, payload in rows:
                counts[prov] = counts.get(prov, 0) + (decode({"payload": payload})["payload"].get("leaves", 1) if kind == "campaign" else 1)
            return counts

class SqliteQueue(SqlQueue):
    def __init__(self, path):
        super().__init__(path if isinstance(path, SqliteIndex) else SqliteIndex(path))

class PostgresQueue(SqlQueue):
    def __init__(self, url, password_file=None):
        super().__init__(url if isinstance(url, PostgresIndex) else PostgresIndex(url, password_file))
