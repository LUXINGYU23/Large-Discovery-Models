"""Transactional task leasing for SQLite and PostgreSQL."""
import time
from dataclasses import asdict, dataclass
from typing import Protocol

from .database import PostgresIndex, SqliteIndex, decode, encode
from .schema import columns


@dataclass
class Task:
    task_id: str
    kind: str
    run_id: str
    provider: str | None
    payload: dict
    state: str = "pending"
    attempt: int = 0
    not_before: float = 0.0
    lease_owner: str | None = None
    lease_until: float | None = None
    result: dict | None = None


class TaskQueue(Protocol):
    def put(self, tasks: list[Task]) -> None: ...
    def lease(self, worker_id: str, free: dict[str, int], provider_free: dict[str, int],
              lease_sec: float) -> list[Task]: ...
    def heartbeat(self, task_id: str, worker_id: str, lease_sec: float) -> bool: ...
    def finish(self, task_id: str, worker_id: str, state: str, result: dict) -> None: ...
    def release(self, task_id: str, worker_id: str, not_before: float) -> None: ...
    def list(self, run_id: str, kind: str | None = None, state: str | None = None) -> list[Task]: ...
    def inflight(self) -> dict[str, int]: ...


class SqlQueue:
    def __init__(self, index):
        self.index = index
        self.p = index.placeholder

    def put(self, tasks):
        names = columns("tasks")
        with self.index.connect() as conn:
            if not self.index.postgres:
                conn.execute("BEGIN IMMEDIATE")
            for task in tasks:
                row = asdict(task)
                if not self.index.postgres:
                    row["queue_order"] = conn.execute("SELECT COALESCE(MAX(queue_order), 0) + 1 FROM tasks").fetchone()[0]
                cols = list(row)
                conn.execute(f'INSERT INTO tasks ({", ".join(cols)}) VALUES '
                             f'({", ".join([self.p] * len(cols))}) ON CONFLICT (task_id) DO NOTHING',
                             [encode(name, row[name]) for name in cols])
            conn.commit()

    def lease(self, worker_id, free, provider_free, lease_sec):
        now = time.time()
        free, provider_free = dict(free), dict(provider_free)
        names = columns("tasks")
        leased = []
        with self.index.connect() as conn:
            if not self.index.postgres:
                conn.execute("BEGIN IMMEDIATE")
            # Lock candidates in enqueue order. SKIP LOCKED permits other workers to make progress.
            lock = " FOR UPDATE SKIP LOCKED" if self.index.postgres else ""
            query = (f'SELECT {", ".join(names)} FROM tasks WHERE '
                     f'((state = \'pending\' AND not_before <= {self.p}) OR '
                     f'(state = \'leased\' AND lease_until <= {self.p})) ORDER BY queue_order{lock}')
            for raw in conn.execute(query, (now, now)).fetchall():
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
                conn.execute(f"UPDATE tasks SET state='leased', lease_owner={self.p}, lease_until={self.p} "
                             f"WHERE task_id={self.p}", (worker_id, now + lease_sec, row["task_id"]))
                row.update(state="leased", lease_owner=worker_id, lease_until=now + lease_sec)
                leased.append(Task(**row))
            conn.commit()
        return leased

    def heartbeat(self, task_id, worker_id, lease_sec):
        now = time.time()
        with self.index.connect() as conn:
            cur = conn.execute(f"UPDATE tasks SET lease_until={self.p} WHERE task_id={self.p} "
                               f"AND state='leased' AND lease_owner={self.p} AND lease_until>{self.p}",
                               (now + lease_sec, task_id, worker_id, now))
            conn.commit()
            return cur.rowcount == 1

    def finish(self, task_id, worker_id, state, result):
        if state not in ("done", "failed"):
            raise ValueError("state must be done or failed")
        self._end(task_id, worker_id, state, result, None)

    def release(self, task_id, worker_id, not_before):
        self._end(task_id, worker_id, "pending", None, not_before)

    def _end(self, task_id, worker_id, state, result, not_before):
        now = time.time()
        with self.index.connect() as conn:
            cur = conn.execute(f"UPDATE tasks SET state={self.p}, result={self.p}, not_before={self.p}, "
                               f"lease_owner=NULL, lease_until=NULL WHERE task_id={self.p} AND state='leased' "
                               f"AND lease_owner={self.p} AND lease_until>{self.p}",
                               (state, encode("result", result), not_before or 0.0, task_id, worker_id, now))
            if cur.rowcount != 1:
                raise ValueError("task lease is no longer held by worker")
            conn.commit()

    def list(self, run_id, kind=None, state=None):
        where = {"run_id": run_id}
        if kind is not None:
            where["kind"] = kind
        if state is not None:
            where["state"] = state
        return [Task(**row) for row in self.index.query("tasks", where)]

    def inflight(self):
        with self.index.connect() as conn:
            rows = conn.execute(f"SELECT provider, kind, payload FROM tasks WHERE state='leased' "
                                f"AND lease_until>{self.p} AND kind IN ('episode', 'campaign') "
                                "AND provider IS NOT NULL", (time.time(),)).fetchall()
            counts = {}
            for provider, kind, payload in rows:
                row = decode({"payload": payload})
                weight = row["payload"].get("leaves", 1) if kind == "campaign" else 1
                counts[provider] = counts.get(provider, 0) + weight
            return counts


class SqliteQueue(SqlQueue):
    def __init__(self, path):
        super().__init__(path if isinstance(path, SqliteIndex) else SqliteIndex(path))


class PostgresQueue(SqlQueue):
    def __init__(self, url, password_file=None):
        super().__init__(url if isinstance(url, PostgresIndex) else PostgresIndex(url, password_file))
