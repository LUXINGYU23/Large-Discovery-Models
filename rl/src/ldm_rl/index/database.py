import contextlib
import json
import sqlite3
from itertools import groupby
from pathlib import Path
from typing import Protocol

from .schema import INTEGER, JSON, TABLES, columns, create_schema


class Index(Protocol):
    def upsert(self, table: str, rows: list[dict]) -> None: ...
    def query(self, table: str, where: dict | None = None, order_by: str | None = None, limit: int | None = None) -> list[dict]: ...
    def delete(self, table: str, where: dict) -> int: ...

encode = lambda col, v: int(v) if col in INTEGER and isinstance(v, bool) else (json.dumps(v, ensure_ascii=False) if col in JSON and v is not None else v)
decode = lambda row: {k: json.loads(v) if k in JSON and v is not None else v for k, v in row.items()}

class SqlIndex:
    postgres, placeholder = False, "?"
    def __init__(self):
        with self.connect() as conn:
            create_schema(conn, self.postgres)
    def exec_many(self, conn, sql, batch):
        if len(batch) == 1:
            conn.execute(sql, batch[0])
        elif self.postgres:
            with conn.cursor() as cur:
                cur.executemany(sql, batch)
        else:
            conn.executemany(sql, batch)
    def _where(self, table, where):
        allowed, terms, vals = columns(table), [], []
        for k, v in (where or {}).items():
            if k not in allowed:
                raise ValueError(f"unknown column {k}")
            terms.append(f'"{k}" IS NULL' if v is None else f'"{k}" = {self.placeholder}')
            if v is not None:
                vals.append(encode(k, v))
        return (" WHERE " + " AND ".join(terms) if terms else ""), vals
    def upsert(self, table, rows):
        if not rows:
            return
        allowed, keys = set(columns(table)), TABLES[table][0].split()
        key_set, conflict = set(keys), ", ".join(f'"{k}"' for k in keys)
        for row in rows:
            names = tuple(row)
            if any(n not in allowed for n in names) or any(k not in row for k in keys):
                raise ValueError(f"invalid {table} row")
        with self.connect() as conn:
            for names, group in groupby(rows, key=lambda row: tuple(row)):
                batch = [[encode(n, row[n]) for n in names] for row in group]
                quoted, params = ", ".join(f'"{n}"' for n in names), ", ".join([self.placeholder] * len(names))
                updates = ", ".join(f'"{n}" = excluded."{n}"' for n in names if n not in key_set)
                self.exec_many(conn, f'INSERT INTO "{table}" ({quoted}) VALUES ({params}) ON CONFLICT ({conflict}) ' + (f"DO UPDATE SET {updates}" if updates else "DO NOTHING"), batch)
            conn.commit()
    def query(self, table, where=None, order_by=None, limit=None):
        names, (clause, vals) = columns(table), self._where(table, where)
        if order_by is not None:
            if order_by not in names:
                raise ValueError(f"unknown column {order_by}")
            clause += f' ORDER BY "{order_by}"'
        if limit is not None:
            if limit < 0:
                raise ValueError("limit must be nonnegative")
            clause += f" LIMIT {self.placeholder}"
            vals.append(limit)
        with self.connect() as conn:
            return [decode(dict(zip(names, r, strict=True))) for r in conn.execute(f'SELECT {", ".join(names)} FROM "{table}"{clause}', vals).fetchall()]
    def delete(self, table, where):
        if not where:
            raise ValueError("delete requires a filter")
        clause, vals = self._where(table, where)
        with self.connect() as conn:
            cur = conn.execute(f'DELETE FROM "{table}"{clause}', vals)
            conn.commit()
            return cur.rowcount

class SqliteIndex(SqlIndex):
    def __init__(self, path):
        s = "/" + str(path)[10:].lstrip("/") if str(path).startswith("sqlite:///") else str(path)
        self.path = Path(s)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        super().__init__()
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
    @contextlib.contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path, timeout=30)
        try:
            conn.execute("PRAGMA busy_timeout = 30000")
            conn.execute("PRAGMA synchronous = NORMAL")
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

class PostgresIndex(SqlIndex):
    postgres, placeholder = True, "%s"
    def __init__(self, url, password_file=None):
        self.url, self.password_file = url, password_file
        super().__init__()
    def connect(self):
        import psycopg
        return psycopg.connect(self.url, **({"password": Path(self.password_file).read_text().strip()} if self.password_file else {}))
