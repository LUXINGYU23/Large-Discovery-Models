import json
import sqlite3
from pathlib import Path
from typing import Protocol

from .schema import INTEGER, JSON, TABLES, columns, create_schema


class Index(Protocol):
    def upsert(self, table: str, rows: list[dict]) -> None: ...
    def query(self, table: str, where: dict | None = None, order_by: str | None = None,
              limit: int | None = None) -> list[dict]: ...
    def delete(self, table: str, where: dict) -> int: ...


def encode(col, value):
    if col in INTEGER and isinstance(value, bool):
        return int(value)
    return json.dumps(value, ensure_ascii=False) if col in JSON and value is not None else value


def decode(row):
    return {key: json.loads(value) if key in JSON and value is not None else value for key, value in row.items()}


class SqlIndex:
    postgres = False
    placeholder = "?"

    def __init__(self):
        with self.connect() as conn:
            create_schema(conn, self.postgres)

    def _where(self, table, where):
        allowed = columns(table)
        terms, values = [], []
        for key, value in (where or {}).items():
            if key not in allowed:
                raise ValueError(f"unknown column {key}")
            if value is None:
                terms.append(f'"{key}" IS NULL')
            else:
                terms.append(f'"{key}" = {self.placeholder}')
                values.append(encode(key, value))
        return (" WHERE " + " AND ".join(terms) if terms else ""), values

    def upsert(self, table, rows):
        allowed = columns(table)
        keys = TABLES[table][0].split()
        with self.connect() as conn:
            for row in rows:
                names = list(row)
                if any(name not in allowed for name in names) or any(key not in row for key in keys):
                    raise ValueError(f"invalid {table} row")
                quoted = ", ".join(f'"{name}"' for name in names)
                params = ", ".join([self.placeholder] * len(names))
                conflict = ", ".join(f'"{key}"' for key in keys)
                updates = ", ".join(f'"{name}" = excluded."{name}"' for name in names if name not in keys)
                action = f"DO UPDATE SET {updates}" if updates else "DO NOTHING"
                conn.execute(f'INSERT INTO "{table}" ({quoted}) VALUES ({params}) '
                             f'ON CONFLICT ({conflict}) {action}', [encode(n, row[n]) for n in names])
            conn.commit()

    def query(self, table, where=None, order_by=None, limit=None):
        names = columns(table)
        clause, values = self._where(table, where)
        if order_by is not None:
            if order_by not in names:
                raise ValueError(f"unknown column {order_by}")
            clause += f' ORDER BY "{order_by}"'
        if limit is not None:
            if limit < 0:
                raise ValueError("limit must be nonnegative")
            clause += f" LIMIT {self.placeholder}"
            values.append(limit)
        with self.connect() as conn:
            result = conn.execute(f'SELECT {", ".join(names)} FROM "{table}"{clause}', values)
            return [decode(dict(zip(names, row, strict=True))) for row in result.fetchall()]

    def delete(self, table, where):
        if not where:
            raise ValueError("delete requires a filter")
        clause, values = self._where(table, where)
        with self.connect() as conn:
            cursor = conn.execute(f'DELETE FROM "{table}"{clause}', values)
            conn.commit()
            return cursor.rowcount


class SqliteIndex(SqlIndex):
    def __init__(self, path):
        path = str(path)
        if path.startswith("sqlite:///"):
            path = path[len("sqlite:///"):]
            if not path.startswith("/"):
                path = "/" + path
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        super().__init__()

    def connect(self):
        conn = sqlite3.connect(self.path, timeout=30)
        conn.execute("PRAGMA busy_timeout = 30000")
        return conn


class PostgresIndex(SqlIndex):
    postgres = True
    placeholder = "%s"

    def __init__(self, url, password_file=None):
        self.url, self.password_file = url, password_file
        super().__init__()

    def connect(self):
        import psycopg

        kwargs = {"password": Path(self.password_file).read_text().strip()} if self.password_file else {}
        return psycopg.connect(self.url, **kwargs)
