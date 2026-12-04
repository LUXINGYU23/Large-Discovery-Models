"""Durable handoff between an Experiment Service executor and external lab receipts."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

from experiment_service import AttemptStatus, ExecutorCapabilities
from ldm_tts.async_runtime.wire import canonical, digest

from .protocol import BACKENDS, KIND, VERSION, validate_receipt, validate_spec


class ReceiptConflict(ValueError):
    """An existing request or terminal receipt disagrees with a replay."""


class ReceiptStore:
    def __init__(self, path, backend, *, read_only=False):
        if backend not in BACKENDS:
            raise ValueError("unknown minibinder backend")
        self.path = Path(path).resolve()
        self.backend = backend
        self.read_only = read_only
        with self.connect() as db:
            if not read_only:
                db.execute("PRAGMA journal_mode=WAL")
                db.executescript("""
                    CREATE TABLE IF NOT EXISTS setup (id INTEGER PRIMARY KEY CHECK (id=1), backend TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS requests (
                        experiment_id TEXT PRIMARY KEY, campaign_id TEXT NOT NULL, round INTEGER NOT NULL,
                        sample_id TEXT NOT NULL UNIQUE, spec TEXT NOT NULL, requested_at TEXT NOT NULL,
                        receipt TEXT, received_at TEXT
                    );
                """)
                db.execute("INSERT OR IGNORE INTO setup VALUES (1, ?)", (backend,))
            if db.execute("SELECT backend FROM setup").fetchone()[0] != backend:
                raise ValueError("the receipt database belongs to a different backend")

    @contextmanager
    def connect(self):
        address = self.path.as_uri() + "?mode=ro" if self.read_only else self.path
        with closing(sqlite3.connect(address, timeout=10, uri=self.read_only)) as db, db:
            db.row_factory = sqlite3.Row
            yield db

    def register(self, attempt):
        sample_id = attempt.experiment_id
        spec = canonical(dict(attempt.spec))
        with self.connect() as db:
            db.execute("""INSERT OR IGNORE INTO requests
                          (experiment_id, campaign_id, round, sample_id, spec, requested_at)
                          VALUES (?, ?, ?, ?, ?, ?)""", (
                attempt.experiment_id, attempt.campaign_id, attempt.spec["round"], sample_id, spec, utc_now(),
            ))
            row = db.execute("SELECT campaign_id, spec FROM requests WHERE experiment_id=?",
                             (attempt.experiment_id,)).fetchone()
            if tuple(row) != (attempt.campaign_id, spec):
                raise ReceiptConflict("existing handoff differs from the request")
        return sample_id

    def get(self, experiment_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM requests WHERE experiment_id=?", (experiment_id,)).fetchone()
        return self.record(row) if row is not None else None

    def for_sample(self, campaign_id, sample_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM requests WHERE campaign_id=? AND sample_id=?",
                             (campaign_id, sample_id)).fetchone()
        return self.record(row) if row is not None else None

    def list(self, campaign_id, *, round_number=None, pending_only=False):
        with self.connect() as db:
            rows = db.execute("""SELECT * FROM requests WHERE campaign_id=?
                              AND (? IS NULL OR round=?) AND (?=0 OR receipt IS NULL)
                              ORDER BY round, experiment_id""",
                              (campaign_id, round_number, round_number, pending_only)).fetchall()
        return [self.record(row) for row in rows]

    def save(self, experiment_id, body, *, check_only=False):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM requests WHERE experiment_id=?", (experiment_id,)).fetchone()
            if row is None:
                raise KeyError(experiment_id)
            receipt = canonical(validate_receipt(body, self.record(row)))
            if row["receipt"] is not None:
                if receipt != row["receipt"]:
                    raise ReceiptConflict("a different terminal receipt was already saved")
                return "duplicate", row["received_at"]
            if check_only:
                return "validated", None
            received_at = utc_now()
            db.execute("UPDATE requests SET receipt=?, received_at=? WHERE experiment_id=?",
                       (receipt, received_at, experiment_id))
            return "accepted", received_at

    def record(self, row):
        return {
            **json.loads(row["spec"]),
            "experiment_id": row["experiment_id"], "campaign_id": row["campaign_id"],
            "sample_id": row["sample_id"], "source": self.backend, "requested_at": row["requested_at"],
            "receipt": json.loads(row["receipt"]) if row["receipt"] is not None else None,
            "received_at": row["received_at"],
        }


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def mock_receipt(request):
    """Generate fixture labels only, from a stable hash rather than a scientific model."""
    number = int(digest([request["target_construct_id"], request["sequence"]])[7:15], 16)
    measurement = ({"binding_detected": bool(number % 2)} if request["assay"] == "supernatant_binding"
                   else {"kd": {"value": 1 + number % 100, "unit": "nM", "relation": "eq"}})
    return {**{key: request[key] for key in ("experiment_id", "sample_id", "assay")},
            "outcome": "valid", "measurement": measurement, "details": {"oracle": "mock_oracle_v1"}}


class AssayExecutor:
    kind = KIND
    kind_version = VERSION
    capabilities = ExecutorCapabilities(dispatch="idempotent", cancel_running="none")

    def __init__(self, store):
        self.store = store

    def validate(self, spec):
        try:
            validate_spec(spec)
        except ValueError as exc:
            return [str(exc)]
        return []

    def start(self, attempt):
        self.store.register(attempt)
        return attempt.experiment_id

    def poll(self, executor_ref):
        request = self.store.get(executor_ref)
        if request is None:
            return AttemptStatus.unreachable("assay handoff is missing")
        if request["receipt"] is None and self.store.backend == "dry":
            self.store.save(executor_ref, mock_receipt(request))
            request = self.store.get(executor_ref)
        if request["receipt"] is None:
            return AttemptStatus.active("awaiting_lab_receipt")
        return AttemptStatus.succeeded({key: request[key] for key in (
            "sample_id", "source", "receipt", "received_at",
        )})

    def cancel(self, executor_ref):
        # The service declares that it cannot cancel an issued external request.
        return None


def make_executor(context):
    return AssayExecutor(ReceiptStore(context.options["receipt_db"], context.options["backend"]))
