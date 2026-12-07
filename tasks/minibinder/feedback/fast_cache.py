"""Standalone fast-compute cache, accounting, crash recovery, and round snapshots."""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path
from threading import Lock

from .contracts import FastResult, FileLock, canonical_sequence, finite_value, nonblank

LOG = logging.getLogger(__name__)
PUBLIC_ERROR_CODE = "simulation_failed"


class SimulationTools:
    def __init__(self, path, *, target, schedule, config_id, evaluate, allow_shortlist=False, max_workers=2):
        self.path = Path(path).resolve()
        self.target, self.schedule = target, schedule
        self.config_id, self.evaluate = config_id, evaluate
        self.allow_shortlist = allow_shortlist
        self.request_lock = Lock()
        self.writer_lock = FileLock(self.path.with_suffix(self.path.suffix + ".lock"))
        self.writer_lock.__enter__()
        self.executor = None
        self.running = {}
        try:
            with self.database() as db:
                db.execute("PRAGMA journal_mode=WAL")
                tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if "jobs" in tables and "recorded_executions" not in tables:
                    raise ValueError("incompatible legacy simulation.sqlite3 schema; start a fresh run directory")
                if "metrics" in tables:
                    cols = {row[1] for row in db.execute("PRAGMA table_info(metrics)")}
                    if "actual_executions" in cols:
                        raise ValueError("incompatible legacy simulation.sqlite3 schema; start a fresh run directory")
                db.executescript("""
                    CREATE TABLE IF NOT EXISTS candidates (id TEXT PRIMARY KEY, sequence TEXT UNIQUE, round INTEGER);
                    CREATE TABLE IF NOT EXISTS jobs (
                        id TEXT PRIMARY KEY, candidate_id TEXT NOT NULL, state TEXT NOT NULL,
                        value REAL, artifact_ref TEXT, error_code TEXT, elapsed REAL,
                        dispatched_count INTEGER NOT NULL DEFAULT 0
                    );
                    CREATE TABLE IF NOT EXISTS metrics (
                        singleton INTEGER PRIMARY KEY CHECK (singleton=1),
                        dispatches INTEGER NOT NULL DEFAULT 0,
                        cache_hits INTEGER NOT NULL DEFAULT 0,
                        inflight_reuses INTEGER NOT NULL DEFAULT 0
                    );
                    CREATE TABLE IF NOT EXISTS recorded_executions (
                        execution_id TEXT PRIMARY KEY
                    );
                    CREATE TABLE IF NOT EXISTS snapshots (round INTEGER PRIMARY KEY, snapshot TEXT);
                    CREATE TABLE IF NOT EXISTS settings (singleton INTEGER PRIMARY KEY, identity TEXT);
                """)
                db.execute("INSERT OR IGNORE INTO metrics "
                           "(singleton, dispatches, cache_hits, inflight_reuses) "
                           "VALUES (1, 0, 0, 0)")
                identity = json.dumps([target, config_id, schedule.to_json(), allow_shortlist], sort_keys=True)
                db.execute("INSERT OR IGNORE INTO settings VALUES (1, ?)", (identity,))
                if db.execute("SELECT identity FROM settings WHERE singleton=1").fetchone()[0] != identity:
                    raise ValueError("simulation configuration differs from the existing campaign")
                pending = [dict(row) for row in db.execute(
                    "SELECT jobs.id, jobs.candidate_id, candidates.sequence FROM jobs "
                    "JOIN candidates ON candidates.id=jobs.candidate_id WHERE jobs.state='pending' ORDER BY jobs.rowid",
                )]
            self.executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="minibinder-sim")
            with self.request_lock:
                for row in pending:
                    self._launch_locked(row["id"], row["candidate_id"], row["sequence"])
        except Exception:
            self.close()
            raise

    def close(self):
        if self.executor is not None:
            self.executor.shutdown(wait=True)
            self.executor = None
        if self.writer_lock is not None:
            self.writer_lock.__exit__(None, None, None)
            self.writer_lock = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @contextmanager
    def database(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.row_factory = sqlite3.Row
            yield db

    def register(self, candidates):
        if not isinstance(candidates, list) or not candidates:
            raise ValueError("candidates must be a nonempty array")
        accepted = []
        with self.database() as db:
            db.execute("BEGIN IMMEDIATE")
            for row in candidates:
                if not isinstance(row, dict) or set(row) != {"candidate_id", "sequence", "round"}:
                    raise ValueError("candidate needs candidate_id, sequence and round")
                candidate_id = nonblank(row["candidate_id"], "candidate_id")
                sequence, number = canonical_sequence(row["sequence"]), row["round"]
                self.schedule.assay(number)
                existing = db.execute("SELECT id, sequence, round FROM candidates WHERE id=? OR sequence=?",
                                      (candidate_id, sequence)).fetchall()
                if existing:
                    if len(existing) != 1 or tuple(existing[0]) != (candidate_id, sequence, number):
                        raise ValueError("candidate ID or sequence conflicts with a prior round or candidate")
                else:
                    if db.execute("SELECT 1 FROM snapshots WHERE round=?", (number,)).fetchone():
                        raise ValueError("candidate round is already frozen")
                    db.execute("INSERT INTO candidates VALUES (?, ?, ?)", (candidate_id, sequence, number))
                accepted.append(candidate_id)
        return {"candidate_ids": accepted}

    def catalog(self, number):
        with self.database() as db:
            return [dict(row) for row in db.execute(
                "SELECT id AS candidate_id, sequence, round FROM candidates WHERE round=? ORDER BY rowid", (number,),
            )]

    @staticmethod
    def validate_ids(ids):
        if not isinstance(ids, list) or not ids or any(not isinstance(v, str) or not v for v in ids):
            raise ValueError("expected a nonempty array of IDs")
        return list(dict.fromkeys(ids))

    def _job_id(self, sequence):
        key = json.dumps([self.target, sequence, self.config_id], separators=(",", ":"))
        return sha256(key.encode()).hexdigest()

    def _launch_locked(self, job, candidate_id, sequence):
        if job in self.running:
            return
        with self.database() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT state FROM jobs WHERE id=?", (job,)).fetchone()
            if row is None or row["state"] != "pending":
                return
            db.execute("UPDATE jobs SET dispatched_count = dispatched_count + 1 WHERE id=?", (job,))
            db.execute("UPDATE metrics SET dispatches = dispatches + 1 WHERE singleton=1")
        spec = {"candidate_id": candidate_id, "target_construct_id": self.target, "sequence": sequence}
        self.running[job] = self.executor.submit(self.complete, job, spec)

    def submit(self, candidate_ids):
        jobs = []
        with self.request_lock:
            to_launch = []
            with self.database() as db:
                db.execute("BEGIN IMMEDIATE")
                for candidate_id in self.validate_ids(candidate_ids):
                    row = db.execute("SELECT sequence FROM candidates WHERE id=?", (candidate_id,)).fetchone()
                    if row is None:
                        raise ValueError(f"unknown candidate ID: {candidate_id}")
                    sequence = row["sequence"]
                    job = self._job_id(sequence)
                    existing = db.execute("SELECT state FROM jobs WHERE id=?", (job,)).fetchone()
                    if existing is None:
                        db.execute("INSERT INTO jobs (id, candidate_id, state) VALUES (?, ?, 'pending')",
                                   (job, candidate_id))
                        to_launch.append((job, candidate_id, sequence))
                    elif existing["state"] == "pending":
                        db.execute("UPDATE metrics SET inflight_reuses = inflight_reuses + 1 WHERE singleton=1")
                        if job not in self.running:
                            to_launch.append((job, candidate_id, sequence))
                    else:
                        db.execute("UPDATE metrics SET cache_hits = cache_hits + 1 WHERE singleton=1")
                    jobs.append(job)
            for job, candidate_id, sequence in to_launch:
                self._launch_locked(job, candidate_id, sequence)
        return self.status(jobs)

    def _public_record(self, row):
        record = {
            "job_id": row["id"], "candidate_id": row["candidate_id"], "status": row["state"],
            "simulation_config": self.config_id, "result_ref": f"simulation.sqlite3#job={row['id']}",
        }
        if row["state"] == "completed":
            record["compute_score"] = row["value"]
            if row["artifact_ref"] is not None:
                record["artifact_ref"] = row["artifact_ref"]
        elif row["state"] == "failed":
            record["error"] = row["error_code"] or PUBLIC_ERROR_CODE
        return record

    def status(self, job_ids):
        """Read-only status query; never dispatches work or mutates accounting counters."""
        result = []
        with self.database() as db:
            for job in self.validate_ids(job_ids):
                row = db.execute("SELECT * FROM jobs WHERE id=?", (job,)).fetchone()
                if row is None:
                    raise ValueError(f"unknown simulation job ID: {job}")
                result.append(self._public_record(row))
        return {"jobs": result}

    def accounting(self):
        with self.database() as db:
            metrics = dict(db.execute(
                "SELECT dispatches, cache_hits, inflight_reuses FROM metrics WHERE singleton=1"
            ).fetchone())
            actual_executions, = db.execute("SELECT COUNT(*) FROM recorded_executions").fetchone()
            states = {row["state"]: row["count"] for row in db.execute(
                "SELECT state, COUNT(*) AS count FROM jobs GROUP BY state"
            )}
            total_elapsed, unique_jobs = db.execute(
                "SELECT COALESCE(SUM(elapsed), 0.0), COUNT(*) FROM jobs"
            ).fetchone()
        return {
            **metrics,
            "actual_executions": int(actual_executions),
            "unique_jobs": int(unique_jobs),
            "jobs_by_state": states,
            "total_elapsed_s": float(total_elapsed),
        }

    def complete(self, job, spec):
        started = time.monotonic()
        artifact_ref = None
        elapsed = None
        execution_id = None
        try:
            raw = self.evaluate(spec, job_id=job)
            if raw is None:
                state, value, error_code = "unavailable", None, None
            elif isinstance(raw, FastResult):
                value = finite_value(raw.compute_score, "compute_score")
                artifact_ref = nonblank(raw.artifact_ref, "artifact_ref") if raw.artifact_ref is not None else None
                elapsed = finite_value(raw.elapsed_s, "elapsed_s") if raw.elapsed_s is not None else None
                execution_id = nonblank(raw.execution_id, "execution_id") if raw.execution_id is not None else None
                state, error_code = "completed", None
            else:
                raise TypeError("fast provider must return FastResult or None")
        except Exception as exc:
            exc_exec = getattr(exc, "execution_id", None)
            if isinstance(exc_exec, str) and exc_exec.strip():
                execution_id = exc_exec.strip()
            LOG.warning("fast provider failed for job=%s candidate=%s (%s)",
                        job, spec["candidate_id"], type(exc).__name__)
            state, value, artifact_ref, error_code = "failed", None, None, PUBLIC_ERROR_CODE
        elapsed = time.monotonic() - started if elapsed is None else elapsed
        try:
            with self.database() as db:
                db.execute("BEGIN IMMEDIATE")
                cursor = db.execute(
                    "UPDATE jobs SET state=?, value=?, artifact_ref=?, error_code=?, elapsed=? "
                    "WHERE id=? AND state='pending'",
                    (state, value, artifact_ref, error_code, elapsed, job),
                )
                if cursor.rowcount and execution_id is not None:
                    db.execute("INSERT OR IGNORE INTO recorded_executions (execution_id) VALUES (?)", (execution_id,))
        finally:
            with self.request_lock:
                self.running.pop(job, None)

    def dispatch(self, name, arguments):
        if name == "register_candidates":
            return self.register(arguments["candidates"])
        if name == "simulate_binding":
            return self.submit(arguments["candidate_ids"])
        if name == "simulation_status":
            return self.status(arguments["job_ids"])
        if name == "submit_designs" and self.allow_shortlist:
            number, ids = arguments["round"], arguments["candidate_ids"]
            self.schedule.assay(number)
            self.validate_ids(ids)
            snapshot = self.freeze(number, selected_ids=ids)
            if [row["candidate_id"] for row in snapshot["candidates"]] != ids:
                raise ValueError("agent already submitted a different shortlist for this round")
            return {"status": "accepted", "candidate_ids": ids}
        raise ValueError(f"unknown simulation tool: {name}")

    def frozen(self, number):
        with self.database() as db:
            row = db.execute("SELECT snapshot FROM snapshots WHERE round=?", (number,)).fetchone()
            return json.loads(row["snapshot"]) if row else None

    def freeze(self, number, *, selected_ids=None):
        with self.database() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT snapshot FROM snapshots WHERE round=?", (number,)).fetchone()
            if row:
                return json.loads(row["snapshot"])
            candidates = [dict(c) for c in db.execute(
                "SELECT id AS candidate_id, sequence, round FROM candidates WHERE round=? ORDER BY rowid", (number,),
            )]
            if selected_ids is not None:
                index = {c["candidate_id"]: c for c in candidates}
                if len(selected_ids) != self.schedule.rounds[number - 1][1] or len(set(selected_ids)) != len(selected_ids):
                    raise ValueError("agent submission must fill the round quota with distinct IDs")
                if not set(selected_ids) <= index.keys():
                    raise ValueError("agent submitted an ID outside this round")
                candidates = [index[key] for key in selected_ids]
            scores = {r["sequence"]: r["value"] for r in db.execute(
                "SELECT sequence, value FROM candidates JOIN jobs ON candidates.id=candidate_id WHERE state='completed'",
            )}
            snapshot = {"candidates": candidates, "scores": scores}
            db.execute("INSERT INTO snapshots VALUES (?, ?)", (number, json.dumps(snapshot, sort_keys=True)))
            return snapshot
