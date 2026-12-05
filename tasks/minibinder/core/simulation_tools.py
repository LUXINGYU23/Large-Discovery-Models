"""Candidate registration, cached dry evaluations and immutable round snapshots."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from hashlib import sha256
from threading import Lock

from .features import finite_value
from .protocol import canonical_sequence, nonblank


class SimulationTools:
    def __init__(self, path, *, target, schedule, config_id, evaluate, allow_shortlist=False):
        self.path, self.target, self.schedule = path, target, schedule
        self.config_id, self.evaluate = config_id, evaluate
        self.allow_shortlist = allow_shortlist
        self.request_lock = Lock()
        with self.database() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS candidates (id TEXT PRIMARY KEY, sequence TEXT UNIQUE, round INTEGER);
                CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, candidate_id TEXT, state TEXT,
                    value REAL, error TEXT, elapsed REAL);
                CREATE TABLE IF NOT EXISTS snapshots (round INTEGER PRIMARY KEY, snapshot TEXT);
                CREATE TABLE IF NOT EXISTS settings (singleton INTEGER PRIMARY KEY, identity TEXT);
            """)
            identity = json.dumps([target, config_id, schedule.to_json(), allow_shortlist], sort_keys=True)
            db.execute("INSERT OR IGNORE INTO settings VALUES (1, ?)", (identity,))
            if db.execute("SELECT identity FROM settings WHERE singleton=1").fetchone()[0] != identity:
                raise ValueError("simulation configuration differs from the existing campaign")
        self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="minibinder-sim")
        self.running = {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.executor.shutdown(wait=True)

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

    def submit(self, candidate_ids):
        with self.database() as db:
            db.execute("BEGIN IMMEDIATE")
            jobs = []
            for candidate_id in self.validate_ids(candidate_ids):
                row = db.execute("SELECT sequence FROM candidates WHERE id=?", (candidate_id,)).fetchone()
                if row is None:
                    raise ValueError(f"unknown candidate ID: {candidate_id}")
                key = json.dumps([self.target, row["sequence"], self.config_id], separators=(",", ":"))
                job = sha256(key.encode()).hexdigest()
                db.execute("INSERT OR IGNORE INTO jobs (id, candidate_id, state) VALUES (?, ?, 'pending')",
                           (job, candidate_id))
                jobs.append(job)
        return self.status(jobs)

    def status(self, job_ids):
        result = []
        with self.request_lock, self.database() as db:
            for job in self.validate_ids(job_ids):
                row = db.execute("SELECT jobs.*, candidates.sequence FROM jobs JOIN candidates ON candidates.id=candidate_id "
                                 "WHERE jobs.id=?", (job,)).fetchone()
                if row is None:
                    raise ValueError(f"unknown simulation job ID: {job}")
                if row["state"] == "pending" and job not in self.running:
                    self.running[job] = self.executor.submit(self.complete, job, row["sequence"])
                elif row["state"] != "pending":
                    self.running.pop(job, None)
                record = {"job_id": job, "candidate_id": row["candidate_id"], "status": row["state"],
                          "simulation_config": self.config_id, "result_ref": f"simulation.sqlite3#job={job}"}
                if row["state"] == "completed":
                    record["compute_score"] = row["value"]
                if row["state"] == "failed":
                    record["error"] = row["error"]
                result.append(record)
        return {"jobs": result}

    def complete(self, job, sequence):
        import time

        started = time.monotonic()
        try:
            value = self.evaluate(sequence)
            state, error = ("completed", None) if value is not None else ("unavailable", None)
            if value is not None:
                value = finite_value(value, "compute_score")
        except Exception as exc:
            state, value, error = "failed", None, f"{type(exc).__name__}: {exc}"
        with self.database() as db:
            db.execute("UPDATE jobs SET state=?, value=?, error=?, elapsed=? WHERE id=?",
                       (state, value, error, time.monotonic() - started, job))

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
