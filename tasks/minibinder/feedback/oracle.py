"""Private hidden-oracle worker communicating strictly over WP01 HTTP."""

from __future__ import annotations

import logging
import math
import os
import random
import sqlite3
import time
from contextlib import closing
from datetime import datetime
from hashlib import sha256
from pathlib import Path

from .client import LabClient, LabClientError
from .contracts import AFFINITY, FAST, FileLock, OracleConfig, canonical_json, finite_value

LOG = logging.getLogger(__name__)


class OraclePermanentError(RuntimeError):
    """Raised when an experiment cannot be settled due to exhausted retries or permanent HTTP rejection."""

    def __init__(self, message: str, *, experiment_id: str | None = None):
        super().__init__(message)
        self.experiment_id = experiment_id


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def _seeded_rng(seed: int, target_construct_id: str, sequence: str, channel: str) -> random.Random:
    key = f"{seed}:{channel}:{target_construct_id}:{sequence}".encode("utf-8")
    return random.Random(int.from_bytes(sha256(key).digest()[:8], "big"))


def _parse_iso_timestamp(value: str) -> float:
    return datetime.fromisoformat(value).timestamp()


def _ensure_private_dir(path: Path) -> Path:
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path, 0o700)
    return path


class _ReferenceCache:
    """Private 0600 SQLite cache bound to provider identity and private config digest."""

    def __init__(self, path: Path, identity: str):
        self.path = Path(path).resolve()
        _ensure_private_dir(self.path.parent)
        fd = os.open(str(self.path), os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        os.chmod(self.path, 0o600)
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS meta (
                    singleton INTEGER PRIMARY KEY CHECK (singleton=1),
                    identity TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS reference_scores (
                    cache_key TEXT PRIMARY KEY,
                    value REAL NOT NULL
                );
            """)
            db.execute("INSERT OR IGNORE INTO meta (singleton, identity) VALUES (1, ?)", (identity,))
            stored = db.execute("SELECT identity FROM meta WHERE singleton=1").fetchone()[0]
            if stored != identity:
                raise ValueError("private oracle cache belongs to a different provider or provider_config")

    def get(self, key: str) -> float | None:
        with closing(sqlite3.connect(self.path, timeout=10)) as db:
            row = db.execute("SELECT value FROM reference_scores WHERE cache_key=?", (key,)).fetchone()
            return float(row[0]) if row is not None else None

    def put(self, key: str, value: float) -> None:
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.execute("INSERT OR REPLACE INTO reference_scores (cache_key, value) VALUES (?, ?)", (key, value))


class OracleWorker:
    """Polls WP01 pending requests and posts noisy receipts derived from a private hidden oracle."""

    def __init__(
        self, lab_url: str, campaign_id: str, *, reference_score, config: OracleConfig,
        token: str | None = None, poll_interval: float = 0.1, clock=time.time,
        state_dir: Path | None = None, provider_id: str | None = None,
    ):
        self.client = LabClient(lab_url, token=token, expected_backend="mock")
        self.campaign_id = campaign_id
        self.reference_score = reference_score
        self.config = config
        self.poll_interval = poll_interval
        self.clock = clock
        self.provider_id = provider_id or getattr(reference_score, "__qualname__", "callable")
        self._cache_identity = sha256(
            canonical_json([self.provider_id, config.public_version, config.provider_config]).encode("utf-8")
        ).hexdigest()
        self.state_dir = _ensure_private_dir(state_dir) if state_dir is not None else None
        self._cache = (
            _ReferenceCache(self.state_dir / "oracle-cache.sqlite3", self._cache_identity)
            if self.state_dir is not None else None
        )
        self._lock = FileLock(self.state_dir / f"oracle-{campaign_id}.lock") if self.state_dir is not None else None
        self.stats = {
            "accepted": 0, "duplicate": 0, "conflict": 0,
            "transient_errors": 0, "oracle_errors": 0, "cache_hits": 0, "oracle_evals": 0,
        }
        self._conflicts: set[str] = set()
        self._failures: dict[str, tuple[int, float]] = {}

    def verify_mock_backend(self) -> None:
        info = self.client.info()
        if info.get("backend") != "mock":
            raise ValueError(
                f"run-oracle requires a mock backend; refusing to write simulated receipts to {info.get('backend')!r}"
            )

    def delay_seconds(self, request: dict) -> float:
        if self.config.delay_max_s <= 0:
            return 0.0
        rng = _seeded_rng(self.config.oracle_seed, request["target_construct_id"], request["sequence"],
                          f"delay:{request['assay']}")
        if self.config.delay_min_s == self.config.delay_max_s:
            return float(self.config.delay_min_s)
        return float(rng.uniform(self.config.delay_min_s, self.config.delay_max_s))

    def due_at(self, request: dict) -> float:
        return _parse_iso_timestamp(request["requested_at"]) + self.delay_seconds(request)

    def _eval_reference(self, spec: dict) -> float:
        cache_key = sha256(
            f"{self._cache_identity}:{spec['target_construct_id']}:{spec['sequence']}".encode("utf-8")
        ).hexdigest()
        if self._cache is not None:
            cached = self._cache.get(cache_key)
            if cached is not None:
                self.stats["cache_hits"] += 1
                return cached
        val = finite_value(self.reference_score(spec), "reference_score")
        self.stats["oracle_evals"] += 1
        if self._cache is not None:
            self._cache.put(cache_key, val)
        return val

    def build_receipt(self, request: dict) -> dict:
        target = request["target_construct_id"]
        sequence = request["sequence"]
        assay = request["assay"]
        base = {
            "experiment_id": request["experiment_id"],
            "sample_id": request["sample_id"],
            "assay": assay,
            "details": {"oracle_version": self.config.public_version},
        }
        fail_draw = _seeded_rng(self.config.oracle_seed, target, sequence, f"outcome:{assay}").random()
        if fail_draw < self.config.expression_fail_rate:
            return {**base, "outcome": "expression_failed", "reason": "simulated expression failure"}
        if fail_draw < self.config.expression_fail_rate + self.config.qc_fail_rate:
            return {**base, "outcome": "qc_failed", "reason": "simulated qc failure"}
        if assay == AFFINITY and fail_draw < (
            self.config.expression_fail_rate + self.config.qc_fail_rate + self.config.not_quantifiable_rate
        ):
            return {**base, "outcome": "not_quantifiable", "reason": "simulated non-quantifiable sensorgram"}

        spec = {"candidate_id": request["candidate_id"], "target_construct_id": target, "sequence": sequence}
        ref = self._eval_reference(spec)
        standardized = (ref - self.config.reference_center) / self.config.reference_scale
        directed = standardized if self.config.pkd_scale > 0 else -standardized
        pkd_mean = self.config.pkd_center + self.config.pkd_scale * standardized

        if assay == FAST:
            rng = _seeded_rng(self.config.oracle_seed, target, sequence, FAST)
            bias = rng.gauss(0.0, 1.0)
            rho = self.config.supernatant_correlation
            latent = rho * directed + math.sqrt(max(0.0, 1.0 - rho * rho)) * bias
            if self.config.supernatant_noise > 0:
                latent += rng.gauss(0.0, self.config.supernatant_noise)
            prob = _sigmoid(self.config.supernatant_intercept + self.config.supernatant_slope * latent)
            return {**base, "outcome": "valid", "measurement": {"binding_detected": rng.random() < prob}}

        if assay == AFFINITY:
            rng = _seeded_rng(self.config.oracle_seed, target, sequence, AFFINITY)
            noisy_pkd = pkd_mean + rng.gauss(0.0, self.config.affinity_noise)
            kd_nm = 10.0 ** (9.0 - noisy_pkd)
            if kd_nm < self.config.kd_min_nm:
                kd = {"value": self.config.kd_min_nm, "unit": "nM", "relation": "lt"}
            elif kd_nm > self.config.kd_max_nm:
                kd = {"value": self.config.kd_max_nm, "unit": "nM", "relation": "gt"}
            elif self.config.interval_rate > 0 and rng.random() < self.config.interval_rate:
                lower = max(self.config.kd_min_nm, round(kd_nm * 0.75, 4))
                upper = min(self.config.kd_max_nm, round(kd_nm * 1.25, 4))
                if lower < upper:
                    kd = {"lower": lower, "upper": upper, "unit": "nM", "relation": "interval"}
                else:
                    kd = {"value": round(kd_nm, 4), "unit": "nM", "relation": "eq"}
            else:
                kd = {"value": round(kd_nm, 4), "unit": "nM", "relation": "eq"}
            return {**base, "outcome": "valid", "measurement": {"kd": kd}}

        raise ValueError(f"unsupported assay: {assay}")

    def step(self, *, fail_fast: bool = False) -> int:
        try:
            pending = self.client.list_requests(self.campaign_id, pending_only=True)
        except LabClientError as exc:
            if not exc.transient or fail_fast:
                raise
            self.stats["transient_errors"] += 1
            return 0

        now = self.clock()
        due = []
        for request in pending:
            exp_id = request["experiment_id"]
            if exp_id in self._conflicts:
                continue
            if exp_id in self._failures:
                _, next_retry = self._failures[exp_id]
                if now < next_retry:
                    continue
            due_ts = self.due_at(request)
            if due_ts <= now:
                due.append((due_ts, exp_id, request))
        due.sort(key=lambda item: (item[0], item[1]))

        submitted = 0
        for _, experiment_id, request in due:
            try:
                receipt = self.build_receipt(request)
            except Exception as exc:
                self.stats["oracle_errors"] += 1
                attempts = self._failures.get(experiment_id, (0, 0.0))[0] + 1
                LOG.warning("oracle evaluation failed for experiment_id=%s attempt=%d/%d (%s)",
                            experiment_id, attempts, self.config.max_provider_retries, type(exc).__name__)
                if fail_fast or attempts >= self.config.max_provider_retries:
                    raise OraclePermanentError(
                        f"oracle provider failed {attempts} times for {experiment_id}; fix provider and restart worker",
                        experiment_id=experiment_id,
                    ) from exc
                backoff = min(30.0, self.poll_interval * (2 ** attempts))
                self._failures[experiment_id] = (attempts, now + backoff)
                continue
            try:
                reply = self.client.submit_receipt(receipt)
                status = reply.get("status", "accepted")
                if status in self.stats:
                    self.stats[status] += 1
                self._failures.pop(experiment_id, None)
                submitted += 1
            except LabClientError as exc:
                if exc.status_code == 409 and "backend mismatch" not in str(exc):
                    self.stats["conflict"] += 1
                    self._conflicts.add(experiment_id)
                    LOG.warning("receipt conflict for experiment_id=%s; preserving first terminal record", experiment_id)
                elif exc.transient and not fail_fast:
                    self.stats["transient_errors"] += 1
                else:
                    self.stats["oracle_errors"] += 1
                    raise OraclePermanentError(
                        f"lab-results rejected {experiment_id} (HTTP {exc.status_code}): {exc}",
                        experiment_id=experiment_id,
                    ) from exc
        return submitted

    def run(self, stop_event=None, *, once: bool = False) -> dict:
        if self._lock is not None:
            with self._lock:
                return self._loop(stop_event, once=once)
        return self._loop(stop_event, once=once)

    def _loop(self, stop_event, *, once: bool) -> dict:
        self.verify_mock_backend()
        while True:
            self.step(fail_fast=once)
            if once or (stop_event is not None and stop_event.is_set()):
                return dict(self.stats)
            if stop_event is not None:
                stop_event.wait(self.poll_interval)
            else:
                time.sleep(self.poll_interval)
