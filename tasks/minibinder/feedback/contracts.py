"""Zero-dependency wire contracts, validation, atomic I/O, and file locks for minibinder feedback."""

from __future__ import annotations

import importlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

KIND = "minibinder.assay"
VERSION = "1"
FAST = "supernatant_binding"
AFFINITY = "purified_affinity"
ASSAYS = (FAST, AFFINITY)
SLOTS = 32
DEFAULT_ASSAYS = (FAST,) * 3 + (AFFINITY,) * 3
BACKENDS = ("mock", "dry", "wet")
AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
MIN_SEQUENCE_LENGTH, MAX_SEQUENCE_LENGTH = 40, 100
OUTCOMES = frozenset({"valid", "expression_failed", "qc_failed", "not_quantifiable"})
MOLAR = {"M": 1.0, "mM": 1e-3, "uM": 1e-6, "nM": 1e-9, "pM": 1e-12, "fM": 1e-15}
TOKEN_VAR = "MINIBINDER_TOKEN"
METHOD_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def nonblank(value, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{name} must be a nonempty string without surrounding whitespace")
    return value


def validate_method_name(value: str, name: str = "method") -> str:
    cleaned = nonblank(value, name)
    if not METHOD_NAME_RE.fullmatch(cleaned):
        raise ValueError(f"invalid {name} {cleaned!r}; must match {METHOD_NAME_RE.pattern}")
    return cleaned


def finite_value(value, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def validate_round(number: int) -> int:
    if type(number) is not int or number < 1:
        raise ValueError("round must be a positive integer")
    return number


def canonical_sequence(sequence: str) -> str:
    if not isinstance(sequence, str):
        raise ValueError("sequence must be a string")
    sequence = sequence.strip().upper()
    if not MIN_SEQUENCE_LENGTH <= len(sequence) <= MAX_SEQUENCE_LENGTH or not set(sequence) <= AMINO_ACIDS:
        raise ValueError(f"sequence must contain {MIN_SEQUENCE_LENGTH}–{MAX_SEQUENCE_LENGTH} standard amino acids")
    return sequence


def kd_value(value, unit: str) -> float:
    if type(value) not in (int, float) or not 0 < value <= 1e308 or not 0 < value * MOLAR[unit] < math.inf:
        raise ValueError("kd values must be positive and finite in molar units")
    return float(value)


def affinity_measurement(kd) -> dict:
    if not isinstance(kd, dict):
        raise ValueError("kd must be an object")
    unit = nonblank(kd.get("unit"), "kd.unit").replace("μ", "u").replace("µ", "u")
    relation = nonblank(kd.get("relation"), "kd.relation")
    if unit not in MOLAR:
        raise ValueError("kd requires a supported molar unit")
    if relation == "interval" and set(kd) == {"lower", "upper", "unit", "relation"}:
        lower, upper = kd_value(kd["lower"], unit), kd_value(kd["upper"], unit)
        if lower >= upper:
            raise ValueError("kd interval must have strictly ordered bounds")
        return {"lower": lower, "upper": upper, "unit": unit, "relation": relation}
    if relation in {"eq", "lt", "le", "gt", "ge"} and set(kd) == {"value", "unit", "relation"}:
        return {"value": kd_value(kd["value"], unit), "unit": unit, "relation": relation}
    raise ValueError("kd must contain value and eq/lt/le/gt/ge, or lower/upper and interval")


def validate_receipt(body, request) -> dict:
    if not isinstance(body, dict):
        raise ValueError("receipt must be a JSON object")
    required = {"experiment_id", "sample_id", "assay", "outcome"}
    optional = {"measurement", "reason", "report_ref", "details"}
    if not required <= body.keys() or body.keys() - required - optional:
        raise ValueError("receipt must contain experiment_id, sample_id, assay and outcome")
    for key in required - {"outcome"}:
        if nonblank(body[key], key) != request[key]:
            raise ValueError(f"{key} does not match the registered request")
    outcome = nonblank(body["outcome"], "outcome")
    if outcome not in OUTCOMES:
        raise ValueError("unknown outcome")
    receipt = {key: body[key] for key in required}
    for key in ("reason", "report_ref"):
        if key in body:
            receipt[key] = nonblank(body[key], key)
    if "details" in body:
        if not isinstance(body["details"], dict):
            raise ValueError("details must be a JSON object")
        receipt["details"] = body["details"]
    if outcome == "valid":
        measurement = body.get("measurement")
        if request["assay"] == FAST:
            if not isinstance(measurement, dict) or set(measurement) != {"binding_detected"} or \
                    type(measurement["binding_detected"]) is not bool:
                raise ValueError("valid supernatant results require a boolean binding_detected")
        else:
            if not isinstance(measurement, dict) or set(measurement) != {"kd"}:
                raise ValueError("valid affinity results require kd")
            measurement = {"kd": affinity_measurement(measurement["kd"])}
        receipt["measurement"] = measurement
    elif "measurement" in body or "reason" not in receipt:
        raise ValueError("non-valid outcomes require reason and cannot supply a measurement")
    return receipt


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, payload) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


class FileLock:
    """Non-blocking exclusive advisory file lock for single-writer SQLite and workers."""

    def __init__(self, path: Path):
        self.path = Path(path).resolve()
        self._fd: int | None = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            raise RuntimeError(f"lock is already held: {self.path}") from exc
        self._fd = fd
        return self

    def __exit__(self, *_):
        if self._fd is not None:
            try:
                if os.name == "nt":
                    import msvcrt
                    os.lseek(self._fd, 0, os.SEEK_SET)
                    msvcrt.locking(self._fd, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None


def load_factory(spec: str):
    module_name, sep, attr = nonblank(spec, "provider").partition(":")
    if not sep or not module_name or not attr:
        raise ValueError("provider must be in MODULE:FACTORY format")
    module = importlib.import_module(module_name)
    factory = getattr(module, attr)
    if not callable(factory):
        raise ValueError(f"provider {spec} is not callable")
    return factory


@dataclass(frozen=True)
class FastResult:
    """Public fast-compute result returned by a WP02 provider."""

    compute_score: float
    artifact_ref: str | None = None
    elapsed_s: float | None = None
    execution_id: str | None = None


@dataclass(frozen=True)
class CampaignTarget:
    """HTTP routing target for one minibinder campaign."""

    method: str
    campaign_id: str
    lab_url: str
    token: str | None = None


@dataclass(frozen=True)
class OracleConfig:
    oracle_seed: int
    public_version: str = "wp03-oracle-v1"
    reference_center: float = 7.0
    reference_scale: float = 1.0
    pkd_center: float = 7.0
    pkd_scale: float = 1.0
    supernatant_intercept: float = -0.5
    supernatant_slope: float = 2.0
    supernatant_correlation: float = 0.8
    supernatant_noise: float = 0.0
    affinity_noise: float = 0.25
    kd_min_nm: float = 0.5
    kd_max_nm: float = 1000.0
    interval_rate: float = 0.0
    expression_fail_rate: float = 0.0
    qc_fail_rate: float = 0.0
    not_quantifiable_rate: float = 0.0
    delay_min_s: float = 0.0
    delay_max_s: float = 0.0
    max_provider_retries: int = 3
    provider_config: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> OracleConfig:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.keys() - cls.__dataclass_fields__.keys():
            raise ValueError("unknown oracle configuration keys")
        if "oracle_seed" not in raw or type(raw["oracle_seed"]) is not int:
            raise ValueError("oracle_config requires an integer oracle_seed")
        config = cls(**raw)
        nonblank(config.public_version, "public_version")
        if not isinstance(config.provider_config, dict):
            raise ValueError("provider_config must be a JSON object")
        if finite_value(config.reference_scale, "reference_scale") <= 0:
            raise ValueError("reference_scale must be positive")
        finite_value(config.pkd_center, "pkd_center")
        if finite_value(config.pkd_scale, "pkd_scale") == 0:
            raise ValueError("pkd_scale must be non-zero")
        if not -1.0 <= finite_value(config.supernatant_correlation, "supernatant_correlation") <= 1.0:
            raise ValueError("supernatant_correlation must be in [-1, 1]")
        for name in ("supernatant_noise", "affinity_noise", "delay_min_s", "delay_max_s"):
            if finite_value(getattr(config, name), name) < 0:
                raise ValueError(f"{name} must be non-negative")
        if config.delay_max_s < config.delay_min_s:
            raise ValueError("delay_max_s must be >= delay_min_s")
        if not 0 < finite_value(config.kd_min_nm, "kd_min_nm") < finite_value(config.kd_max_nm, "kd_max_nm"):
            raise ValueError("kd_min_nm and kd_max_nm must satisfy 0 < kd_min_nm < kd_max_nm")
        for name in ("interval_rate", "expression_fail_rate", "qc_fail_rate", "not_quantifiable_rate"):
            val = finite_value(getattr(config, name), name)
            if not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if config.expression_fail_rate + config.qc_fail_rate + config.not_quantifiable_rate >= 1.0:
            raise ValueError("failure rates must sum to less than 1")
        if type(config.max_provider_retries) is not int or config.max_provider_retries < 1:
            raise ValueError("max_provider_retries must be a positive integer")
        return config
