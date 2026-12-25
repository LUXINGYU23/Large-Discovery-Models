"""Scorer execution wrapper for Discovery-Bench tasks."""

import json
import math
import tempfile
from pathlib import Path

from ldm_tts.contracts import Candidate, CandidateRejection

from ldm_rl.cases.scorer import LocalDockerScorer, ScorerInfraError

_THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OPENMM_CPU_THREADS",
    "TORCH_NUM_THREADS",
)


def _candidate_bytes(candidate, domain):
    if domain is not None:
        payload = candidate.payload if isinstance(candidate, Candidate) else candidate
        return domain.native_files(payload)["candidate.json"]
    if isinstance(candidate, Candidate):
        raw = candidate.payload
        return bytes(raw) if isinstance(raw, (bytes, bytearray)) else raw.encode("utf-8")
    if isinstance(candidate, dict):
        return json.dumps(candidate, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if isinstance(candidate, str):
        return candidate.encode("utf-8")
    raise ValueError(f"unsupported candidate type {type(candidate).__name__}")


def db_evaluate(case, scorer, candidate, *, domain=None):
    """Evaluate a Discovery-Bench candidate through a ScorerRunner without leaking private details."""
    try:
        if isinstance(candidate, CandidateRejection):
            receipt = {"status": "invalid", "metrics": {}, "error": candidate.reason}
            reason = "invalid_candidate"
        else:
            cand_bytes = _candidate_bytes(candidate, domain)
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                cand_path, out_dir = root / "candidate.json", root / "out"
                cand_path.write_bytes(cand_bytes)
                out_dir.mkdir()
                if isinstance(scorer, LocalDockerScorer):
                    root.chmod(0o755)
                    cand_path.chmod(0o644)
                    out_dir.chmod(0o777)
                argv = [
                    arg.replace("{candidate}", "/input/candidate.json").replace("{report}", "/output/report.json")
                    for arg in case.scorer["argv"]
                ]
                threads = str(case.scorer.get("threads", 1))
                env = {key: threads for key in _THREAD_ENV_KEYS}
                mounts = [(cand_path, "/input/candidate.json", True), (out_dir, "/output", False)]
                if isinstance(scorer, LocalDockerScorer) or getattr(scorer, "supports_resources", False):
                    resources = {
                        key: case.scorer[key]
                        for key in ("threads", "memory_gb", "tmpfs_mb", "shm_mb", "pids_limit", "tmpfs_exec")
                        if key in case.scorer
                    }
                    rc = scorer.run(
                        case.images["scorer"],
                        mounts,
                        argv,
                        case.scorer["timeout_sec"],
                        env,
                        resources=resources,
                    )
                else:
                    rc = scorer.run(
                        case.images["scorer"],
                        mounts,
                        argv,
                        case.scorer["timeout_sec"],
                        env,
                    )
                report_path = out_dir / "report.json"
                if rc != 0 and not report_path.is_file():
                    raise ValueError(f"scorer exited {rc}")
                receipt = json.loads(report_path.read_text(encoding="utf-8"))
                if not isinstance(receipt, dict) or "status" not in receipt:
                    raise ValueError("malformed scorer report")
                if rc != 0:
                    receipt["scorer_exit_code"] = rc
                    if receipt["status"] == "succeeded":
                        receipt["status"] = "failed"
                        receipt["error"] = f"scorer exited {rc} after reporting success"
                if receipt["status"] == "succeeded":
                    metrics = receipt.get("metrics")
                    if not isinstance(metrics, dict) or case.metric not in metrics:
                        raise ValueError(f"missing metric {case.metric!r} in scorer report")
                    raw_value = metrics[case.metric]
                    if isinstance(raw_value, bool):
                        raise ValueError("boolean objective")
                    value = float(raw_value)
                    if not math.isfinite(value):
                        raise ValueError("non-finite objective")
                    metrics[case.metric] = value
                reason = {"succeeded": None, "invalid": "invalid_candidate"}.get(
                    receipt["status"], "scorer_failed"
                )
    except ScorerInfraError:
        raise
    except Exception as exc:  # noqa: BLE001 - scorer errors remain private
        reason = "timeout" if isinstance(exc, TimeoutError) else "scorer_failed"
        receipt = {"status": "failed", "metrics": {}, "error": f"{type(exc).__name__}: {exc}"}
    receipt["scorer"] = scorer.descriptor(case.images["scorer"])
    public_metrics = {}
    if receipt.get("status") == "succeeded":
        raw_metrics = receipt.get("metrics") or {}
        for key in case.public["metric_keys"]:
            if key in raw_metrics and not isinstance(raw_metrics[key], bool):
                val = float(raw_metrics[key])
                if math.isfinite(val):
                    public_metrics[key] = val
    public = {"status": receipt["status"], "reason": reason, "metrics": public_metrics}
    if receipt.get("status") == "invalid":
        fb = (receipt.get("details") or {}).get("feedback")
        if isinstance(fb, str) and fb.strip():
            public["feedback"] = fb.strip()[:240]
    if reason is not None and reason not in case.public["failure_reasons"]:
        raise ValueError(f"failure reason {reason!r} is not configured")
    return public, receipt
