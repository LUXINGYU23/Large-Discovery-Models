"""Scorer execution wrapper for Discovery-Bench tasks."""

import json
import math
import os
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


def _resolve_static_ro_mounts(case):
    raw_mounts = case.scorer.get("static_ro_mounts") or []
    resolved = []
    case_root = Path(case.root) if getattr(case, "root", None) is not None else None
    for entry in raw_mounts:
        if isinstance(entry, (list, tuple)) and len(entry) == 2:
            src_path = Path(entry[0])
            if not src_path.is_absolute() and case_root is not None:
                candidate_path = case_root / src_path
                if candidate_path.exists():
                    src_path = candidate_path
            target = str(entry[1])
        elif isinstance(entry, dict):
            target = str(entry["target"])
            if "source" in entry:
                src_path = Path(entry["source"])
                if not src_path.is_absolute() and case_root is not None:
                    candidate_path = case_root / src_path
                    if candidate_path.exists():
                        src_path = candidate_path
            elif "case_relpath" in entry:
                if case_root is None:
                    raise ValueError("case_relpath static mount requires case.root")
                src_path = case_root / str(entry["case_relpath"])
            elif "host_env" in entry:
                env_name = str(entry["host_env"])
                env_root = os.environ.get(env_name)
                if not env_root:
                    raise ScorerInfraError(
                        f"missing required environment variable {env_name!r} for static mount",
                        ambiguous=False,
                    )
                relpath = entry.get("relpath")
                src_path = Path(env_root) / str(relpath) if relpath else Path(env_root)
            else:
                raise ValueError(f"unsupported static_ro_mounts entry: {entry!r}")
        else:
            raise ValueError(f"unsupported static_ro_mounts entry: {entry!r}")
        resolved.append((src_path, target, True))
    return resolved


def db_evaluate(case, scorer, candidate, *, domain=None):
    """Evaluate a Discovery-Bench candidate through a ScorerRunner without leaking private details."""
    scorer_started = False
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
                if isinstance(scorer, LocalDockerScorer) or getattr(scorer, "needs_world_accessible_mounts", False):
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
                mounts.extend(_resolve_static_ro_mounts(case))
                scorer_started = True
                if isinstance(scorer, LocalDockerScorer) or getattr(scorer, "supports_resources", False):
                    resources = {
                        key: case.scorer[key]
                        for key in ("threads", "memory_gb", "tmpfs_mb", "shm_mb", "pids_limit", "tmpfs_exec", "gpu")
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
                infra_codes = {int(code) for code in (case.scorer.get("infra_exit_codes") or ())}
                # Fail-closed against all abnormal runtime/container/signal exits (negative signals
                # such as -6/-9/-11/-15, Docker CLI codes 125-127, and signal exits >= 128 such as
                # 134/137/139/143) so they never settle as a terminal candidate failure (0.0 reward).
                is_abnormal_rc = isinstance(rc, int) and (rc < 0 or rc >= 125)
                if (infra_codes and rc in infra_codes) or is_abnormal_rc:
                    detail = f"scorer exited with infra/abnormal code {rc}"
                    if report_path.is_file():
                        try:
                            err_doc = json.loads(report_path.read_text(encoding="utf-8"))
                            if isinstance(err_doc, dict) and err_doc.get("error"):
                                detail = f"{detail}: {err_doc['error']}"
                        except Exception:  # noqa: BLE001
                            pass
                    raise ScorerInfraError(detail, ambiguous=(isinstance(rc, int) and (rc < 0 or rc >= 128)))
                scorer_started = False
                if not report_path.is_file():
                    raise ScorerInfraError(
                        f"scorer exited {rc} without writing report.json",
                        ambiguous=False,
                    )
                try:
                    receipt = json.loads(report_path.read_text(encoding="utf-8"))
                except (OSError, ValueError, TypeError) as exc:
                    raise ScorerInfraError(
                        f"malformed scorer report JSON (rc={rc}): {exc}",
                        ambiguous=False,
                    ) from exc
                if not isinstance(receipt, dict) or "status" not in receipt:
                    raise ScorerInfraError(
                        f"malformed scorer report envelope (rc={rc})",
                        ambiguous=False,
                    )
                status = receipt.get("status")
                if status == "infra_error":
                    detail = receipt.get("error") or "scorer reported infra_error"
                    raise ScorerInfraError(str(detail), ambiguous=False)
                allowed_reasons = set(case.public.get("failure_reasons") or ())
                allowed_statuses = {"succeeded", "invalid", "failed"} | (
                    allowed_reasons - {"infra_error", "timeout"}
                )
                if not isinstance(status, str) or status not in allowed_statuses:
                    raise ScorerInfraError(
                        f"invalid scorer report status {status!r} (rc={rc})",
                        ambiguous=False,
                    )
                if rc != 0:
                    receipt["scorer_exit_code"] = rc
                    if status == "succeeded":
                        raise ScorerInfraError(
                            f"scorer exited {rc} after reporting succeeded",
                            ambiguous=False,
                        )
                if status == "succeeded":
                    metrics = receipt.get("metrics")
                    if not isinstance(metrics, dict) or case.metric not in metrics:
                        raise ScorerInfraError(
                            f"missing metric {case.metric!r} in succeeded scorer report",
                            ambiguous=False,
                        )
                    raw_value = metrics[case.metric]
                    if isinstance(raw_value, bool):
                        raise ScorerInfraError(
                            f"boolean objective {case.metric!r} in succeeded scorer report",
                            ambiguous=False,
                        )
                    try:
                        value = float(raw_value)
                    except (TypeError, ValueError, OverflowError) as exc:
                        raise ScorerInfraError(
                            f"non-numeric objective {case.metric!r} in succeeded scorer report: {raw_value!r}",
                            ambiguous=False,
                        ) from exc
                    if not math.isfinite(value):
                        raise ScorerInfraError(
                            f"non-finite objective {case.metric!r} in succeeded scorer report: {raw_value!r}",
                            ambiguous=False,
                        )
                    metrics[case.metric] = value
                allowed_reasons = set(case.public.get("failure_reasons") or ())
                if status == "succeeded":
                    reason = None
                elif status == "invalid":
                    declared = receipt.get("reason")
                    if isinstance(declared, str) and declared in allowed_reasons:
                        reason = declared
                    else:
                        reason = "invalid_candidate"
                elif status in allowed_reasons:
                    reason = status
                else:
                    reason = "scorer_failed"
    except ScorerInfraError:
        raise
    except TimeoutError as exc:
        raise ScorerInfraError(f"scorer timed out: {exc}", ambiguous=True) from exc
    except Exception as exc:
        raise ScorerInfraError(
            f"unexpected scorer infrastructure error ({type(exc).__name__}): {exc}",
            ambiguous=scorer_started,
        ) from exc
    receipt["scorer"] = scorer.descriptor(case.images["scorer"])
    public_metrics = {}
    if receipt.get("status") == "succeeded":
        raw_metrics = receipt.get("metrics") or {}
        for key in case.public["metric_keys"]:
            if key in raw_metrics and not isinstance(raw_metrics[key], bool):
                try:
                    val = float(raw_metrics[key])
                except (TypeError, ValueError, OverflowError):
                    continue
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
