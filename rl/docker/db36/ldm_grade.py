#!/usr/bin/env python3
"""Evaluate one DB36 candidate in the task's isolated interpreter."""

import argparse
import contextlib
import importlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

MANIFEST = Path(__file__).with_name("scorer_manifest.json")
TASK_ROOT = Path("/opt/db_tasks")

_FORBIDDEN_FEEDBACK_RE = re.compile(
    r"(?:baseline|incumbent|oracle|reference_score|benchmark\.json|"
    r"/opt/db_tasks|/opt/bench|/dev/shm|access_key|secret|token|"
    r"password|api_key|ldm_rl|\breward\b)",
    re.IGNORECASE,
)
_ABS_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])/(?:[A-Za-z0-9._-]+/)+[A-Za-z0-9._-]*")
_FEEDBACK_KEYS = (
    "error",
    "reason",
    "message",
    "violations",
    "violation",
    "failure_reason",
    "constraint_violations",
)


_D305_MFE_RE = re.compile(r"^MFE secondary structure mismatch \(\d+/400 positions differ\)$")
_VIOLATION_DETAIL_RE = re.compile(
    r"\b(violated|exceeded|failed)\s*:\s*(?![^;]*\b(?:violated|exceeded|failed)\b)([^;]*\d[^;]*)",
    re.IGNORECASE,
)
_METRIC_KV_RE = re.compile(
    r"\b(?:Dmax|Dmin|Dmean|V\d+|efficiency|dose|voxels?|margin|residual|gap|ramp|dt|energy|barrier)\b"
    r"\s*[:=<>!~]+\s*[^;,)]+",
    re.IGNORECASE,
)
_INEQ_NUM_RE = re.compile(
    r"(?:[<>]=?|=)\s*-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?:\s*%?[A-Za-z/_-]+)?"
)
_VOXEL_RATIO_RE = re.compile(r"\b\d+/\d+\s+voxels?\b", re.IGNORECASE)
_FLOAT_NUM_RE = re.compile(r"\b-?\d+\.\d+(?:[eE][+-]?\d+)?\b")
_TELEMETRY_UNIT_RE = re.compile(r"\b(?:voxels?|Dmax|Dmin|Dmean|Gy)\b", re.IGNORECASE)
_SEP_CLEAN_RE = re.compile(r"(?:\s*[;,:]\s*){2,}")


def _sanitize_text(text):
    if not isinstance(text, str):
        return ""
    cleaned = " ".join(text.split()).strip()
    if not cleaned:
        return ""
    if _FORBIDDEN_FEEDBACK_RE.search(cleaned):
        return ""
    if _D305_MFE_RE.match(cleaned):
        return cleaned
    cleaned = _ABS_PATH_RE.sub("<path>", cleaned)
    cleaned = _VIOLATION_DETAIL_RE.sub(r"\1", cleaned)
    cleaned = _METRIC_KV_RE.sub("", cleaned)
    cleaned = _VOXEL_RATIO_RE.sub("", cleaned)
    cleaned = _INEQ_NUM_RE.sub("", cleaned)
    cleaned = _FLOAT_NUM_RE.sub("", cleaned)
    cleaned = _TELEMETRY_UNIT_RE.sub("", cleaned)
    cleaned = _SEP_CLEAN_RE.sub("; ", cleaned)
    cleaned = " ".join(cleaned.split()).strip(" ;,:")
    if not cleaned:
        return ""
    if len(cleaned) > 240:
        cleaned = cleaned[:237] + "..."
    return cleaned


def _sanitize_feedback(raw_value):
    if raw_value is None:
        return ""
    if isinstance(raw_value, str):
        return _sanitize_text(raw_value)
    if isinstance(raw_value, (list, tuple)):
        parts = []
        for item in raw_value:
            piece = _sanitize_feedback(item)
            if piece and piece not in parts:
                parts.append(piece)
            if len(parts) >= 3:
                break
        return _sanitize_text("; ".join(parts))
    if isinstance(raw_value, dict):
        for key in _FEEDBACK_KEYS:
            if key in raw_value and raw_value[key]:
                piece = _sanitize_feedback(raw_value[key])
                if piece:
                    return piece
    return ""


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _constant(_value):
    raise ValueError("non-finite JSON number")


def _report(status, objective=None, feedback=None):
    metrics = {"objective": objective} if status == "succeeded" else {}
    details = {"feedback": feedback} if (status == "invalid" and feedback) else {}
    return {"status": status, "metrics": metrics, "details": details}


def score_one(config, candidate_path, bench):
    """Return a sanitized receipt; only emit strictly scrubbed invalid-candidate feedback."""
    try:
        raw = candidate_path.read_text(encoding="utf-8")
        candidate = json.loads(raw, object_pairs_hook=_pairs, parse_constant=_constant)
    except OSError:
        return _report("invalid")
    except (UnicodeError, ValueError, RecursionError) as exc:
        return _report("invalid", feedback=_sanitize_feedback("Invalid candidate JSON: {}".format(exc)))
    adapter = config["adapter"]
    sys.path.insert(0, str(bench))
    try:
        # Upstream libraries sometimes print diagnostics containing private information.
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            parser = config.get("input_parser")
            if parser == "score_parse":
                candidate = importlib.import_module("score").parse(raw)
            elif parser == "score_read_json":
                candidate = importlib.import_module("score").read_json(candidate_path)
            elif parser == "decimal":
                candidate = json.loads(raw, object_pairs_hook=_pairs, parse_constant=_constant, parse_float=Decimal)
            if adapter == "score_grade_dict":
                result = importlib.import_module("score").grade(candidate)
            elif adapter == "score_grade_path":
                result = importlib.import_module("score").grade(candidate_path)
            elif adapter == "score_evaluate_dict":
                result = importlib.import_module("score").evaluate(candidate)
            elif adapter == "score_evaluate_tuple":
                value, _ = importlib.import_module("score").evaluate(candidate)
                result = {"valid": True, "objective": value}
            elif adapter == "d910_pesp_network":
                network = importlib.import_module("score").Network(bench / "R1L1.txt")
                value, _ = network.evaluate(candidate)
                result = {"valid": True, "objective": value}
            elif adapter == "score_candidate_dict":
                result = importlib.import_module("score").score_candidate_dict(candidate)
            elif adapter == "d018_evaluate_path":
                result = importlib.import_module("evaluate").evaluate(candidate_path, root=bench)
            elif adapter == "d043_model_reflectance":
                model = importlib.import_module("model")
                result = {"reflectance": float(model.reflectance(model.load_candidate(candidate_path)))}
            elif adapter == "d294_evaluate_path":
                evaluate = importlib.import_module("evaluate")
                result = evaluate.score(evaluate.data(), evaluate.load(candidate_path))
            elif adapter == "batch_score_stdin":
                proc = subprocess.run(
                    [sys.executable, "-B", str(bench / "batch_score.py")],
                    input=json.dumps([candidate], allow_nan=False), universal_newlines=True,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, cwd=bench,
                )
                try:
                    rows = json.loads(proc.stdout, parse_constant=_constant)
                except (ValueError, TypeError):
                    return _report("failed")
                if not isinstance(rows, list) or len(rows) != 1:
                    return _report("failed")
                result = rows[0]
            elif adapter == "model_objective":
                model = importlib.import_module("model")
                result = model.objective(model.read_model(candidate_path))
            elif adapter == "evaluate_py_d525":
                evaluate = importlib.import_module("evaluate")
                spec = json.loads((bench / "public_spec.json").read_text(encoding="utf-8"))
                seq = evaluate.parse_submission(raw, spec)
                result = evaluate.evaluate(seq, spec)
            else:
                return _report("failed")
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError) as exc:
        return _report("invalid", feedback=_sanitize_feedback(str(exc)))
    except Exception:
        return _report("failed")
    finally:
        sys.path.pop(0)
    if not isinstance(result, dict):
        return _report("failed")
    valid_key = config.get("valid_key")
    if valid_key and not result.get(valid_key):
        return _report("invalid", feedback=_sanitize_feedback(result))
    value = result.get(config["objective_key"])
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        return _report("failed")
    value = float(value)
    if not math.isfinite(value):
        return _report("failed")
    return _report("succeeded", value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    try:
        tasks = json.loads(MANIFEST.read_text(encoding="utf-8"))["tasks"]
        config = tasks[args.task]
        bench = TASK_ROOT / args.task / "bench"
        if os.environ.get("LDM_DB_CHILD") != args.task:
            with tempfile.TemporaryDirectory(prefix="db36-", dir="/tmp") as tmp:
                env = os.environ.copy()
                env.update({
                    "TMPDIR": tmp, "HOME": tmp,
                    "XDG_CACHE_HOME": tmp, "MPLCONFIGDIR": tmp, "NUMBA_CACHE_DIR": tmp,
                    "PYTHONDONTWRITEBYTECODE": "1",
                })
                for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                            "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
                    env.setdefault(key, "1")
                seed = config.get("numba_seed_cache")
                if seed and Path(seed).is_dir():
                    cache = Path(tmp) / "numba_cache"
                    shutil.copytree(seed, str(cache))
                    env["NUMBA_CACHE_DIR"] = str(cache)
                env.update(config.get("env", {}))
                env["LDM_DB_CHILD"] = args.task
                proc = subprocess.run(
                    [config["venv_python"], str(Path(__file__).resolve()), "--task", args.task,
                     str(args.candidate.absolute()), str(args.report.absolute())],
                    cwd=tmp, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    universal_newlines=True, check=False,
                )
                if proc.returncode != 0 or not args.report.is_file():
                    args.report.write_text(json.dumps(_report("failed")) + "\n", encoding="utf-8")
            return
        receipt = score_one(config, args.candidate, bench)
    except Exception:
        receipt = _report("failed")
    args.report.write_text(json.dumps(receipt, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
