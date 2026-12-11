#!/usr/bin/env python3
"""Evaluate one DB50 candidate in the task's isolated interpreter."""

import argparse
import contextlib
import importlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

MANIFEST = Path(__file__).with_name("scorer_manifest.json")
TASK_ROOT = Path("/opt/db_tasks")


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _constant(_value):
    raise ValueError("non-finite JSON number")


def _report(status, objective=None):
    metrics = {"objective": objective} if status == "succeeded" else {}
    return {"status": status, "metrics": metrics, "details": {}}


def score_one(config, candidate_path, bench):
    """Return a sanitized receipt; never propagate upstream feedback or diagnostics."""
    try:
        raw = candidate_path.read_text(encoding="utf-8")
        candidate = json.loads(raw, object_pairs_hook=_pairs, parse_constant=_constant)
    except (OSError, UnicodeError, ValueError, RecursionError):
        return _report("invalid")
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
            elif adapter == "batch_score_stdin":
                proc = subprocess.run(
                    [sys.executable, "-B", str(bench / "batch_score.py")],
                    input=json.dumps([candidate], allow_nan=False), text=True,
                    capture_output=True, check=True, cwd=bench,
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
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
        return _report("invalid")
    except Exception:
        return _report("failed")
    finally:
        sys.path.pop(0)
    if not isinstance(result, dict):
        return _report("failed")
    valid_key = config.get("valid_key")
    if valid_key and not result.get(valid_key):
        return _report("invalid")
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
        if os.environ.get("LDM_DB50_CHILD") != args.task:
            with tempfile.TemporaryDirectory(prefix="db50-", dir="/tmp") as tmp:
                env = os.environ.copy()
                env.update(config.get("env", {}))
                env.update({
                    "LDM_DB50_CHILD": args.task, "TMPDIR": tmp, "HOME": tmp,
                    "XDG_CACHE_HOME": tmp, "MPLCONFIGDIR": tmp, "NUMBA_CACHE_DIR": tmp,
                    "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                    "NUMEXPR_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1",
                })
                proc = subprocess.run(
                    [config["venv_python"], str(Path(__file__).resolve()), "--task", args.task,
                     str(args.candidate.absolute()), str(args.report.absolute())],
                    cwd=tmp, env=env, capture_output=True, check=False,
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
