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

MANIFEST, TASK_ROOT = Path(__file__).with_name("scorer_manifest.json"), Path("/opt/db_tasks")
_report = lambda s, o=None: {"status": s, "metrics": {"objective": o} if s == "succeeded" else {}, "details": {}}

def _pairs(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("duplicate JSON key")
        out[k] = v
    return out
def _constant(_value):
    raise ValueError("non-finite JSON number")
def _eval(adapter, cand, cand_path, raw, bench):
    if adapter == "batch_score_stdin":
        proc = subprocess.run([sys.executable, "-B", str(bench / "batch_score.py")], input=json.dumps([cand], allow_nan=False), text=True, capture_output=True, check=True, cwd=bench)
        with contextlib.suppress(ValueError, TypeError):
            rows = json.loads(proc.stdout, parse_constant=_constant)
            return rows[0] if isinstance(rows, list) and len(rows) == 1 else None
        return None
    if adapter == "model_objective":
        return (m := importlib.import_module("model")).objective(m.read_model(cand_path))
    if adapter == "evaluate_py_d525":
        ev, spec = importlib.import_module("evaluate"), json.loads((bench / "public_spec.json").read_text(encoding="utf-8"))
        return ev.evaluate(ev.parse_submission(raw, spec), spec)
    fn = {"score_grade_dict": lambda s: s.grade(cand), "score_grade_path": lambda s: s.grade(cand_path),
          "score_evaluate_dict": lambda s: s.evaluate(cand), "score_evaluate_tuple": lambda s: {"valid": True, "objective": s.evaluate(cand)[0]}}.get(adapter)
    return fn(importlib.import_module("score")) if fn else None
def score_one(config, candidate_path, bench):
    """Return a sanitized receipt; never propagate upstream feedback or diagnostics."""
    try:
        raw = candidate_path.read_text(encoding="utf-8")
        cand = json.loads(raw, object_pairs_hook=_pairs, parse_constant=_constant)
    except (OSError, UnicodeError, ValueError, RecursionError):
        return _report("invalid")
    sys.path.insert(0, str(bench))
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            parsers = {"score_parse": lambda: importlib.import_module("score").parse(raw), "score_read_json": lambda: importlib.import_module("score").read_json(candidate_path),
                       "decimal": lambda: json.loads(raw, object_pairs_hook=_pairs, parse_constant=_constant, parse_float=Decimal)}
            if (p := config.get("input_parser")) in parsers:
                cand = parsers[p]()
            result = _eval(config["adapter"], cand, candidate_path, raw, bench)
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
        return _report("invalid")
    except Exception:
        return _report("failed")
    finally:
        sys.path.pop(0)
    if not isinstance(result, dict):
        return _report("failed")
    if (vk := config.get("valid_key")) and not result.get(vk):
        return _report("invalid")
    val = result.get(config["objective_key"])
    return _report("failed") if isinstance(val, bool) or not isinstance(val, (float, int)) or not math.isfinite(val := float(val)) else _report("succeeded", val)
def main():
    p = argparse.ArgumentParser()
    for fl, kw in (("--task", {"required": True}), ("candidate", {"type": Path}), ("report", {"type": Path})):
        p.add_argument(fl, **kw)
    args = p.parse_args()
    try:
        cfg = json.loads(MANIFEST.read_text(encoding="utf-8"))["tasks"][args.task]
        if os.environ.get("LDM_DB50_CHILD") != args.task:
            with tempfile.TemporaryDirectory(prefix="db50-", dir="/tmp") as tmp:
                env = {**os.environ, **cfg.get("env", {}), "LDM_DB50_CHILD": args.task, **{k: tmp for k in ("TMPDIR", "HOME", "XDG_CACHE_HOME", "MPLCONFIGDIR", "NUMBA_CACHE_DIR")},
                       **{k: "1" for k in ("PYTHONDONTWRITEBYTECODE", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS")}}
                proc = subprocess.run([cfg["venv_python"], str(Path(__file__).resolve()), "--task", args.task, str(args.candidate.absolute()), str(args.report.absolute())], cwd=tmp, env=env, capture_output=True, check=False)
                if proc.returncode != 0 or not args.report.is_file():
                    args.report.write_text(json.dumps(_report("failed")) + "\n", encoding="utf-8")
            return
        receipt = score_one(cfg, args.candidate, TASK_ROOT / args.task / "bench")
    except Exception:
        receipt = _report("failed")
    args.report.write_text(json.dumps(receipt, allow_nan=False) + "\n", encoding="utf-8")
if __name__ == "__main__":
    main()
