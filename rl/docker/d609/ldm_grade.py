"""Strict CLI entrypoint wrapping D609 score.grade for ldm-rl report output."""
from __future__ import annotations

import contextlib
import importlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

DEFAULT_BENCH_DIR = Path("/opt/bench")
_DETAIL_KEYS = ("dG_mdm2_kcal", "dG_mdmx_kcal", "dG_minimax_kcal", "elapsed_s")


def _reject_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant: {token}")

def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key: {k!r}")
        out[k] = v
    return out

def parse_candidate(candidate_path: Path) -> dict[str, Any]:
    payload = json.loads(candidate_path.read_text(encoding="utf-8"), parse_constant=_reject_constant, object_pairs_hook=_reject_duplicate_keys)
    if not isinstance(payload, dict) or set(payload) != {"peptide_11"} or not isinstance(payload["peptide_11"], str):
        raise ValueError("candidate must be a JSON object with string field 'peptide_11'")
    return payload

def write_report_atomic(report_path: Path, report: dict[str, Any]) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=report_path.parent, prefix=f".{report_path.name}.", suffix=".tmp", delete=False) as h:
            tmp_path = Path(h.name)
            h.write(json.dumps(report, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n")
            h.flush()
            os.fsync(h.fileno())
        os.replace(tmp_path, report_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()

def run_grade(candidate_path: Path, report_path: Path, *, bench_dir: Path = DEFAULT_BENCH_DIR) -> int:
    try:
        try:
            payload = parse_candidate(candidate_path)
        except (ValueError, json.JSONDecodeError, UnicodeError) as exc:
            write_report_atomic(report_path, {"status": "invalid", "metrics": {}, "error": str(exc)})
            return 0
        with contextlib.redirect_stdout(sys.stderr):
            if bench_dir.is_dir() and str(bench_dir) not in sys.path:
                sys.path.insert(0, str(bench_dir))
            if not callable(grade_fn := getattr(importlib.import_module("score"), "grade", None)):
                raise RuntimeError("score.grade is not callable")
            result = grade_fn(payload)
        if not isinstance(result, dict):
            raise RuntimeError(f"score.grade returned non-dict: {type(result).__name__}")
        if (feasible := result.get("feasible")) is True:
            raw_obj = result.get("objective")
            if "objective" not in result or isinstance(raw_obj, bool) or raw_obj is None or not math.isfinite(obj := float(raw_obj)):
                raise RuntimeError(f"invalid objective value: {raw_obj!r}")
            details = {"feasible": True, **{k: float(v) for k in _DETAIL_KEYS if k in result and not isinstance(v := result[k], bool) and isinstance(v, (int, float)) and math.isfinite(float(v))}}
            write_report_atomic(report_path, {"status": "succeeded", "metrics": {"objective": obj}, "details": details})
            return 0
        if feasible is False:
            write_report_atomic(report_path, {"status": "invalid", "metrics": {}, "error": str(result.get("reason") or result.get("error") or "infeasible")})
            return 0
        raise RuntimeError(f"unexpected feasible flag: {feasible!r}")
    except Exception as exc:
        write_report_atomic(report_path, {"status": "failed", "metrics": {}, "error": f"{type(exc).__name__}: {exc}"})
        return 1

def main(argv: list[str] | None = None) -> int:
    if len(args := sys.argv[1:] if argv is None else argv) != 2:
        sys.stderr.write("Usage: python3 /opt/bench/ldm_grade.py <candidate_path> <report_path>\n")
        return 2
    return run_grade(Path(args[0]), Path(args[1]))

if __name__ == "__main__":
    raise SystemExit(main())
