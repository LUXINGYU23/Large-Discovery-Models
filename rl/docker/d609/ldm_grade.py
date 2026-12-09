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
_ALLOWED_NUMERIC_DETAIL_KEYS = (
    "dG_mdm2_kcal",
    "dG_mdmx_kcal",
    "dG_minimax_kcal",
    "elapsed_s",
)


def _reject_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant: {token}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def parse_candidate(candidate_path: Path) -> dict[str, Any]:
    """Read and strictly validate a D609 candidate JSON file."""
    raw = candidate_path.read_text(encoding="utf-8")
    payload = json.loads(
        raw,
        parse_constant=_reject_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )
    if not isinstance(payload, dict):
        raise ValueError("candidate JSON must be an object")
    if set(payload) != {"peptide_11"}:
        raise ValueError(f"candidate keys must be exactly {{'peptide_11'}}; got {sorted(payload)}")
    if not isinstance(payload["peptide_11"], str):
        raise ValueError("peptide_11 must be a string")
    return payload


def write_report_atomic(report_path: Path, report: dict[str, Any]) -> None:
    """Atomically write the JSON report, creating parent directories if needed."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(report, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=report_path.parent,
            prefix=f".{report_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, report_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()


def _extract_details(result: dict[str, Any]) -> dict[str, Any]:
    details: dict[str, Any] = {"feasible": True}
    for key in _ALLOWED_NUMERIC_DETAIL_KEYS:
        if key not in result:
            continue
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        num = float(value)
        if math.isfinite(num):
            details[key] = num
    return details


def _load_grade_fn(bench_dir: Path):
    bench_str = str(bench_dir)
    if bench_dir.is_dir() and bench_str not in sys.path:
        sys.path.insert(0, bench_str)
    score_mod = importlib.import_module("score")
    grade_fn = getattr(score_mod, "grade", None)
    if not callable(grade_fn):
        raise RuntimeError("score.grade is not callable")
    return grade_fn


def run_grade(
    candidate_path: Path,
    report_path: Path,
    *,
    bench_dir: Path = DEFAULT_BENCH_DIR,
) -> int:
    """Validate candidate, invoke score.grade, write report atomically, return exit code."""
    try:
        try:
            payload = parse_candidate(candidate_path)
        except (ValueError, json.JSONDecodeError, UnicodeError) as exc:
            write_report_atomic(
                report_path,
                {"status": "invalid", "metrics": {}, "error": str(exc)},
            )
            return 0

        with contextlib.redirect_stdout(sys.stderr):
            grade_fn = _load_grade_fn(bench_dir)
            result = grade_fn(payload)

        if not isinstance(result, dict):
            raise RuntimeError(f"score.grade returned non-dict: {type(result).__name__}")

        feasible = result.get("feasible")
        if feasible is True:
            if "objective" not in result:
                raise RuntimeError("missing objective in feasible scorer result")
            raw_obj = result["objective"]
            if isinstance(raw_obj, bool) or raw_obj is None:
                raise RuntimeError(f"invalid objective value: {raw_obj!r}")
            obj = float(raw_obj)
            if not math.isfinite(obj):
                raise RuntimeError(f"non-finite objective value: {raw_obj!r}")
            report = {
                "status": "succeeded",
                "metrics": {"objective": obj},
                "details": _extract_details(result),
            }
            write_report_atomic(report_path, report)
            return 0

        if feasible is False:
            reason = result.get("reason") or result.get("error") or "infeasible"
            report = {
                "status": "invalid",
                "metrics": {},
                "error": str(reason),
            }
            write_report_atomic(report_path, report)
            return 0

        raise RuntimeError(f"unexpected feasible flag: {feasible!r}")
    except Exception as exc:  # noqa: BLE001
        write_report_atomic(
            report_path,
            {"status": "failed", "metrics": {}, "error": f"{type(exc).__name__}: {exc}"},
        )
        return 1


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        sys.stderr.write("Usage: python3 /opt/bench/ldm_grade.py <candidate_path> <report_path>\n")
        return 2
    return run_grade(Path(args[0]), Path(args[1]))


if __name__ == "__main__":
    raise SystemExit(main())
