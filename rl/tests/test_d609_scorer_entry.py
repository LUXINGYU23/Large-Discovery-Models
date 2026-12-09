"""Unit tests for the D609 scorer CLI wrapper (rl/docker/d609/ldm_grade.py)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

ENTRYPOINT = Path(__file__).resolve().parents[1] / "docker" / "d609" / "ldm_grade.py"


def _load_entrypoint():
    spec = importlib.util.spec_from_file_location("ldm_d609_grade", ENTRYPOINT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _install_fake_score(monkeypatch, grade_fn):
    mod = types.ModuleType("score")
    mod.grade = grade_fn
    monkeypatch.setitem(sys.modules, "score", mod)


def test_feasible_candidate_preserves_raw_objective_and_redirects_stdout(tmp_path, monkeypatch, capsys):
    grade_mod = _load_entrypoint()
    candidate = tmp_path / "candidate.json"
    candidate.write_text(json.dumps({"peptide_11": "AAADDDKKKAA"}), encoding="utf-8")
    report_path = tmp_path / "nested" / "out" / "report.json"

    def fake_grade(payload):
        assert payload == {"peptide_11": "AAADDDKKKAA"}
        print("noisy openmm log that must not pollute stdout")
        return {
            "feasible": True,
            "objective": -3.25,
            "reward": 0.0,
            "reward_unclipped": -4.5,
            "anchor": -99.0,
            "incumbent_score_target": -88.0,
            "dG_mdm2_kcal": -12.5,
            "dG_mdmx_kcal": -3.25,
            "dG_minimax_kcal": -3.25,
            "elapsed_s": 4.2,
            "limiting_target": "MDMX",
            "net_charge": 0,
            "gravy": -1.2,
        }

    _install_fake_score(monkeypatch, fake_grade)
    rc = grade_mod.run_grade(candidate, report_path, bench_dir=tmp_path / "missing_bench")
    captured = capsys.readouterr()

    assert rc == 0
    assert captured.out == ""
    assert "noisy openmm log" in captured.err

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "succeeded"
    assert report["metrics"] == {"objective": -3.25}
    assert report["details"] == {
        "feasible": True,
        "dG_mdm2_kcal": -12.5,
        "dG_mdmx_kcal": -3.25,
        "dG_minimax_kcal": -3.25,
        "elapsed_s": 4.2,
    }


def test_details_whitelist_rejects_unknown_and_non_numeric_fields(tmp_path, monkeypatch):
    grade_mod = _load_entrypoint()
    candidate = tmp_path / "candidate.json"
    candidate.write_text(json.dumps({"peptide_11": "AAADDDKKKAA"}), encoding="utf-8")
    report_path = tmp_path / "report.json"

    def fake_grade(_payload):
        return {
            "feasible": True,
            "objective": -5.5,
            "anchor": -42.0,
            "incumbent_score_target": -50.0,
            "secret_reference": "do-not-leak",
            "reward": 0.0,
            "reward_unclipped": -1.2,
            "dG_mdm2_kcal": -11.0,
            "dG_mdmx_kcal": float("nan"),
            "dG_minimax_kcal": True,
            "elapsed_s": "not-a-number",
        }

    _install_fake_score(monkeypatch, fake_grade)
    rc = grade_mod.run_grade(candidate, report_path, bench_dir=tmp_path / "missing_bench")

    assert rc == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "succeeded"
    assert report["metrics"] == {"objective": -5.5}
    assert report["details"] == {
        "feasible": True,
        "dG_mdm2_kcal": -11.0,
    }


@pytest.mark.parametrize(
    ("grade_result", "expected_error"),
    [
        ({"feasible": False, "reason": "charge out of range"}, "charge out of range"),
        ({"feasible": False, "error": "disallowed character"}, "disallowed character"),
        ({"feasible": False}, "infeasible"),
    ],
)
def test_infeasible_candidate_writes_invalid_and_exits_zero(
    tmp_path, monkeypatch, grade_result, expected_error
):
    grade_mod = _load_entrypoint()
    candidate = tmp_path / "candidate.json"
    candidate.write_text(json.dumps({"peptide_11": "CCCCCCCCCCC"}), encoding="utf-8")
    report_path = tmp_path / "report.json"

    _install_fake_score(monkeypatch, lambda _payload: grade_result)
    rc = grade_mod.run_grade(candidate, report_path, bench_dir=tmp_path / "missing_bench")

    assert rc == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report == {"status": "invalid", "metrics": {}, "error": expected_error}


@pytest.mark.parametrize(
    "raw_bytes",
    [
        b"{not valid json",
        b'{"peptide_11": NaN}',
        b'{"peptide_11": Infinity}',
        b'{"peptide_11": -Infinity}',
        b'{"peptide_11": "AAADDDKKKAA", "peptide_11": "AAADDDKKKAA"}',
        b'["AAADDDKKKAA"]',
        b"{}",
        b'{"peptide_11": "AAADDDKKKAA", "extra": 1}',
        b'{"peptide_11": 12345}',
        b"\xff\xfe\x00",
    ],
)
def test_strict_json_and_schema_validation_writes_invalid_and_exits_zero(
    tmp_path, monkeypatch, raw_bytes
):
    grade_mod = _load_entrypoint()
    candidate = tmp_path / "candidate.json"
    candidate.write_bytes(raw_bytes)
    report_path = tmp_path / "report.json"

    called = False

    def should_not_be_called(_payload):
        nonlocal called
        called = True
        return {"feasible": True, "objective": -1.0}

    _install_fake_score(monkeypatch, should_not_be_called)
    rc = grade_mod.run_grade(candidate, report_path, bench_dir=tmp_path / "missing_bench")

    assert rc == 0
    assert not called
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "invalid"
    assert report["metrics"] == {}
    assert report["error"]


@pytest.mark.parametrize(
    "bad_result",
    [
        {"feasible": True},
        {"feasible": True, "objective": float("nan")},
        {"feasible": True, "objective": float("inf")},
        {"feasible": True, "objective": float("-inf")},
        {"feasible": True, "objective": True},
        {"feasible": True, "objective": None},
        {"feasible": None, "objective": -1.0},
        "not-a-dict",
    ],
)
def test_malformed_scorer_result_writes_failed_and_exits_one(tmp_path, monkeypatch, bad_result):
    grade_mod = _load_entrypoint()
    candidate = tmp_path / "candidate.json"
    candidate.write_text(json.dumps({"peptide_11": "AAADDDKKKAA"}), encoding="utf-8")
    report_path = tmp_path / "report.json"

    _install_fake_score(monkeypatch, lambda _payload: bad_result)
    rc = grade_mod.run_grade(candidate, report_path, bench_dir=tmp_path / "missing_bench")

    assert rc == 1
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["metrics"] == {}
    assert report["error"]


def test_unexpected_scorer_exception_writes_failed_and_exits_one(tmp_path, monkeypatch):
    grade_mod = _load_entrypoint()
    candidate = tmp_path / "candidate.json"
    candidate.write_text(json.dumps({"peptide_11": "AAADDDKKKAA"}), encoding="utf-8")
    report_path = tmp_path / "report.json"

    def exploding_grade(_payload):
        raise RuntimeError("openmm failure")

    _install_fake_score(monkeypatch, exploding_grade)
    rc = grade_mod.run_grade(candidate, report_path, bench_dir=tmp_path / "missing_bench")

    assert rc == 1
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report == {
        "status": "failed",
        "metrics": {},
        "error": "RuntimeError: openmm failure",
    }


def test_missing_candidate_file_writes_failed_and_exits_one(tmp_path):
    grade_mod = _load_entrypoint()
    report_path = tmp_path / "report.json"

    rc = grade_mod.run_grade(
        tmp_path / "does_not_exist.json",
        report_path,
        bench_dir=tmp_path / "missing_bench",
    )

    assert rc == 1
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["metrics"] == {}
    assert "FileNotFoundError" in report["error"]


def test_cli_subprocess_invocation(tmp_path):
    fake_bench = tmp_path / "fake_bench"
    fake_bench.mkdir()
    (fake_bench / "score.py").write_text(
        "def grade(payload):\n"
        "    print('stdout noise from scorer')\n"
        "    return {\n"
        "        'feasible': True,\n"
        "        'objective': -4.25,\n"
        "        'reward': 0.0,\n"
        "        'dG_mdm2_kcal': -9.5,\n"
        "        'dG_mdmx_kcal': -4.25,\n"
        "    }\n",
        encoding="utf-8",
    )
    candidate = tmp_path / "cand.json"
    candidate.write_text(json.dumps({"peptide_11": "AAADDDKKKAA"}), encoding="utf-8")
    report_path = tmp_path / "out" / "report.json"

    env = dict(os.environ)
    env["PYTHONPATH"] = str(fake_bench)
    proc = subprocess.run(
        [sys.executable, str(ENTRYPOINT), str(candidate), str(report_path)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )

    assert proc.returncode == 0
    assert proc.stdout == ""
    assert "stdout noise from scorer" in proc.stderr
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "succeeded"
    assert report["metrics"] == {"objective": -4.25}
    assert report["details"]["dG_mdm2_kcal"] == -9.5
    assert report["details"]["dG_mdmx_kcal"] == -4.25
