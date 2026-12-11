"""Offline contract checks for the DB50 single-candidate entry point."""

import importlib.util
import json
import math
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

DB50 = Path(__file__).resolve().parents[1] / "docker" / "db50"


def load(name):
    spec = importlib.util.spec_from_file_location(name, DB50 / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


grade = load("ldm_grade")
prepare = load("prepare_task_payloads")
build = load("build_images")


def test_manifest():
    def unique(pairs):
        result = {}
        for key, value in pairs:
            assert key not in result, f"duplicate key: {key}"
            result[key] = value
        return result

    manifest = json.loads((DB50 / "scorer_manifest.json").read_text(), object_pairs_hook=unique)
    tasks = manifest["tasks"]
    assert len(tasks) == 50
    assert {v["pack"].split("_")[0] for v in tasks.values()} == {f"s{i}" for i in range(1, 8)}
    assert len({name for name in tasks}) == 50
    for task, config in tasks.items():
        assert task.startswith("D") and len(task) == 4
        assert config["adapter"] in ADAPTERS
        assert config["venv_python"].startswith("/opt/venvs/")
        assert config["venv_python"].endswith("/bin/python")
        assert config["direction"] in {"minimize", "maximize"}
        assert config["objective_key"] != "reward"
    assert tasks["D304"]["venv_python"] != tasks["D766"]["venv_python"]
    assert tasks["D533"]["venv_python"] != tasks["D830"]["venv_python"]
    assert tasks["D049"]["objective_key"] == "guaranteed_gain_W_m2"
    assert tasks["D560"]["oracle_anchors"]["baseline_objective"] == 2997.08
    assert tasks["D562"]["oracle_anchors"]["incumbent_objective"] == 153123


ADAPTERS = (
    "score_grade_dict", "score_grade_path", "score_evaluate_dict",
    "score_evaluate_tuple", "batch_score_stdin", "model_objective", "evaluate_py_d525",
)


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize("case,expected", [("ok", "succeeded"), ("invalid", "invalid"),
                                            ("error", "failed"), ("nan", "failed")])
def test_adapters(monkeypatch, tmp_path, adapter, case, expected):
    candidate = tmp_path / "candidate.json"
    candidate.write_text('{"x":1}')
    (tmp_path / "public_spec.json").write_text('{}')
    config = {"adapter": adapter, "valid_key": None if adapter in ("model_objective", "evaluate_py_d525") else "valid", "objective_key": "objective"}

    def evaluate(*_args):
        if case == "invalid":
            raise ValueError("bad input")
        if case == "error":
            raise RuntimeError("private internal error")
        value = math.nan if case == "nan" else 3.5
        return (value, {}) if adapter == "score_evaluate_tuple" else {"valid": True, "objective": value}

    fake = SimpleNamespace(grade=evaluate, evaluate=evaluate, objective=evaluate,
                           read_model=lambda path: {}, parse_submission=lambda raw, spec: {})
    monkeypatch.setattr(grade.importlib, "import_module", lambda _name: fake)

    def run(*_args, **_kwargs):
        row = evaluate()
        return SimpleNamespace(stdout=json.dumps([row]))

    monkeypatch.setattr(grade.subprocess, "run", run)
    result = grade.score_one(config, candidate, tmp_path)
    assert result["status"] == expected
    assert result["details"] == {}
    assert result["metrics"] == ({"objective": 3.5} if case == "ok" else {})


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_bad_json_is_invalid(tmp_path, adapter):
    candidate = tmp_path / "candidate.json"
    candidate.write_text('{"x":1,"x":2}')
    assert grade.score_one({"adapter": adapter}, candidate, tmp_path)["status"] == "invalid"


@pytest.mark.parametrize("adapter", ["score_grade_dict", "score_grade_path", "score_evaluate_dict", "batch_score_stdin"])
def test_upstream_infeasible_result(monkeypatch, tmp_path, adapter):
    candidate = tmp_path / "candidate.json"
    candidate.write_text('{}')
    result = {"valid": False, "objective": None, "error": "private"}
    fake = SimpleNamespace(grade=lambda _: result, evaluate=lambda _: result)
    monkeypatch.setattr(grade.importlib, "import_module", lambda _: fake)
    monkeypatch.setattr(grade.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=json.dumps([result])))
    receipt = grade.score_one({"adapter": adapter, "valid_key": "valid", "objective_key": "objective"}, candidate, tmp_path)
    assert receipt == {"status": "invalid", "metrics": {}, "details": {}}


@pytest.mark.parametrize("prefix", ["/opt/bench", "/grade"])
def test_prepare_rewrites(tmp_path, prefix):
    path = tmp_path / "score.py"
    path.write_text(f'path = "{prefix}/data.json"\n')
    config = {"path_rewrites": [{"file": "score.py", "from": prefix, "to": "/opt/db_tasks/D123/bench"}]}
    prepare.prepare(tmp_path, config)
    assert path.read_text() == 'path = "/opt/db_tasks/D123/bench/data.json"\n'
    with pytest.raises(ValueError):
        prepare.prepare(tmp_path, config)


def test_prepare_rejects_unreviewed_path(tmp_path):
    (tmp_path / "score.py").write_text('path = "/opt/bench/private"\n')
    with pytest.raises(ValueError, match="unreviewed"):
        prepare.prepare(tmp_path, {"path_rewrites": []})


def test_staging_excludes_reference_files(tmp_path):
    payload = tmp_path / "cache/final/tasks/D304/tests/verifier_env/payload"
    payload.mkdir(parents=True)
    (payload / "score.py").write_text("pass\n")
    (payload / "incumbent.json").write_text("{}")
    (payload / "_verifier_refs").mkdir()
    (payload / "_verifier_refs/baseline.json").write_text("{}")
    context = tmp_path / "context"
    context.mkdir()
    build.stage_scorer(context, tmp_path / "cache", {"D304": {}}, "s1")
    bench = context / "tasks/D304/bench"
    assert (bench / "score.py").is_file()
    assert not (bench / "incumbent.json").exists()
    assert not (bench / "_verifier_refs").exists()


@pytest.mark.parametrize("parser", ["score_parse", "score_read_json", "decimal"])
def test_preserves_upstream_numeric_parser(monkeypatch, tmp_path, parser):
    candidate = tmp_path / "candidate.json"
    candidate.write_text('{"x": 1e0}')

    def evaluate(value):
        assert value["x"] == Decimal("1")
        assert isinstance(value["x"], Decimal)
        return {"valid": True, "objective": 1}

    parse = lambda raw: json.loads(raw, parse_float=Decimal)  # noqa: E731
    fake = SimpleNamespace(grade=evaluate, evaluate=evaluate, parse=parse,
                           read_json=lambda path: parse(path.read_text()))
    monkeypatch.setattr(grade.importlib, "import_module", lambda _: fake)
    config = {"adapter": "score_grade_dict", "input_parser": parser,
              "valid_key": "valid", "objective_key": "objective"}
    assert grade.score_one(config, candidate, tmp_path)["status"] == "succeeded"


def test_cached_payloads_match_rewrite_manifest():
    root = Path("/Aidata/shared/xingyulu/ldm-rl/cache/hf_db50_97314680/final/tasks")
    if not root.is_dir():
        pytest.skip("optional pinned H20 cache is not present")
    tasks = json.loads((DB50 / "scorer_manifest.json").read_text())["tasks"]
    for task, config in tasks.items():
        payload = root / task / "tests/verifier_env/payload"
        assert payload.is_dir(), task
        declared = {(item["file"], item["from"]) for item in config["path_rewrites"]}
        found = set()
        for file in payload.rglob("*.py"):
            text = file.read_text(encoding="utf-8")
            for prefix in ("/opt/bench", "/grade", "/opt/models"):
                if prefix in text:
                    found.add((str(file.relative_to(payload)), prefix))
        assert found == declared, task
