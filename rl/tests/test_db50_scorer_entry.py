"""Offline contract checks for the DB50 single-candidate entry point."""

import importlib.util
import json
import math
import subprocess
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
controller_probe = load("controller_probe")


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
    assert tasks["D049"]["oracle_anchors"]["baseline_objective"] == -13.42859347
    assert tasks["D049"]["oracle_anchors"]["incumbent_objective"] == 0.0
    assert tasks["D218"]["oracle_anchors"]["baseline_objective"] == 0.3325824521
    assert tasks["D218"]["oracle_anchors"]["incumbent_objective"] == 0.702135751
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


def test_s6_uses_bookworm_openmpi_package():
    dockerfile = (DB50 / "scorer_s6_fusion_jax.Dockerfile").read_text()
    assert "libopenmpi3 " in dockerfile
    assert "libopenmpi40" not in dockerfile


@pytest.mark.parametrize("failure", [None, "timeout", "error", "interrupt", "termination"])
def test_docker_probe_always_removes_its_named_container(monkeypatch, failure):
    calls = []

    def fake_run(args, **kwargs):
        calls.append(args)
        if args[1] == "run":
            if failure == "timeout":
                raise subprocess.TimeoutExpired(args, 1)
            if failure == "error":
                raise subprocess.CalledProcessError(1, args)
            if failure == "interrupt":
                raise KeyboardInterrupt()
            if failure == "termination":
                raise SystemExit(143)
        return SimpleNamespace(stdout="")

    monkeypatch.setattr(build, "run", fake_run)
    expected = {"timeout": subprocess.TimeoutExpired, "error": subprocess.CalledProcessError,
                "interrupt": KeyboardInterrupt, "termination": SystemExit}
    if failure is None:
        build.docker_run(["--network=none", "example", "true"])
    else:
        with pytest.raises(expected[failure]):
            build.docker_run(["--network=none", "example", "true"], timeout=1)
    assert calls[0][:3] == ["docker", "run", "--name"]
    assert calls[0][3].startswith("ldmrl-db50-probe-")
    assert calls[1] == ["docker", "rm", "-f", calls[0][3]]


def test_docker_probe_names_are_unique(monkeypatch):
    calls = []
    monkeypatch.setattr(build, "run", lambda args, **kw: calls.append(args) or SimpleNamespace(stdout=""))
    build.docker_run(["image"])
    build.docker_run(["image"])
    assert calls[0][3] != calls[2][3]


def test_docker_probe_reports_cleanup_failure(monkeypatch):
    def fake_run(args, **kwargs):
        if args[1] == "rm":
            raise subprocess.CalledProcessError(1, args, stderr="daemon unavailable")
        return SimpleNamespace(stdout="")

    monkeypatch.setattr(build, "run", fake_run)
    with pytest.raises(RuntimeError, match="failed to remove probe container"):
        build.docker_run(["image"])


@pytest.mark.parametrize("direction,baseline,incumbent,passes", [
    ("maximize", 0, 0, False), ("minimize", 0, 0, False),
    ("maximize", -1, 0, True), ("minimize", 1, 0, True),
    ("maximize", 1, 0, False), ("minimize", -1, 0, False),
])
def test_oracle_requires_strict_improvement(monkeypatch, tmp_path, direction, baseline, incumbent, passes):
    refs = tmp_path / "cache/final/tasks/D049/tests/_verifier_refs"
    refs.mkdir(parents=True)
    for name in ("baseline", "incumbent"):
        (refs / f"{name}.json").write_text("{}")
    config = {"direction": direction, "oracle_anchors": {"baseline_objective": None,
              "incumbent_objective": None, "rtol": 1e-6, "atol": 1e-6}}

    def fake_docker(args, **kwargs):
        output = next(item.removesuffix(":/output:rw") for item in args if item.endswith(":/output:rw"))
        candidate = args[-2]
        if candidate == "/invalid.json":
            result = {"status": "invalid", "metrics": {}}
        else:
            value = baseline if candidate.endswith("/baseline.json") else incumbent
            result = {"status": "succeeded", "metrics": {"objective": value}}
        (Path(output) / "report.json").write_text(json.dumps(result))

    monkeypatch.setattr(build, "assert_no_proxy", lambda _: None)
    monkeypatch.setattr(build, "docker_run", fake_docker)
    if passes:
        build.verify_scorer("image", {"D049": config}, tmp_path / "cache", tmp_path / "oracle.json")
        assert (tmp_path / "oracle.json").is_file()
    else:
        with pytest.raises(RuntimeError, match="wrong direction"):
            build.verify_scorer("image", {"D049": config}, tmp_path / "cache", tmp_path / "oracle.json")


@pytest.mark.parametrize("task", ["D049", "D218"])
def test_oracle_rejects_always_zero_scorer(monkeypatch, tmp_path, task):
    refs = tmp_path / "cache/final/tasks" / task / "tests/_verifier_refs"
    refs.mkdir(parents=True)
    for name in ("baseline", "incumbent"):
        (refs / f"{name}.json").write_text("{}")
    config = json.loads((DB50 / "scorer_manifest.json").read_text())["tasks"][task]

    def fake_docker(args, **kwargs):
        output = next(item.removesuffix(":/output:rw") for item in args if item.endswith(":/output:rw"))
        receipt = {"status": "succeeded", "metrics": {"objective": 0.0}}
        (Path(output) / "report.json").write_text(json.dumps(receipt))

    monkeypatch.setattr(build, "assert_no_proxy", lambda _: None)
    monkeypatch.setattr(build, "docker_run", fake_docker)
    with pytest.raises(RuntimeError, match="differs from anchor"):
        build.verify_scorer("image", {task: config}, tmp_path / "cache", tmp_path / "oracle.json")


def test_controller_build_embeds_git_head(monkeypatch, tmp_path):
    commands = []
    sha = "a" * 40
    monkeypatch.delenv("LDM_RL_COMMIT", raising=False)

    def fake_run(args, **kwargs):
        commands.append(args)
        return SimpleNamespace(stdout=sha + "\n")

    monkeypatch.setattr(build, "run", fake_run)
    binary = tmp_path / "delta-cli"
    binary.write_text("test")
    build.docker_build("controller", "v1", tmp_path, {}, binary)
    assert commands[0][0] == "git"
    assert f"LDM_RL_COMMIT={sha}" in commands[1]
    assert "--build-context" in commands[1]
    monkeypatch.setenv("LDM_RL_COMMIT", "unknown")
    with pytest.raises(RuntimeError, match="full Git commit"):
        build.source_commit()
    monkeypatch.setenv("LDM_RL_COMMIT", "b" * 40)
    assert build.source_commit() == "b" * 40


def test_controller_probe_checks_all_configurations(tmp_path):
    manifest = DB50 / "scorer_manifest.json"
    tasks = json.loads(manifest.read_text())["tasks"]
    cases = tmp_path / "db50"
    calls = []

    def load_case(path):
        calls.append(path)
        return SimpleNamespace(case_id=path.parent.name.lower(), scorer={"timeout_sec": 600})

    controller_probe.verify_cases(cases, manifest, load_case)
    assert not calls
    for task in tasks:
        folder = cases / task
        folder.mkdir(parents=True)
        (folder / "case.yaml").write_text("case")
    controller_probe.verify_cases(cases, manifest, load_case)
    assert len(calls) == 50

    def low_timeout_loader(path):
        timeout = 180 if path.parent.name == "D792" else 600
        return SimpleNamespace(case_id=path.parent.name.lower(), scorer={"timeout_sec": timeout})

    with pytest.raises(ValueError, match="D792 scorer.timeout_sec=180 < required 600"):
        controller_probe.verify_cases(cases, manifest, low_timeout_loader)
    assert build._case_timeout_sec("D792") == 600
    assert build._case_timeout_sec("D794") == 420
    commented = tmp_path / "commented_case.yaml"
    commented.write_text("scorer:\n  timeout_sec: 600  # measured D792 cap\n", encoding="utf-8")
    assert build._case_timeout_sec("D792", case_yaml=commented) == 600
    missing_timeout = tmp_path / "no_timeout_case.yaml"
    missing_timeout.write_text("scorer:\n  threads: 1\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="missing scorer.timeout_sec"):
        build._case_timeout_sec("D792", case_yaml=missing_timeout)

    (cases / "D304/case.yaml").unlink()
    with pytest.raises(ValueError, match="50 scorer tasks"):
        controller_probe.verify_cases(cases, manifest, load_case)


def test_controller_delta_version_and_probe_dispatch(monkeypatch):
    calls = []
    monkeypatch.setattr(controller_probe.subprocess, "run", lambda args, **kw: calls.append(args) or SimpleNamespace(stdout="1.1.69", stderr=""))
    controller_probe.verify_delta()
    assert calls == [["delta-cli", "--version"]]
    monkeypatch.setattr(controller_probe.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="", stderr=""))
    with pytest.raises(ValueError, match="no version"):
        controller_probe.verify_delta()
    monkeypatch.setattr(build, "assert_no_proxy", lambda _: None)
    probes = []
    monkeypatch.setattr(build, "docker_run", lambda args, **kw: probes.append(args))
    build.verify_basic("controller", "controller-image", Path("delta-cli"))
    assert "--expect-delta-cli" in probes[0][-1]
    build.verify_basic("controller", "controller-image")
    assert "--expect-delta-cli" not in probes[1][-1]
