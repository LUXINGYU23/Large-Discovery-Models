"""Tests for the DB87 scorer process and its upstream adapters."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCORER = Path(__file__).resolve().parents[1] / "docker/db87/ldm_grade.py"
SPEC = importlib.util.spec_from_file_location("db87_grade", SCORER)
grade = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(grade)


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, SCORER.parent / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build = load_module("build_images")
probe = load_module("controller_probe")


@pytest.mark.parametrize("adapter", [
    "d018_evaluate_path", "d043_model_reflectance", "d294_evaluate_path",
    "score_candidate_dict", "score_grade_dict", "evaluate_py_d525", "batch_score_stdin",
])
def test_adapters(monkeypatch, tmp_path, adapter):
    candidate = tmp_path / "candidate.json"
    candidate.write_text('{}')
    (tmp_path / "public_spec.json").write_text('{}')
    row = {"valid": True, "objective": 3.5}
    fake = SimpleNamespace(
        grade=lambda value: row, score_candidate_dict=lambda value: row,
        evaluate=lambda *args, **kwargs: row, load_candidate=lambda value: {},
        reflectance=lambda value: 3.5, data=lambda: {}, load=lambda value: {},
        score=lambda *args: row, parse_submission=lambda *args: {},
    )
    monkeypatch.setattr(grade.importlib, "import_module", lambda name: fake)
    monkeypatch.setattr(grade.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=json.dumps([row])))
    objective = "reflectance" if adapter == "d043_model_reflectance" else "objective"
    config = {"adapter": adapter, "valid_key": None if adapter == "d043_model_reflectance" else "valid",
              "objective_key": objective}
    assert grade.score_one(config, candidate, tmp_path) == {
        "status": "succeeded", "metrics": {"objective": 3.5}, "details": {},
    }


def test_child_environment_and_seed_cache(monkeypatch, tmp_path):
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "compiled").write_text("cache")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"tasks": {"D862": {"venv_python": sys.executable,
        "numba_seed_cache": str(seed), "env": {"OMP_NUM_THREADS": "8"}}}}))
    report = tmp_path / "report.json"
    monkeypatch.setattr(grade, "MANIFEST", manifest)
    monkeypatch.setattr(sys, "argv", ["ldm_grade.py", "--task", "D862", str(tmp_path / "c.json"), str(report)])
    monkeypatch.delenv("LDM_DB_CHILD", raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "2")

    def run(command, **kwargs):
        env = kwargs["env"]
        assert env["OMP_NUM_THREADS"] == "8"
        assert env["LDM_DB_CHILD"] == "D862"
        cache = Path(env["NUMBA_CACHE_DIR"])
        assert cache.parent == Path(env["TMPDIR"])
        assert (cache / "compiled").read_text() == "cache"
        (cache / "new").write_text("writable")
        report.write_text('{}')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(grade.subprocess, "run", run)
    grade.main()
    assert report.is_file()


def test_compatible_subprocess_options():
    source = SCORER.read_text()
    assert "capture_output=" not in source
    assert "text=" not in source
    assert "from __future__ import annotations" not in source


def test_image_names_and_explicit_tags():
    assert len(build.NAMES) == 17
    assert build.image_name("controller", None) == "ldmrl-controller:v3"
    assert build.image_name("s6", None) == "ldmrl-scorer-fusion-jax:v2"
    assert build.image_name("s6", "custom") == "ldmrl-scorer-fusion-jax:custom"
    assert build.image_name("agent", None) == "ldmrl-db87-agent:v1"


def test_staging_checks_support_digest(monkeypatch, tmp_path):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    for name in ("ldm_grade.py", "prepare_task_payloads.py", "scorer_manifest.json"):
        (source_dir / name).write_text("{}")
    monkeypatch.setattr(build, "HERE", source_dir)
    cache = tmp_path / "cache"
    assets = []
    for name in ("common/micromamba-linux-64.tar.bz2", "D790/polanyi.tar.gz"):
        path = cache / "support" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
        assets.append({"path": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    (cache / "support/db87_support_manifest.json").write_text(json.dumps({"assets": assets}))
    context = tmp_path / "context"
    context.mkdir()
    build.stage_scorer(context, cache, {}, "s11")
    assert (context / "support/D790/polanyi.tar.gz").is_file()
    (cache / "support/D790/polanyi.tar.gz").write_text("corrupt")
    (tmp_path / "context2").mkdir()
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        build.stage_scorer(tmp_path / "context2", cache, {}, "s11")


def test_controller_requires_complete_cases(tmp_path):
    tasks = {f"D{i:03}": {} for i in range(87)}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"tasks": tasks}))
    cases = tmp_path / "cases"
    with pytest.raises(ValueError, match="87 scorer tasks"):
        probe.verify_cases(cases, manifest, None)
    for task in tasks:
        folder = cases / task
        folder.mkdir(parents=True)
        (folder / "case.yaml").touch()
    probe.verify_cases(cases, manifest, lambda path: SimpleNamespace(
        case_id=path.parent.name, scorer={"timeout_sec": 600},
    ))


def test_manifest_all_packs_and_anchors():
    from collections import Counter

    tasks = json.loads((SCORER.parent / "scorer_manifest.json").read_text())["tasks"]
    packs = [
        "s1_pysci_np2", "s2_pysci_np1", "s3_bio_rna", "s4_chem_mol", "s5_aero_struct",
        "s6_fusion_jax", "s7_py312_optics", "s8_pysci_ext", "s9_geo_cfor", "s10_py312_bio",
        "s11_pyscf_dft", "s12_julia", "s13_ubuntu_sim", "s14_conda_phys", "s15_openfoam",
        "s16_dafoam", "s17_openmkm",
    ]
    assert len(tasks) == 87
    assert Counter(c["pack"] for c in tasks.values()) == dict(zip(packs, [14, 6, 8, 9, 5, 6, 4, 9, 6, 2, 4, 3, 4, 3, 1, 2, 1], strict=True))
    for task, config in tasks.items():
        assert config["direction"] in ("minimize", "maximize"), task
        assert config.get("cpus", 1) >= 1, task
        anchors = config["oracle_anchors"]
        assert all(anchors.get(key) is not None for key in ("baseline_objective", "incumbent_objective", "rtol", "atol", "source")), task
        assert isinstance(anchors["baseline_objective"], (float, int))
        assert isinstance(anchors["incumbent_objective"], (float, int))
    assert tasks["D669"]["cpus"] == 16 and tasks["D669"]["memory_gb"] == 24
    assert tasks["D789"]["cpus"] == 8 and tasks["D789"]["pids_limit"] == 1024
    assert tasks["D862"]["numba_seed_cache"] == "/opt/numba_cache"
    assert tasks["D815"]["shm_mb"] == tasks["D819"]["shm_mb"] == 1024


def test_prepare_rewrite_and_reject(tmp_path):
    prepare = load_module("prepare_task_payloads")
    (tmp_path / "score.py").write_text('x = "/opt/bench/payload/a"\n')
    rule = {"file": "score.py", "from": "/opt/bench/payload", "to": "/opt/db_tasks/D823/bench"}
    prepare.prepare(tmp_path, {"path_rewrites": [rule]})
    assert (tmp_path / "score.py").read_text() == 'x = "/opt/db_tasks/D823/bench/a"\n'
    with pytest.raises(ValueError, match="expected rewrite absent"):
        prepare.prepare(tmp_path, {"path_rewrites": [rule]})
    (tmp_path / "other.py").write_text('x = "/opt/models/a"\n')
    with pytest.raises(ValueError, match="unreviewed hard-coded path"):
        prepare.prepare(tmp_path, {"path_rewrites": []})


def test_python36_syntax():
    import ast

    ast.parse(SCORER.read_text(), feature_version=(3, 6))


@pytest.mark.parametrize("key", ["feasible", "valid"])
def test_feasibility_gate(monkeypatch, tmp_path, key):
    candidate = tmp_path / "candidate.json"
    candidate.write_text('{}')
    fake = SimpleNamespace(grade=lambda value: {key: False, "objective": 1})
    monkeypatch.setattr(grade.importlib, "import_module", lambda name: fake)
    receipt = grade.score_one({"adapter": "score_grade_dict", "valid_key": key,
                               "objective_key": "objective"}, candidate, tmp_path)
    assert receipt == {"status": "invalid", "metrics": {}, "details": {}}


def test_d561_calibration_staging(monkeypatch, tmp_path):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    for name in ("ldm_grade.py", "prepare_task_payloads.py", "scorer_manifest.json"):
        (source_dir / name).write_text("{}")
    monkeypatch.setattr(build, "HERE", source_dir)
    monkeypatch.setitem(build.ASSET_TASKS, "s8", set())
    monkeypatch.setitem(build.ASSETS, "s8", set())
    cache = tmp_path / "cache"
    for task in ("D018", "D294", "D561"):
        verifier = cache / "final/tasks" / task / "tests/verifier_env"
        (verifier / "payload").mkdir(parents=True)
        (verifier / "payload/score.py").write_text("pass")
        (verifier / "wheels").mkdir()
        if task == "D561":
            for name in ("linux-pins.txt", "linux-wheel-sha256.txt"):
                (verifier / name).write_text("")
            for name in ("baseline.json", "reference.json"):
                (verifier / "payload" / name).write_text("{}")
    (cache / "support").mkdir()
    (cache / "support/db87_support_manifest.json").write_text('{"assets": []}')
    context = tmp_path / "context"
    context.mkdir()
    build.stage_scorer(context, cache, {"D018": {}, "D294": {}, "D561": {}}, "s8")
    for name in ("baseline.json", "reference.json"):
        assert (context / "support/D561/calibration" / name).is_file()
        assert not (context / "tasks/D561/bench" / name).exists()


def test_timeout_case_required(tmp_path):
    case = tmp_path / "case.yaml"
    with pytest.raises(RuntimeError, match="missing scorer case"):
        build._case_timeout_sec("D018", case)
    case.write_text("agent:\n  timeout_sec: 1\nscorer:\n  timeout_sec: 600 # seconds\n")
    assert build._case_timeout_sec("D018", case) == 600


def test_controller_timeout_floor(tmp_path):
    tasks = {f"D{i:03}": {} for i in range(86)}
    tasks["D792"] = {}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"tasks": tasks}))
    cases = tmp_path / "cases"
    for task in tasks:
        folder = cases / task
        folder.mkdir(parents=True)
        (folder / "case.yaml").touch()
    with pytest.raises(ValueError, match="D792 scorer.timeout_sec=180 < required 600"):
        probe.verify_cases(cases, manifest, lambda path: SimpleNamespace(
            case_id=path.parent.name, scorer={"timeout_sec": 180},
        ))


def test_rewrites_cover_all_new_verifier_python(tmp_path):
    import shutil

    cache = Path("/Aidata/shared/xingyulu/ldm-rl/cache/hf_db87_97314680/final/tasks")
    if not cache.is_dir():
        pytest.skip("DB87 verifier cache is not staged on this host")
    tasks = json.loads((SCORER.parent / "scorer_manifest.json").read_text())["tasks"]
    new = "D018 D043 D294 D526 D561 D660 D669 D772 D773 D777 D789 D790 D797 D811 D812 D813 D814 D815 D816 D817 D819 D821 D822 D823 D854 D855 D856 D857 D858 D859 D860 D861 D862 D863 D864 D865 D866".split()
    prepare = load_module("prepare_task_payloads")
    for task in new:
        source = cache / task / "tests/verifier_env/payload"
        assert source.is_dir(), task
        dest = tmp_path / task
        dest.mkdir()
        for file in source.rglob("*.py"):
            target = dest / file.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, target)
        prepare.prepare(dest, tasks[task])


def test_new_dockerfiles_use_staged_support():
    for name in list(build.NAMES.values())[7:]:
        selector = next(key for key, value in build.NAMES.items() if value == name)
        pack = next(c["pack"] for c in json.loads((SCORER.parent / "scorer_manifest.json").read_text())["tasks"].values() if c["pack"].startswith(selector + "_"))
        dockerfile = (SCORER.parent / f"scorer_{pack}.Dockerfile").read_text()
        assert "git clone" not in dockerfile
        assert "curl " not in dockerfile
        assert "chmod -R a+rX,u+w,go-w /opt/db_tasks /opt/bench" in dockerfile


def test_verify_resources_and_timeout(monkeypatch, tmp_path):
    refs = tmp_path / "cache/final/tasks/D815/tests/_verifier_refs"
    refs.mkdir(parents=True)
    for name in ("baseline", "incumbent"):
        (refs / f"{name}.json").write_text('{}')
    seen = []

    def fake_docker(args, **kwargs):
        seen.append((args, kwargs))
        output = next(arg[:-len(":/output:rw")] for arg in args if arg.endswith(":/output:rw"))
        if args[-2] == "/invalid.json":
            receipt = {"status": "invalid", "metrics": {}}
        else:
            value = 1.0 if args[-2].endswith("baseline.json") else 0.5
            receipt = {"status": "succeeded", "metrics": {"objective": value}}
        (Path(output) / "report.json").write_text(json.dumps(receipt))

    monkeypatch.setattr(build, "assert_no_proxy", lambda image: None)
    monkeypatch.setattr(build, "docker_run", fake_docker)
    monkeypatch.setattr(build, "_case_timeout_sec", lambda task: 600)
    monkeypatch.setattr(build.os, "cpu_count", lambda: 2)
    config = {"cpus": 4, "memory_gb": 16, "shm_mb": 1024, "direction": "minimize",
              "oracle_anchors": {"baseline_objective": 1.0, "incumbent_objective": 0.5,
                                 "rtol": 1e-6, "atol": 1e-6}}
    build.verify_scorer("image", {"D815": config}, tmp_path / "cache", tmp_path / "out.json")
    assert len(seen) == 3
    for command, options in seen:
        assert "--cpus=2" in command
        assert "--memory=16g" in command
        assert "--shm-size=1024m" in command
        assert "--pids-limit=512" in command
        assert options["timeout"] == 600


def test_d018_receives_path_and_root(monkeypatch, tmp_path):
    candidate = tmp_path / "candidate.json"
    candidate.write_text('{}')

    def evaluate(path, root):
        assert path == candidate and root == tmp_path
        return {"feasible": True, "worst_last_elution_min": 19.5}

    monkeypatch.setattr(grade.importlib, "import_module", lambda name: SimpleNamespace(evaluate=evaluate))
    result = grade.score_one({"adapter": "d018_evaluate_path", "valid_key": "feasible",
                              "objective_key": "worst_last_elution_min"}, candidate, tmp_path)
    assert result["metrics"]["objective"] == 19.5


def test_d294_receives_loaded_data_and_candidate(monkeypatch, tmp_path):
    candidate = tmp_path / "candidate.json"
    candidate.write_text('{}')
    data, parsed = object(), object()

    def score(received_data, received_candidate):
        assert received_data is data and received_candidate is parsed
        return {"objective": 0.3}

    module = SimpleNamespace(data=lambda: data, load=lambda path: parsed if path == candidate else None, score=score)
    monkeypatch.setattr(grade.importlib, "import_module", lambda name: module)
    result = grade.score_one({"adapter": "d294_evaluate_path", "valid_key": None,
                              "objective_key": "objective"}, candidate, tmp_path)
    assert result["metrics"]["objective"] == 0.3


def test_duplicate_json_and_nonfinite_are_invalid(tmp_path):
    candidate = tmp_path / "candidate.json"
    for raw in ('{"x": 1, "x": 2}', '{"x": NaN}', '{"x": Infinity}'):
        candidate.write_text(raw)
        assert grade.score_one({"adapter": "score_grade_dict"}, candidate, tmp_path)["status"] == "invalid"


def test_per_kind_oracle_anchor_tolerance(monkeypatch, tmp_path):
    refs = tmp_path / "cache/final/tasks/D790/tests/_verifier_refs"
    refs.mkdir(parents=True)
    for name in ("baseline", "incumbent"):
        (refs / f"{name}.json").write_text('{}')

    def fake_docker(args, **kwargs):
        output = next(arg[:-len(":/output:rw")] for arg in args if arg.endswith(":/output:rw"))
        if args[-2] == "/invalid.json":
            receipt = {"status": "invalid", "metrics": {}}
        elif args[-2].endswith("baseline.json"):
            receipt = {"status": "succeeded", "metrics": {"objective": 84.09}}
        else:
            receipt = {"status": "succeeded", "metrics": {"objective": 14.0}}
        (Path(output) / "report.json").write_text(json.dumps(receipt))

    monkeypatch.setattr(build, "assert_no_proxy", lambda image: None)
    monkeypatch.setattr(build, "docker_run", fake_docker)
    monkeypatch.setattr(build, "_case_timeout_sec", lambda task: 600)
    tasks = json.loads((SCORER.parent / "scorer_manifest.json").read_text())["tasks"]
    with pytest.raises(RuntimeError, match="D790 incumbent: objective 14.0 differs from anchor"):
        build.verify_scorer("image", {"D790": tasks["D790"]}, tmp_path / "cache", tmp_path / "out.json")
