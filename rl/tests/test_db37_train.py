"""Contract, disjointness, encoder, and leakage checks for the DB37-train suite."""

import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from ldm_rl.cases.config import CASES_DIR, load_case, resolve_case_config_path
from ldm_rl.cases.db.encoders import make_encoder

RL_ROOT = Path(__file__).resolve().parents[1]
DB36_DIR = RL_ROOT / "src/ldm_rl/cases/db36"
DB37_DIR = RL_ROOT / "src/ldm_rl/cases/db37_train"
REGISTRY_PATH = DB37_DIR / "registry.yaml"

EXPECTED_SCORER_IMAGES = {
    "S1": "ldmrl-scorer-pysci-core:v1",
    "S2": "ldmrl-scorer-phys-heavy:v1",
    "S3": "ldmrl-scorer-ubuntu-sim:v1",
    "S4": "ldmrl-scorer-openfoam:v1",
    "S6": "ldmrl-scorer-openmkm:v1",
}
EXPECTED_EXCLUDED = {
    "D218", "D512", "D513", "D515", "D660", "D682",
    "D507", "D514", "D516", "D517", "D518", "D816", "D830", "D920", "D921",
    "D906",
}


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_registry() -> dict:
    return yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))


def _db87_cache_tasks() -> Path | None:
    for env_key in ("LDMRL_HF_DB87_CACHE", "DB87_FIXTURE_ROOT"):
        explicit = os.environ.get(env_key)
        if explicit:
            root = Path(explicit)
            return root / "final/tasks" if (root / "final/tasks").is_dir() else root
    shared = Path("/Aidata/shared/xingyulu/ldm-rl/cache/hf_db87_97314680/final/tasks")
    return shared if shared.is_dir() else None


def test_db37_train_registry_disjoint_and_loadable():
    reg = _load_registry()
    assert reg["suite"] == "db37_train"
    assert reg["agent_image"] == "ldmrl-db87-agent:v1"
    assert reg["controller_image"] == "ldmrl-controller:v6"
    assert reg["scorer_images"] == EXPECTED_SCORER_IMAGES
    assert reg["counts"]["total"] == 37
    assert reg["counts"]["train"] == 37
    assert reg["counts"]["eval"] == 0

    rows = reg["tasks"]
    ids = {row["task_id"] for row in rows}
    assert len(rows) == 37 and len(ids) == 37
    dirs = {p.name for p in DB37_DIR.iterdir() if p.is_dir() and p.name.startswith("D")}
    assert dirs == ids

    db36_ids = {p.name for p in DB36_DIR.iterdir() if p.is_dir() and p.name.startswith("D")}
    assert len(db36_ids) == 36
    assert ids.isdisjoint(db36_ids)
    assert ids.isdisjoint(EXPECTED_EXCLUDED)

    for row in rows:
        tid = row["task_id"]
        cid = row["case_id"]
        assert cid == tid.lower()
        assert row["split"] == "train"
        assert row["scorer_image"] == EXPECTED_SCORER_IMAGES[row["scorer_pack"]]

        path = DB37_DIR / tid / "case.yaml"
        assert resolve_case_config_path(tid) == path
        assert resolve_case_config_path(cid) == path
        assert resolve_case_config_path(CASES_DIR / "db87" / tid / "case.yaml") == path

        case = load_case(tid)
        assert case.case_id == cid
        assert case.backend == "discovery_bench"
        assert case.images["agent"] == "ldmrl-db87-agent:v1"
        assert case.images["scorer"] == row["scorer_image"]
        assert case.bo["encoder"]["version"] == f"db37-train-{cid}-v1"
        assert (case.root / case.public["instruction"]).is_file()
        for rel in case.public["files"]:
            assert (case.root / "public" / rel).is_file(), f"missing {tid}/public/{rel}"


def test_db37_train_resolution_rejects_invalid_and_excluded():
    for bad in ("db37_train/D018", "d682", "d218", "d513", "d816", "d906", "../db37_train/D018"):
        with pytest.raises(FileNotFoundError):
            resolve_case_config_path(bad)


def test_db37_train_controller_probe():
    probe = _load_module("controller_probe", RL_ROOT / "docker/db36/controller_probe.py")
    tasks = probe.verify_cases(
        DB37_DIR, REGISTRY_PATH, load_case,
        expected_count=37, label="DB37_TRAIN", min_timeouts=probe.MIN_TIMEOUTS_DB37_TRAIN,
    )
    assert len(tasks) == 37


def test_d866_dssat5_rejects_wraparound_sliver():
    case = load_case("d866")
    enc = make_encoder(case)
    base = {k: (lo + hi) / 2.0 for k, (lo, hi) in case.bo["encoder"]["params"]["bounds"].items()}
    base["LSPHS"], base["LSPHE"] = 4.5, 6.0
    base["TDPHS"], base["TDPHE"] = 2.0, 4.0

    for bad_val in (0.99995, 0.99996, 0.99999, 0.999999999):
        doc = {"params": {**base, "VEFF": bad_val}}
        assert enc.canonicalize(doc) is None, f"expected {bad_val} rejected"
        assert not enc.encode(SimpleNamespace(candidate_id="c", payload=doc)).metadata["representable"]

    for ok_val in (0.0, 0.99994, 1.0, 1.0 + 5e-13):
        doc = {"params": {**base, "LAFR": ok_val if ok_val >= 0.1 else 0.5, "VEFF": ok_val}}
        assert enc.canonicalize(doc) is not None, f"expected {ok_val} accepted"


def test_db37_train_public_zero_leakage():
    leak = _load_module("test_db36_leakage", Path(__file__).parent / "test_db36_leakage.py")
    reg = _load_registry()
    for row in reg["tasks"]:
        tid = row["task_id"]
        pub = DB37_DIR / tid / "public"
        assert (pub / "task.md").is_file()
        assert (pub / "public_spec.json").is_file()
        for path in sorted(pub.rglob("*")):
            assert not (set(path.relative_to(pub).parts) & leak.FORBIDDEN_DIR_NAMES)
            if not path.is_file():
                continue
            assert path.name not in leak.FORBIDDEN_FILENAMES
            text = path.read_text(encoding="utf-8", errors="replace")
            assert "/opt/bench" not in text
            assert "/workspace/public_spec.json" not in text
            for pat in leak.SECRET_PATTERNS:
                assert not pat.search(text), f"secret match in {path}"
            for match in leak.PUBLIC_PATH_RE.finditer(text):
                rel = match.group(1)
                while rel and not (pub / rel).is_file() and rel[-1] in ".,;:!?)":
                    rel = rel[:-1]
                assert rel and (pub / rel).is_file(), f"dangling {match.group(0)} in {path}"
            if path.suffix.lower() == ".json":
                def _reject(val):
                    raise ValueError(f"non-finite JSON {val}")
                json.loads(text.lstrip("\ufeff"), parse_constant=_reject)

    for path in sorted(DB37_DIR.rglob("*.yaml")):
        text = path.read_text(encoding="utf-8")
        for pat in leak.SECRET_PATTERNS:
            assert not pat.search(text), f"secret match in {path}"

    cache_tasks = _db87_cache_tasks()
    if cache_tasks is not None:
        checked = 0
        for row in reg["tasks"]:
            tid = row["task_id"]
            inc_path = cache_tasks / tid / "tests/_verifier_refs/incumbent.json"
            assert inc_path.is_file(), f"missing {inc_path}"
            incumbent = json.loads(inc_path.read_text(encoding="utf-8-sig"))
            for jpath in sorted((DB37_DIR / tid / "public").rglob("*.json")):
                doc = json.loads(jpath.read_text(encoding="utf-8-sig"))
                assert not leak._contains_equal(doc, incumbent), f"incumbent leaked in {jpath}"
            checked += 1
        assert checked == 37


@pytest.mark.parametrize("tid", [r["task_id"] for r in _load_registry()["tasks"]])
def test_db37_train_real_reference_candidates(tid):
    cache_tasks = _db87_cache_tasks()
    if cache_tasks is None:
        pytest.skip("DB87 HF fixture cache unavailable")
    case = load_case(tid)
    enc = make_encoder(case)
    if type(enc).__name__ == "MolecularSMILESEncoder":
        pytest.importorskip("rdkit")
    for label in ("baseline", "incumbent"):
        ref = json.loads((cache_tasks / tid / "tests/_verifier_refs" / f"{label}.json").read_text(encoding="utf-8-sig"))
        canonical = enc.canonicalize(ref)
        assert canonical is not None, f"{tid} {label} rejected"
        vec = enc.encode(SimpleNamespace(candidate_id=label, payload=ref))
        assert vec.metadata["representable"], f"{tid} {label} not representable"
        assert len(vec.values) == enc.dimension and np.isfinite(vec.values).all()
        assert enc.canonicalize(canonical[0]) == canonical, f"{tid} {label} canonical form unstable"
