"""Configuration, resolution, resource parity, and adapter wiring tests for DB87."""

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import yaml
from ldm_tts.contracts import (
    AcquisitionSpec,
    Candidate,
    CandidateRejection,
    RawProposal,
    SurrogateSpaceSpec,
)
from ldm_tts.optimization.records import BOObservation, BOSelectionResult, SurrogateVector

import ldm_rl.cases.scorer as scorer_module
from ldm_rl.cases.adapter import CaseAdapter
from ldm_rl.cases.config import CaseConfig, load_case, resolve_case_config_path
from ldm_rl.cases.db import DiscoveryBenchDomain, db_evaluate, db_task_spec
from ldm_rl.cases.scorer import LocalDockerScorer, ScorerInfraError
from ldm_rl.snapshot.export_snapshots import export_snapshots
from ldm_rl.testing.fake_campaign import synthetic_db_candidate

DB87_DIR = Path(__file__).parents[1] / "src/ldm_rl/cases/db87"
REGISTRY_PATH = DB87_DIR / "registry.yaml"
EXPECTED_HF_COMMIT = "9731468090b6d43b7a1e1544b71dc46f1ac3ba73"
EXPECTED_PACK_COUNTS = {
    "S1": 14,
    "S2": 6,
    "S3": 8,
    "S4": 9,
    "S5": 5,
    "S6": 6,
    "S7": 4,
    "S8": 9,
    "S9": 6,
    "S10": 2,
    "S11": 4,
    "S12": 3,
    "S13": 4,
    "S14": 3,
    "S15": 1,
    "S16": 2,
    "S17": 1,
}
VALID_SCORER_IMAGES = {
    "ldmrl-scorer-pysci-np2:v1",
    "ldmrl-scorer-pysci-np1:v1",
    "ldmrl-scorer-bio-rna:v1",
    "ldmrl-scorer-chem-mol:v1",
    "ldmrl-scorer-aero-struct:v1",
    "ldmrl-scorer-fusion-jax:v2",
    "ldmrl-scorer-py312-optics:v1",
    "ldmrl-scorer-pysci-ext:v1",
    "ldmrl-scorer-geo-cfor:v1",
    "ldmrl-scorer-py312-bio:v1",
    "ldmrl-scorer-pyscf-dft:v1",
    "ldmrl-scorer-julia:v1",
    "ldmrl-scorer-ubuntu-sim:v1",
    "ldmrl-scorer-conda-phys:v1",
    "ldmrl-scorer-openfoam:v1",
    "ldmrl-scorer-dafoam:v1",
    "ldmrl-scorer-openmkm:v1",
}
VALID_ENCODERS = {
    "ContinuousVectorEncoder",
    "MixedVectorEncoder",
    "MolecularSMILESEncoder",
    "RNASequenceEncoder",
    "ProteinSequenceEncoder",
    "DiscreteSubsetEncoder",
    "BinaryStructureEncoder",
    "PermutationEncoder",
}
VALID_KERNELS = {
    "matern52",
    "ard_matern52",
    "grouped_ard_matern52",
    "tanimoto",
    "categorical",
    "additive_tanimoto_matern52",
    "additive_cat_matern52",
    "additive_cat_grouped_ard_matern52",
    "additive_tanimoto_cat_matern52",
}
VALID_SELECTORS = {"ucb_topk", "ucb_kb", "ei_kb", "ts_batch"}


class _StubEncoder:
    candidate_format = "json"

    def __init__(self, case):
        self.case = case
        self.version = case.bo["encoder"]["version"]
        kernel = case.bo["gp"]["kernel"]
        self.categorical_dims = (0,) if "cat" in kernel else ()
        self.tanimoto_dims = (0, 1) if "tanimoto" in kernel else ()
        start = len(self.categorical_dims) + len(self.tanimoto_dims)
        self.continuous_dims = (start, start + 1)
        self.continuous_groups = ((start,), (start + 1,)) if "grouped" in kernel else ()
        self.dimension = start + len(self.continuous_dims)

    def describe(self):
        return SurrogateSpaceSpec(
            kind="vector",
            representation="stub DB87 features",
            dimension_policy="fixed",
            dimension=self.dimension,
            encoder=self.case.bo["encoder"]["name"],
            version=self.version,
        )

    def canonicalize(self, raw):
        try:
            doc = json.loads(raw) if isinstance(raw, (str, bytes, bytearray)) else raw
            if not isinstance(doc, dict) or not doc:
                return None
            data = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
            return data, hashlib.sha256(data).hexdigest()
        except (TypeError, ValueError):
            return None

    def encode(self, candidate):
        res = self.canonicalize(candidate.payload)
        if res is None:
            return SurrogateVector((), self.version, candidate.candidate_id, {"representable": False})
        digest = res[1]
        base = int(digest[:6], 16) / 16**6
        vals = [0.0 for _ in self.categorical_dims] + [1.0 for _ in self.tanimoto_dims] + [base, 1.0 - base]
        return SurrogateVector(tuple(vals), self.version, candidate.candidate_id, {"representable": True})


class _StubModularGP:
    def __init__(self, history, kernel_kind, dims):
        self.observations = list(history)
        self.ready = len(self.observations) >= 2
        self.fit_status = "fitted" if self.ready else ("prior" if not self.observations else "fallback")
        self.kernel_kind = kernel_kind
        self.dims = dims

    def snapshot_fields(self):
        return {
            "x_mean": [0.0] * self.dims,
            "x_scale": [1.0] * self.dims,
            "training_features": [list(o.feature.values) for o in self.observations],
            "alpha": [0.1] * len(self.observations),
            "cholesky": [[1.0 if i == j else 0.0 for j in range(len(self.observations))]
                         for i in range(len(self.observations))],
            "target_mean": sum(o.scalar_score for o in self.observations) / len(self.observations),
            "target_scale": 1.0,
            "kernel": {"type": "additive", "components": [{"type": self.kernel_kind, "dims": list(range(self.dims)),
                                                           "weight": 1.0}], "noise": 1e-4},
        }


class _StubModularGPSelector:
    last_init_kwargs = None

    def __init__(self, **kwargs):
        _StubModularGPSelector.last_init_kwargs = kwargs
        self.objective_name = kwargs["objective_name"]
        self.direction = kwargs["direction"]
        self.kernel_kind = kwargs["kernel_kind"]
        self.name = kwargs["name"]
        self.pool_size = kwargs["pool_size"]
        self.seed = kwargs["seed"]
        self.beta = kwargs["beta"]
        self.dims = sum(len(kwargs[k]) for k in ("categorical_dims", "tanimoto_dims", "continuous_dims"))
        self.history = []
        self.history_excluded = 0
        self.gp = _StubModularGP([], self.kernel_kind, self.dims)

    def describe(self):
        return AcquisitionSpec(
            name=self.name,
            objective_names=(self.objective_name,),
            score_direction="maximize",
            selection_rule=self.name,
            parameters={"beta": self.beta, "pool_size": self.pool_size, "seed": self.seed},
        )

    def fit(self, history):
        sign = -1.0 if self.direction == "minimize" else 1.0
        self.history = [
            BOObservation(item.candidate_id, (sign * item.scalar_score,), item.feature)
            for item in history
            if item.feature is not None and item.feature.metadata.get("representable", True)
        ]
        self.history_excluded = len(history) - len(self.history)
        self.gp = _StubModularGP(self.history, self.kernel_kind, self.dims)

    def select(self, candidates, representations, *, count=1, round_idx=0):
        ordered = sorted(c.candidate_id for c in candidates)
        return BOSelectionResult(tuple(ordered[:count]))


def _install_bo_stubs(monkeypatch):
    import ldm_rl.cases.gp as gp_mod

    enc_mod = ModuleType("ldm_rl.cases.db.encoders")
    enc_mod.make_encoder = lambda case: _StubEncoder(case)
    monkeypatch.setitem(sys.modules, "ldm_rl.cases.db.encoders", enc_mod)
    monkeypatch.setattr(gp_mod, "ModularGPSelector", _StubModularGPSelector, raising=False)


def test_registry_and_all_87_case_yamls_load():
    registry = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))
    assert registry["hf_commit"] == EXPECTED_HF_COMMIT
    assert registry["agent_image"] == "ldmrl-db87-agent:v1"
    tasks = registry["tasks"]
    assert len(tasks) == 87
    assert sum(1 for t in tasks if t["split"] == "train") == 66
    assert sum(1 for t in tasks if t["split"] == "eval") == 21
    assert sum(1 for t in tasks if t["source"] == "final51") == 51
    assert sum(1 for t in tasks if t["source"] == "final_new") == 36

    pack_counts: dict[str, int] = {}
    for entry in tasks:
        pack_counts[entry["scorer_pack"]] = pack_counts.get(entry["scorer_pack"], 0) + 1
    assert pack_counts == EXPECTED_PACK_COUNTS

    case_dirs = sorted(p.name for p in DB87_DIR.iterdir() if p.is_dir())
    assert case_dirs == sorted(t["task_id"] for t in tasks)

    spec = importlib.util.spec_from_file_location(
        "sync_db87_public", Path(__file__).parents[1] / "scripts/sync_db87_public.py"
    )
    sync_mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(sync_mod)
    expected_max_bytes = dict(sync_mod.UPSTREAM_MAX_BYTES)
    expected_mem_gb = {"D669": 24, "D660": 16, "D814": 16, "D815": 16, "D819": 16}
    expected_threads = {
        "D669": 16,
        "D660": 8,
        "D789": 8,
        "D814": 8,
        "D815": 4,
        "D817": 4,
        "D819": 4,
        "D857": 2,
    }

    for entry in tasks:
        tid = entry["task_id"]
        cid = entry["case_id"]
        assert cid == tid.lower() and "/" not in cid
        assert entry["hf_commit"] == EXPECTED_HF_COMMIT
        assert isinstance(entry["baseline_embedded"], bool)

        resolved_lower = resolve_case_config_path(cid)
        resolved_upper = resolve_case_config_path(tid)
        expected_path = (DB87_DIR / tid / "case.yaml").resolve()
        assert resolved_lower.resolve() == expected_path
        assert resolved_upper.resolve() == expected_path

        case = CaseConfig.load(resolved_lower)
        assert case == load_case(cid)
        assert case.case_id == cid
        assert case.backend == "discovery_bench"
        assert case.metric == "objective"
        assert case.direction in {"minimize", "maximize"}
        assert case.direction == entry["direction"]
        assert case.images["agent"] == "ldmrl-db87-agent:v1"
        assert case.images["scorer"] in VALID_SCORER_IMAGES
        assert case.images["scorer"] == entry["scorer_image"]
        assert case.scorer["argv"] == [
            "python3", "/opt/bench/ldm_grade.py", "--task", tid, "{candidate}", "{report}"
        ]
        assert case.scorer["threads"] == expected_threads.get(tid, 1)
        assert case.scorer["memory_gb"] == expected_mem_gb.get(tid, 8)
        if tid in ("D815", "D819"):
            assert case.scorer["shm_mb"] == 1024
        else:
            assert "shm_mb" not in case.scorer
        assert case.candidate["max_bytes"] == expected_max_bytes.get(tid, 262144)
        assert case.campaign == {"rounds": 10, "leaves": 4}
        assert case.candidate["submit_max"] == 32
        assert case.bo["selector"]["pool_size"] == 128
        assert case.bo["selector"]["k"] == 32
        assert case.bo["selector"]["name"] in VALID_SELECTORS
        assert case.bo["encoder"]["name"] in VALID_ENCODERS
        assert case.bo["gp"]["kernel"] in VALID_KERNELS

        inst = case.root / case.public["instruction"]
        assert inst.is_file() and inst.stat().st_size > 0
        assert "public_spec.json" in case.public["files"]
        for rel in case.public["files"]:
            p = case.root / "public" / rel
            assert p.is_file() and p.stat().st_size > 0

        params = case.bo["encoder"]["params"]
        for file_key in (
            "bounds_file", "keys_source_file", "structure_file",
            "codon_usage_file", "vocab_file", "workloads_file", "spec_file",
        ):
            if file_key in params:
                assert (case.root / "public" / params[file_key]).is_file(), f"{tid} missing {params[file_key]}"

        if params.get("mode") == "flat_dict":
            names = params["param_names"]
            bounds = params["bounds"]
            assert len(names) > 0 and set(bounds) == set(names)
            for lk in params.get("log_keys", ()):
                assert lk in bounds and bounds[lk][0] > 0.0, f"{tid} non-positive log_key {lk}"
            if "groups" in params:
                flat = [i for grp in params["groups"] for i in grp]
                assert all(grp for grp in params["groups"])
                assert sorted(flat) == list(range(len(names)))

    # Spot-check frozen DB87 §6.1 encoder contracts.
    d789 = CaseConfig.load("d789").bo["encoder"]["params"]
    assert d789["scale_invariant_unit_max"] is True
    assert [len(g) for g in d789["groups"]] == [18, 37, 40]
    assert sorted(i for g in d789["groups"] for i in g) == list(range(95))

    d854 = CaseConfig.load("d854").bo["encoder"]["params"]
    assert d854["log_keys"] == [
        "gamma_CaDynamics_E2.axonal",
        "decay_CaDynamics_E2.axonal",
        "gamma_CaDynamics_E2.somatic",
        "decay_CaDynamics_E2.somatic",
    ]
    assert [len(g) for g in d854["groups"]] == [3, 10, 7]

    d855 = CaseConfig.load("d855").bo["encoder"]["params"]
    assert d855["window_height_pairs"] == [[0, 1], [2, 3], [4, 5], [6, 7]]
    assert d855["groups"] == [
        [0, 1, 2, 3, 4, 5, 6, 7],
        [13, 14, 15, 16],
        [8, 9, 10, 11, 12],
    ]

    d859 = CaseConfig.load("d859").bo["encoder"]["params"]
    assert len(d859["param_names"]) == 42 and len(d859["groups"]) == 6
    assert sorted(i for g in d859["groups"] for i in g) == list(range(42))

    d864 = CaseConfig.load("d864").bo["encoder"]["params"]
    assert len(d864["param_names"]) == 37 and len(d864["log_keys"]) == 25 and len(d864["groups"]) == 7

    d866 = CaseConfig.load("d866").bo["encoder"]["params"]
    assert len(d866["param_names"]) == 32 and len(d866["groups"]) == 5
    assert d866["formatter"] == "dssat5"
    assert d866["ordering_constraints"] == [["LSPHE", "LSPHS", -1e-9], ["TDPHE", "TDPHS", -1e-9]]

    d821 = CaseConfig.load("d821").bo["encoder"]["params"]
    assert len(d821["cat_keys"]) == 10 and len(d821["cont_keys"]) == 14
    assert [len(g) for g in d821["cont_groups"]] == [4, 3, 5, 2, 4]
    assert sorted(i for g in d821["cont_groups"] for i in g) == list(range(10, 28))

    assert CaseConfig.load("d526").bo["encoder"]["params"]["require_legal_pairs"] is True
    assert CaseConfig.load("d811").bo["encoder"]["params"]["strict_int"] is True
    assert CaseConfig.load("d811").bo["encoder"]["params"]["append_count_feature"] is True
    assert CaseConfig.load("d797").bo["encoder"]["params"]["check_symmetry"] is True
    assert CaseConfig.load("d901").bo["encoder"]["params"] == {
        "mode": "unsigned_ids", "key": "sites", "id_start": 1, "universe_size": 79,
        "min_count": 61, "max_count": 61,
    }


def test_resolve_case_config_path_existing_and_errors():
    assert resolve_case_config_path("d609").name == "case.yaml"
    assert resolve_case_config_path("dev_d085").name == "case.yaml"
    assert resolve_case_config_path("dev_d313").name == "case.yaml"
    assert resolve_case_config_path("d304").parent.name == "D304"
    assert resolve_case_config_path("D304").parent.name == "D304"
    assert resolve_case_config_path("d860").parent.name == "D860"
    assert resolve_case_config_path("D669").parent.name == "D669"
    for bad in ("nonexistent_case", "db87/D304", "db50/D304", "../d609", ""):
        with pytest.raises(FileNotFoundError):
            resolve_case_config_path(bad)


def test_local_docker_scorer_resource_flags_and_legacy_defaults(monkeypatch, tmp_path):
    captured = []
    monkeypatch.setattr(scorer_module.uuid, "uuid4", lambda: SimpleNamespace(hex="deadbeef"))
    monkeypatch.setattr(scorer_module.os, "getuid", lambda: 1000)
    monkeypatch.setattr(scorer_module.os, "getgid", lambda: 1000)
    monkeypatch.setattr(scorer_module.os, "cpu_count", lambda: 8)

    class _Proc:
        def wait(self, timeout=None):
            return 0

    def fake_popen(args, **kwargs):
        captured.append(args)
        return _Proc()

    monkeypatch.setattr(scorer_module.subprocess, "Popen", fake_popen)
    runner = LocalDockerScorer()
    mounts = [(tmp_path, "/input/candidate.json", True), (tmp_path, "/output", False)]

    # 1. Legacy call without resources preserves exact historical defaults.
    assert runner.run("img:v1", mounts, ["cmd"], 30, {}) == 0
    legacy = captured[-1]
    assert "--cpus=4" in legacy
    assert "--memory=8g" in legacy
    assert "--pids-limit=128" in legacy
    assert "/tmp:rw,size=512m,mode=1777" in legacy
    assert not any(a.startswith("--shm-size=") for a in legacy)

    # 2. Explicit DB87 resources clamp threads to host cpu_count, raise pids-limit & tmpfs, and set shm.
    assert runner.run(
        "img:v1",
        mounts,
        ["cmd"],
        30,
        {"OMP_NUM_THREADS": "16"},
        resources={"threads": 16, "memory_gb": 24, "tmpfs_mb": 4096, "shm_mb": 1024},
    ) == 0
    res_args = captured[-1]
    assert "--cpus=8" in res_args
    assert "--memory=24g" in res_args
    assert "--pids-limit=512" in res_args
    assert "/tmp:rw,size=4096m,mode=1777" in res_args
    assert "--shm-size=1024m" in res_args

    # 3. Empty resources dict uses DB87 defaults (2048m tmpfs, 512 pids-limit, no shm-size).
    assert runner.run("img:v1", mounts, ["cmd"], 30, {}, resources={}) == 0
    default_db87 = captured[-1]
    assert "--cpus=4" in default_db87
    assert "--memory=8g" in default_db87
    assert "--pids-limit=512" in default_db87
    assert "/tmp:rw,size=2048m,mode=1777" in default_db87
    assert not any(a.startswith("--shm-size=") for a in default_db87)


def test_db_evaluate_passes_resources_and_preserves_legacy_mock_compat(monkeypatch):
    # 1. Legacy 5-arg ScorerRunner mock without `resources` kwarg continues to work seamlessly.
    seen_legacy = []

    class LegacyMockScorer:
        def descriptor(self, image):
            return {"runner": "legacy", "image": image}

        def run(self, image, mounts, argv, seconds, env):
            seen_legacy.append((image, env["OMP_NUM_THREADS"]))
            (mounts[1][0] / "report.json").write_text(
                json.dumps({"status": "succeeded", "metrics": {"objective": 1.25}}),
                encoding="utf-8",
            )
            return 0

    case_d669 = CaseConfig.load("d669")
    pub, _ = db_evaluate(case_d669, LegacyMockScorer(), {"smiles": "CCO"})
    assert pub == {"status": "succeeded", "reason": None, "metrics": {"objective": 1.25}}
    assert seen_legacy == [("ldmrl-scorer-pyscf-dft:v1", "16")]

    # 2. Resource-aware scorer (LocalDockerScorer or supports_resources=True) receives case.scorer resources.
    seen_res = []

    class ResourceMockScorer:
        supports_resources = True

        def descriptor(self, image):
            return {"runner": "res", "image": image}

        def run(self, image, mounts, argv, seconds, env, *, resources=None):
            seen_res.append(resources)
            (mounts[1][0] / "report.json").write_text(
                json.dumps({"status": "succeeded", "metrics": {"objective": 0.018}}),
                encoding="utf-8",
            )
            return 0

    case_d815 = CaseConfig.load("d815")
    pub, _ = db_evaluate(case_d815, ResourceMockScorer(), {"twist": [0] * 5, "shape": [0] * 120, "aoa": 1.0})
    assert pub["status"] == "succeeded"
    assert seen_res == [{"threads": 4, "memory_gb": 16, "shm_mb": 1024, "tmpfs_exec": True}]

    # 3. Real LocalDockerScorer receives resources through db_evaluate.
    docker_cmds = []
    monkeypatch.setattr(scorer_module.os, "cpu_count", lambda: 16)

    class _OkProc:
        def wait(self, timeout=None):
            return 0

    def fake_popen(args, **kwargs):
        docker_cmds.append(args)
        for i, tok in enumerate(args):
            if tok == "-v" and args[i + 1].endswith(":/output:rw"):
                out_dir = Path(args[i + 1].split(":/output:rw")[0])
                (out_dir / "report.json").write_text(
                    json.dumps({"status": "succeeded", "metrics": {"objective": 2.5}}),
                    encoding="utf-8",
                )
        return _OkProc()

    monkeypatch.setattr(scorer_module.subprocess, "Popen", fake_popen)
    pub, _ = db_evaluate(case_d669, LocalDockerScorer(), {"smiles": "NCCO"})
    assert pub == {"status": "succeeded", "reason": None, "metrics": {"objective": 2.5}}
    assert "--cpus=16" in docker_cmds[-1]
    assert "--memory=24g" in docker_cmds[-1]
    assert "--pids-limit=512" in docker_cmds[-1]
    assert "/tmp:rw,size=2048m,mode=1777" in docker_cmds[-1]


def test_case_adapter_discovery_bench_end_to_end(tmp_path, monkeypatch):
    _install_bo_stubs(monkeypatch)
    case = CaseConfig.load("d304")

    class FakeScorer:
        mode = "succeeded"
        rc = 0
        metric_val = 12.5

        def descriptor(self, image):
            return {"runner": "test", "image": image}

        def run(self, image, mounts, argv, seconds, env):
            assert image == "ldmrl-scorer-pysci-np2:v1"
            assert argv == ["python3", "/opt/bench/ldm_grade.py", "--task", "D304",
                            "/input/candidate.json", "/output/report.json"]
            assert env["OMP_NUM_THREADS"] == "1"
            assert json.loads(mounts[0][0].read_text(encoding="utf-8"))
            if self.mode == "timeout":
                raise TimeoutError("scorer timeout")
            if self.mode == "infra":
                raise ScorerInfraError("sandbox down")
            if self.mode == "no_report":
                return 2
            (mounts[1][0] / "report.json").write_text(
                json.dumps({
                    "status": self.mode,
                    "metrics": {"objective": self.metric_val, "hidden_secret": 99},
                    "error": "private traceback detail",
                }),
                encoding="utf-8",
            )
            return self.rc

    scorer = FakeScorer()
    adapter = CaseAdapter(case, scorer=scorer)
    assert isinstance(adapter.domain, DiscoveryBenchDomain)
    assert isinstance(adapter.selector, _StubModularGPSelector)
    assert _StubModularGPSelector.last_init_kwargs["kernel_kind"] == "ard_matern52"

    cand_a = synthetic_db_candidate(case, 0)
    cand_b = synthetic_db_candidate(case, 1)
    admitted = adapter.domain.admit(RawProposal(json.dumps(cand_a), "test"))
    assert isinstance(admitted, Candidate)
    assert "candidate.json" in adapter.native_files(admitted.payload)
    assert isinstance(adapter.domain.admit(RawProposal("{}", "test")), CandidateRejection)

    spec = adapter.task_spec(bo_pool_size=128, seed=99)
    assert spec.task == "d304"
    assert spec.surrogate.dimension == adapter.encoder.dimension
    assert db_task_spec(case, bo_pool_size=64, seed=0).task == "d304"

    r0 = adapter.r0_snapshot(tmp_path / "r0")
    assert (r0 / "visible/task.md").is_file()
    assert (r0 / "visible/public/bounds.json").is_file()
    assert (r0 / "visible/public/public_spec.json").is_file()
    assert json.loads((r0 / "meta.json").read_text())["case_id"] == "d304"

    adapter.fit_gp([
        {"candidate": cand_a, "status": "succeeded", "metrics": {"objective": 20.0}},
        {"candidate": cand_b, "status": "succeeded", "metrics": {"objective": 10.0}},
    ])
    assert isinstance(adapter.selector.gp, _StubModularGP)
    snap = adapter.gp_snapshot()
    assert snap["available"] is True
    assert snap["kernel"]["type"] == "additive"
    assert snap["target_mean"] == pytest.approx(-15.0)

    pub, priv = adapter.evaluate(cand_a)
    assert pub == {"status": "succeeded", "reason": None, "metrics": {"objective": 12.5}}
    assert "hidden_secret" not in pub["metrics"] and priv["metrics"]["hidden_secret"] == 99

    scorer.mode = "invalid"
    pub, _ = adapter.evaluate(cand_a)
    assert pub == {"status": "invalid", "reason": "invalid_candidate", "metrics": {}}
    assert "private traceback detail" not in json.dumps(pub)

    scorer.mode = "succeeded"
    scorer.metric_val = float("nan")
    pub, _ = adapter.evaluate(cand_a)
    assert pub == {"status": "failed", "reason": "scorer_failed", "metrics": {}}

    scorer.metric_val = True
    pub, _ = adapter.evaluate(cand_a)
    assert pub == {"status": "failed", "reason": "scorer_failed", "metrics": {}}

    scorer.metric_val = 5.0
    scorer.rc = 1
    pub, priv = adapter.evaluate(cand_a)
    assert pub == {"status": "failed", "reason": "scorer_failed", "metrics": {}}
    assert priv["scorer_exit_code"] == 1

    scorer.mode = "no_report"
    pub, priv = adapter.evaluate(cand_a)
    assert pub["reason"] == "scorer_failed" and "scorer exited 2" in priv["error"]

    scorer.mode = "timeout"
    scorer.rc = 0
    pub, _ = adapter.evaluate(cand_a)
    assert pub == {"status": "failed", "reason": "timeout", "metrics": {}}

    scorer.mode = "infra"
    with pytest.raises(ScorerInfraError):
        adapter.evaluate(cand_a)

    pub, _ = db_evaluate(case, scorer, CandidateRejection("invalid_candidate", source="test"))
    assert pub == {"status": "invalid", "reason": "invalid_candidate", "metrics": {}}


def test_export_snapshots_resolves_db87_tts_and_checkpoint_only(tmp_path, monkeypatch):
    _install_bo_stubs(monkeypatch)
    case = CaseConfig.load("d304")
    enc = _StubEncoder(case)
    domain = DiscoveryBenchDomain(case, enc)

    for task_label, run_name in (("D304", "ext1"), ("discovery_d304", "ext2")):
        run = tmp_path / run_name
        run.mkdir()
        observations = []
        for idx, obj in enumerate((30.0, 20.0)):
            cand = domain.admit(RawProposal(json.dumps(synthetic_db_candidate(case, idx)), "test"))
            observations.append({
                "round_idx": 0,
                "candidate": {"canonical_key": cand.canonical_key, "payload": cand.payload},
                "evaluation": {"status": "succeeded", "metrics": {"objective": obj}},
            })
        (run / "checkpoint.json").write_text(
            json.dumps({"task": task_label, "state": {"next_round": 1, "observations": observations}}),
            encoding="utf-8",
        )
        out = tmp_path / f"data_{run_name}"
        exported = export_snapshots(run, out)
        assert exported == [f"d304/{run_name}/r1"]
        meta = json.loads((out / f"snapshots/d304/{run_name}/r1/meta.json").read_text())
        assert meta["case_id"] == "d304" and "/" not in meta["case_id"]
        gp = json.loads((out / f"snapshots/d304/{run_name}/r1/private/gp.json").read_text())
        assert gp["available"] is True and gp["kernel"]["type"] == "additive"

    tts_run = tmp_path / "tts_run"
    (tts_run / "inputs/r1/public").mkdir(parents=True)
    (tts_run / "gp").mkdir(parents=True)
    (tts_run / "receipts").mkdir(parents=True)
    (tts_run / "run.json").write_text(json.dumps({"case_id": "d304", "case_version": "1", "rounds": 2, "k": 2}))
    (tts_run / "inputs/r1/history.json").write_text(json.dumps({"observations": []}))
    (tts_run / "gp/r1.json").write_text(json.dumps({"available": True, "kernel": {"type": "additive"}}))
    out_tts = tmp_path / "data_tts"
    assert export_snapshots(tts_run, out_tts) == ["d304/tts_run/r1"]


def test_fake_campaign_generates_diverse_candidates_for_all_87_cases():
    registry = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))
    assert len(registry["tasks"]) == 87
    for entry in registry["tasks"]:
        case = CaseConfig.load(entry["case_id"])
        generated = [synthetic_db_candidate(case, idx) for idx in range(8)]
        serialized = [json.dumps(doc, sort_keys=True, allow_nan=False) for doc in generated]
        assert len(set(serialized)) == 8, f"{entry['task_id']} produced duplicate synthetic candidates"
        for doc in generated:
            assert isinstance(doc, dict) and doc

    # Explicit D561 check: idx=0 is all_open, idx>=1 are distinct valid constant_flow params in bounds.
    d561 = CaseConfig.load("d561")
    lo = d561.bo["encoder"]["params"]["lower"]
    hi = d561.bo["encoder"]["params"]["upper"]
    c0 = synthetic_db_candidate(d561, 0)
    assert c0 == {"policy": "all_open"}
    for idx in range(1, 5):
        ci = synthetic_db_candidate(d561, idx)
        assert ci["policy"] == "constant_flow"
        assert len(ci["params"]) == 10
        for v, l_v, h_v in zip(ci["params"], lo, hi, strict=True):
            assert l_v <= v <= h_v


def test_smoke_cloud_script_supports_discovery_bench(tmp_path):
    script = (Path(__file__).parents[1] / "scripts/smoke_cloud.sh").read_text(encoding="utf-8")
    assert "discovery_bench" in script
    assert "case['campaign']['rounds'] = 2" in script
    assert "case['candidate']['submit_max'] = min(case['candidate']['submit_max'], 4)" in script
    assert "case['bo']['selector']['pool_size'] = min(case['bo']['selector']['pool_size'], 16)" in script
    assert "case['bo']['selector']['k'] = min(case['bo']['selector']['k'], 2)" in script

    case_data = yaml.safe_load((DB87_DIR / "D561/case.yaml").read_text(encoding="utf-8"))
    case_data["campaign"]["rounds"] = 2
    case_data["candidate"]["submit_max"] = min(case_data["candidate"]["submit_max"], 4)
    case_data["bo"]["selector"]["pool_size"] = min(case_data["bo"]["selector"]["pool_size"], 16)
    case_data["bo"]["selector"]["k"] = min(case_data["bo"]["selector"]["k"], 2)
    tmp_case = tmp_path / "case.yaml"
    tmp_case.write_text(yaml.safe_dump(case_data), encoding="utf-8")
    loaded = load_case(tmp_case, m=2)
    assert loaded.campaign["rounds"] == 2
    assert loaded.bo["selector"]["pool_size"] == 16
    assert loaded.bo["selector"]["k"] == 2
    assert loaded.candidate["submit_max"] == 4


def test_cli_resolves_db87_case_id_without_breaking_custom_paths(tmp_path):
    from ldm_rl.cli import _resolve_case_arg

    assert _resolve_case_arg(Path("d304")).resolve() == (DB87_DIR / "D304/case.yaml").resolve()
    assert _resolve_case_arg(Path("D860")).resolve() == (DB87_DIR / "D860/case.yaml").resolve()
    missing = tmp_path / "missing.yaml"
    assert _resolve_case_arg(missing) == missing
    existing = SimpleNamespace(path=tmp_path / "custom.yaml")
    existing.path.write_text("case_id: x\n", encoding="utf-8")
    assert _resolve_case_arg(existing.path) == existing.path


def test_task_instructions_require_single_candidate_files_and_sync_helpers(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "sync_db87_public", Path(__file__).parents[1] / "scripts/sync_db87_public.py"
    )
    sync_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sync_mod)

    # All 87 synced task.md files must pass single-candidate submission validation cleanly.
    registry = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))
    for entry in registry["tasks"]:
        tid = entry["task_id"]
        pub_dir = DB87_DIR / tid / "public"
        assert not sync_mod.sanitize_submission_instructions(tid, pub_dir)
    for tid in (
        "D525", "D526", "D560", "D561", "D562", "D564", "D811", "D812",
        "D854", "D855", "D856", "D857", "D858", "D859", "D861", "D862",
        "D863", "D864", "D865", "D866", "D901", "D903", "D916", "D934",
    ):
        text = (DB87_DIR / tid / "public/task.md").read_text(encoding="utf-8")
        assert "do **not** wrap" in text.lower()
        assert "submit_candidates" in text
        assert "/workspace/candidates.json" not in text

    # rewrite_public_paths rewrites /opt/bench/<file>, /opt/bench/, and /workspace/<public_file>.
    pub = tmp_path / "D919/public"
    pub.mkdir(parents=True)
    (pub / "public_spec.json").write_text(json.dumps({"baseline_candidate": {"x": [1, 2]}}), encoding="utf-8")
    (pub / "task.md").write_text(
        "See `/opt/bench/` and read `/workspace/public_spec.json` and `/opt/bench/public_spec.json.` "
        "Write `/workspace/candidate.json` or `/workspace/candidates/`.\n",
        encoding="utf-8",
    )
    rewritten = sync_mod.rewrite_public_paths(pub)
    assert rewritten == ["public_spec.json"]
    updated = (pub / "task.md").read_text(encoding="utf-8")
    assert "/workspace/public_spec.json" not in updated
    assert "/opt/bench" not in updated
    assert "/workspace/inputs/public/" in updated
    assert updated.count("/workspace/inputs/public/public_spec.json") == 2
    assert "/workspace/candidate.json" in updated and "/workspace/candidates/" in updated

    # --local-cache resolves tests/_verifier_refs/baseline.json automatically.
    hf_cache = tmp_path / "hf_cache"
    ref_dir = hf_cache / "final/tasks/D919/tests/_verifier_refs"
    ref_dir.mkdir(parents=True)
    (ref_dir / "baseline.json").write_text(json.dumps({"x": [1, 2]}), encoding="utf-8")
    resolved = sync_mod.resolve_baseline_path("D919", baselines_dir=None, hf_cache_dir=hf_cache)
    assert resolved == ref_dir / "baseline.json"
    embedded, mode = sync_mod.detect_baseline_embedding(pub, resolved)
    assert embedded is True and mode == "exact_dict"

    # --skip-download preserves prior baseline_embedded counts on a copied DB87 tree.
    copy_dir = tmp_path / "db87_copy"
    shutil.copytree(DB87_DIR, copy_dir)
    rc = sync_mod.main(["--skip-download", "--out-dir", str(copy_dir)])
    assert rc == 0
    rebuilt = yaml.safe_load((copy_dir / "registry.yaml").read_text(encoding="utf-8"))
    assert rebuilt["counts"]["total"] == 87
    assert rebuilt["counts"]["baseline_embedded"] == registry["counts"]["baseline_embedded"]
    assert rebuilt["counts"]["baseline_embedded_exact_dict"] == registry["counts"]["baseline_embedded_exact_dict"]

    # Online sync into an empty directory fetches baseline.json via _hf_get.
    mp = pytest.MonkeyPatch()
    try:
        fresh_dir = tmp_path / "db87_online"

        def fake_download_public(tid, out_dir, token, siblings=None):
            pub_d = out_dir / tid / "public"
            pub_d.mkdir(parents=True, exist_ok=True)
            (pub_d / "task.md").write_text(f"# {tid}\n", encoding="utf-8")
            (pub_d / "public_spec.json").write_text(
                json.dumps({"baseline_candidate": {"v": tid}}), encoding="utf-8"
            )
            return ["public_spec.json"]

        mp.setattr(sync_mod, "_load_hf_token", lambda: "tok")
        mp.setattr(sync_mod, "_download_task_public", fake_download_public)
        mp.setattr(
            sync_mod,
            "_hf_get",
            lambda url, token: json.dumps({"v": url.split("/final/tasks/")[1].split("/")[0]}).encode("utf-8"),
        )
        mp.setattr(sync_mod, "sanitize_submission_instructions", lambda tid, pub_dir: False)
        assert sync_mod.main(["--out-dir", str(fresh_dir), "--workers", "2"]) == 0
        online_reg = yaml.safe_load((fresh_dir / "registry.yaml").read_text(encoding="utf-8"))
        assert online_reg["counts"]["total"] == 87
        assert online_reg["counts"]["baseline_embedded"] == 87
    finally:
        mp.undo()


def test_local_docker_timeout_kills_container(monkeypatch, tmp_path):
    events = []
    monkeypatch.setattr(scorer_module.uuid, "uuid4", lambda: SimpleNamespace(hex="t1"))

    class _TimeoutProc:
        def wait(self, timeout=None):
            events.append(("wait", timeout))
            if timeout is not None:
                raise subprocess.TimeoutExpired("docker", timeout)
            return 137

    monkeypatch.setattr(scorer_module.subprocess, "Popen", lambda args, **kw: _TimeoutProc())
    monkeypatch.setattr(scorer_module.subprocess, "run", lambda args, **kw: events.append(("run", args)))
    with pytest.raises(TimeoutError, match="scorer timed out"):
        LocalDockerScorer().run("img", [(tmp_path, "/out", False)], ["cmd"], 5, {}, resources={"threads": 2})
    assert events == [
        ("wait", 5),
        ("run", ["docker", "rm", "-f", "ldm-case-t1"]),
        ("wait", None),
    ]
