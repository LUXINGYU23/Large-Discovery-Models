"""Configuration, resolution, and end-to-end adapter wiring tests for DB50."""

import hashlib
import json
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

from ldm_rl.cases.adapter import CaseAdapter
from ldm_rl.cases.config import CaseConfig, load_case, resolve_case_config_path
from ldm_rl.cases.db import DiscoveryBenchDomain, db_evaluate, db_task_spec
from ldm_rl.cases.scorer import ScorerInfraError
from ldm_rl.snapshot.export_snapshots import export_snapshots
from ldm_rl.testing.fake_campaign import synthetic_db_candidate

DB50_DIR = Path(__file__).parents[1] / "src/ldm_rl/cases/db50"
REGISTRY_PATH = DB50_DIR / "registry.yaml"
EXPECTED_HF_COMMIT = "9731468090b6d43b7a1e1544b71dc46f1ac3ba73"
VALID_SCORER_IMAGES = {
    "ldmrl-scorer-pysci-np2:v1",
    "ldmrl-scorer-pysci-np1:v1",
    "ldmrl-scorer-bio-rna:v1",
    "ldmrl-scorer-chem-mol:v1",
    "ldmrl-scorer-aero-struct:v1",
    "ldmrl-scorer-fusion-jax:v1",
    "ldmrl-scorer-py312-optics:v1",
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
    "additive_tanimoto_cat_matern52",
}
VALID_SELECTORS = {"ucb_topk", "ucb_kb", "ei_kb", "ts_batch"}


class _StubEncoder:
    candidate_format = "json"

    def __init__(self, case):
        self.case = case
        self.version = case.bo["encoder"]["version"]
        self.categorical_dims = (0,) if case.bo["gp"]["kernel"] == "additive_cat_matern52" else ()
        self.tanimoto_dims = (0, 1) if "tanimoto" in case.bo["gp"]["kernel"] else ()
        start = len(self.categorical_dims) + len(self.tanimoto_dims)
        self.continuous_dims = (start, start + 1)
        self.continuous_groups = ((start,), (start + 1,)) if case.bo["gp"]["kernel"] == "grouped_ard_matern52" else ()
        self.dimension = start + len(self.continuous_dims)

    def describe(self):
        return SurrogateSpaceSpec(
            kind="vector",
            representation="stub DB50 features",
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


def test_registry_and_all_50_case_yamls_load():
    registry = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))
    assert registry["hf_commit"] == EXPECTED_HF_COMMIT
    assert registry["agent_image"] == "ldmrl-db50-agent:v1"
    tasks = registry["tasks"]
    assert len(tasks) == 50
    assert sum(1 for t in tasks if t["split"] == "train") == 40
    assert sum(1 for t in tasks if t["split"] == "eval") == 10
    assert sum(1 for t in tasks if t["source"] == "final51") == 31
    assert sum(1 for t in tasks if t["source"] == "final_new") == 19

    case_dirs = sorted(p.name for p in DB50_DIR.iterdir() if p.is_dir())
    assert case_dirs == sorted(t["task_id"] for t in tasks)

    for entry in tasks:
        tid = entry["task_id"]
        cid = entry["case_id"]
        assert cid == tid.lower() and "/" not in cid
        assert entry["hf_commit"] == EXPECTED_HF_COMMIT
        assert isinstance(entry["baseline_embedded"], bool)

        resolved_lower = resolve_case_config_path(cid)
        resolved_upper = resolve_case_config_path(tid)
        expected_path = (DB50_DIR / tid / "case.yaml").resolve()
        assert resolved_lower.resolve() == expected_path
        assert resolved_upper.resolve() == expected_path

        case = CaseConfig.load(resolved_lower)
        assert case == load_case(cid)
        assert case.case_id == cid
        assert case.backend == "discovery_bench"
        assert case.metric == "objective"
        assert case.direction in {"minimize", "maximize"}
        assert case.direction == entry["direction"]
        assert case.images["agent"] == "ldmrl-db50-agent:v1"
        assert case.images["scorer"] in VALID_SCORER_IMAGES
        assert case.images["scorer"] == entry["scorer_image"]
        assert case.scorer["argv"] == [
            "python3", "/opt/bench/ldm_grade.py", "--task", tid, "{candidate}", "{report}"
        ]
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
            "codon_usage_file", "vocab_file", "workloads_file",
        ):
            if file_key in params:
                assert (case.root / "public" / params[file_key]).is_file(), f"{tid} missing {params[file_key]}"

    # Spot-check frozen §7.4 + Wave 1 aligned parameter keys across representative tasks.
    assert CaseConfig.load("d901").bo["encoder"]["params"] == {
        "mode": "unsigned_ids", "key": "sites", "id_start": 1, "universe_size": 79,
        "min_count": 61, "max_count": 61,
    }
    assert CaseConfig.load("d903").bo["encoder"]["params"] == {
        "mode": "d903_starts", "key": "starts",
        "keys_source_file": "public_spec.json", "keys_source_path": ["baseline_candidate", "starts"],
    }
    assert CaseConfig.load("d218").bo["encoder"]["params"]["max_filters"] == 3


def test_resolve_case_config_path_existing_and_errors():
    assert resolve_case_config_path("d609").name == "case.yaml"
    assert resolve_case_config_path("dev_d085").name == "case.yaml"
    assert resolve_case_config_path("d304").parent.name == "D304"
    assert resolve_case_config_path("D304").parent.name == "D304"
    for bad in ("nonexistent_case", "db50/D304", "../d609", ""):
        with pytest.raises(FileNotFoundError):
            resolve_case_config_path(bad)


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
    assert _StubModularGPSelector.last_init_kwargs["continuous_dims"] == adapter.encoder.continuous_dims
    assert _StubModularGPSelector.last_init_kwargs["tanimoto_dims"] == adapter.encoder.tanimoto_dims
    assert _StubModularGPSelector.last_init_kwargs["categorical_dims"] == adapter.encoder.categorical_dims

    # Domain admit & native_files
    cand_a = synthetic_db_candidate(case, 0)
    cand_b = synthetic_db_candidate(case, 1)
    admitted = adapter.domain.admit(RawProposal(json.dumps(cand_a), "test"))
    assert isinstance(admitted, Candidate)
    assert "candidate.json" in adapter.native_files(admitted.payload)
    assert isinstance(adapter.domain.admit(RawProposal("{}", "test")), CandidateRejection)

    # Task spec
    spec = adapter.task_spec(bo_pool_size=128, seed=99)
    assert spec.task == "d304"
    assert spec.surrogate.dimension == adapter.encoder.dimension
    assert spec.acquisition.parameters["seed"] == case.bo["selector"]["seed"]
    assert db_task_spec(case, bo_pool_size=64, seed=0).task == "d304"

    # r0 snapshot
    r0 = adapter.r0_snapshot(tmp_path / "r0")
    assert (r0 / "visible/task.md").is_file()
    assert (r0 / "visible/public/bounds.json").is_file()
    assert (r0 / "visible/public/public_spec.json").is_file()
    assert json.loads((r0 / "meta.json").read_text())["case_id"] == "d304"

    # HIGH #3: fit_selector must NOT overwrite ModularGPSurrogate with RBFGPSurrogate
    adapter.fit_gp([
        {"candidate": cand_a, "status": "succeeded", "metrics": {"objective": 20.0}},
        {"candidate": cand_b, "status": "succeeded", "metrics": {"objective": 10.0}},
    ])
    assert isinstance(adapter.selector.gp, _StubModularGP)
    snap = adapter.gp_snapshot()
    assert snap["available"] is True
    assert "kernel" in snap and snap["kernel"]["type"] == "additive"
    assert snap["target_mean"] == pytest.approx(-15.0)  # minimize -> utility = -objective

    # Evaluate: succeeded, invalid, non-finite, bool, nonzero exit, timeout, infra
    pub, priv = adapter.evaluate(cand_a)
    assert pub == {"status": "succeeded", "reason": None, "metrics": {"objective": 12.5}}
    assert "hidden_secret" not in pub["metrics"] and priv["metrics"]["hidden_secret"] == 99

    scorer.mode = "invalid"
    pub, priv = adapter.evaluate(cand_a)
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

    # Direct db_evaluate with rejected candidate never runs scorer
    pub, priv = db_evaluate(case, scorer, CandidateRejection("invalid_candidate", source="test"))
    assert pub == {"status": "invalid", "reason": "invalid_candidate", "metrics": {}}


def test_export_snapshots_resolves_db50_tts_and_checkpoint_only(tmp_path, monkeypatch):
    _install_bo_stubs(monkeypatch)
    case = CaseConfig.load("d304")
    enc = _StubEncoder(case)
    domain = DiscoveryBenchDomain(case, enc)

    # 1. Checkpoint-only export with uppercase D304 and discovery_d304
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

    # 2. TTS export with run.json
    tts_run = tmp_path / "tts_run"
    (tts_run / "inputs/r1/public").mkdir(parents=True)
    (tts_run / "gp").mkdir(parents=True)
    (tts_run / "receipts").mkdir(parents=True)
    (tts_run / "run.json").write_text(json.dumps({"case_id": "d304", "case_version": "1", "rounds": 2, "k": 2}))
    (tts_run / "inputs/r1/history.json").write_text(json.dumps({"observations": []}))
    (tts_run / "gp/r1.json").write_text(json.dumps({"available": True, "kernel": {"type": "additive"}}))
    out_tts = tmp_path / "data_tts"
    assert export_snapshots(tts_run, out_tts) == ["d304/tts_run/r1"]


def test_fake_campaign_generates_diverse_candidates_for_all_50_cases():
    registry = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))
    for entry in registry["tasks"]:
        case = CaseConfig.load(entry["case_id"])
        generated = [synthetic_db_candidate(case, idx) for idx in range(4)]
        serialized = [json.dumps(doc, sort_keys=True, allow_nan=False) for doc in generated]
        assert len(set(serialized)) == 4, f"{entry['task_id']} produced duplicate synthetic candidates"
        for doc in generated:
            assert isinstance(doc, dict) and doc


def test_smoke_cloud_script_supports_discovery_bench(tmp_path):
    script = (Path(__file__).parents[1] / "scripts/smoke_cloud.sh").read_text(encoding="utf-8")
    assert "discovery_bench" in script
    assert "case['campaign']['rounds'] = 2" in script
    assert "case['candidate']['submit_max'] = min(case['candidate']['submit_max'], 4)" in script
    assert "case['bo']['selector']['pool_size'] = min(case['bo']['selector']['pool_size'], 16)" in script
    assert "case['bo']['selector']['k'] = min(case['bo']['selector']['k'], 2)" in script

    # Verify the smoke_cloud.sh case-override snippet produces a valid CaseConfig for D304.
    case_data = yaml.safe_load((DB50_DIR / "D304/case.yaml").read_text(encoding="utf-8"))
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


def test_cli_resolves_db50_case_id_without_breaking_custom_paths(tmp_path):
    from ldm_rl.cli import _resolve_case_arg

    assert _resolve_case_arg(Path("d304")).resolve() == (DB50_DIR / "D304/case.yaml").resolve()
    assert _resolve_case_arg(Path("D304")).resolve() == (DB50_DIR / "D304/case.yaml").resolve()
    missing = tmp_path / "missing.yaml"
    assert _resolve_case_arg(missing) == missing
    existing = SimpleNamespace(path=tmp_path / "custom.yaml")
    existing.path.write_text("case_id: x\n", encoding="utf-8")
    assert _resolve_case_arg(existing.path) == existing.path


def test_task_instructions_require_single_candidate_files_and_sync_helpers(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "sync_db50_public", Path(__file__).parents[1] / "scripts/sync_db50_public.py"
    )
    sync_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sync_mod)

    # All 50 synced task.md files must pass single-candidate submission validation.
    for entry in yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))["tasks"]:
        tid = entry["task_id"]
        pub_dir = DB50_DIR / tid / "public"
        assert not sync_mod.sanitize_submission_instructions(tid, pub_dir)
    for tid in ("D901", "D903", "D916", "D934", "D525", "D560", "D562", "D564"):
        text = (DB50_DIR / tid / "public/task.md").read_text(encoding="utf-8")
        assert 'do **not** wrap' in text.lower()
        assert "submit_candidates" in text

    # rewrite_public_paths rewrites /opt/bench/<file> and /workspace/<public_file>, keeping candidate paths.
    pub = tmp_path / "D919/public"
    pub.mkdir(parents=True)
    (pub / "public_spec.json").write_text(json.dumps({"baseline_candidate": {"x": [1, 2]}}), encoding="utf-8")
    (pub / "task.md").write_text(
        "Read `/workspace/public_spec.json` and `/opt/bench/public_spec.json.` "
        "Write `/workspace/candidate.json` or `/workspace/candidates/`.\n",
        encoding="utf-8",
    )
    rewritten = sync_mod.rewrite_public_paths(pub)
    assert rewritten == ["public_spec.json"]
    updated = (pub / "task.md").read_text(encoding="utf-8")
    assert "/workspace/public_spec.json" not in updated
    assert "/opt/bench" not in updated
    assert updated.count("/workspace/inputs/public/public_spec.json") == 2
    assert "/workspace/candidate.json" in updated and "/workspace/candidates/" in updated

    # --hf-cache-dir without --baselines-dir resolves tests/_verifier_refs/baseline.json automatically.
    hf_cache = tmp_path / "hf_cache"
    ref_dir = hf_cache / "final/tasks/D919/tests/_verifier_refs"
    ref_dir.mkdir(parents=True)
    (ref_dir / "baseline.json").write_text(json.dumps({"x": [1, 2]}), encoding="utf-8")
    resolved = sync_mod.resolve_baseline_path("D919", baselines_dir=None, hf_cache_dir=hf_cache)
    assert resolved == ref_dir / "baseline.json"
    embedded, mode = sync_mod.detect_baseline_embedding(pub, resolved)
    assert embedded is True and mode == "exact_dict"

    # --skip-download without --hf-cache-dir preserves prior baseline_embedded counts on a copied DB50 tree.
    import shutil

    copy_dir = tmp_path / "db50_copy"
    shutil.copytree(DB50_DIR, copy_dir)
    rc = sync_mod.main(["--skip-download", "--out-dir", str(copy_dir)])
    assert rc == 0
    rebuilt = yaml.safe_load((copy_dir / "registry.yaml").read_text(encoding="utf-8"))
    assert rebuilt["counts"]["baseline_embedded"] == 46
    assert rebuilt["counts"]["baseline_embedded_exact_dict"] == 44

    # Online sync into an empty directory fetches baseline.json via _hf_get (no undefined symbols).
    import pytest

    mp = pytest.MonkeyPatch()
    try:
        fresh_dir = tmp_path / "db50_online"
        def fake_download_public(tid, out_dir, token, siblings=None):
            pub = out_dir / tid / "public"
            pub.mkdir(parents=True, exist_ok=True)
            (pub / "task.md").write_text(f"# {tid}\n", encoding="utf-8")
            (pub / "public_spec.json").write_text(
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
        assert online_reg["counts"]["baseline_embedded"] == 50
    finally:
        mp.undo()

