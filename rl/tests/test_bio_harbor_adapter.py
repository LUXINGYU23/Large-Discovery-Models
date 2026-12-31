"""Tests for Bio-Harbor suite importer, governance checks, GPU passthrough, and db_evaluate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import ldm_rl.cases.scorer as scorer_module
from ldm_rl.cases.adapter import CaseAdapter
from ldm_rl.cases.bio_harbor import (
    import_bio_harbor_suite,
    import_bio_harbor_task,
)
from ldm_rl.cases.bio_harbor.importer import main as importer_main
from ldm_rl.cases.config import CaseConfig, resolve_case_config_path
from ldm_rl.cases.db import db_evaluate
from ldm_rl.cases.resident_scorer import ResidentScorerPool, RoutingScorerRunner
from ldm_rl.cases.scorer import LocalDockerScorer, ScorerInfraError

_UNSET = object()


def _write_harbor_task(
    suite_dir: Path,
    *,
    task_id: str,
    family: str,
    include_neutral_meta: bool = True,
    target_group_id: str | None = None,
    split: str | None = None,
    timeout_sec: Any = _UNSET,
    copies: int = 1,
    model_revision: str = "rev-esmfold2-abc123",
    target_id: str | None = None,
) -> dict:
    task_dir = suite_dir / "tasks" / task_id
    payload_dir = task_dir / "environment" / "payload"
    ver_dir = task_dir / "tests" / "verifier_env"
    payload_dir.mkdir(parents=True, exist_ok=True)
    ver_dir.mkdir(parents=True, exist_ok=True)

    is_struct = family in ("M", "V")
    oracle_engine = "struct" if is_struct else "absolut"
    direction = "maximize" if is_struct else "minimize"
    cand_key = "sequence" if is_struct else "cdrh3"
    constraints = (
        {"min_length": 100, "max_length": 150}
        if family == "V"
        else {"min_length": 40, "max_length": 100}
        if family == "M"
        else {"length": 11, "max_cysteine": 1}
    )
    failure_reasons = (
        ["invalid_candidate", "invalid_vhh", "scorer_failed", "timeout"]
        if is_struct
        else ["invalid_candidate", "scorer_failed", "timeout"]
    )
    resolved_target_id = target_id or ("pdcd1_ecd" if family == "V" else "egfr_ecd")
    resolved_group = target_group_id or (
        "pdcd1" if family == "V" else "egfr" if family == "M" else "lysozyme"
    )
    resolved_split = split or ("eval" if family == "V" else "train")

    (task_dir / "instruction.md").write_text(f"# Task {task_id}\nDesign a {family} candidate.\n", encoding="utf-8")
    (payload_dir / "TOOLS.md").write_text("# Tools\n", encoding="utf-8")
    (payload_dir / "check_submission.py").write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    if is_struct:
        (payload_dir / "target.fasta").write_text(">target\nACDEFGHIKLMNPQRSTVWY\n", encoding="utf-8")
    else:
        (payload_dir / "antigen.pdb").write_text("HEADER TEST\nEND\n", encoding="utf-8")

    public_spec = {
        "task_id": task_id,
        "task_family": family,
        "oracle_engine": oracle_engine,
        "candidate_key": cand_key,
        "max_bytes": 16384,
        "constraints": constraints,
        "objective": "objective",
        "direction": direction,
    }
    task_spec: dict = {
        "schema_version": 1,
        "task_id": task_id,
        "task_family": family,
        "oracle_engine": oracle_engine,
        "template_version": "1",
        "verifier_image": "bio-verifier-struct:v1" if is_struct else "bio-verifier-absolut:v1",
        "agent_image": "bio-agent:v1",
        "candidate_key": cand_key,
        "max_bytes": 16384,
        "constraints": constraints,
        "cpus": 4 if is_struct else 2,
        "memory_gb": 48 if is_struct else 8,
        "pids_limit": 512 if is_struct else 128,
        "scoring_profile": {
            "id": "score-struct-ipsae-v1" if is_struct else "score-absolut-energy-v1",
            "version": "1",
            "metric": "objective",
            "direction": direction,
            "public_fields": ["objective"],
        },
    }
    if timeout_sec is _UNSET:
        task_spec["timeout_sec"] = 300 if is_struct else 240
    elif timeout_sec is not None:
        task_spec["timeout_sec"] = timeout_sec

    if is_struct:
        task_spec["target_id"] = resolved_target_id
        task_spec["gpus"] = 1
        task_spec["vhh_check"] = family == "V"
        task_spec["construct"] = {"uniprot": "P00533", "span": "1-100", "sequence": "A" * 100, "copies": copies}
        public_spec["construct"] = dict(task_spec["construct"])
    else:
        task_spec["antigen_id"] = "1NSN_C"

    catalog_row: dict = {
        "task_id": task_id,
        "task_family": family,
        "oracle_engine": oracle_engine,
        "verifier_image": task_spec["verifier_image"],
        "agent_image": task_spec["agent_image"],
        "verification_level": "engineering_verified",
    }

    if include_neutral_meta:
        public_spec["candidate_format"] = "json"
        public_spec["failure_reasons"] = failure_reasons
        task_spec["target_group_id"] = resolved_group
        task_spec["split"] = resolved_split
        task_spec["candidate_format"] = "json"
        task_spec["verifier_entrypoint"] = (
            ["python3", "/opt/bench/grade_struct.py"]
            if is_struct
            else ["python3", "/opt/bench/ldm_grade.py"]
        )
        task_spec["asset_relpath"] = f"struct/{resolved_target_id}" if is_struct else "absolut/1NSN_C"
        task_spec["scoring_profile"]["failure_reasons"] = failure_reasons
        if is_struct:
            task_spec["model_revision"] = model_revision
        catalog_row["target_group_id"] = task_spec["target_group_id"]
        catalog_row["split"] = task_spec["split"]
        catalog_row["task_digest"] = "a" * 64

    (payload_dir / "public_spec.json").write_text(json.dumps(public_spec, indent=2), encoding="utf-8")
    (ver_dir / "task_spec.json").write_text(json.dumps(task_spec, indent=2), encoding="utf-8")
    return catalog_row


def test_import_bio_harbor_suite_all_families_and_no_double_inversion(tmp_path):
    suite_dir = tmp_path / "suite"
    assets_root = tmp_path / "assets"
    models_root = tmp_path / "models"
    (assets_root / "absolut" / "1NSN_C").mkdir(parents=True)
    (assets_root / "struct" / "egfr_ecd").mkdir(parents=True)
    (assets_root / "struct" / "pdcd1_ecd").mkdir(parents=True)
    (models_root / "esmfold2").mkdir(parents=True)

    rows = [
        _write_harbor_task(
            suite_dir, task_id="A0001", family="A", include_neutral_meta=True,
            target_group_id="lysozyme", split="train",
        ),
        _write_harbor_task(
            suite_dir, task_id="M0001", family="M", include_neutral_meta=True,
            target_group_id="egfr", split="train",
        ),
        _write_harbor_task(
            suite_dir, task_id="V0001", family="V", include_neutral_meta=True,
            target_group_id="pdcd1", split="eval",
        ),
    ]
    (suite_dir / "catalog.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    out_dir = tmp_path / "ldm_cases"
    imported = import_bio_harbor_suite(
        suite_dir,
        out_dir,
        assets_root=assets_root,
        models_root=models_root,
        gpu="4",
    )
    assert [p.name for p in imported] == ["A0001", "M0001", "V0001"]

    # Family A: minimize, fixed-length ProteinSequenceEncoder, CPU-only (no gpu), static RO mounts.
    case_a = CaseConfig.load(out_dir / "A0001")
    assert case_a.backend == "discovery_bench"
    assert case_a.metric == "objective"
    assert case_a.direction == "minimize"
    assert case_a.scorer["infra_exit_codes"] == [2]
    assert "gpu" not in case_a.scorer
    assert case_a.scorer["argv"][:2] == ["python3", "/opt/bench/ldm_grade.py"]
    assert case_a.bo["encoder"]["name"] == "ProteinSequenceEncoder"
    assert case_a.bo["encoder"]["params"]["mode"] == "fixed"
    assert case_a.bo["encoder"]["params"]["length"] == 11
    assert case_a.bo["gp"]["kernel"] == "additive_cat_matern52"
    assert case_a.metadata["target_group_id"] == "lysozyme"
    assert case_a.metadata["split"] == "train"
    assert case_a.metadata["task_digest"] == "a" * 64
    assert case_a.metadata["candidate_format"] == "json"
    assert case_a.metadata["asset_relpath"] == "absolut/1NSN_C"
    assert (case_a.root / "public" / "task.md").is_file()
    assert (case_a.root / "verifier" / "task_spec.json").is_file()
    assert not (case_a.root / "public" / "task_spec.json").exists()

    # Family M & V: maximize, variable-length ProteinSequenceEncoder, GPU mount + models mount.
    case_m = CaseConfig.load(out_dir / "M0001")
    assert case_m.direction == "maximize"
    assert case_m.scorer["gpu"] == "4"
    assert case_m.scorer["argv"][:2] == ["python3", "/opt/bench/grade_struct.py"]
    assert case_m.bo["encoder"]["version"] == "bio-harbor-m-varlen-v2"
    assert case_m.bo["encoder"]["params"] == {
        "mode": "variable_length",
        "representation": "spectrum_v2",
        "seq_key": "sequence",
        "min_length": 40,
        "max_length": 100,
    }
    assert case_m.bo["gp"]["kernel"] == "additive_tanimoto_matern52"
    assert case_m.metadata["model_revision"] == "rev-esmfold2-abc123"
    assert any(m["target"] == "/models/esmfold2" for m in case_m.scorer["static_ro_mounts"])

    case_v = CaseConfig.load(out_dir / "V0001")
    assert case_v.direction == "maximize"
    assert "invalid_vhh" in case_v.public["failure_reasons"]
    assert case_v.metadata["target_group_id"] == "pdcd1"
    assert case_v.metadata["split"] == "eval"
    assert case_v.bo["encoder"]["params"]["min_length"] == 100
    assert case_v.bo["encoder"]["params"]["max_length"] == 150

    # Verify r0_snapshot layout reconciliation and zero leakage of private task_spec.json.
    snap_dir = tmp_path / "snap_m"
    adapter_m = CaseAdapter(case_m)
    adapter_m.r0_snapshot(snap_dir)
    assert "Design a M candidate." in (snap_dir / "visible" / "task.md").read_text(encoding="utf-8")
    assert (snap_dir / "visible" / "public" / "target.fasta").is_file()
    assert not (snap_dir / "visible" / "public" / "task_spec.json").exists()

    # Verify no double-inversion: CaseAdapter GP fits raw objective with declared direction.
    adapter_a = CaseAdapter(case_a)
    obs_a = [
        {"status": "succeeded", "candidate": {"cdrh3": "A" * 11}, "metrics": {"objective": -95.0}},
        {"status": "succeeded", "candidate": {"cdrh3": "D" * 11}, "metrics": {"objective": -10.0}},
    ]
    adapter_a.fit_gp(obs_a)
    utilities_a = {o.candidate_id: o.scalar_score for o in adapter_a.selector.history}
    assert sorted(utilities_a.values()) == [10.0, 95.0]

    obs_m = [
        {"status": "succeeded", "candidate": {"sequence": "A" * 50}, "metrics": {"objective": 0.82}},
        {"status": "succeeded", "candidate": {"sequence": "D" * 50}, "metrics": {"objective": 0.15}},
    ]
    adapter_m.fit_gp(obs_m)
    utilities_m = {o.candidate_id: o.scalar_score for o in adapter_m.selector.history}
    assert sorted(utilities_m.values()) == [0.15, 0.82]


def test_import_bio_harbor_suite_rejects_cross_family_split_leakage(tmp_path):
    suite_dir = tmp_path / "leaking_suite"
    assets_root = tmp_path / "assets"
    (assets_root / "struct" / "egfr_ecd").mkdir(parents=True)
    rows = [
        _write_harbor_task(
            suite_dir, task_id="M0001", family="M", include_neutral_meta=True,
            target_group_id="egfr", split="train", target_id="egfr_ecd",
        ),
        _write_harbor_task(
            suite_dir, task_id="V0001", family="V", include_neutral_meta=True,
            target_group_id="egfr", split="eval", target_id="egfr_ecd",
        ),
    ]
    (suite_dir / "catalog.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    out_dir = tmp_path / "should_not_exist"
    with pytest.raises(ValueError, match="split leakage.*egfr"):
        import_bio_harbor_suite(suite_dir, out_dir, assets_root=assets_root)
    assert not out_dir.exists()


def test_import_bio_harbor_incremental_split_leakage_rejected_and_omitted_gpu(tmp_path):
    suite_m = tmp_path / "suite_m"
    suite_v = tmp_path / "suite_v"
    assets_root = tmp_path / "assets"
    (assets_root / "struct" / "egfr_ecd").mkdir(parents=True)

    _write_harbor_task(
        suite_m, task_id="M0001", family="M", include_neutral_meta=True,
        target_group_id="egfr", split="train", target_id="egfr_ecd",
    )
    _write_harbor_task(
        suite_v, task_id="V0001", family="V", include_neutral_meta=True,
        target_group_id="egfr", split="eval", target_id="egfr_ecd",
    )

    out_dir = tmp_path / "shared_cases"
    # First batch: M0001 (egfr, train), omitting gpu arg -> scorer.gpu must remain unset (no fake "0").
    m_dir = import_bio_harbor_task(suite_m, "M0001", out_dir, assets_root=assets_root)
    case_m = CaseConfig.load(m_dir)
    assert "gpu" not in case_m.scorer

    # Re-importing the same task_id M0001 (updating it) succeeds cleanly.
    import_bio_harbor_task(suite_m, "M0001", out_dir, assets_root=assets_root)

    # Second batch into the same out_dir: V0001 (egfr, eval) must fail via both task and suite APIs.
    with pytest.raises(ValueError, match="split leakage.*egfr"):
        import_bio_harbor_task(suite_v, "V0001", out_dir, assets_root=assets_root)
    assert not (out_dir / "V0001").exists()

    with pytest.raises(ValueError, match="split leakage.*egfr"):
        import_bio_harbor_suite(suite_v, out_dir, assets_root=assets_root)
    assert not (out_dir / "V0001").exists()


def test_importer_struct_timeout_fallbacks_monomer_vs_multimer(tmp_path):
    suite_dir = tmp_path / "timeout_suite"
    assets_root = tmp_path / "assets"
    (assets_root / "struct" / "egfr_ecd").mkdir(parents=True)
    (assets_root / "struct" / "tnf_trimer").mkdir(parents=True)

    _write_harbor_task(
        suite_dir, task_id="M0010", family="M", timeout_sec=None, copies=1, target_id="egfr_ecd"
    )
    _write_harbor_task(
        suite_dir, task_id="M0011", family="M", timeout_sec=None, copies=3, target_id="tnf_trimer"
    )

    out_dir = tmp_path / "cases_timeout"
    monomer = CaseConfig.load(import_bio_harbor_task(suite_dir, "M0010", out_dir, assets_root=assets_root))
    multimer = CaseConfig.load(import_bio_harbor_task(suite_dir, "M0011", out_dir, assets_root=assets_root))
    assert monomer.scorer["timeout_sec"] == 180
    assert multimer.scorer["timeout_sec"] == 300


def test_importer_fallbacks_without_optional_metadata_and_cli(tmp_path):
    suite_dir = tmp_path / "legacy_suite"
    assets_root = tmp_path / "assets"
    (assets_root / "absolut" / "1NSN_C").mkdir(parents=True)
    _write_harbor_task(suite_dir, task_id="A0002", family="A", include_neutral_meta=False)

    out_dir = tmp_path / "cases_single"
    case_dir = import_bio_harbor_task(suite_dir, "A0002", out_dir, assets_root=assets_root)
    case = CaseConfig.load(case_dir)
    assert case.case_id == "a0002"
    assert case.scorer["argv"][:2] == ["python3", "/opt/bench/ldm_grade.py"]
    assert case.metadata["asset_relpath"] == "absolut/1NSN_C"
    assert "target_group_id" not in case.metadata

    cli_out = tmp_path / "cases_cli"
    rc = importer_main([
        "--suite", str(suite_dir),
        "--out", str(cli_out),
        "--assets-root", str(assets_root),
        "--task-id", "A0002",
    ])
    assert rc == 0
    assert (cli_out / "A0002" / "case.yaml").is_file()


@pytest.mark.parametrize(
    ("gpu_val", "expected_flag"),
    [
        ("device=4", "device=4"),
        ("4", "device=4"),
        ("0", "device=0"),
        (4, "device=4"),
        ("all", "all"),
        (0, None),
        (None, None),
    ],
)
def test_local_docker_scorer_gpu_passthrough(monkeypatch, tmp_path, gpu_val, expected_flag):
    captured = []

    class _Proc:
        def wait(self, timeout=None):
            return 0

    def fake_popen(args, **kwargs):
        captured.append(args)
        return _Proc()

    monkeypatch.setattr(scorer_module.subprocess, "Popen", fake_popen)
    runner = LocalDockerScorer()
    resources = {"threads": 2, "memory_gb": 8}
    if gpu_val is not None:
        resources["gpu"] = gpu_val

    rc = runner.run(
        "bio-verifier-struct:v1",
        [(tmp_path, "/output", False)],
        ["python3", "/opt/bench/grade_struct.py"],
        30,
        {},
        resources=resources,
    )
    assert rc == 0
    argv = captured[-1]
    if expected_flag is None:
        assert "--gpus" not in argv
    else:
        idx = argv.index("--gpus")
        assert argv[idx + 1] == expected_flag


def test_db_evaluate_static_ro_mounts_gpu_and_scoped_infra_error(tmp_path):
    suite_dir = tmp_path / "suite"
    assets_root = tmp_path / "assets"
    models_root = tmp_path / "models"
    (assets_root / "struct" / "pdcd1_ecd").mkdir(parents=True)
    (models_root / "esmfold2").mkdir(parents=True)
    _write_harbor_task(suite_dir, task_id="V0002", family="V", include_neutral_meta=True)

    case_dir = import_bio_harbor_task(
        suite_dir, "V0002", tmp_path / "cases", assets_root=assets_root, models_root=models_root, gpu="3"
    )
    case = CaseConfig.load(case_dir)
    extra_mount = tmp_path / "extra_ro"
    extra_mount.mkdir()
    case.scorer["static_ro_mounts"].append([str(extra_mount), "/extra"])

    seen = {}

    class InspectScorer:
        supports_resources = True

        def __init__(self, *, rc=0, report=None):
            self.rc = rc
            self.report = report

        def descriptor(self, image):
            return {"runner": "inspect", "image": image}

        def run(self, image, mounts, command, seconds, env, *, resources=None):
            seen["mounts"] = mounts
            seen["resources"] = resources
            out_dir = mounts[1][0]
            if self.report is not None:
                (out_dir / "report.json").write_text(json.dumps(self.report), encoding="utf-8")
            return self.rc

    # 1. Normal succeeded evaluation checks static RO mounts and GPU resource passthrough.
    pub, _ = db_evaluate(
        case,
        InspectScorer(rc=0, report={"status": "succeeded", "metrics": {"objective": 0.71}}),
        {"sequence": "A" * 120},
    )
    assert pub == {"status": "succeeded", "reason": None, "metrics": {"objective": 0.71}}
    assert seen["resources"]["gpu"] == "3"
    mount_targets = {target: ro for _, target, ro in seen["mounts"]}
    assert mount_targets["/assets/current"] is True
    assert mount_targets["/verifier/task_spec.json"] is True
    assert mount_targets["/models/esmfold2"] is True
    assert mount_targets["/extra"] is True

    # 2. invalid_vhh maps cleanly to reason="invalid_vhh" when configured.
    pub_vhh, _ = db_evaluate(
        case,
        InspectScorer(rc=0, report={"status": "invalid_vhh", "metrics": {}}),
        {"sequence": "A" * 120},
    )
    assert pub_vhh == {"status": "invalid_vhh", "reason": "invalid_vhh", "metrics": {}}

    # 3. Scoped infra_exit_codes: rc=2 raises ScorerInfraError(ambiguous=False).
    with pytest.raises(ScorerInfraError) as exc_info:
        db_evaluate(
            case,
            InspectScorer(rc=2, report={"status": "infra_error", "metrics": {}, "error": "oom"}),
            {"sequence": "A" * 120},
        )
    assert exc_info.value.ambiguous is False
    assert "infra/abnormal code 2" in str(exc_info.value)

    # 4. Scoped infra_exit_codes also catches receipt status == "infra_error" even if rc == 0.
    with pytest.raises(ScorerInfraError) as exc_info2:
        db_evaluate(
            case,
            InspectScorer(rc=0, report={"status": "infra_error", "metrics": {}, "error": "corrupt asset"}),
            {"sequence": "A" * 120},
        )
    assert exc_info2.value.ambiguous is False

    # 5. H6a/H6b contract: even when infra_exit_codes is unset/empty, missing report.json
    # and status="infra_error" must raise ScorerInfraError rather than settling as 0.0.
    db36_case = CaseConfig.load("d689")
    assert not db36_case.scorer.get("infra_exit_codes")
    with pytest.raises(ScorerInfraError, match="without writing report.json"):
        db_evaluate(db36_case, InspectScorer(rc=2, report=None), {"x": 1})

    with pytest.raises(ScorerInfraError, match="infra_error"):
        db_evaluate(
            db36_case,
            InspectScorer(rc=0, report={"status": "infra_error", "metrics": {}}),
            {"x": 1},
        )


def _write_v8_task(
    suite_dir: Path,
    *,
    task_id: str,
    family: str,
    target_group_id: str,
    split: str,
    asset_relpath: str,
    task_spec_extra: dict[str, Any] | None = None,
    public_spec_override: dict[str, Any] | None = None,
    include_tools_md: bool = False,
) -> None:
    oracle_engine = "struct" if family in ("M", "V") else ("vina" if family == "S" else "absolut")
    _write_harbor_task(
        suite_dir,
        task_id=task_id,
        family="A" if family == "S" else family,
        target_group_id=target_group_id,
        split=split,
    )
    task_dir = suite_dir / "tasks" / task_id
    payload_dir = task_dir / "environment" / "payload"
    if not include_tools_md and (payload_dir / "TOOLS.md").exists():
        (payload_dir / "TOOLS.md").unlink()
    ts_path = task_dir / "tests" / "verifier_env" / "task_spec.json"
    ts = json.loads(ts_path.read_text(encoding="utf-8"))
    ts["task_family"] = family
    ts["oracle_engine"] = oracle_engine
    ts["asset_relpath"] = asset_relpath
    if task_spec_extra:
        ts.update(task_spec_extra)
    ts_path.write_text(json.dumps(ts), encoding="utf-8")
    if public_spec_override is not None:
        (payload_dir / "public_spec.json").write_text(json.dumps(public_spec_override), encoding="utf-8")


def test_v8_multifamily_import_governance_policy_v5_and_v2_contract(tmp_path):
    suite_root = tmp_path / "v8_suite"
    assets_root = tmp_path / "bio_assets"
    models_root = tmp_path / "models"
    (models_root / "esmfold2").mkdir(parents=True)
    out_dir = tmp_path / "out_cases"

    # Family A (EXT_*) with policy v5, constraints, and opt-in v2 reward contract
    a_ext_dir = suite_root / "absolut"
    (assets_root / "absolut" / "EXT_DEMO_A").mkdir(parents=True)
    _write_v8_task(
        a_ext_dir,
        task_id="A0095",
        family="A",
        target_group_id="ext_demo",
        split="train",
        asset_relpath="absolut/EXT_DEMO_A",
        task_spec_extra={
            "antigen_id": "EXT_DEMO_A",
            "antigen_def_sha256": "a" * 64,
            "verifier_image_id": "sha256:" + "1" * 64,
            "scientific_status": "engineering",
            "homology_cluster_id": "cluster_001",
            "constraints": {
                "length": 11,
                "max_cysteine": 1,
                "max_aromatic": 2,
                "max_hydrophobic_run": 4,
                "net_charge_range": [-1.0, 2.0],
                "forbid_regex": ["N[^P][ST]"],
            },
            "scoring_profile": {
                "id": "score-absolut-v2",
                "version": "2",
                "reward_contract_version": 2,
                "invalid_reward": -0.25,
                "metric": "objective",
                "direction": "maximize",
                "public_fields": ["objective"],
                "failure_reasons": ["invalid_candidate", "infra_error"],
            },
        },
        public_spec_override={
            "task_id": "A0095",
            "task_family": "A",
            "split": "train",
            "target_group_id": "ext_demo",
            "scientific_status": "engineering",
            "candidate_format": "json",
            "candidate_key": "cdrh3",
            "max_bytes": 16384,
            "direction": "maximize",
            "public_structure_mode": "sequence_only",
            "public_files": ["public_spec.json", "check_submission.py"],
        },
        include_tools_md=False,
    )
    (a_ext_dir / "MANIFEST.json").write_text(json.dumps({"public_policy_version": 5}), encoding="utf-8")

    # Family M: one eligible train, one quarantined train, one calibration_pending eval
    m_dir = suite_root / "minibinder"
    (assets_root / "struct" / "demo_m").mkdir(parents=True)
    for tid, grp, sp, sci in (
        ("M0003", "m_elig", "train", "engineering"),
        ("M0001", "m_quar", "train", "quarantined"),
        ("M0099", "m_pend", "eval", "calibration_pending"),
    ):
        _write_v8_task(
            m_dir,
            task_id=tid,
            family="M",
            target_group_id=grp,
            split=sp,
            asset_relpath="struct/demo_m",
            task_spec_extra={
                "target_id": "demo_m",
                "scientific_status": sci,
                "cpus": 8,
            },
            public_spec_override={
                "task_id": tid,
                "task_family": "M",
                "split": sp,
                "target_group_id": grp,
                "scientific_status": sci,
                "candidate_format": "json",
                "candidate_key": "sequence",
                "max_bytes": 16384,
                "direction": "maximize",
                "public_structure_mode": "sequence_only",
                "public_files": ["public_spec.json", "check_submission.py"],
            },
            include_tools_md=False,
        )
    (m_dir / "MANIFEST.json").write_text(json.dumps({"public_policy_version": 5}), encoding="utf-8")

    # Dock S pilot directory MUST be ignored by default
    dock_dir = suite_root / "dock"
    _write_v8_task(
        dock_dir,
        task_id="S0001",
        family="S",
        target_group_id="s_pilot",
        split="train",
        asset_relpath="dock/S0001",
        task_spec_extra={"production_eligible": False, "scientific_status": "engineering"},
        include_tools_md=False,
    )

    # Default import excludes quarantined, calibration_pending, and dock/
    imported = import_bio_harbor_suite(
        suite_root, out_dir, assets_root=assets_root, models_root=models_root, gpu="4"
    )
    assert sorted(p.name for p in imported) == ["A0095", "M0003"]

    case_a = CaseConfig.load(out_dir / "A0095")
    assert case_a.direction == "maximize"
    assert case_a.metadata["reward_contract_version"] == 2
    assert case_a.metadata["invalid_reward"] == -0.25
    assert case_a.metadata["antigen_def_sha256"] == "a" * 64
    assert case_a.metadata["public_policy_version"] == 5
    assert case_a.metadata["homology_cluster_id"] == "cluster_001"
    assert case_a.metadata["verifier_image_id"] == "sha256:" + "1" * 64
    assert case_a.bo["encoder"]["params"]["max_cysteine"] == 1
    assert case_a.bo["encoder"]["params"]["forbid_regex"] == ["N[^P][ST]"]
    assert case_a.public["files"] == ["check_submission.py", "public_spec.json"]
    assert not (out_dir / "A0095" / "public" / "antigen.pdb").exists()

    # Split filter
    train_cases = import_bio_harbor_suite(
        suite_root,
        tmp_path / "out_train",
        assets_root=assets_root,
        models_root=models_root,
        split="train",
        include_quarantined=True,
    )
    assert sorted(p.name for p in train_cases) == ["A0095", "M0001", "M0003"]

    # Explicit include_quarantined + include_calibration_pending brings all 4 A/M/V (still excluding dock/)
    all_amv = import_bio_harbor_suite(
        suite_root,
        tmp_path / "out_all",
        assets_root=assets_root,
        models_root=models_root,
        include_quarantined=True,
        include_calibration_pending=True,
    )
    assert sorted(p.name for p in all_amv) == ["A0095", "M0001", "M0003", "M0099"]

    # Resolve case IDs from generated/ and bio_harbor/ dirs
    gen_dir = tmp_path / "cases_root" / "generated" / "A0095"
    gen_dir.mkdir(parents=True)
    (gen_dir / "case.yaml").write_text((out_dir / "A0095" / "case.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    assert resolve_case_config_path("a0095", cases_dir=tmp_path / "cases_root") == gen_dir / "case.yaml"


def test_v8_policy_v5_rejects_tools_md_antigen_def_and_bad_scientific_status(tmp_path):
    suite_dir = tmp_path / "bad_v5"
    assets_root = tmp_path / "assets"
    (assets_root / "absolut" / "EXT_BAD").mkdir(parents=True)
    _write_v8_task(
        suite_dir,
        task_id="A0100",
        family="A",
        target_group_id="g_bad",
        split="train",
        asset_relpath="absolut/EXT_BAD",
        include_tools_md=True,
    )
    (suite_dir / "MANIFEST.json").write_text(json.dumps({"public_policy_version": 5}), encoding="utf-8")
    with pytest.raises(ValueError, match="TOOLS\\.md is forbidden"):
        import_bio_harbor_task(suite_dir, "A0100", tmp_path / "out1", assets_root=assets_root)

    # antigen_def.txt inside payload must always be rejected
    payload_dir = suite_dir / "tasks" / "A0100" / "environment" / "payload"
    (payload_dir / "TOOLS.md").unlink()
    (payload_dir / "antigen_def.txt").write_text("schema_version=1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="forbidden private file"):
        import_bio_harbor_task(suite_dir, "A0100", tmp_path / "out2", assets_root=assets_root)

    # Unknown scientific_status rejected fail-closed
    (payload_dir / "antigen_def.txt").unlink()
    ts_path = suite_dir / "tasks" / "A0100" / "tests" / "verifier_env" / "task_spec.json"
    ts = json.loads(ts_path.read_text(encoding="utf-8"))
    ts["scientific_status"] = "mystery_status"
    ts_path.write_text(json.dumps(ts), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown scientific_status"):
        import_bio_harbor_task(suite_dir, "A0100", tmp_path / "out3", assets_root=assets_root)


def test_v8_multifamily_cross_split_leakage_detected(tmp_path):
    suite_root = tmp_path / "leak_v8"
    assets_root = tmp_path / "assets"
    (assets_root / "absolut" / "1N8Z_C").mkdir(parents=True)
    (assets_root / "struct" / "her2").mkdir(parents=True)
    _write_v8_task(
        suite_root / "absolut",
        task_id="A0001",
        family="A",
        target_group_id="shared_her2",
        split="train",
        asset_relpath="absolut/1N8Z_C",
    )
    _write_v8_task(
        suite_root / "minibinder",
        task_id="M0010",
        family="M",
        target_group_id="shared_her2",
        split="eval",
        asset_relpath="struct/her2",
    )
    with pytest.raises(ValueError, match="cross-family train/eval split leakage"):
        import_bio_harbor_suite(suite_root, tmp_path / "out", assets_root=assets_root)


def test_importer_agent_image_manifests_and_world_readable_perms(tmp_path):
    suite_root = tmp_path / "suite_v8"
    assets_root = tmp_path / "assets"
    models_root = tmp_path / "models"
    (assets_root / "absolut" / "1N8Z_C").mkdir(parents=True)
    (assets_root / "struct" / "egfr").mkdir(parents=True)
    (assets_root / "struct" / "pdcd1").mkdir(parents=True)
    (models_root / "esmfold2").mkdir(parents=True)

    _write_v8_task(
        suite_root / "absolut",
        task_id="A0001",
        family="A",
        target_group_id="g_a",
        split="train",
        asset_relpath="absolut/1N8Z_C",
    )
    _write_v8_task(
        suite_root / "minibinder",
        task_id="M0003",
        family="M",
        target_group_id="g_m",
        split="train",
        asset_relpath="struct/egfr",
    )
    _write_v8_task(
        suite_root / "vhh",
        task_id="V0001",
        family="V",
        target_group_id="g_v",
        split="eval",
        asset_relpath="struct/pdcd1",
    )

    out_dir = tmp_path / "cases_out"
    rc = importer_main([
        "--suite", str(suite_root),
        "--out", str(out_dir),
        "--assets-root", str(assets_root),
        "--models-root", str(models_root),
        "--agent-image", "ldmrl-bio-agent:v1",
        "--rounds", "4",
        "--leaves", "2",
        "--submit-max", "8",
        "--pool-size", "32",
        "--selector-k", "8",
        "--write-manifests",
    ])
    assert rc == 0

    case_a = CaseConfig.load(out_dir / "A0001", m=2)
    assert case_a.images["agent"] == "ldmrl-bio-agent:v1"
    assert case_a.campaign == {"rounds": 4, "leaves": 2}
    assert case_a.candidate["submit_max"] == 8
    assert (case_a.root / "verifier" / "task_spec.json").stat().st_mode & 0o444 == 0o444
    assert (case_a.root / "verifier").stat().st_mode & 0o555 == 0o555

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["total"] == 3
    assert manifest["splits"] == {"train": 2, "eval": 1}
    assert manifest["families"] == {"A": 1, "M": 1, "V": 1}
    train_lines = (out_dir / "train_cases.txt").read_text(encoding="utf-8").splitlines()
    eval_lines = (out_dir / "eval_cases.txt").read_text(encoding="utf-8").splitlines()
    assert len(train_lines) == 2 and len(eval_lines) == 1


def test_cli_cases_file_parsing(tmp_path):
    from ldm_rl.cli import _load_cases_file

    sub_case = tmp_path / "A0001" / "case.yaml"
    sub_case.parent.mkdir(parents=True)
    sub_case.write_text("case_id: a0001\n", encoding="utf-8")
    manifest = tmp_path / "cases.txt"
    manifest.write_text(
        "# comment\n\nA0001/case.yaml\n/abs/path/M0003/case.yaml\n",
        encoding="utf-8",
    )
    loaded = _load_cases_file(manifest)
    assert loaded == [sub_case, Path("/abs/path/M0003/case.yaml")]


def test_fake_campaign_synthetic_bio_harbor_candidates(tmp_path):
    from ldm_rl.testing.fake_campaign import synthetic_db_candidate

    suite_root = tmp_path / "suite_fake"
    assets_root = tmp_path / "assets"
    models_root = tmp_path / "models"
    (assets_root / "absolut" / "1N8Z_C").mkdir(parents=True)
    (assets_root / "struct" / "egfr").mkdir(parents=True)
    (assets_root / "struct" / "pdcd1").mkdir(parents=True)
    (models_root / "esmfold2").mkdir(parents=True)

    _write_v8_task(
        suite_root / "absolut",
        task_id="A0001",
        family="A",
        target_group_id="g_a",
        split="train",
        asset_relpath="absolut/1N8Z_C",
        task_spec_extra={
            "constraints": {
                "length": 11,
                "max_cysteine": 1,
                "max_hydrophobic_run": 4,
                "max_aromatic": 2,
                "net_charge_range": [-1.0, 2.0],
                "forbid_regex": ["N[^P][ST]"],
            },
        },
    )
    _write_v8_task(
        suite_root / "minibinder",
        task_id="M0003",
        family="M",
        target_group_id="g_m",
        split="train",
        asset_relpath="struct/egfr",
    )
    _write_v8_task(
        suite_root / "vhh",
        task_id="V0001",
        family="V",
        target_group_id="g_v",
        split="eval",
        asset_relpath="struct/pdcd1",
    )

    out_dir = tmp_path / "cases_fake"
    import_bio_harbor_suite(suite_root, out_dir, assets_root=assets_root, models_root=models_root)
    for tid in ("A0001", "M0003", "V0001"):
        case = CaseConfig.load(out_dir / tid, m=2)
        adapter = CaseAdapter(case)
        c0 = synthetic_db_candidate(case, 0)
        c1 = synthetic_db_candidate(case, 1)
        assert c0 != c1
        for cand in (c0, c1):
            p = tmp_path / f"{tid}.json"
            p.write_text(json.dumps(cand), encoding="utf-8")
            adm = adapter.admit([p], [])
            assert adm[0]["reason"] is None, (tid, cand, adm)
            assert adapter.encode([p]).shape == (1, adapter.encoder.dimension)
        if tid == "V0001":
            seq = c0["sequence"]
            assert seq.startswith("QVQLVESGGGLVQAGGSLRLSCAAS")
            assert seq.endswith("WGQGTQVTVSS")
            assert 100 <= len(seq) <= 150


def test_db_evaluate_routing_scorer_chmods_mounts_for_local_docker(monkeypatch, tmp_path):
    suite_dir = tmp_path / "suite_perm"
    assets_root = tmp_path / "assets"
    (assets_root / "absolut" / "1N8Z_C").mkdir(parents=True)
    _write_v8_task(
        suite_dir,
        task_id="A0001",
        family="A",
        target_group_id="g_a",
        split="train",
        asset_relpath="absolut/1N8Z_C",
    )
    case_dir = import_bio_harbor_task(suite_dir, "A0001", tmp_path / "cases", assets_root=assets_root)
    case = CaseConfig.load(case_dir, m=2)

    observed_modes: dict[str, int] = {}
    local_runner = LocalDockerScorer()

    def fake_run(image, mounts, command, seconds, env, *, resources=None):
        cand_path = mounts[0][0]
        out_dir = mounts[1][0]
        observed_modes["root"] = cand_path.parent.stat().st_mode & 0o777
        observed_modes["cand"] = cand_path.stat().st_mode & 0o777
        observed_modes["out"] = out_dir.stat().st_mode & 0o777
        (out_dir / "report.json").write_text(
            json.dumps({"status": "succeeded", "metrics": {"objective": -42.5}}),
            encoding="utf-8",
        )
        return 0

    monkeypatch.setattr(local_runner, "run", fake_run)

    class DummyWorker:
        def run(self, *args, **kwargs):
            raise AssertionError("CPU A-family task must not hit GPU struct pool")

        def close(self):
            pass

    pool = ResidentScorerPool(gpus=["4"], image="bio-verifier-struct:v1", workers=[DummyWorker()])
    routed = RoutingScorerRunner(local_runner, pool)
    assert routed.needs_world_accessible_mounts is True

    pub, _ = db_evaluate(case, routed, {"cdrh3": "GQPSTGQPSTG"})
    assert pub["status"] == "succeeded"
    assert observed_modes == {"root": 0o755, "cand": 0o644, "out": 0o777}
    pool.close()


def test_importer_symlinks_incremental_leak_and_governance(tmp_path):
    assets_root = tmp_path / "assets"
    (assets_root / "absolut" / "1N8Z_C").mkdir(parents=True)
    (assets_root / "struct" / "her2").mkdir(parents=True)

    # HIGH #1: reject symlinked instruction.md and task_spec.json
    sym_suite = tmp_path / "sym_suite"
    _write_v8_task(
        sym_suite,
        task_id="A0001",
        family="A",
        target_group_id="g_sym",
        split="train",
        asset_relpath="absolut/1N8Z_C",
    )
    inst = sym_suite / "tasks" / "A0001" / "instruction.md"
    spec = sym_suite / "tasks" / "A0001" / "tests" / "verifier_env" / "task_spec.json"
    inst.unlink()
    inst.symlink_to(spec)
    with pytest.raises(ValueError, match="symlink forbidden"):
        import_bio_harbor_task(sym_suite, "A0001", tmp_path / "sym_out1", assets_root=assets_root)

    sym_suite2 = tmp_path / "sym_suite2"
    _write_v8_task(
        sym_suite2,
        task_id="A0002",
        family="A",
        target_group_id="g_sym2",
        split="train",
        asset_relpath="absolut/1N8Z_C",
    )
    real_spec = tmp_path / "external_spec.json"
    spec2 = sym_suite2 / "tasks" / "A0002" / "tests" / "verifier_env" / "task_spec.json"
    real_spec.write_text(spec2.read_text(encoding="utf-8"), encoding="utf-8")
    spec2.unlink()
    spec2.symlink_to(real_spec)
    with pytest.raises(ValueError, match="symlink forbidden"):
        import_bio_harbor_task(sym_suite2, "A0002", tmp_path / "sym_out2", assets_root=assets_root)

    # HIGH #2: incremental cross-split leakage when updated A task is filtered out as quarantined
    out_inc = tmp_path / "inc_out"
    old_suite = tmp_path / "old_suite"
    _write_v8_task(
        old_suite,
        task_id="A0010",
        family="A",
        target_group_id="shared_g",
        split="train",
        asset_relpath="absolut/1N8Z_C",
    )
    import_bio_harbor_suite(old_suite, out_inc, assets_root=assets_root)

    new_suite = tmp_path / "new_suite"
    _write_v8_task(
        new_suite / "absolut",
        task_id="A0010",
        family="A",
        target_group_id="shared_g",
        split="eval",
        asset_relpath="absolut/1N8Z_C",
        task_spec_extra={"scientific_status": "quarantined"},
        public_spec_override={
            "task_id": "A0010",
            "task_family": "A",
            "split": "eval",
            "target_group_id": "shared_g",
            "scientific_status": "quarantined",
            "candidate_format": "json",
            "candidate_key": "cdrh3",
            "max_bytes": 16384,
            "direction": "minimize",
        },
    )
    _write_v8_task(
        new_suite / "minibinder",
        task_id="M0010",
        family="M",
        target_group_id="shared_g",
        split="eval",
        asset_relpath="struct/her2",
    )
    with pytest.raises(ValueError, match="split leakage.*shared_g"):
        import_bio_harbor_suite(new_suite, out_inc, assets_root=assets_root, split="eval")

    # MEDIUM #1: explicit task_ids respect quarantined filter and CLI --split
    quar_only = import_bio_harbor_suite(
        new_suite,
        tmp_path / "gov_out",
        assets_root=assets_root,
        task_ids=["A0010"],
    )
    assert quar_only == []
    cli_split_rc = importer_main([
        "--suite", str(new_suite / "absolut"),
        "--out", str(tmp_path / "cli_split_out"),
        "--assets-root", str(assets_root),
        "--task-id", "A0010",
        "--split", "train",
        "--include-quarantined",
    ])
    assert cli_split_rc == 0
    assert not (tmp_path / "cli_split_out" / "A0010").exists()


def test_importer_symlink_split_case_sensitivity_and_task_id_match(tmp_path):
    assets_root = tmp_path / "assets"
    (assets_root / "absolut" / "1N8Z_C").mkdir(parents=True)
    (assets_root / "struct" / "her2").mkdir(parents=True)

    # HIGH #1 residual: suite split validation rejects symlinked task_spec.json before reading it
    sym_suite = tmp_path / "sym_suite_r2"
    _write_v8_task(
        sym_suite,
        task_id="A0001",
        family="A",
        target_group_id="g_sym",
        split="train",
        asset_relpath="absolut/1N8Z_C",
    )
    spec_path = sym_suite / "tasks" / "A0001" / "tests" / "verifier_env" / "task_spec.json"
    huge_target = tmp_path / "target.json"
    huge_target.write_text("{}", encoding="utf-8")
    spec_path.unlink()
    spec_path.symlink_to(huge_target)
    with pytest.raises(ValueError, match="symlink forbidden"):
        import_bio_harbor_suite(sym_suite, tmp_path / "sym_out_r2", assets_root=assets_root)

    # HIGH #2 residual: case-sensitive directory exclusion catches A0010 (train) vs a0010 (eval)
    out_case = tmp_path / "case_out"
    old_suite = tmp_path / "old_case_suite"
    _write_v8_task(
        old_suite,
        task_id="A0010",
        family="A",
        target_group_id="case_g",
        split="train",
        asset_relpath="absolut/1N8Z_C",
    )
    import_bio_harbor_suite(old_suite, out_case, assets_root=assets_root)

    new_case_suite = tmp_path / "new_case_suite"
    _write_v8_task(
        new_case_suite,
        task_id="a0010",
        family="A",
        target_group_id="case_g",
        split="eval",
        asset_relpath="absolut/1N8Z_C",
    )
    with pytest.raises(ValueError, match="split leakage.*case_g"):
        import_bio_harbor_suite(new_case_suite, out_case, assets_root=assets_root)

    # task_spec.task_id mismatch with directory name rejected
    mismatch_suite = tmp_path / "mismatch_suite"
    _write_v8_task(
        mismatch_suite,
        task_id="A0010",
        family="A",
        target_group_id="case_g",
        split="eval",
        asset_relpath="absolut/1N8Z_C",
        task_spec_extra={"task_id": "a0010"},
    )
    with pytest.raises(ValueError, match="does not match task directory"):
        import_bio_harbor_suite(mismatch_suite, out_case, assets_root=assets_root)


def test_importer_security_and_governance_regressions(tmp_path):
    assets_root = tmp_path / "assets"
    models_root = tmp_path / "models"
    (assets_root / "absolut" / "1N8Z_C").mkdir(parents=True)
    (assets_root / "struct" / "demo_m").mkdir(parents=True)
    (models_root / "esmfold2").mkdir(parents=True)

    # H1: symlinked ancestor directories (verifier_env/ and environment/payload/) rejected
    anc_suite = tmp_path / "anc_suite"
    _write_v8_task(
        anc_suite,
        task_id="A0001",
        family="A",
        target_group_id="g_anc",
        split="train",
        asset_relpath="absolut/1N8Z_C",
    )
    real_ver = tmp_path / "real_ver"
    ver_dir = anc_suite / "tasks" / "A0001" / "tests" / "verifier_env"
    ver_dir.rename(real_ver)
    ver_dir.symlink_to(real_ver)
    with pytest.raises(ValueError, match="symlink forbidden"):
        import_bio_harbor_suite(anc_suite, tmp_path / "anc_out1", assets_root=assets_root)

    anc_suite2 = tmp_path / "anc_suite2"
    _write_v8_task(
        anc_suite2,
        task_id="A0002",
        family="A",
        target_group_id="g_anc2",
        split="train",
        asset_relpath="absolut/1N8Z_C",
    )
    real_pay = tmp_path / "real_pay"
    pay_dir = anc_suite2 / "tasks" / "A0002" / "environment" / "payload"
    pay_dir.rename(real_pay)
    pay_dir.symlink_to(real_pay)
    with pytest.raises(ValueError, match="symlink forbidden"):
        import_bio_harbor_task(anc_suite2, "A0002", tmp_path / "anc_out2", assets_root=assets_root)

    # H2: traversal task_id and asset_relpath rejected
    with pytest.raises(ValueError, match="single path component"):
        import_bio_harbor_task(anc_suite2, "../escape", tmp_path / "esc_out", assets_root=assets_root)

    trav_suite = tmp_path / "trav_suite"
    _write_v8_task(
        trav_suite,
        task_id="A0003",
        family="A",
        target_group_id="g_trav",
        split="train",
        asset_relpath="../outside",
    )
    with pytest.raises(ValueError, match="safe relative path"):
        import_bio_harbor_task(trav_suite, "A0003", tmp_path / "trav_out", assets_root=assets_root)

    # H3: public_files allowlist excludes undeclared files & destination symlink rejected on reimport
    pub_suite = tmp_path / "pub_suite"
    _write_v8_task(
        pub_suite,
        task_id="A0004",
        family="A",
        target_group_id="g_pub",
        split="train",
        asset_relpath="absolut/1N8Z_C",
        public_spec_override={
            "task_id": "A0004",
            "task_family": "A",
            "split": "train",
            "target_group_id": "g_pub",
            "candidate_format": "json",
            "candidate_key": "cdrh3",
            "max_bytes": 16384,
            "direction": "minimize",
            "public_files": ["public_spec.json", "check_submission.py"],
        },
    )
    (pub_suite / "tasks" / "A0004" / "environment" / "payload" / "private_notes.txt").write_text(
        "secret", encoding="utf-8"
    )
    pub_out = tmp_path / "pub_out"
    case_dir = import_bio_harbor_task(pub_suite, "A0004", pub_out, assets_root=assets_root)
    assert not (case_dir / "public" / "private_notes.txt").exists()
    assert sorted(p.name for p in (case_dir / "public").iterdir()) == [
        "check_submission.py",
        "public_spec.json",
        "task.md",
    ]
    leak_link = case_dir / "public" / "public_spec.json"
    leak_link.unlink()
    leak_link.symlink_to(case_dir / "verifier" / "task_spec.json")
    with pytest.raises(ValueError, match="symlink forbidden"):
        import_bio_harbor_task(pub_suite, "A0004", pub_out, assets_root=assets_root)

    # H4: agent_image == verifier_image rejected
    same_img_suite = tmp_path / "same_img_suite"
    _write_v8_task(
        same_img_suite,
        task_id="A0005",
        family="A",
        target_group_id="g_img",
        split="train",
        asset_relpath="absolut/1N8Z_C",
        task_spec_extra={"agent_image": "bio-verifier-absolut:v1"},
    )
    with pytest.raises(ValueError, match="must be distinct from verifier image"):
        import_bio_harbor_task(same_img_suite, "A0005", tmp_path / "same_out", assets_root=assets_root)

    # H5: whitespace task_id, empty target_group_id vs catalog, and explicit task_ids on leaky suite
    with pytest.raises(ValueError, match="whitespace"):
        import_bio_harbor_task(pub_suite, "A0004 ", tmp_path / "ws_out", assets_root=assets_root)

    empty_grp_suite = tmp_path / "empty_grp_suite"
    _write_v8_task(
        empty_grp_suite,
        task_id="A0006",
        family="A",
        target_group_id="g_real",
        split="train",
        asset_relpath="absolut/1N8Z_C",
        task_spec_extra={"target_group_id": ""},
    )
    (empty_grp_suite / "catalog.jsonl").write_text(
        json.dumps({"task_id": "A0006", "target_group_id": "g_real", "split": "train"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="inconsistent target_group_id"):
        import_bio_harbor_task(empty_grp_suite, "A0006", tmp_path / "eg_out", assets_root=assets_root)

    leaky_suite = tmp_path / "leaky_suite"
    _write_v8_task(leaky_suite, task_id="A0010", family="A", target_group_id="leak_g", split="train", asset_relpath="absolut/1N8Z_C")
    _write_v8_task(leaky_suite, task_id="A0011", family="A", target_group_id="leak_g", split="eval", asset_relpath="absolut/1N8Z_C")
    with pytest.raises(ValueError, match="split leakage.*leak_g"):
        import_bio_harbor_suite(leaky_suite, tmp_path / "leak_out", assets_root=assets_root, task_ids=["A0010"])

    # M5: missing task_spec.task_id and conflicting production_eligible rejected
    miss_id_suite = tmp_path / "miss_id_suite"
    _write_v8_task(miss_id_suite, task_id="A0020", family="A", target_group_id="g_mid", split="train", asset_relpath="absolut/1N8Z_C")
    ts_p = miss_id_suite / "tasks" / "A0020" / "tests" / "verifier_env" / "task_spec.json"
    ts_doc = json.loads(ts_p.read_text(encoding="utf-8"))
    del ts_doc["task_id"]
    ts_p.write_text(json.dumps(ts_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="missing or invalid task_spec.task_id"):
        import_bio_harbor_task(miss_id_suite, "A0020", tmp_path / "mid_out", assets_root=assets_root)

    conflict_prod_suite = tmp_path / "conflict_prod_suite"
    _write_v8_task(
        conflict_prod_suite,
        task_id="A0021",
        family="A",
        target_group_id="g_prod",
        split="train",
        asset_relpath="absolut/1N8Z_C",
        task_spec_extra={"production_eligible": True},
    )
    (conflict_prod_suite / "catalog.jsonl").write_text(
        json.dumps({"task_id": "A0021", "target_group_id": "g_prod", "split": "train", "production_eligible": False}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="inconsistent production_eligible"):
        import_bio_harbor_suite(conflict_prod_suite, tmp_path / "prod_out", assets_root=assets_root)

    # M6 & M7: variable-length tasks forward developability constraints and V-family sets scaffold='vhh'
    varlen_suite = tmp_path / "varlen_suite"
    _write_v8_task(
        varlen_suite,
        task_id="V0009",
        family="V",
        target_group_id="g_v9",
        split="eval",
        asset_relpath="struct/demo_m",
        task_spec_extra={
            "constraints": {
                "min_length": 110,
                "max_length": 140,
                "max_cysteine": 2,
                "forbid_regex": ["N[^P][ST]"],
            }
        },
    )
    v_dir = import_bio_harbor_task(
        varlen_suite, "V0009", tmp_path / "varlen_out", assets_root=assets_root, models_root=models_root
    )
    v_case = CaseConfig.load(v_dir, m=2)
    assert v_case.bo["encoder"]["params"]["max_cysteine"] == 2
    assert v_case.bo["encoder"]["params"]["forbid_regex"] == ["N[^P][ST]"]
    assert v_case.metadata["scaffold"] == "vhh"

    # Explicit public_files: null rejected instead of falling back to unrestricted copy
    null_pub_suite = tmp_path / "null_pub_suite"
    _write_v8_task(
        null_pub_suite,
        task_id="A0030",
        family="A",
        target_group_id="g_null_pub",
        split="train",
        asset_relpath="absolut/1N8Z_C",
        public_spec_override={
            "task_id": "A0030",
            "task_family": "A",
            "split": "train",
            "target_group_id": "g_null_pub",
            "candidate_format": "json",
            "candidate_key": "cdrh3",
            "max_bytes": 16384,
            "direction": "minimize",
            "public_files": None,
        },
    )
    with pytest.raises(ValueError, match="invalid public_spec.public_files"):
        import_bio_harbor_task(null_pub_suite, "A0030", tmp_path / "null_pub_out", assets_root=assets_root)

    # Duplicate task_id in catalog.jsonl rejected
    dup_cat_suite = tmp_path / "dup_cat_suite"
    _write_v8_task(dup_cat_suite, task_id="A0031", family="A", target_group_id="g_dup", split="train", asset_relpath="absolut/1N8Z_C")
    (dup_cat_suite / "catalog.jsonl").write_text(
        json.dumps({"task_id": "A0031", "production_eligible": False}) + "\n"
        + json.dumps({"task_id": "A0031", "production_eligible": True}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate task_id"):
        import_bio_harbor_suite(dup_cat_suite, tmp_path / "dup_cat_out", assets_root=assets_root)

    # Missing task_spec.json in catalog-listed task fails closed even when task_ids omits it
    miss_cat_suite = tmp_path / "miss_cat_suite"
    _write_v8_task(miss_cat_suite, task_id="A0040", family="A", target_group_id="g_mc", split="train", asset_relpath="absolut/1N8Z_C")
    _write_v8_task(miss_cat_suite, task_id="A0041", family="A", target_group_id="g_mc", split="eval", asset_relpath="absolut/1N8Z_C")
    (miss_cat_suite / "catalog.jsonl").write_text(
        json.dumps({"task_id": "A0040", "target_group_id": "g_mc", "split": "train"}) + "\n"
        + json.dumps({"task_id": "A0041", "target_group_id": "g_mc", "split": "eval"}) + "\n",
        encoding="utf-8",
    )
    (miss_cat_suite / "tasks" / "A0041" / "tests" / "verifier_env" / "task_spec.json").unlink()
    with pytest.raises(FileNotFoundError, match="missing Harbor task_spec.json"):
        import_bio_harbor_suite(miss_cat_suite, tmp_path / "mc_out", assets_root=assets_root, task_ids=["A0040"])

    # Case-insensitive case_id collision rejected for distinct groups
    col_suite = tmp_path / "col_suite"
    _write_v8_task(col_suite, task_id="A0050", family="A", target_group_id="g_c1", split="train", asset_relpath="absolut/1N8Z_C")
    _write_v8_task(col_suite, task_id="a0050", family="A", target_group_id="g_c2", split="train", asset_relpath="absolut/1N8Z_C")
    with pytest.raises(ValueError, match="normalized case_id collision"):
        import_bio_harbor_suite(col_suite, tmp_path / "col_out", assets_root=assets_root)

    # Atomic batch staging: failed 2nd task leaves 1st task unwritten and existing 2nd task untouched
    atomic_out = tmp_path / "atomic_out"
    init_suite = tmp_path / "init_suite"
    _write_v8_task(init_suite, task_id="A0061", family="A", target_group_id="g_old", split="train", asset_relpath="absolut/1N8Z_C")
    import_bio_harbor_suite(init_suite, atomic_out, assets_root=assets_root)
    old_yaml_text = (atomic_out / "A0061" / "case.yaml").read_text(encoding="utf-8")
    bad_batch = tmp_path / "bad_batch"
    _write_v8_task(bad_batch, task_id="A0060", family="A", target_group_id="g_new", split="eval", asset_relpath="absolut/1N8Z_C")
    _write_v8_task(
        bad_batch,
        task_id="A0061",
        family="A",
        target_group_id="g_h",
        split="train",
        asset_relpath="absolut/1N8Z_C",
        task_spec_extra={"agent_image": "bio-verifier-absolut:v1"},
    )
    with pytest.raises(ValueError, match="must be distinct from verifier image"):
        import_bio_harbor_suite(bad_batch, atomic_out, assets_root=assets_root)
    assert not (atomic_out / "A0060").exists()
    assert (atomic_out / "A0061" / "case.yaml").read_text(encoding="utf-8") == old_yaml_text

    # Manifest symlink destination rejected before write and leaves committed case & manifests intact
    man_out = tmp_path / "man_out"
    import_bio_harbor_suite(init_suite, man_out, assets_root=assets_root, write_manifests=True)
    orig_case_yaml = (man_out / "A0061" / "case.yaml").read_text(encoding="utf-8")
    orig_train_txt = (man_out / "train_cases.txt").read_text(encoding="utf-8")
    eval_reimport = tmp_path / "eval_reimport"
    _write_v8_task(eval_reimport, task_id="A0061", family="A", target_group_id="g_old", split="eval", asset_relpath="absolut/1N8Z_C")
    victim = tmp_path / "victim.txt"
    victim.write_text("keep", encoding="utf-8")
    (man_out / "all_cases.txt").unlink()
    (man_out / "all_cases.txt").symlink_to(victim)
    with pytest.raises(ValueError, match="symlink forbidden for manifest output"):
        import_bio_harbor_suite(eval_reimport, man_out, assets_root=assets_root, write_manifests=True)
    assert victim.read_text(encoding="utf-8") == "keep"
    assert (man_out / "A0061" / "case.yaml").read_text(encoding="utf-8") == orig_case_yaml
    assert (man_out / "train_cases.txt").read_text(encoding="utf-8") == orig_train_txt

    # Unmanaged destination directory and extra user files rejected without deletion
    unmanaged_out = tmp_path / "unmanaged_out"
    (unmanaged_out / "A0061").mkdir(parents=True)
    notes_file = unmanaged_out / "A0061" / "notes.txt"
    notes_file.write_text("do not delete", encoding="utf-8")
    with pytest.raises(ValueError, match="refusing to overwrite"):
        import_bio_harbor_task(init_suite, "A0061", unmanaged_out, assets_root=assets_root)
    assert notes_file.read_text(encoding="utf-8") == "do not delete"

    extra_out = tmp_path / "extra_out"
    extra_case_dir = import_bio_harbor_task(init_suite, "A0061", extra_out, assets_root=assets_root)
    extra_file = extra_case_dir / "custom.txt"
    extra_file.write_text("user data", encoding="utf-8")
    with pytest.raises(ValueError, match="unrecognized entries"):
        import_bio_harbor_task(init_suite, "A0061", extra_out, assets_root=assets_root)
    assert extra_file.read_text(encoding="utf-8") == "user data"

    # Catalog-free discovery fails closed on incomplete task dir even when omitted from task_ids
    nocat_suite = tmp_path / "nocat_suite"
    _write_v8_task(nocat_suite, task_id="A0070", family="A", target_group_id="g_nc", split="train", asset_relpath="absolut/1N8Z_C")
    _write_v8_task(nocat_suite, task_id="A0071", family="A", target_group_id="g_nc", split="eval", asset_relpath="absolut/1N8Z_C")
    (nocat_suite / "tasks" / "A0071" / "tests" / "verifier_env" / "task_spec.json").unlink()
    with pytest.raises(FileNotFoundError, match="missing Harbor task_spec.json"):
        import_bio_harbor_suite(nocat_suite, tmp_path / "nocat_out", assets_root=assets_root, task_ids=["A0070"])

    # Invalid generated case.yaml (pool_size too small) rejected without replacing working case
    valid_out = tmp_path / "valid_out"
    import_bio_harbor_task(init_suite, "A0061", valid_out, assets_root=assets_root)
    valid_yaml = (valid_out / "A0061" / "case.yaml").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="selector pool_size"):
        import_bio_harbor_task(init_suite, "A0061", valid_out, assets_root=assets_root, pool_size=1)
    assert (valid_out / "A0061" / "case.yaml").read_text(encoding="utf-8") == valid_yaml

    # Hidden and newline task IDs rejected
    for bad_id in (".A0001", "A0001\nA0002", "A0001\r"):
        with pytest.raises(ValueError, match="whitespace|ASCII alphanumeric"):
            import_bio_harbor_task(init_suite, bad_id, tmp_path / "bad_id_out", assets_root=assets_root)

    # Concurrent imports on overlapping group splits are serialized by out_dir lock
    import threading
    race_a = tmp_path / "race_a"
    race_b = tmp_path / "race_b"
    _write_v8_task(race_a, task_id="A0080", family="A", target_group_id="g_race", split="train", asset_relpath="absolut/1N8Z_C")
    _write_v8_task(race_b, task_id="A0081", family="A", target_group_id="g_race", split="eval", asset_relpath="absolut/1N8Z_C")
    race_out = tmp_path / "race_out"
    outcomes: list[str] = []
    out_lock = threading.Lock()

    def _run_imp(sdir, tid):
        try:
            import_bio_harbor_task(sdir, tid, race_out, assets_root=assets_root)
            with out_lock:
                outcomes.append("ok")
        except ValueError as exc:
            with out_lock:
                outcomes.append(f"err:{exc}")

    t1 = threading.Thread(target=_run_imp, args=(race_a, "A0080"))
    t2 = threading.Thread(target=_run_imp, args=(race_b, "A0081"))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert sorted(o.split(":")[0] for o in outcomes) == ["err", "ok"]
    assert any("split leakage" in o for o in outcomes)

    # R4 #1: incremental task reimport refreshes existing train/eval manifests automatically
    inc_man_out = tmp_path / "inc_man_out"
    import_bio_harbor_suite(init_suite, inc_man_out, assets_root=assets_root, write_manifests=True)
    assert "A0061" in (inc_man_out / "train_cases.txt").read_text(encoding="utf-8")
    assert (inc_man_out / "eval_cases.txt").read_text(encoding="utf-8") == ""
    import_bio_harbor_task(eval_reimport, "A0061", inc_man_out, assets_root=assets_root)
    assert (inc_man_out / "train_cases.txt").read_text(encoding="utf-8") == ""
    assert "A0061" in (inc_man_out / "eval_cases.txt").read_text(encoding="utf-8")

    # R4 #2: public/ extra file, mismatched case_id, and directory verifier/task_spec.json rejected
    pub_extra_out = tmp_path / "pub_extra_out"
    pe_dir = import_bio_harbor_task(init_suite, "A0061", pub_extra_out, assets_root=assets_root)
    pub_notes = pe_dir / "public" / "notes.txt"
    pub_notes.write_text("user notes", encoding="utf-8")
    with pytest.raises(ValueError, match="unrecognized file"):
        import_bio_harbor_task(init_suite, "A0061", pub_extra_out, assets_root=assets_root)
    assert pub_notes.read_text(encoding="utf-8") == "user notes"

    bad_cid_out = tmp_path / "bad_cid_out"
    bc_dir = import_bio_harbor_task(init_suite, "A0061", bad_cid_out, assets_root=assets_root)
    bc_yaml = bc_dir / "case.yaml"
    bc_yaml.write_text(bc_yaml.read_text(encoding="utf-8").replace("case_id: a0061", "case_id: wrong_id"), encoding="utf-8")
    with pytest.raises(ValueError, match="refusing to overwrite"):
        import_bio_harbor_task(init_suite, "A0061", bad_cid_out, assets_root=assets_root)

    dir_spec_out = tmp_path / "dir_spec_out"
    ds_dir = import_bio_harbor_task(init_suite, "A0061", dir_spec_out, assets_root=assets_root)
    ts_file = ds_dir / "verifier" / "task_spec.json"
    ts_file.unlink()
    ts_file.mkdir()
    (ts_file / "keep.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="missing or non-file verifier spec"):
        import_bio_harbor_task(init_suite, "A0061", dir_spec_out, assets_root=assets_root)
    assert (ts_file / "keep.txt").read_text(encoding="utf-8") == "keep"

    # R4 #3: reserved manifest filename rejected as task_id; directory at manifest path rejected
    with pytest.raises(ValueError, match="reserved manifest filename"):
        import_bio_harbor_task(init_suite, "manifest.json", tmp_path / "res_out", assets_root=assets_root)
    man_dir_out = tmp_path / "man_dir_out"
    (man_dir_out / "eval_cases.txt").mkdir(parents=True)
    with pytest.raises(ValueError, match="non-file destination"):
        import_bio_harbor_suite(init_suite, man_dir_out, assets_root=assets_root, write_manifests=True)

    # R4 #4: rollback continues restoring cases even if restoring one manifest raises OSError
    from ldm_rl.cases.bio_harbor import importer as imp_mod
    rb_out = tmp_path / "rb_out"
    import_bio_harbor_suite(init_suite, rb_out, assets_root=assets_root, write_manifests=True)
    rb_orig_yaml = (rb_out / "A0061" / "case.yaml").read_text(encoding="utf-8")
    rb_stage_case = rb_out / ".A0061.stage-test"
    rb_stage_case.mkdir()
    (rb_stage_case / "case.yaml").write_text("new: 1\n", encoding="utf-8")
    rb_stage_m1 = rb_out / ".all_cases.txt.stage-test"
    rb_stage_m2 = rb_out / ".eval_cases.txt.stage-test"
    rb_stage_m1.write_text("new1\n", encoding="utf-8")
    rb_stage_m2.write_text("new2\n", encoding="utf-8")
    orig_rename = Path.rename

    def flaky_rename(self, target):
        if Path(target).name == "eval_cases.txt":
            raise OSError("persistent manifest rename error")
        return orig_rename(self, target)

    Path.rename = flaky_rename  # type: ignore[method-assign]
    try:
        with pytest.raises(OSError, match="persistent manifest rename error"):
            imp_mod._commit_staged_cases(
                [(rb_stage_case, rb_out / "A0061")],
                [(rb_stage_m1, rb_out / "all_cases.txt"), (rb_stage_m2, rb_out / "eval_cases.txt")],
            )
    finally:
        Path.rename = orig_rename  # type: ignore[method-assign]
    assert (rb_out / "A0061" / "case.yaml").read_text(encoding="utf-8") == rb_orig_yaml

    # R4 #5: single-root mixed-family suite respects families=['A']
    mixed_suite = tmp_path / "mixed_single"
    _write_v8_task(mixed_suite, task_id="A0090", family="A", target_group_id="g_ma", split="train", asset_relpath="absolut/1N8Z_C")
    _write_v8_task(mixed_suite, task_id="M0090", family="M", target_group_id="g_mm", split="train", asset_relpath="struct/demo_m")
    only_a = import_bio_harbor_suite(
        mixed_suite, tmp_path / "mixed_out", assets_root=assets_root, models_root=models_root, families=["A"]
    )
    assert [p.name for p in only_a] == ["A0090"]

    # R5 micro-fixes: regular-file public, missing verifier spec, absolute public.files, symlink dir skipped in manifest refresh
    file_pub_out = tmp_path / "file_pub_out"
    fp_dir = import_bio_harbor_task(init_suite, "A0061", file_pub_out, assets_root=assets_root)
    import shutil
    shutil.rmtree(fp_dir / "public")
    (fp_dir / "public").write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="non-directory"):
        import_bio_harbor_task(init_suite, "A0061", file_pub_out, assets_root=assets_root)
    assert (fp_dir / "public").read_text(encoding="utf-8") == "keep"

    miss_ver_out = tmp_path / "miss_ver_out"
    mv_dir = import_bio_harbor_task(init_suite, "A0061", miss_ver_out, assets_root=assets_root)
    (mv_dir / "verifier" / "task_spec.json").unlink()
    with pytest.raises(ValueError, match="missing or non-file verifier spec"):
        import_bio_harbor_task(init_suite, "A0061", miss_ver_out, assets_root=assets_root)

    abs_pub_out = tmp_path / "abs_pub_out"
    ap_dir = import_bio_harbor_task(init_suite, "A0061", abs_pub_out, assets_root=assets_root)
    ap_yaml = ap_dir / "case.yaml"
    ap_yaml.write_text(ap_yaml.read_text(encoding="utf-8").replace("check_submission.py", "/notes.txt"), encoding="utf-8")
    with pytest.raises(ValueError, match="unsafe public.files entry"):
        import_bio_harbor_task(init_suite, "A0061", abs_pub_out, assets_root=assets_root)

    ext_case = import_bio_harbor_task(eval_reimport, "A0061", tmp_path / "ext_case_root", assets_root=assets_root)
    sym_man_out = tmp_path / "sym_man_out"
    import_bio_harbor_suite(init_suite, sym_man_out, assets_root=assets_root, write_manifests=True)
    (sym_man_out / "ext_link").symlink_to(ext_case)
    import_bio_harbor_task(init_suite, "A0061", sym_man_out, assets_root=assets_root)
    assert "ext_link" not in (sym_man_out / "all_cases.txt").read_text(encoding="utf-8")
    assert "ext_case_root" not in (sym_man_out / "all_cases.txt").read_text(encoding="utf-8")


def _minimal_target_cif(block: str = "demo", chains: tuple[str, ...] = ("A",)) -> str:
    rows = [
        f"ATOM {idx} CA ALA {ch} 1 {idx}.000 0.000 0.000 1.00 50.00 C {ch} 1"
        for idx, ch in enumerate(chains, start=1)
    ]
    return "\n".join([
        f"data_{block}",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.type_symbol",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_seq_id",
        *rows,
        "#",
        "",
    ])


def test_import_tools_design_v1_and_base_profile_unchanged(tmp_path: Path) -> None:
    import yaml

    assets_root = tmp_path / "assets"
    models_root = tmp_path / "models"
    (models_root / "esmfold2").mkdir(parents=True)
    struct_dir = assets_root / "struct" / "demo_d"
    struct_dir.mkdir(parents=True)
    target_cif_text = _minimal_target_cif()
    (struct_dir / "target.fasta").write_text(">demo_d\n" + "A" * 60 + "\n", encoding="utf-8")
    (struct_dir / "target_only.cif").write_text(target_cif_text, encoding="utf-8")

    # Base profile (tools-a-v1-base) must NOT append bio-tool instructions
    base_suite = tmp_path / "base_suite"
    _write_v8_task(
        base_suite,
        task_id="M0901",
        family="M",
        target_group_id="g_base",
        split="train",
        asset_relpath="struct/demo_d",
    )
    base_task = base_suite / "tasks" / "M0901"
    ts_base = json.loads((base_task / "tests" / "verifier_env" / "task_spec.json").read_text(encoding="utf-8"))
    ts_base["tool_profile"] = "tools-a-v1-base"
    ts_base["public_structure_mode"] = "sequence_only"
    (base_task / "tests" / "verifier_env" / "task_spec.json").write_text(
        json.dumps(ts_base, indent=2), encoding="utf-8"
    )
    base_case = import_bio_harbor_task(
        base_suite, "M0901", tmp_path / "out_base", assets_root=assets_root, models_root=models_root
    )
    base_cfg = yaml.safe_load((base_case / "case.yaml").read_text(encoding="utf-8"))
    assert base_cfg["metadata"]["tool_profile"] == "tools-a-v1-base"
    assert base_cfg["metadata"]["public_structure_mode"] == "sequence_only"
    assert "bio-tool" not in (base_case / "public" / "task.md").read_text(encoding="utf-8")

    # tools-design-v1 copies target.cif, preserves bio-agent:v2, and performs neutral path rewrite only (H4: no injected addendum).
    design_suite = tmp_path / "design_suite"
    _write_v8_task(
        design_suite,
        task_id="M0902",
        family="M",
        target_group_id="g_design",
        split="train",
        asset_relpath="struct/demo_d",
    )
    design_task = design_suite / "tasks" / "M0902"
    (design_task / "instruction.md").write_text(
        "Read /workspace/inputs/target.cif and /workspace/inputs/public_spec.json.\n"
        "Run python3 /workspace/inputs/check_submission.py /workspace/candidate.json.\n"
        "Already rewritten: /workspace/inputs/public/target.cif.\n",
        encoding="utf-8",
    )
    (design_task / "environment" / "payload" / "target.cif").write_text(target_cif_text, encoding="utf-8")
    ps_path = design_task / "environment" / "payload" / "public_spec.json"
    ps = json.loads(ps_path.read_text(encoding="utf-8"))
    ps["public_structure_mode"] = "target_only_cif"
    ps["public_files"] = sorted(
        set(ps.get("public_files", [])) | {"public_spec.json", "check_submission.py", "target.cif"}
    )
    ps_path.write_text(json.dumps(ps, indent=2), encoding="utf-8")
    ts_path = design_task / "tests" / "verifier_env" / "task_spec.json"
    ts = json.loads(ts_path.read_text(encoding="utf-8"))
    ts["tool_profile"] = "tools-design-v1"
    ts["public_structure_mode"] = "target_only_cif"
    ts["agent_image"] = "bio-agent:v2"
    ts_path.write_text(json.dumps(ts, indent=2), encoding="utf-8")

    design_case = import_bio_harbor_task(
        design_suite, "M0902", tmp_path / "out_design", assets_root=assets_root, models_root=models_root
    )
    design_cfg = yaml.safe_load((design_case / "case.yaml").read_text(encoding="utf-8"))
    assert design_cfg["images"]["agent"] == "bio-agent:v2"
    assert design_cfg["metadata"]["tool_profile"] == "tools-design-v1"
    assert design_cfg["metadata"]["public_structure_mode"] == "target_only_cif"
    assert "target.cif" in design_cfg["public"]["files"]
    assert (design_case / "public" / "target.cif").read_text(encoding="utf-8") == target_cif_text
    design_md = (design_case / "public" / "task.md").read_text(encoding="utf-8")
    expected_md = (
        "Read /workspace/inputs/public/target.cif and /workspace/inputs/public/public_spec.json.\n"
        "Run python3 /workspace/inputs/public/check_submission.py /workspace/candidate.json.\n"
        "Already rewritten: /workspace/inputs/public/target.cif.\n"
    )
    assert design_md == expected_md
    assert "/workspace/inputs/public/public/" not in design_md
    for forbidden in (
        "bio-tool",
        "anarci",
        "never** pass a file path",
        'resp["result"]["backbone_cif"]',
        'resp["result"]["designs"]',
    ):
        assert forbidden not in design_md


def test_rewrite_public_input_paths_edge_cases():
    from ldm_rl.cases.bio_harbor.importer import _rewrite_public_input_paths

    files = ["target.cif", "target.cif.gz", "sub/data.json", "public/nested.txt"]
    text = (
        "ok1=/workspace/inputs/target.cif.\n"
        "ok2=/workspace/inputs/target.cif.gz\n"
        "ok3=/workspace/inputs/sub/data.json\n"
        "already=/workspace/inputs/public/target.cif\n"
        "nested_pub=/workspace/inputs/public/nested.txt\n"
        "prefix_bad=/tmp/workspace/inputs/target.cif\n"
        "suffix_bad=/workspace/inputs/target.cif+backup\n"
        "other=/workspace/inputs/other.json\n"
    )
    rewritten = _rewrite_public_input_paths(text, files)
    assert "ok1=/workspace/inputs/public/target.cif." in rewritten
    assert "ok2=/workspace/inputs/public/target.cif.gz" in rewritten
    assert "ok3=/workspace/inputs/public/sub/data.json" in rewritten
    assert "already=/workspace/inputs/public/target.cif\n" in rewritten
    assert "nested_pub=/workspace/inputs/public/public/nested.txt\n" in rewritten
    assert "prefix_bad=/tmp/workspace/inputs/target.cif\n" in rewritten
    assert "suffix_bad=/workspace/inputs/target.cif+backup\n" in rewritten
    assert "other=/workspace/inputs/other.json\n" in rewritten
    assert "/workspace/inputs/public/public/target.cif" not in rewritten


def test_design_profile_and_sequence_only_validation(tmp_path):
    assets_root = tmp_path / "assets"
    models_root = tmp_path / "models"
    (assets_root / "struct" / "demo_v").mkdir(parents=True)
    (models_root / "esmfold2").mkdir(parents=True)

    # 1. tools-design-v1 missing target.cif must fail
    s1 = tmp_path / "s1"
    _write_v8_task(s1, task_id="M0910", family="M", target_group_id="gv1", split="train", asset_relpath="struct/demo_v")
    ts1 = s1 / "tasks" / "M0910" / "tests" / "verifier_env" / "task_spec.json"
    d1 = json.loads(ts1.read_text(encoding="utf-8"))
    d1["tool_profile"] = "tools-design-v1"
    d1["public_structure_mode"] = "target_only_cif"
    ts1.write_text(json.dumps(d1), encoding="utf-8")
    with pytest.raises(ValueError, match="target.cif"):
        import_bio_harbor_task(s1, "M0910", tmp_path / "o1", assets_root=assets_root, models_root=models_root)

    # 2. sequence_only with target.cif in payload (legacy recursive copy) must fail
    s2 = tmp_path / "s2"
    _write_v8_task(s2, task_id="M0911", family="M", target_group_id="gv2", split="train", asset_relpath="struct/demo_v")
    t2 = s2 / "tasks" / "M0911"
    (t2 / "environment" / "payload" / "target.cif").write_text("data_x\n#\n", encoding="utf-8")
    ps2 = t2 / "environment" / "payload" / "public_spec.json"
    p2 = json.loads(ps2.read_text(encoding="utf-8"))
    p2.pop("public_files", None)
    p2["public_structure_mode"] = "sequence_only"
    ps2.write_text(json.dumps(p2), encoding="utf-8")
    with pytest.raises(ValueError, match="sequence_only"):
        import_bio_harbor_task(s2, "M0911", tmp_path / "o2", assets_root=assets_root, models_root=models_root)

    # 3. Conflicting tool_profile between task_spec and public_spec must fail
    s3 = tmp_path / "s3"
    _write_v8_task(s3, task_id="M0912", family="M", target_group_id="gv3", split="train", asset_relpath="struct/demo_v")
    t3 = s3 / "tasks" / "M0912"
    ps3 = t3 / "environment" / "payload" / "public_spec.json"
    p3 = json.loads(ps3.read_text(encoding="utf-8"))
    p3["tool_profile"] = "tools-a-v1-base"
    ps3.write_text(json.dumps(p3), encoding="utf-8")
    ts3 = t3 / "tests" / "verifier_env" / "task_spec.json"
    d3 = json.loads(ts3.read_text(encoding="utf-8"))
    d3["tool_profile"] = "tools-design-v1"
    ts3.write_text(json.dumps(d3), encoding="utf-8")
    with pytest.raises(ValueError, match="tool_profile"):
        import_bio_harbor_task(s3, "M0912", tmp_path / "o3", assets_root=assets_root, models_root=models_root)

    # 4. sequence_only rejects compressed structure files (target.cif.gz / target.pdb.zst) in BOTH declared & recursive paths (H14).
    for idx, (fname, declared) in enumerate([("target.cif.gz", True), ("target.pdb.zst", False)], start=1):
        sc = tmp_path / f"sc{idx}"
        tid = f"M092{idx}"
        _write_v8_task(sc, task_id=tid, family="M", target_group_id=f"gsc{idx}", split="train", asset_relpath="struct/demo_v")
        tc = sc / "tasks" / tid
        (tc / "environment" / "payload" / fname).write_bytes(b"compressed")
        psc = tc / "environment" / "payload" / "public_spec.json"
        pc = json.loads(psc.read_text(encoding="utf-8"))
        pc["public_structure_mode"] = "sequence_only"
        if declared:
            pc["public_files"] = sorted(set(pc.get("public_files", [])) | {"public_spec.json", "check_submission.py", fname})
        else:
            pc.pop("public_files", None)
        psc.write_text(json.dumps(pc), encoding="utf-8")
        with pytest.raises(ValueError, match="sequence_only"):
            import_bio_harbor_task(sc, tid, tmp_path / f"oc{idx}", assets_root=assets_root, models_root=models_root)

    # 5. tools-design-v1 rejects missing/unknown public_structure_mode, conflicting candidate_key, and defaults agent_image to bio-agent:v2 (M9).
    s4 = tmp_path / "s4"
    _write_v8_task(s4, task_id="M0930", family="M", target_group_id="gv4", split="train", asset_relpath="struct/demo_v")
    t4 = s4 / "tasks" / "M0930"
    (t4 / "environment" / "payload" / "target.cif").write_text(_minimal_target_cif("x"), encoding="utf-8")
    ps4 = t4 / "environment" / "payload" / "public_spec.json"
    p4 = json.loads(ps4.read_text(encoding="utf-8"))
    p4["public_files"] = sorted(set(p4.get("public_files", [])) | {"public_spec.json", "check_submission.py", "target.cif"})
    p4["public_structure_mode"] = "mystery_mode"
    ps4.write_text(json.dumps(p4), encoding="utf-8")
    ts4 = t4 / "tests" / "verifier_env" / "task_spec.json"
    d4 = json.loads(ts4.read_text(encoding="utf-8"))
    d4["tool_profile"] = "tools-design-v1"
    d4["public_structure_mode"] = "mystery_mode"
    ts4.write_text(json.dumps(d4), encoding="utf-8")
    with pytest.raises(ValueError, match="public_structure_mode"):
        import_bio_harbor_task(s4, "M0930", tmp_path / "o4", assets_root=assets_root, models_root=models_root)

    p4["public_structure_mode"] = "target_only_cif"
    p4["candidate_key"] = "cdrh3"
    ps4.write_text(json.dumps(p4), encoding="utf-8")
    d4["public_structure_mode"] = "target_only_cif"
    d4["candidate_key"] = "sequence"
    ts4.write_text(json.dumps(d4), encoding="utf-8")
    with pytest.raises(ValueError, match="candidate_key"):
        import_bio_harbor_task(s4, "M0930", tmp_path / "o4b", assets_root=assets_root, models_root=models_root)

    p4["candidate_key"] = "sequence"
    ps4.write_text(json.dumps(p4), encoding="utf-8")
    d4.pop("agent_image", None)
    ts4.write_text(json.dumps(d4), encoding="utf-8")
    case_d = import_bio_harbor_task(s4, "M0930", tmp_path / "o4c", assets_root=assets_root, models_root=models_root)
    import yaml
    assert yaml.safe_load((case_d / "case.yaml").read_text(encoding="utf-8"))["images"]["agent"] == "bio-agent:v2"

    # 6. H18: SEQUENCE_ONLY vs sequence_only canonicalizes and blocks structures; arbitrary .zip archive rejected.
    s5 = tmp_path / "s5"
    _write_v8_task(s5, task_id="M0940", family="M", target_group_id="gv5", split="train", asset_relpath="struct/demo_v")
    t5 = s5 / "tasks" / "M0940"
    (t5 / "environment" / "payload" / "target.cif").write_text("data_x\n#\n", encoding="utf-8")
    ts5 = t5 / "tests" / "verifier_env" / "task_spec.json"
    d5 = json.loads(ts5.read_text(encoding="utf-8"))
    d5["public_structure_mode"] = "SEQUENCE_ONLY"
    ts5.write_text(json.dumps(d5), encoding="utf-8")
    ps5 = t5 / "environment" / "payload" / "public_spec.json"
    p5 = json.loads(ps5.read_text(encoding="utf-8"))
    p5["public_structure_mode"] = "sequence_only"
    p5.pop("public_files", None)
    ps5.write_text(json.dumps(p5), encoding="utf-8")
    with pytest.raises(ValueError, match="sequence_only"):
        import_bio_harbor_task(s5, "M0940", tmp_path / "o5", assets_root=assets_root, models_root=models_root)

    (t5 / "environment" / "payload" / "target.cif").unlink()
    (t5 / "environment" / "payload" / "bundle.zip").write_bytes(b"PK\x03\x04")
    with pytest.raises(ValueError, match="archive|sequence_only"):
        import_bio_harbor_task(s5, "M0940", tmp_path / "o5b", assets_root=assets_root, models_root=models_root)

    # 7. M12: target_pdb rejected for tools-design-v1 (requires target.cif).
    p4["public_structure_mode"] = "target_pdb"
    ps4.write_text(json.dumps(p4), encoding="utf-8")
    d4["public_structure_mode"] = "target_pdb"
    ts4.write_text(json.dumps(d4), encoding="utf-8")
    with pytest.raises(ValueError, match="public_structure_mode"):
        import_bio_harbor_task(s4, "M0930", tmp_path / "o4d", assets_root=assets_root, models_root=models_root)

    # 8. M14: case-sensitive candidate_key conflict (sequence vs Sequence) rejected.
    p4["public_structure_mode"] = "target_only_cif"
    p4["candidate_key"] = "Sequence"
    ps4.write_text(json.dumps(p4), encoding="utf-8")
    d4["public_structure_mode"] = "target_only_cif"
    d4["candidate_key"] = "sequence"
    ts4.write_text(json.dumps(d4), encoding="utf-8")
    with pytest.raises(ValueError, match="candidate_key"):
        import_bio_harbor_task(s4, "M0930", tmp_path / "o4e", assets_root=assets_root, models_root=models_root)


def _write_scorer_specs_manifest(
    specs_dir: Path,
    *,
    release: str = "v8.1.0",
    public_policy_version: int | None = 6,
) -> Path:
    import hashlib

    entries = []
    for p in sorted(specs_dir.rglob("*")):
        if not p.is_file() or p == specs_dir / "MANIFEST.json":
            continue
        data = p.read_bytes()
        rel = p.relative_to(specs_dir).as_posix()
        entries.append({
            "path": rel,
            "sha256": hashlib.sha256(data).hexdigest(),
            "size": len(data),
        })
    doc: dict[str, Any] = {
        "schema_version": 1,
        "release": release,
        "counts": {"total": len(entries)},
        "entries": entries,
    }
    if public_policy_version is not None:
        doc["public_policy_version"] = public_policy_version
    mp = specs_dir / "MANIFEST.json"
    mp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return mp


def test_h1_scorer_specs_dir_resolution_and_mode_0644(tmp_path: Path) -> None:
    import shutil
    import stat

    from ldm_rl.cases.bio_harbor.importer import _prepare_and_stage_task, _resolve_scorer_spec_path

    assets_root = tmp_path / "assets"
    models_root = tmp_path / "models"
    (assets_root / "absolut" / "1N8Z_C").mkdir(parents=True)
    (assets_root / "struct" / "demo_h1").mkdir(parents=True)
    (models_root / "esmfold2").mkdir(parents=True)

    suite_root = tmp_path / "sanitized_suite"
    specs_dir = tmp_path / "scorer_specs"

    # Build sanitized A and M tasks with tests/verifier_env/task_spec.json removed.
    _write_v8_task(
        suite_root / "absolut",
        task_id="A0950",
        family="A",
        target_group_id="g_h1_a",
        split="train",
        asset_relpath="absolut/1N8Z_C",
    )
    a_orig_spec = suite_root / "absolut" / "tasks" / "A0950" / "tests" / "verifier_env" / "task_spec.json"
    a_op_spec = specs_dir / "absolut" / "A0950" / "scorer_spec.json"
    a_op_spec.parent.mkdir(parents=True)
    a_op_spec.write_text(a_orig_spec.read_text(encoding="utf-8"), encoding="utf-8")
    shutil.rmtree(suite_root / "absolut" / "tasks" / "A0950" / "tests")

    _write_v8_task(
        suite_root / "minibinder",
        task_id="M0950",
        family="M",
        target_group_id="g_h1_m",
        split="eval",
        asset_relpath="struct/demo_h1",
    )
    m_orig_spec = suite_root / "minibinder" / "tasks" / "M0950" / "tests" / "verifier_env" / "task_spec.json"
    m_op_spec = specs_dir / "minibinder" / "M0950" / "task_spec.json"
    m_op_spec.parent.mkdir(parents=True)
    m_op_spec.write_text(m_orig_spec.read_text(encoding="utf-8"), encoding="utf-8")
    shutil.rmtree(suite_root / "minibinder" / "tasks" / "M0950" / "tests")

    # H05: missing MANIFEST.json in scorer_specs_dir fails closed.
    with pytest.raises(FileNotFoundError, match="MANIFEST.json"):
        _resolve_scorer_spec_path(
            suite_root / "absolut" / "tasks" / "A0950", suite_root / "absolut", "A0950", specs_dir
        )

    _write_scorer_specs_manifest(specs_dir, release="v8.1.0", public_policy_version=6)

    # H05: release mismatch against suite MANIFEST.json fails closed.
    with pytest.raises(ValueError, match="release mismatch"):
        _resolve_scorer_spec_path(
            suite_root / "absolut" / "tasks" / "A0950",
            suite_root / "absolut",
            "A0950",
            specs_dir,
            suite_manifest={"release": "v9.9.9"},
        )

    # Direct resolver supports both scorer_spec.json and task_spec.json operator layouts when manifested.
    assert _resolve_scorer_spec_path(
        suite_root / "absolut" / "tasks" / "A0950", suite_root / "absolut", "A0950", str(specs_dir)
    ) == a_op_spec.resolve()
    assert _resolve_scorer_spec_path(
        suite_root / "minibinder" / "tasks" / "M0950", suite_root / "minibinder", "M0950", specs_dir
    ) == m_op_spec.resolve()

    # H05: unmanifested extra spec file fails closed.
    stray = specs_dir / "absolut" / "A0957" / "scorer_spec.json"
    stray.parent.mkdir(parents=True)
    stray.write_text(a_op_spec.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="coverage mismatch"):
        _resolve_scorer_spec_path(
            suite_root / "absolut" / "tasks" / "A0950", suite_root / "absolut", "A0950", specs_dir
        )
    shutil.rmtree(stray.parent)

    # Missing operator spec and symlinked operator spec fail closed.
    with pytest.raises(FileNotFoundError, match="A0959"):
        _resolve_scorer_spec_path(
            suite_root / "absolut" / "tasks" / "A0959", suite_root / "absolut", "A0959", specs_dir
        )
    sym_target = tmp_path / "outside_spec.json"
    sym_target.write_text(a_op_spec.read_text(encoding="utf-8"), encoding="utf-8")
    sym_spec = specs_dir / "absolut" / "A0958" / "scorer_spec.json"
    sym_spec.parent.mkdir(parents=True)
    sym_spec.symlink_to(sym_target)
    with pytest.raises(ValueError, match="symlink"):
        _resolve_scorer_spec_path(
            suite_root / "absolut" / "tasks" / "A0958", suite_root / "absolut", "A0958", specs_dir
        )
    shutil.rmtree(sym_spec.parent)

    # H05: tampered spec content (same byte length) fails SHA256 check against MANIFEST.json.
    orig_a_bytes = a_op_spec.read_bytes()
    tampered_a_bytes = orig_a_bytes.replace(b"A0950", b"A0959", 1)
    assert len(tampered_a_bytes) == len(orig_a_bytes) and tampered_a_bytes != orig_a_bytes
    a_op_spec.write_bytes(tampered_a_bytes)
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        _resolve_scorer_spec_path(
            suite_root / "absolut" / "tasks" / "A0950", suite_root / "absolut", "A0950", specs_dir
        )
    a_op_spec.write_bytes(orig_a_bytes)

    # M03: single-task import accepts str scorer_specs_dir and passes it into split validation.
    single_out = tmp_path / "single_sanitized_out"
    single_case = import_bio_harbor_task(
        suite_root / "absolut",
        "A0950",
        single_out,
        assets_root=assets_root,
        models_root=models_root,
        scorer_specs_dir=str(specs_dir),
    )
    assert stat.S_IMODE((single_case / "verifier" / "task_spec.json").stat().st_mode) == 0o644

    # _prepare_and_stage_task resolves from scorer_specs_dir and writes verifier/task_spec.json mode 0644 (UID 65534 readable).
    stage_dir, _ = _prepare_and_stage_task(
        suite_root / "absolut",
        "A0950",
        tmp_path / "stage_out",
        assets_root=assets_root,
        models_root=models_root,
        skip_split_check=True,
        scorer_specs_dir=specs_dir,
    )
    try:
        staged_spec = stage_dir / "verifier" / "task_spec.json"
        assert staged_spec.is_file()
        assert stat.S_IMODE(staged_spec.stat().st_mode) == 0o644
        assert not (stage_dir / "public" / "task_spec.json").exists()
        assert not (stage_dir / "public" / "scorer_spec.json").exists()
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)

    # End-to-end suite import using CLI --scorer-specs-dir on sanitized suite without tests/.
    out_dir = tmp_path / "sanitized_out"
    rc = importer_main([
        "--suite", str(suite_root),
        "--out", str(out_dir),
        "--assets-root", str(assets_root),
        "--models-root", str(models_root),
        "--scorer-specs-dir", str(specs_dir),
        "--write-manifests",
    ])
    assert rc == 0
    for tid in ("A0950", "M0950"):
        ver_spec = out_dir / tid / "verifier" / "task_spec.json"
        assert ver_spec.is_file()
        assert stat.S_IMODE(ver_spec.stat().st_mode) == 0o644
        assert not (out_dir / tid / "public" / "task_spec.json").exists()
        assert not (out_dir / tid / "public" / "scorer_spec.json").exists()


def _write_sha256sums(root: Path) -> Path:
    import hashlib

    lines = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p == root / "SHA256SUMS":
            continue
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        lines.append(f"{digest}  {p.relative_to(root).as_posix()}")
    sums = root / "SHA256SUMS"
    sums.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sums


def test_h8a_sha256sums_target_only_cif_and_policy_v6(tmp_path: Path) -> None:
    import hashlib

    assets_root = tmp_path / "assets"
    models_root = tmp_path / "models"
    (assets_root / "struct" / "demo_h8").mkdir(parents=True)
    (models_root / "esmfold2").mkdir(parents=True)

    # 1. Missing SHA256SUMS rejected when require_checksums=True
    s_no_sums = tmp_path / "s_no_sums"
    _write_v8_task(s_no_sums, task_id="M0970", family="M", target_group_id="gh8_0", split="train", asset_relpath="struct/demo_h8")
    with pytest.raises(FileNotFoundError, match="SHA256SUMS"):
        import_bio_harbor_suite(
            s_no_sums,
            tmp_path / "o_no_sums",
            assets_root=assets_root,
            models_root=models_root,
            require_checksums=True,
        )

    # 2. Valid SHA256SUMS passes; tampering triggers SHA256 mismatch
    s_sums = tmp_path / "s_sums"
    _write_v8_task(s_sums, task_id="M0971", family="M", target_group_id="gh8_1", split="train", asset_relpath="struct/demo_h8")
    _write_sha256sums(s_sums)
    imported = import_bio_harbor_suite(
        s_sums,
        tmp_path / "o_sums_ok",
        assets_root=assets_root,
        models_root=models_root,
        require_checksums=True,
    )
    assert [p.name for p in imported] == ["M0971"]

    (s_sums / "tasks" / "M0971" / "instruction.md").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        import_bio_harbor_suite(
            s_sums,
            tmp_path / "o_sums_bad",
            assets_root=assets_root,
            models_root=models_root,
            require_checksums=True,
        )

    # 2b. H04: truncated README-only SHA256SUMS rejected
    s_trunc = tmp_path / "s_sums_trunc"
    _write_v8_task(s_trunc, task_id="M0979", family="M", target_group_id="gh8_t", split="train", asset_relpath="struct/demo_h8")
    readme_p = s_trunc / "README.md"
    readme_p.write_text("hello\n", encoding="utf-8")
    readme_sha = hashlib.sha256(readme_p.read_bytes()).hexdigest()
    (s_trunc / "SHA256SUMS").write_text(f"{readme_sha}  README.md\n", encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete SHA256SUMS coverage"):
        import_bio_harbor_suite(s_trunc, tmp_path / "o_trunc", assets_root=assets_root, models_root=models_root, require_checksums=True)

    # 2c. H04: duplicate SHA256SUMS entry rejected
    s_dup = tmp_path / "s_sums_dup"
    _write_v8_task(s_dup, task_id="M0980", family="M", target_group_id="gh8_d", split="train", asset_relpath="struct/demo_h8")
    sums_dup = _write_sha256sums(s_dup)
    first_line = sums_dup.read_text(encoding="utf-8").splitlines()[0]
    sums_dup.write_text(sums_dup.read_text(encoding="utf-8") + first_line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate SHA256SUMS entry"):
        import_bio_harbor_suite(s_dup, tmp_path / "o_dup", assets_root=assets_root, models_root=models_root, require_checksums=True)

    # Helper to construct a v6 tools-design-v1 task using the genuine producer public_spec schema (H03)
    def _make_design_task(root: Path, tid: str, *, cif_text: str, mode: str = "target_only_cif", policy_version: int = 6, cif_sha: str | None = None, target_chains: list[str] | None = None, include_sha: bool = True, include_chains: bool = True) -> None:
        _write_v8_task(root, task_id=tid, family="M", target_group_id=f"g_{tid}", split="train", asset_relpath="struct/demo_h8")
        tdir = root / "tasks" / tid
        (tdir / "environment" / "payload" / "target.cif").write_text(cif_text, encoding="utf-8")
        ps_p = tdir / "environment" / "payload" / "public_spec.json"
        ps = json.loads(ps_p.read_text(encoding="utf-8"))
        ps["public_structure_mode"] = mode
        ps["public_policy_version"] = policy_version
        ps["tool_profile"] = "tools-design-v1"
        ps["public_files"] = sorted(set(ps.get("public_files", [])) | {"public_spec.json", "check_submission.py", "target.cif"})
        if include_sha:
            ps["target_only_cif_sha256"] = cif_sha if cif_sha is not None else hashlib.sha256(cif_text.encode("utf-8")).hexdigest()
        else:
            ps.pop("target_only_cif_sha256", None)
        if include_chains:
            ps["reference_structure"] = {
                "pdb_id": "1abc",
                "chains": target_chains if target_chains is not None else ["A"],
            }
        else:
            ps.pop("reference_structure", None)
        ps_p.write_text(json.dumps(ps), encoding="utf-8")
        ts_p = tdir / "tests" / "verifier_env" / "task_spec.json"
        ts = json.loads(ts_p.read_text(encoding="utf-8"))
        ts["tool_profile"] = "tools-design-v1"
        ts["public_structure_mode"] = mode
        ts["public_policy_version"] = policy_version
        ts["agent_image"] = "bio-agent:v2"
        ts_p.write_text(json.dumps(ts), encoding="utf-8")

    # 3. Valid single-chain target_only_cif under policy v6 succeeds
    good_cif = _minimal_target_cif("target", ("A",))
    good_sha = hashlib.sha256(good_cif.encode("utf-8")).hexdigest()
    s_good = tmp_path / "s_cif_good"
    _make_design_task(s_good, "M0972", cif_text=good_cif, cif_sha=good_sha, target_chains=["A"])
    ok_case = import_bio_harbor_task(s_good, "M0972", tmp_path / "o_cif_good", assets_root=assets_root, models_root=models_root)
    assert (ok_case / "public" / "target.cif").is_file()

    # 3b. H03: missing target_only_cif_sha256 or reference_structure.chains rejected under v6
    s_nosha = tmp_path / "s_cif_nosha"
    _make_design_task(s_nosha, "M0986", cif_text=good_cif, include_sha=False, target_chains=["A"])
    with pytest.raises(ValueError, match="target_only_cif_sha256"):
        import_bio_harbor_task(s_nosha, "M0986", tmp_path / "o_cif_nosha", assets_root=assets_root, models_root=models_root)
    s_noch = tmp_path / "s_cif_noch"
    _make_design_task(s_noch, "M0987", cif_text=good_cif, cif_sha=good_sha, include_chains=False)
    with pytest.raises(ValueError, match="reference_structure.chains"):
        import_bio_harbor_task(s_noch, "M0987", tmp_path / "o_cif_noch", assets_root=assets_root, models_root=models_root)

    # 4. Extra binder chain rejected
    s_extra = tmp_path / "s_cif_extra"
    _make_design_task(s_extra, "M0973", cif_text=_minimal_target_cif("complex", ("A", "B")), target_chains=["A"])
    with pytest.raises(ValueError, match="chain mismatch"):
        import_bio_harbor_task(s_extra, "M0973", tmp_path / "o_cif_extra", assets_root=assets_root, models_root=models_root)

    # 5. target_only_cif_sha256 mismatch rejected
    s_sha = tmp_path / "s_cif_sha"
    _make_design_task(s_sha, "M0974", cif_text=good_cif, cif_sha="0" * 64, target_chains=["A"])
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        import_bio_harbor_task(s_sha, "M0974", tmp_path / "o_cif_sha", assets_root=assets_root, models_root=models_root)

    # 5b. H03: HETATM, disallowed mmCIF category, and non-canonical residue rejected
    s_het = tmp_path / "s_cif_het"
    _make_design_task(s_het, "M0988", cif_text=good_cif.replace("ATOM ", "HETATM "), target_chains=["A"])
    with pytest.raises(ValueError, match="HETATM"):
        import_bio_harbor_task(s_het, "M0988", tmp_path / "o_cif_het", assets_root=assets_root, models_root=models_root)
    s_cat = tmp_path / "s_cif_cat"
    cat_cif = good_cif.replace("data_target\n", "data_target\n_entity_poly.type polypeptide\n")
    _make_design_task(s_cat, "M0989", cif_text=cat_cif, target_chains=["A"])
    with pytest.raises(ValueError, match="disallowed metadata categories"):
        import_bio_harbor_task(s_cat, "M0989", tmp_path / "o_cif_cat", assets_root=assets_root, models_root=models_root)
    s_unk = tmp_path / "s_cif_unk"
    unk_cif = good_cif.replace(" ALA ", " UNK ")
    _make_design_task(s_unk, "M0990", cif_text=unk_cif, target_chains=["A"])
    with pytest.raises(ValueError, match="non-canonical amino acids"):
        import_bio_harbor_task(s_unk, "M0990", tmp_path / "o_cif_unk", assets_root=assets_root, models_root=models_root)

    # 6. Forbidden metadata tags rejected
    for idx, tag in enumerate(
        ("_entity_poly.pdbx_seq_one_letter_code_can", "_struct_ref_seq.", "pdbx_binder", "baseline_sequence"),
        start=1,
    ):
        s_tag = tmp_path / f"s_cif_tag_{idx}"
        bad_cif = good_cif + f"# {tag} LEAK\n"
        _make_design_task(s_tag, f"M098{idx}", cif_text=bad_cif, target_chains=["A"])
        with pytest.raises(ValueError, match="prohibited metadata tag"):
            import_bio_harbor_task(s_tag, f"M098{idx}", tmp_path / f"o_cif_tag_{idx}", assets_root=assets_root, models_root=models_root)

    # 7. Legacy public_structure_mode='target_cif' rejected under public_policy_version=6
    s_legacy = tmp_path / "s_cif_legacy"
    _make_design_task(s_legacy, "M0975", cif_text=good_cif, mode="target_cif", policy_version=6, target_chains=["A"])
    with pytest.raises(ValueError, match="target_only_cif"):
        import_bio_harbor_task(s_legacy, "M0975", tmp_path / "o_cif_legacy", assets_root=assets_root, models_root=models_root)


def test_m4_profile_by_split_manifests_and_strict_current_only(tmp_path: Path) -> None:
    assets_root = tmp_path / "assets"
    models_root = tmp_path / "models"
    (assets_root / "absolut" / "1N8Z_C").mkdir(parents=True)
    (assets_root / "struct" / "demo_m4").mkdir(parents=True)
    (models_root / "esmfold2").mkdir(parents=True)

    suite_root = tmp_path / "m4_suite"
    cif_text = _minimal_target_cif()

    def _add_task(fam_dir: str, tid: str, fam: str, grp: str, split: str, profile: str, mode: str, *, quarantined: bool = False) -> None:
        asset_rel = "absolut/1N8Z_C" if fam == "A" else "struct/demo_m4"
        extra: dict[str, Any] = {
            "tool_profile": profile,
            "public_structure_mode": mode,
            "public_policy_version": 6,
        }
        if quarantined:
            extra["scientific_status"] = "quarantined"
        if profile == "tools-design-v1":
            extra["agent_image"] = "bio-agent:v2"
        _write_v8_task(
            suite_root / fam_dir,
            task_id=tid,
            family=fam,
            target_group_id=grp,
            split=split,
            asset_relpath=asset_rel,
            task_spec_extra=extra,
        )
        tdir = suite_root / fam_dir / "tasks" / tid
        if mode == "sequence_only":
            ag = tdir / "environment" / "payload" / "antigen.pdb"
            if ag.exists():
                ag.unlink()
        if profile == "tools-design-v1":
            import hashlib
            (tdir / "environment" / "payload" / "target.cif").write_text(cif_text, encoding="utf-8")
            ps_p = tdir / "environment" / "payload" / "public_spec.json"
            ps = json.loads(ps_p.read_text(encoding="utf-8"))
            ps["public_files"] = sorted(set(ps.get("public_files", [])) | {"public_spec.json", "check_submission.py", "target.cif"})
            ps["public_structure_mode"] = mode
            ps["tool_profile"] = profile
            ps["target_only_cif_sha256"] = hashlib.sha256(cif_text.encode("utf-8")).hexdigest()
            ps["reference_structure"] = {"pdb_id": "1abc", "chains": ["A"]}
            ps_p.write_text(json.dumps(ps), encoding="utf-8")

    _add_task("absolut", "A0961", "A", "g_a_tr", "train", "tools-a-v1-base", "sequence_only")
    _add_task("absolut", "A0962", "A", "g_a_ev", "eval", "tools-a-v1-base", "sequence_only")
    _add_task("minibinder", "M0961", "M", "g_m_tr", "train", "tools-design-v1", "target_only_cif")
    _add_task("vhh", "V0961", "V", "g_v_ev", "eval", "tools-design-v1", "target_only_cif")
    _add_task("minibinder", "M0962", "M", "g_m_q", "train", "tools-design-v1", "target_only_cif", quarantined=True)

    out_dir = tmp_path / "m4_out"
    stale_dir = out_dir / "Z9999"
    stale_dir.mkdir(parents=True)
    (stale_dir / "case.yaml").write_text(
        "case_id: z9999\nmetadata:\n  task_id: Z9999\n  task_family: A\n  split: train\n  tool_profile: tools-a-v1-base\n",
        encoding="utf-8",
    )

    import_bio_harbor_suite(
        suite_root,
        out_dir,
        assets_root=assets_root,
        models_root=models_root,
        include_quarantined=True,
        write_manifests=True,
    )

    def _read_names(fname: str) -> list[str]:
        raw = (out_dir / fname).read_text(encoding="utf-8").splitlines()
        return [Path(line).parent.name for line in raw if line.strip()]

    # Unfiltered import uses strict_current_only=True so stale Z9999 is excluded from all manifests.
    assert "Z9999" not in _read_names("all_cases.txt")
    assert _read_names("all_cases.txt") == ["A0961", "A0962", "M0961", "M0962", "V0961"]
    assert _read_names("train_base_cases.txt") == ["A0961"]
    assert _read_names("eval_base_cases.txt") == ["A0962"]
    assert _read_names("train_design_cases.txt") == ["M0961"]
    assert _read_names("eval_design_cases.txt") == ["V0961"]
    # Quarantined M0962 is excluded from all 4 profile-by-split manifests.
    for mf in ("train_base_cases.txt", "eval_base_cases.txt", "train_design_cases.txt", "eval_design_cases.txt"):
        assert "M0962" not in _read_names(mf)
        assert "Z9999" not in _read_names(mf)

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["profile_splits"] == {
        "train_base": 1,
        "eval_base": 1,
        "train_design": 1,
        "eval_design": 1,
    }
    for key in ("train_base", "eval_base", "train_design", "eval_design"):
        assert manifest["manifests"][key].endswith(f"{key}_cases.txt")

    # M04: Filtered import (split='train') generates manifests ONLY from current import set by default.
    import_bio_harbor_suite(
        suite_root,
        out_dir,
        assets_root=assets_root,
        models_root=models_root,
        split="train",
        write_manifests=True,
    )
    assert _read_names("train_base_cases.txt") == ["A0961"]
    assert _read_names("train_design_cases.txt") == ["M0961"]
    assert _read_names("eval_base_cases.txt") == []
    assert _read_names("eval_design_cases.txt") == []

    # Explicit opt-in merge_existing_manifests=True retains previously imported eval cases.
    import_bio_harbor_suite(
        suite_root,
        out_dir,
        assets_root=assets_root,
        models_root=models_root,
        split="train",
        write_manifests=True,
        merge_existing_manifests=True,
    )
    assert _read_names("eval_base_cases.txt") == ["A0962"]
    assert _read_names("eval_design_cases.txt") == ["V0961"]


def test_m5_tools_design_v1_requires_gateway_url_and_token() -> None:
    from ldm_rl.sandbox.config import assert_provider_allows_case
    from ldm_rl.sandbox.docker import DockerSandbox

    design_case = {"metadata": {"tool_profile": "tools-design-v1", "task_family": "M"}}
    base_case = {"metadata": {"tool_profile": "tools-a-v1-base", "task_family": "A"}}

    # Missing both URL and token
    with pytest.raises(ValueError) as exc_both:
        assert_provider_allows_case(DockerSandbox(), design_case, provider_name="empty")
    assert "BIO_TOOL_GATEWAY_URL" in str(exc_both.value)
    assert "BIO_TOOL_GATEWAY_TOKEN" in str(exc_both.value)

    # Missing token only
    only_url = DockerSandbox(env={"BIO_TOOL_GATEWAY_URL": "http://172.18.0.1:18888"})
    with pytest.raises(ValueError, match="BIO_TOOL_GATEWAY_TOKEN"):
        assert_provider_allows_case(only_url, design_case, provider_name="only_url")

    # Missing URL only
    only_tok = DockerSandbox(env={"BIO_TOOL_GATEWAY_TOKEN": "tok-123"})
    with pytest.raises(ValueError, match="BIO_TOOL_GATEWAY_URL"):
        assert_provider_allows_case(only_tok, design_case, provider_name="only_tok")

    # Blank/whitespace values rejected
    blank_tok = DockerSandbox(env={"BIO_TOOL_GATEWAY_URL": "http://172.18.0.1:18888", "BIO_TOOL_GATEWAY_TOKEN": "   "})
    with pytest.raises(ValueError, match="BIO_TOOL_GATEWAY_TOKEN"):
        assert_provider_allows_case(blank_tok, design_case, provider_name="blank_tok")
    blank_url = DockerSandbox(env={"BIO_TOOL_GATEWAY_URL": "   ", "BIO_TOOL_GATEWAY_TOKEN": "tok-123"})
    with pytest.raises(ValueError, match="BIO_TOOL_GATEWAY_URL"):
        assert_provider_allows_case(blank_url, design_case, provider_name="blank_url")

    # Valid design provider passes design case and rejects base case
    full_design = DockerSandbox(env={"BIO_TOOL_GATEWAY_URL": "http://172.18.0.1:18888", "BIO_TOOL_GATEWAY_TOKEN": "tok-123"})
    assert_provider_allows_case(full_design, design_case, provider_name="full_design")
    with pytest.raises(ValueError, match="tools-design-v1"):
        assert_provider_allows_case(full_design, base_case, provider_name="full_design")


def test_h4_materialized_task_md_v6_disclosure_guard(tmp_path: Path) -> None:
    import hashlib
    import shutil
    from ldm_rl.cases.bio_harbor.importer import TOOLS_DESIGN_V1_CLI_SECTION, _prepare_and_stage_task

    assets_root = tmp_path / "assets"
    models_root = tmp_path / "models"
    (assets_root / "absolut" / "1N8Z_C").mkdir(parents=True)
    (assets_root / "struct" / "t_disc").mkdir(parents=True)
    (models_root / "esmfold2").mkdir(parents=True)
    out_dir = tmp_path / "out"

    # Base profile (A family) under v6 must reject 'bio-tool' in materialized public/task.md.
    suite_base = tmp_path / "suite_base"
    _write_v8_task(
        suite_base,
        task_id="A0970",
        family="A",
        target_group_id="grp_a970",
        split="train",
        asset_relpath="absolut/1N8Z_C",
        task_spec_extra={"public_policy_version": 6, "tool_profile": "tools-a-v1-base"},
        public_spec_override={
            "task_id": "A0970",
            "task_family": "A",
            "target_group_id": "grp_a970",
            "split": "train",
            "public_policy_version": 6,
            "public_structure_mode": "sequence_only",
            "public_files": ["check_submission.py", "public_spec.json"],
        },
    )
    inst_base = suite_base / "tasks" / "A0970" / "instruction.md"
    inst_base.write_text("# Task\nUse bio-tool health.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="forbidden v6 disclosure term 'bio-tool'"):
        _prepare_and_stage_task(
            suite_base,
            "A0970",
            out_dir,
            assets_root=assets_root,
            models_root=models_root,
            skip_split_check=True,
        )

    # Design profile under v6 allows ONLY the exact audited TOOLS_DESIGN_V1_CLI_SECTION once (M02).
    suite_design = tmp_path / "suite_design"
    cif_text = _minimal_target_cif("disc")
    cif_sha = hashlib.sha256(cif_text.encode("utf-8")).hexdigest()
    _write_v8_task(
        suite_design,
        task_id="M0970",
        family="M",
        target_group_id="grp_m970",
        split="train",
        asset_relpath="struct/t_disc",
        task_spec_extra={
            "public_policy_version": 6,
            "tool_profile": "tools-design-v1",
            "public_structure_mode": "target_only_cif",
        },
        public_spec_override={
            "task_id": "M0970",
            "task_family": "M",
            "target_group_id": "grp_m970",
            "split": "train",
            "public_policy_version": 6,
            "public_structure_mode": "target_only_cif",
            "public_files": ["check_submission.py", "public_spec.json", "target.cif", "target.fasta"],
            "target_only_cif_sha256": cif_sha,
            "reference_structure": {
                "pdb_id": "1abc",
                "chains": ["A"],
            },
        },
    )
    (suite_design / "tasks" / "M0970" / "environment" / "payload" / "target.cif").write_text(
        cif_text, encoding="utf-8"
    )
    (suite_design / "tasks" / "M0970" / "environment" / "payload" / "target.fasta").write_text(
        ">target\nAAAA\n", encoding="utf-8"
    )
    inst_design = suite_design / "tasks" / "M0970" / "instruction.md"
    inst_design.write_text("# Task\nDesign a binder.\n\n" + TOOLS_DESIGN_V1_CLI_SECTION, encoding="utf-8")
    stage_dir, _ = _prepare_and_stage_task(
        suite_design,
        "M0970",
        out_dir,
        assets_root=assets_root,
        models_root=models_root,
        skip_split_check=True,
    )
    shutil.rmtree(stage_dir, ignore_errors=True)

    # Duplicate audited CLI section rejected (M02).
    inst_design.write_text(
        "# Task\n" + TOOLS_DESIGN_V1_CLI_SECTION + "\n" + TOOLS_DESIGN_V1_CLI_SECTION,
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate audited bio-tool CLI section"):
        _prepare_and_stage_task(
            suite_design,
            "M0970",
            out_dir,
            assets_root=assets_root,
            models_root=models_root,
            skip_split_check=True,
        )

    # Arbitrary bio-tool prose outside exact section and upstream denylist phrases rejected (M02).
    for term in (
        "bio-tool",
        "model weights",
        "/opt/bench/",
        "binding energy",
        "tools-design-v1",
        "bio-agent:v2",
        "no-network",
        "allowlist",
        "anarci",
        "hmmer",
        "ESMFold2",
        "ipSAE",
    ):
        inst_design.write_text(f"# Task\nLeak: {term}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="forbidden v6 disclosure term"):
            _prepare_and_stage_task(
                suite_design,
                "M0970",
                out_dir,
                assets_root=assets_root,
                models_root=models_root,
                skip_split_check=True,
            )


def test_m05_check_bio_harbor_env_fail_closed(tmp_path: Path, capsys) -> None:
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "check_bio_harbor_env.py"
    spec = importlib.util.spec_from_file_location("check_bio_harbor_env", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Directory mode 0o744 lacks execute/traverse bit (0o005) -> must fail.
    d_bad = tmp_path / "d_bad"
    d_bad.mkdir()
    d_bad.chmod(0o744)
    ok_bad, _ = mod._check_uid65534_readable(d_bad)
    assert not ok_bad
    d_bad.chmod(0o755)
    ok_good, _ = mod._check_uid65534_readable(d_bad)
    assert ok_good

    # Model manifest omitting sha256 or bytes must fail closed.
    weights = d_bad / "model.bin"
    weights.write_bytes(b"abc")
    dm = d_bad / "design_models.json"
    dm.write_text(json.dumps({"models": {"rfd3": {"relpath": "model.bin"}}}), encoding="utf-8")
    ok_m, msg_m = mod._verify_json_manifest(dm, d_bad, mode="design")
    assert not ok_m and "bytes" in msg_m

    # Explicit missing --runtime-manifest must fail preflight.
    mod._docker_image_id = lambda ref: None if ref.startswith("ldmrl-") else ("sha256:" + "a" * 64)
    rc = mod.main(["--profile", "base", "--runtime-manifest", str(tmp_path / "missing_manifest.json")])
    assert rc == 1
    assert "[FAIL] runtime_manifest:" in capsys.readouterr().out

    # Present --runtime-manifest missing an expected source image must fail preflight.
    rm_path = tmp_path / "MANIFEST.json"
    rm_path.write_text(
        json.dumps({"docker_images": [{"name": "bio-agent:v1", "image_id": "sha256:" + "a" * 64}]}),
        encoding="utf-8",
    )
    rc_missing_entry = mod.main(["--profile", "base", "--runtime-manifest", str(rm_path)])
    assert rc_missing_entry == 1
    assert "missing expected image entry in runtime manifest: bio-verifier-absolut:v1" in capsys.readouterr().out


def test_h02_single_task_import_task_digest_binding(tmp_path: Path) -> None:
    """H02: default single-task import loads catalog.jsonl before resolving scorer_spec and enforces task_digest."""
    import shutil

    assets_root = tmp_path / "assets"
    models_root = tmp_path / "models"
    (assets_root / "absolut" / "1N8Z_C").mkdir(parents=True)
    (models_root / "esmfold2").mkdir(parents=True)

    suite_dir = tmp_path / "suite"
    specs_dir = tmp_path / "scorer_specs"
    _write_v8_task(
        suite_dir,
        task_id="A0965",
        family="A",
        target_group_id="g_h02",
        split="train",
        asset_relpath="absolut/1N8Z_C",
        task_spec_extra={"public_policy_version": 6},
    )
    orig_spec = suite_dir / "tasks" / "A0965" / "tests" / "verifier_env" / "task_spec.json"
    op_spec = specs_dir / "absolut" / "A0965" / "scorer_spec.json"
    op_spec.parent.mkdir(parents=True)
    op_spec.write_text(orig_spec.read_text(encoding="utf-8"), encoding="utf-8")
    shutil.rmtree(suite_dir / "tasks" / "A0965" / "tests")

    digest_a = "a" * 64
    digest_b = "b" * 64
    (suite_dir / "catalog.jsonl").write_text(
        json.dumps({"task_id": "A0965", "target_group_id": "g_h02", "split": "train", "task_digest": digest_a}) + "\n",
        encoding="utf-8",
    )
    manifest_path = _write_scorer_specs_manifest(specs_dir, release="v8.1.0", public_policy_version=6)

    # 1. Missing task_digest in scorer_specs MANIFEST.json fails closed under public_policy_version >= 6
    #    even when suite MANIFEST.json is absent (policy detected from task_spec.json).
    with pytest.raises(ValueError, match="missing required task_digest"):
        import_bio_harbor_task(
            suite_dir,
            "A0965",
            tmp_path / "out_missing_ts",
            assets_root=assets_root,
            models_root=models_root,
            scorer_specs_dir=specs_dir,
        )

    # 2. Missing task_digest also fails closed when suite MANIFEST.json declares public_policy_version >= 6.
    (suite_dir / "MANIFEST.json").write_text(
        json.dumps({"release": "v8.1.0", "public_policy_version": 6}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing required task_digest"):
        import_bio_harbor_task(
            suite_dir,
            "A0965",
            tmp_path / "out_missing_manifest",
            assets_root=assets_root,
            models_root=models_root,
            scorer_specs_dir=specs_dir,
        )

    # 3. Mismatched task_digest in scorer_specs MANIFEST.json fails closed on default single-task import.
    spec_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    spec_doc["entries"][0]["task_digest"] = digest_b
    manifest_path.write_text(json.dumps(spec_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="task_digest mismatch"):
        import_bio_harbor_task(
            suite_dir,
            "A0965",
            tmp_path / "out_mismatch",
            assets_root=assets_root,
            models_root=models_root,
            scorer_specs_dir=specs_dir,
        )

    # 4. Missing or blank catalog.jsonl task_digest fails closed under public_policy_version >= 6
    #    in BOTH single-task and suite imports.
    orig_cat_text = (suite_dir / "catalog.jsonl").read_text(encoding="utf-8")
    spec_doc["entries"][0]["task_digest"] = digest_a
    manifest_path.write_text(json.dumps(spec_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for bad_cat in (
        {"task_id": "A0965", "target_group_id": "g_h02", "split": "train"},
        {"task_id": "A0965", "target_group_id": "g_h02", "split": "train", "task_digest": "   "},
    ):
        (suite_dir / "catalog.jsonl").write_text(json.dumps(bad_cat) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="catalog.jsonl missing required task_digest"):
            import_bio_harbor_task(
                suite_dir,
                "A0965",
                tmp_path / "out_bad_cat_single",
                assets_root=assets_root,
                models_root=models_root,
                scorer_specs_dir=specs_dir,
            )
        with pytest.raises(ValueError, match="catalog.jsonl missing required task_digest"):
            import_bio_harbor_suite(
                suite_dir,
                tmp_path / "out_bad_cat_suite",
                assets_root=assets_root,
                models_root=models_root,
                scorer_specs_dir=specs_dir,
            )
    (suite_dir / "catalog.jsonl").write_text(orig_cat_text, encoding="utf-8")

    # 5. Matching task_digest succeeds.
    case_dir = import_bio_harbor_task(
        suite_dir,
        "A0965",
        tmp_path / "out_ok",
        assets_root=assets_root,
        models_root=models_root,
        scorer_specs_dir=specs_dir,
    )
    assert (case_dir / "verifier" / "task_spec.json").is_file()


def test_bio_harbor_importer_defaults_to_20_rounds_x_32(tmp_path: Path) -> None:
    assets_root = tmp_path / "assets"
    models_root = tmp_path / "models"
    (assets_root / "absolut" / "1N8Z_C").mkdir(parents=True)
    (models_root / "esmfold2").mkdir(parents=True)

    suite_dir = tmp_path / "suite"
    _write_v8_task(
        suite_dir,
        task_id="A0099",
        family="A",
        target_group_id="g_default",
        split="train",
        asset_relpath="absolut/1N8Z_C",
    )

    out_api = tmp_path / "out_api"
    case_dir_api = import_bio_harbor_task(
        suite_dir,
        "A0099",
        out_api,
        assets_root=assets_root,
        models_root=models_root,
    )
    case_api = CaseConfig.load(case_dir_api, m=2)
    assert case_api.campaign == {"rounds": 20, "leaves": 4}
    assert case_api.candidate["submit_max"] == 32
    assert case_api.bo["selector"]["k"] == 32
    assert case_api.bo["selector"]["pool_size"] == 128

    out_cli = tmp_path / "out_cli"
    rc = importer_main([
        "--suite", str(suite_dir),
        "--out", str(out_cli),
        "--assets-root", str(assets_root),
        "--models-root", str(models_root),
    ])
    assert rc == 0
    case_cli = CaseConfig.load(out_cli / "A0099", m=2)
    assert case_cli.campaign == {"rounds": 20, "leaves": 4}
    assert case_cli.candidate["submit_max"] == 32
    assert case_cli.bo["selector"]["k"] == 32
    assert case_cli.bo["selector"]["pool_size"] == 128
