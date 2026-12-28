"""Tests for ProteinSequenceEncoder variable-length mode and fixed-mode non-regression."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest
from ldm_tts.contracts import Candidate

from ldm_rl.cases.adapter import CaseAdapter
from ldm_rl.cases.config import CaseConfig
from ldm_rl.cases.d609.plugin import _D609_KYTE_DOOLITTLE, D609_AMINO_ACIDS
from ldm_rl.cases.db.encoders import ProteinSequenceEncoder, make_encoder


def _make_encoder(tmp_path, params, version="v1"):
    case = SimpleNamespace(
        root=tmp_path,
        bo={"encoder": {"name": "ProteinSequenceEncoder", "params": params, "version": version}},
    )
    return make_encoder(case)


def _encode(enc, doc):
    return enc.encode(Candidate("cand-1", json.dumps(doc), "key-1"))


def test_variable_length_minibinder_exact_features_and_segments(tmp_path):
    enc = _make_encoder(
        tmp_path,
        {"mode": "variable_length", "seq_key": "sequence", "min_length": 40, "max_length": 100},
        version="bio-harbor-m-varlen-v1",
    )
    assert enc.dimension == 30
    assert enc.categorical_dims == ()
    assert enc.tanimoto_dims == ()
    assert enc.continuous_dims == tuple(range(30))

    # 60 aa: N-term 20 I (hydrophobic, neutral), middle 20 K (basic +1), C-term 20 D (acidic -1).
    seq = ("I" * 20) + ("K" * 20) + ("D" * 20)
    doc = {"sequence": seq}
    canon = enc.canonicalize(doc)
    assert canon is not None
    raw_bytes, digest = canon
    assert json.loads(raw_bytes) == doc
    assert len(digest) == 64

    vec = _encode(enc, doc)
    assert vec.metadata["representable"] is True
    assert len(vec.values) == 30
    assert all(math.isfinite(v) for v in vec.values)

    # 20 AA frequencies sum to 1.0 and match D609_AMINO_ACIDS order.
    aa_freqs = vec.values[:20]
    assert math.isclose(sum(aa_freqs), 1.0, rel_tol=1e-12)
    for idx, aa in enumerate(D609_AMINO_ACIDS):
        expected = (20 / 60) if aa in ("I", "K", "D") else 0.0
        assert math.isclose(aa_freqs[idx], expected, rel_tol=1e-12)

    # Normalized length: (60 - 40) / (100 - 40) = 1/3.
    assert math.isclose(vec.values[20], 20 / 60, rel_tol=1e-12)

    # Global descriptors: net charge per residue = (20 - 20)/60 = 0.0, mean KD, aromatic fraction = 0.0.
    assert math.isclose(vec.values[21], 0.0, abs_tol=1e-12)
    expected_kd = (_D609_KYTE_DOOLITTLE["I"] + _D609_KYTE_DOOLITTLE["K"] + _D609_KYTE_DOOLITTLE["D"]) / 3.0
    assert math.isclose(vec.values[22], expected_kd, rel_tol=1e-12)
    assert math.isclose(vec.values[23], 0.0, abs_tol=1e-12)

    # Segment hydropathies (N / mid / C).
    assert math.isclose(vec.values[24], _D609_KYTE_DOOLITTLE["I"], rel_tol=1e-12)
    assert math.isclose(vec.values[25], _D609_KYTE_DOOLITTLE["K"], rel_tol=1e-12)
    assert math.isclose(vec.values[26], _D609_KYTE_DOOLITTLE["D"], rel_tol=1e-12)

    # Segment net charges per residue (N=0, mid=+1, C=-1).
    assert math.isclose(vec.values[27], 0.0, abs_tol=1e-12)
    assert math.isclose(vec.values[28], 1.0, rel_tol=1e-12)
    assert math.isclose(vec.values[29], -1.0, rel_tol=1e-12)

    # Reversed sequence has identical global composition but distinct segment descriptors.
    rev_vec = _encode(enc, {"sequence": seq[::-1]})
    assert rev_vec.values[:24] == vec.values[:24]
    assert rev_vec.values[24:] != vec.values[24:]

    # Boundary lengths 40 and 100 produce normalized lengths 0.0 and 1.0.
    assert math.isclose(_encode(enc, {"sequence": "A" * 40}).values[20], 0.0, abs_tol=1e-12)
    assert math.isclose(_encode(enc, {"sequence": "F" * 100}).values[20], 1.0, rel_tol=1e-12)
    assert math.isclose(_encode(enc, {"sequence": "F" * 100}).values[23], 1.0, rel_tol=1e-12)


def test_variable_length_vhh_bounds_and_rejections(tmp_path):
    enc = _make_encoder(
        tmp_path,
        {"mode": "variable_length", "seq_key": "sequence", "min_length": 100, "max_length": 150},
        version="bio-harbor-v-varlen-v1",
    )
    assert enc.dimension == 30

    for length in (100, 123, 150):
        seq = (D609_AMINO_ACIDS * 8)[:length]
        vec = _encode(enc, {"sequence": seq})
        assert vec.metadata["representable"] is True
        assert len(vec.values) == 30
        assert all(math.isfinite(x) for x in vec.values)

    invalid_docs = [
        {"sequence": "A" * 99},          # below min_length
        {"sequence": "A" * 151},         # above max_length
        {"sequence": ""},                # empty
        {"sequence": "A" * 119 + "X"},   # non-canonical X
        {"sequence": "A" * 119 + "U"},   # selenocysteine
        {"sequence": "A" * 119 + "a"},   # lowercase
        {"sequence": "A" * 119 + " "},   # whitespace
        {"sequence": 12345},             # wrong type
        {"sequence": "A" * 120, "extra": 1},  # extra key
        {"cdrh3": "A" * 120},            # wrong key
    ]
    for bad in invalid_docs:
        assert enc.canonicalize(bad) is None
        assert _encode(enc, bad).metadata["representable"] is False


def test_variable_length_invalid_params_rejected(tmp_path):
    with pytest.raises(ValueError, match="invalid protein length bounds"):
        _make_encoder(tmp_path, {"mode": "variable_length", "seq_key": "sequence", "min_length": 0, "max_length": 10})
    with pytest.raises(ValueError, match="invalid protein length bounds"):
        _make_encoder(tmp_path, {"mode": "variable_length", "seq_key": "sequence", "min_length": 50, "max_length": 40})
    with pytest.raises(ValueError, match="unknown protein mode"):
        _make_encoder(tmp_path, {"mode": "unsupported", "seq_key": "sequence", "length": 11})


def test_fixed_mode_non_regression(tmp_path):
    enc_default = _make_encoder(tmp_path, {"seq_key": "cdrh3", "length": 11})
    enc_explicit = _make_encoder(tmp_path, {"mode": "fixed", "seq_key": "cdrh3", "length": 11})
    assert isinstance(enc_default, ProteinSequenceEncoder)
    assert enc_default.dimension == 11 + 11 * 20 + 5 == 236
    assert enc_default.categorical_dims == tuple(range(11))
    assert enc_default.continuous_dims == tuple(range(11, 236))

    seq = "ARNDCEQGHIL"
    v_default = _encode(enc_default, {"cdrh3": seq})
    v_explicit = _encode(enc_explicit, {"cdrh3": seq})
    assert v_default.metadata["representable"] is True
    assert v_default.values == v_explicit.values
    assert _encode(enc_default, {"cdrh3": "A" * 10}).metadata["representable"] is False
    assert _encode(enc_default, {"cdrh3": "A" * 12}).metadata["representable"] is False


def test_variable_length_encoder_works_with_case_adapter_and_gp(tmp_path):
    (tmp_path / "public").mkdir()
    (tmp_path / "public" / "task.md").write_text("# test\n", encoding="utf-8")
    case = CaseConfig(
        case_id="m0001",
        version="1",
        backend="discovery_bench",
        metric="objective",
        direction="maximize",
        candidate={"format": "json", "suffixes": [".json"], "max_bytes": 16384, "submit_max": 4},
        images={"scorer": "bio-verifier-struct:v1", "agent": "bio-agent:v1"},
        scorer={"argv": ["python3", "/opt/bench/grade_struct.py"], "timeout_sec": 300},
        bo={
            "encoder": {
                "name": "ProteinSequenceEncoder",
                "version": "bio-harbor-m-varlen-v1",
                "params": {"mode": "variable_length", "seq_key": "sequence", "min_length": 40, "max_length": 100},
            },
            "gp": {"kernel": "matern52", "feature_scale_floor": 0.2, "min_fit": 2},
            "selector": {"name": "ucb_kb", "beta": 2.0, "pool_size": 16, "k": 2, "seed": 0},
        },
        reward={"utility": "improvement_over_incumbent"},
        public={
            "instruction": "public/task.md",
            "files": [],
            "metric_keys": ["objective"],
            "failure_reasons": ["invalid_candidate", "scorer_failed", "timeout"],
        },
        campaign={"rounds": 5, "leaves": 2},
        root=tmp_path,
    )
    adapter = CaseAdapter(case)
    obs = [
        {"status": "succeeded", "candidate": {"sequence": "A" * 45}, "metrics": {"objective": 0.25}},
        {"status": "succeeded", "candidate": {"sequence": "K" * 75}, "metrics": {"objective": 0.85}},
        {"status": "succeeded", "candidate": {"sequence": "D" * 95}, "metrics": {"objective": 0.45}},
    ]
    pool = [{"sequence": "K" * 70}, {"sequence": "E" * 55}, {"sequence": "W" * 80}]
    selected = adapter.select(pool, obs, round_idx=1)
    assert len(selected) == 2
    snap = adapter.gp_snapshot()
    assert snap["available"] is True
    assert snap["dimension"] == 30


def test_protein_encoder_optional_developability_constraints(tmp_path):
    enc = _make_encoder(
        tmp_path,
        {
            "mode": "fixed",
            "seq_key": "cdrh3",
            "length": 11,
            "max_cysteine": 1,
            "max_hydrophobic_run": 4,
            "hydrophobic_residues": "AILMFWVY",
            "max_aromatic": 2,
            "aromatic_residues": "FWY",
            "net_charge_range": [-1.0, 2.0],
            "forbid_regex": ["N[^P][ST]"],
        },
    )
    # Valid sequence (0 Cys, max hrun 1, 2 aromatic Y/Y, charge = +1)
    assert enc.canonicalize({"cdrh3": "ARDGSYGYRGD"}) is not None
    # Too many cysteines
    assert enc.canonicalize({"cdrh3": "ACDCGSGDRGD"}) is None
    # Hydrophobic run of 5 (AILMF)
    assert enc.canonicalize({"cdrh3": "AILMFGSDRGD"}) is None
    # Too many aromatic (F, W, Y = 3)
    assert enc.canonicalize({"cdrh3": "AFWYGSRDGRD"}) is None
    # Net charge too negative (-3)
    assert enc.canonicalize({"cdrh3": "ADDEGSGRDGD"}) is None
    # Net charge too positive (+3)
    assert enc.canonicalize({"cdrh3": "ARKRGSGRGKD"}) is None
    # Forbidden N-glycosylation motif N[^P][ST]
    assert enc.canonicalize({"cdrh3": "ANASGSGRDGD"}) is None
    # N-P-S is allowed
    assert enc.canonicalize({"cdrh3": "ANPSGSGRDGD"}) is not None


def test_variable_length_spectrum_v2_features_and_gp_integration(tmp_path):
    import numpy as np

    from ldm_rl.cases.gp import kernel_matrix
    from ldm_rl.reward.gp_joint import gp_joint
    from ldm_rl.reward.rewards import reward_marginal, reward_single

    enc = _make_encoder(
        tmp_path,
        {
            "mode": "variable_length",
            "representation": "spectrum_v2",
            "seq_key": "sequence",
            "min_length": 1,
            "max_length": 100,
        },
        version="bio-harbor-m-varlen-v2",
    )
    assert enc.dimension == 863
    assert enc.categorical_dims == ()
    assert enc.tanimoto_dims == tuple(range(743))
    assert enc.continuous_dims == tuple(range(743, 863))
    assert enc.continuous_groups == ()

    # Edge lengths 1, 2, 3 remain finite and normalize k-mer frequencies cleanly.
    v1 = _encode(enc, {"sequence": "A"})
    assert v1.metadata["representable"] is True and len(v1.values) == 863
    assert all(math.isfinite(x) for x in v1.values)
    assert sum(v1.values[:400]) == 0.0 and sum(v1.values[400:743]) == 0.0

    v2 = _encode(enc, {"sequence": "AK"})
    assert v2.metadata["representable"] is True and all(math.isfinite(x) for x in v2.values)
    assert math.isclose(sum(v2.values[:400]), 1.0, rel_tol=1e-12)
    assert sum(v2.values[400:743]) == 0.0

    v3 = _encode(enc, {"sequence": "AKD"})
    assert v3.metadata["representable"] is True and all(math.isfinite(x) for x in v3.values)
    assert math.isclose(sum(v3.values[:400]), 1.0, rel_tol=1e-12)
    assert math.isclose(sum(v3.values[400:743]), 1.0, rel_tol=1e-12)

    # Identical composition with reversed sequence yields distinct Tanimoto, segment, and AC blocks.
    seq = "ILVMFWYKRDEAGSTNQHPC" * 2 + "AAKKDDLLFFWWYYGGSSPP"
    rev = seq[::-1]
    vs = _encode(enc, {"sequence": seq})
    vr = _encode(enc, {"sequence": rev})
    assert vs.metadata["representable"] is True and vr.metadata["representable"] is True
    assert math.isclose(sum(vs.values[:400]), 1.0, rel_tol=1e-12)
    assert math.isclose(sum(vs.values[400:743]), 1.0, rel_tol=1e-12)
    assert vs.values[:743] != vr.values[:743]
    assert vs.values[743:795] == pytest.approx(vr.values[743:795], rel=0, abs=1e-12)
    assert vs.values[795:843] != vr.values[795:843]

    # Alternating vs blocky composition yields distinct lag autocorrelation features.
    alt = ("KD" * 25)
    blk = ("K" * 25) + ("D" * 25)
    va = _encode(enc, {"sequence": alt})
    vb = _encode(enc, {"sequence": blk})
    assert va.values[843:] != vb.values[843:]

    # Unknown representation fails loudly.
    with pytest.raises(ValueError, match="unknown variable_length representation"):
        _make_encoder(
            tmp_path,
            {
                "mode": "variable_length",
                "representation": "invalid_rep",
                "seq_key": "sequence",
                "min_length": 40,
                "max_length": 100,
            },
        )

    # Full CaseAdapter + additive_tanimoto_matern52 GP + gp_joint + reward parity.
    (tmp_path / "public").mkdir(exist_ok=True)
    (tmp_path / "public" / "task.md").write_text("# test\n", encoding="utf-8")
    case = CaseConfig(
        case_id="m0002",
        version="1",
        backend="discovery_bench",
        metric="objective",
        direction="maximize",
        candidate={"format": "json", "suffixes": [".json"], "max_bytes": 16384, "submit_max": 4},
        images={"scorer": "bio-verifier-struct:v1", "agent": "bio-agent:v1"},
        scorer={"argv": ["python3", "/opt/bench/grade_struct.py"], "timeout_sec": 300},
        bo={
            "encoder": {
                "name": "ProteinSequenceEncoder",
                "version": "bio-harbor-m-varlen-v2",
                "params": {
                    "mode": "variable_length",
                    "representation": "spectrum_v2",
                    "seq_key": "sequence",
                    "min_length": 40,
                    "max_length": 100,
                },
            },
            "gp": {"kernel": "additive_tanimoto_matern52", "feature_scale_floor": 0.2, "min_fit": 2},
            "selector": {"name": "ucb_kb", "beta": 2.0, "pool_size": 16, "k": 2, "seed": 0},
        },
        reward={"utility": "improvement_over_incumbent"},
        public={
            "instruction": "public/task.md",
            "files": [],
            "metric_keys": ["objective"],
            "failure_reasons": ["invalid_candidate", "scorer_failed", "timeout"],
        },
        campaign={"rounds": 5, "leaves": 2},
        root=tmp_path,
    )
    adapter = CaseAdapter(case)
    obs = [
        {"status": "succeeded", "candidate": {"sequence": "A" * 45}, "metrics": {"objective": 0.2}},
        {"status": "succeeded", "candidate": {"sequence": "K" * 75}, "metrics": {"objective": 0.8}},
        {"status": "succeeded", "candidate": {"sequence": "D" * 95}, "metrics": {"objective": 0.4}},
        {"status": "succeeded", "candidate": {"sequence": ("ILV" * 20)}, "metrics": {"objective": 0.6}},
    ]
    pool = [{"sequence": "K" * 70}, {"sequence": "E" * 55}, {"sequence": "W" * 80}]
    selected = adapter.select(pool, obs, round_idx=1)
    assert len(selected) == 2
    snap = adapter.gp_snapshot()
    assert snap["available"] is True
    assert snap["dimension"] == 863
    gp = adapter.selector.gp
    assert [c["type"] for c in gp.kernel["components"]] == ["tanimoto", "matern52"]

    q_vecs = [adapter.encoder.encode(Candidate(str(i), json.dumps(d), str(i))).values for i, d in enumerate(pool)]
    q_arr = np.asarray(q_vecs, dtype=float)
    z = (q_arr - gp.x_mean) / gp.x_std
    cross = kernel_matrix(z, gp.Xz, gp.kernel)
    projected = np.linalg.solve(gp.L, cross.T)
    expected_mean = gp.y_mean + cross @ gp.alpha * gp.y_std
    expected_cov = (kernel_matrix(z, z, gp.kernel) - projected.T @ projected) * gp.y_std ** 2
    actual_mean, actual_cov = gp_joint(snap, q_arr)
    np.testing.assert_allclose(actual_mean, expected_mean, rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual_cov, expected_cov, rtol=0, atol=1e-12)

    reward_snap = {"snapshot_id": "test", "incumbent": {"I_t": 0.5}, "gp": snap}
    episodes = [
        {
            "episode_id": str(i),
            "status": "ok",
            "admission": [{"canonical_id": str(i), "reason": None}],
            "features_by_canonical_id": {str(i): q_vecs[i]},
        }
        for i in range(2)
    ]
    assert math.isfinite(reward_single(reward_snap, episodes[0], n_mc=32, seed=4).value)
    assert all(math.isfinite(r.value) for r in reward_marginal(reward_snap, episodes, n_mc=32, seed=4))
