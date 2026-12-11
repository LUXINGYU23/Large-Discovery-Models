import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from discovery_suite.posterior import posterior_snapshot
from ldm_tts.contracts import EvaluationResult, Observation

import ldm_rl.cases.adapter as adapter_module
from ldm_rl.cases.adapter import CaseAdapter
from ldm_rl.cases.config import load_case

CASES = Path(__file__).parents[1] / "src/ldm_rl/cases"


def candidate(value=1.0):
    return {
        "model_weights": [1, 1, 1],
        "model_share": value,
        "memory": 1,
        "penetration": 1,
        "surface_share": 0,
        "mix": 1,
        "wind_power": 1,
        "strat": 1,
        "mix_depth": 1,
        "weather": 0,
    }


@pytest.fixture
def adapter():
    return CaseAdapter(load_case(CASES / "dev_d085/case.yaml"))


@pytest.mark.parametrize("case_id", ["dev_d085", "dev_d313"])
def test_r0_snapshot_and_public_material(case_id, tmp_path):
    case = load_case(CASES / case_id / "case.yaml")
    adapter = CaseAdapter(case)
    out = adapter.r0_snapshot(tmp_path / "r0")
    state = json.loads((out / "visible/state.json").read_text())
    history = json.loads((out / "visible/history.json").read_text())
    meta = json.loads((out / "meta.json").read_text())
    assert state["remaining_evaluations"] == case.campaign["rounds"] * case.bo["selector"]["k"]
    assert state["round"] == meta["round"] == 0
    assert history == {"observations": []}
    assert not meta["gp_available"]
    assert not json.loads((out / "private/gp.json").read_text())["available"]
    assert (out / "private/receipts.jsonl").read_text() == ""
    for name in case.public["files"]:
        assert (out / "visible/public" / name).read_bytes() == (case.root / "public" / name).read_bytes()
    visible = "\n".join(p.read_text() for p in (out / "visible").rglob("*") if p.is_file())
    for token in case.scorer["argv"]:
        if token not in ("python3", "-I"):
            assert token not in visible
    for token in ("reference.json", "incumbent.json", "score.py", "scorer exception secret"):
        assert token not in visible


def test_admission_preserves_duplicate_positions_and_excludes_history(adapter, tmp_path):
    first = tmp_path / "first.json"
    same = tmp_path / "same.json"
    invalid = tmp_path / "invalid.json"
    unrepresentable = tmp_path / "unrepresentable.json"
    measured = tmp_path / "measured.json"
    first.write_text(json.dumps(candidate()))
    same.write_text(json.dumps(candidate(), sort_keys=True, indent=2))
    invalid.write_text("{")
    unrepresentable.write_text("{}")
    measured.write_text(json.dumps(candidate(1.5)))
    measured_id = adapter.admit([measured], [])[0]["canonical_id"]
    results = adapter.admit(
        [first, same, invalid, unrepresentable, measured], [{"candidate_id": measured_id}]
    )
    assert results[0]["canonical_id"] == results[1]["canonical_id"]
    assert results[0]["canonical_id"] is not None
    assert results[0]["reason"] is results[1]["reason"] is None
    assert [item["reason"] for item in results[2:]] == [
        "invalid_candidate_file",
        "unrepresentable",
        "already_measured",
    ]
    assert results[4]["canonical_id"] == measured_id


def test_fitted_gp_matches_ds_snapshot_and_selects(adapter):
    records = []
    upstream = []
    for i, value in enumerate((0.5, 1.0, 1.5)):
        payload = candidate(value)
        c = adapter._candidate(payload)
        result = EvaluationResult(c.candidate_id, "succeeded", metrics={"objective": float(i + 1)})
        upstream.append(Observation(c, result))
        records.append(
            {
                "candidate_id": c.candidate_id,
                "candidate": payload,
                "status": "succeeded",
                "metrics": {"objective": float(i + 1)},
            }
        )
    adapter.fit_gp(records)
    actual = adapter.gp_snapshot()
    expected = posterior_snapshot("D085", upstream)
    assert actual["available"] and actual["training_count"] == 3
    for field in (
        "x_mean",
        "x_scale",
        "training_features",
        "alpha",
        "cholesky",
        "lengthscale",
        "target_mean",
        "target_scale",
    ):
        np.testing.assert_allclose(actual[field], expected[field])
    pool = [candidate(0.6), candidate(1.1), candidate(1.6)]
    assert adapter.encode(pool).shape == (3, adapter.encoder.dimension)
    selected = adapter.select(pool, records)
    assert len(selected) == 2
    assert len({c.candidate_id for c in selected}) == 2


def test_configured_minimum_and_feature_floor(adapter):
    bo = {**adapter.case.bo, "gp": {**adapter.case.bo["gp"], "min_fit": 3, "feature_scale_floor": 0.4}}
    configured = CaseAdapter(replace(adapter.case, bo=bo))
    records = [
        {"candidate": candidate(value), "status": "succeeded", "metrics": {"objective": float(i)}}
        for i, value in enumerate((0.5, 1.0, 1.5))
    ]
    configured.fit_gp(records[:2])
    assert not configured.gp_snapshot()["available"]
    configured.fit_gp(records)
    assert min(configured.gp_snapshot()["x_scale"]) >= 0.4


def test_second_case_encodes_and_selects():
    adapter = CaseAdapter(load_case(CASES / "dev_d313/case.yaml"))
    baseline = json.loads((CASES / "dev_d313/public/baseline.json").read_text())
    pool = [json.loads(json.dumps(baseline)) for _ in range(3)]
    for i, item in enumerate(pool):
        item["turbines"][0][0] += i
    assert adapter.encode(pool).shape == (3, adapter.encoder.dimension)
    assert len(adapter.select(pool, [])) == 2


def test_private_scorer_details_are_not_returned_publicly(adapter, monkeypatch):
    c = adapter._candidate(candidate())

    def failure(*args):
        return EvaluationResult(
            c.candidate_id,
            "failed",
            metrics={"objective": 1, "secret_metric": 2},
            error="scorer exception secret",
        )

    monkeypatch.setattr(adapter_module, "score", failure)
    public, private = adapter.evaluate(c)
    assert public == {"status": "failed", "reason": "scorer_failed", "metrics": {"objective": 1}}
    assert private["error"] == "scorer exception secret"
    assert "secret_metric" not in json.dumps(public)

    def timeout(*args):
        raise TimeoutError("scorer exception secret")

    monkeypatch.setattr(adapter_module, "score", timeout)
    public, private = adapter.evaluate(c)
    assert public == {"status": "failed", "reason": "timeout", "metrics": {}}
    assert "scorer exception secret" in private["error"]


def test_unsupported_backend_is_rejected(adapter):
    with pytest.raises(ValueError, match="unsupported case backend"):
        CaseAdapter(replace(adapter.case, backend="unsupported"))


def test_admit_propagates_os_error_and_rejects_invalid_utf8(adapter, tmp_path):
    missing = tmp_path / "unsynced.json"
    with pytest.raises(FileNotFoundError):
        adapter.admit([missing], [])
    bad_utf8 = tmp_path / "binary.json"
    bad_utf8.write_bytes(b"\xff\xfe\x00")
    assert adapter.admit([bad_utf8], []) == [{"canonical_id": None, "reason": "invalid_candidate_file"}]


def test_fit_gp_rejects_invalid_candidate_with_value_error(adapter):
    records = [{
        "candidate_id": "bad",
        "candidate": "ldm-artifact-v1:" + "0" * 64,
        "status": "succeeded",
        "metrics": {"objective": 1.0},
    }]
    with pytest.raises(ValueError, match="invalid candidate payload"):
        adapter.fit_gp(records)


def test_adapter_preserves_hybrid_gp_selector_across_fit_and_select(adapter):
    from ldm_rl.cases.gp import AdditiveGPSurrogate, HybridGPSelector

    adapter.selector = HybridGPSelector(
        objective_name=adapter.case.metric,
        direction=adapter.case.direction,
        categorical_dims=[0],
        continuous_dims=range(1, adapter.encoder.dimension),
        feature_version=adapter.encoder.version,
        pool_size=16,
        seed=0,
        beta=1.0,
        min_training_observations=2,
    )
    records = [
        {"candidate": candidate(0.5), "status": "succeeded", "metrics": {"objective": 1.0}},
        {"candidate": candidate(1.5), "status": "succeeded", "metrics": {"objective": 2.0}},
    ]
    selected = adapter.select([candidate(0.6), candidate(1.1), candidate(1.6)], records)
    assert len(selected) == 2
    assert isinstance(adapter.selector.gp, AdditiveGPSurrogate)
    assert adapter.selector.gp.ready
    snap = adapter.gp_snapshot()
    assert snap["available"] and snap["kernel"]["type"] == "additive"
