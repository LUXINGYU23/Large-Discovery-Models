import json
from types import SimpleNamespace

import numpy as np
import pytest

from tasks.minibinder.core.schedule import AFFINITY, FAST
from tasks.minibinder.hub_adapter import mock_result, validate_route
from tasks.minibinder.repro.synthetic_mf.calibrate_search import fit
from tasks.minibinder.repro.synthetic_mf.search import load_calibration, mock_routes
from tasks.minibinder.repro.synthetic_mf.world import MockOracleV2, random_families


def test_calibration_targets_and_profile_does_not_accept_seen_seeds(tmp_path):
    rows = random_families(12001, 32)
    rounds = [{"wet": [{"sequence": row.sequence} for row in rows if row.round == number]}
              for number in range(1, 7)]
    profile = fit([{"seed": 12001, "rounds": rounds}], "moderate")
    assert profile["expected_rate"] == pytest.approx(.15)
    assert profile["expected_quantitative_hit_rate"] == pytest.approx(.30)
    path = tmp_path / "profile.json"
    budget = dict(warmup=32, between=4, compute_batch=8, quota=32)
    path.write_text(json.dumps({"budget": budget, "development_seeds": [12001], "validation_seeds": [12011],
                                "accepted": True, "scenarios": {"moderate": profile}}), encoding="utf-8")
    args = SimpleNamespace(**budget, seeds=[42])
    assert load_calibration(path, args) == {"moderate": profile}
    args.seeds = [12011]
    with pytest.raises(ValueError, match="held out"):
        load_calibration(path, args)


def test_v2_routes_are_reproducible_and_dont_return_hidden_values():
    calibration = {"moderate": {"mock_world": {"version": 2, "pkd_center": .2, "pkd_scale": 2.5},
                                 "fast_logit_offset": -.4}}
    routes = mock_routes([("moderate", 42)], calibration)
    assert len(routes) == 3
    oracle = MockOracleV2(42, "moderate", pkd_center=.2, pkd_scale=2.5)
    for route in routes:
        validate_route(route)
        evaluation = route["evaluation"]
        for x in ("A" * 40, "M" * 100, "AGT" * 17):
            spec = {"target_construct_id": route["target"], "sequence": x, "assay": evaluation}
            first = mock_result(spec, route)
            assert first == mock_result(spec, route)
            assert 4 <= oracle.reference(x) <= 9
            if evaluation in (FAST, AFFINITY):
                assert first == {"outcome": "valid", "measurement": oracle.measurement(x, evaluation, fast_logit_offset=-.4)}
            else:
                assert first["compute_score"] == oracle.compute(x)
            assert "reference" not in json.dumps(first)
    stress = MockOracleV2(42, "proxy_bias", pkd_center=.2, pkd_scale=2.5)
    assert np.array_equal(oracle.positions, stress.positions)
    for row in random_families(42, 16, rounds=1):
        assert stress.reference(row.sequence) == oracle.reference(row.sequence)
        for assay in (FAST, AFFINITY):
            assert stress.measurement(row.sequence, assay, fast_logit_offset=-.4) == oracle.measurement(
                row.sequence, assay, fast_logit_offset=-.4)
