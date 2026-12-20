import json
import math
from copy import deepcopy

import pytest
from tests.test_hub_boltz_prodigy import route
from tasks.minibinder import boltz_prodigy_oracle as legacy, boltz_weighted_oracle as oracle
from tasks.minibinder.feedback.contracts import FAST, AFFINITY


def weighted_route(route, **overrides):
    row = deepcopy(route)
    row['provider'] = oracle.PROVIDER
    row['config'] = {'profile': route['config']['profile'], **overrides}
    oracle.validate_route(row)
    return row


def test_rank_weighted_pkd_and_probability():
    for values in ([1e-6, 1e-7, 1e-8], [1e-8, 1e-6, 1e-7]):
        result = oracle.weighted_affinity(values)
        assert result['pkd'] == pytest.approx(6.5)
        assert result['kd_molar'] * 1e9 == pytest.approx(316.227766)
        assert oracle.detection_probability(result['kd_molar'], {})['probability'] == pytest.approx(.0316227766)
    assert oracle.weighted_affinity([1e-7] * 3)['kd_molar'] == pytest.approx(1e-7)
    for nm, probability in [(1, 1), (10, 1), (100, .1), (1000, .01), (10000, .001)]:
        assert oracle.detection_probability(nm * 1e-9, {})['probability'] == pytest.approx(probability)
    for values in ([1e-7], [0, 1e-7, 1e-8], [math.nan, 1e-7, 1e-8]):
        with pytest.raises(ValueError):
            oracle.weighted_affinity(values)


def test_weakest_two_trial_excludes_best_and_is_order_independent():
    from itertools import permutations
    for values in permutations([1e-6, 1e-7, 1e-8]):
        result = oracle.weighted_affinity(values, [.75, .25, 0])
        assert result['pkd'] == pytest.approx(6.25)
        assert result['kd_molar'] * 1e9 == pytest.approx(562.341325)
        assert oracle.detection_probability(result['kd_molar'], {})['probability'] == pytest.approx(.0177827941)
    # Improving only the best conformer cannot improve either receipt source.
    assert oracle.weighted_affinity([1e-6, 1e-7, 1e-12], [.75, .25, 0])['pkd'] == pytest.approx(6.25)
    # The rank is determined from three valid conformers, even with zero weight.
    with pytest.raises(ValueError):
        oracle.weighted_affinity([1e-6, 1e-7, math.nan], [.75, .25, 0])


@pytest.mark.parametrize('w', [[.5, .5], [.6, .3, .2], [-.1, .5, .6], [math.nan, .3, .1]])
def test_invalid_weights(route, w):
    with pytest.raises(ValueError):
        weighted_route(route, affinity_weights_worst_to_best=w)


def test_legacy_cache_reuse_new_receipts_and_restart(tmp_path, monkeypatch, route):
    calls = []
    def fold(a, sequence, profile, seed, gpu):
        calls.append(seed)
        (a / 'model.cif').write_text(str(seed))
        return dict(directory=str(a), structure_sha256=str(seed))
    def affinity(a, directory, profile):
        seed = int((directory / 'model.cif').read_text())
        return {'prediction': {'kd_molar': {19: 1e-6, 43: 1e-7, 101: 1e-8}[seed]}}
    monkeypatch.setattr(legacy, 'run_conformer', fold)
    monkeypatch.setattr(legacy, 'run_affinity', affinity)
    spec = dict(target_construct_id='target', sequence='A' * 40, assay=FAST)
    shared, private = tmp_path / 's', tmp_path / 'p'
    old_id, old_kd = legacy.score_reference(shared, private, spec, route)
    old_receipt = legacy.evaluate_receipt(shared, private, spec, route)
    new_route = weighted_route(route)
    new_id, new_kd = oracle.score_reference(shared, private, spec, new_route)
    assert new_id != old_id and new_kd < old_kd
    first = oracle.evaluate_receipt(shared, private, spec, new_route)
    assert first == oracle.evaluate_receipt(shared, private, {**spec, 'campaign_id': 'fork'}, new_route)
    assert len(list(private.glob('detection/*/completed.json'))) == 2
    assert calls == [19, 43, 101]
    assert legacy.evaluate_receipt(shared, private, spec, route) == old_receipt
    q = dict(new_route, evaluation=AFFINITY, result_unit='M', config={'profile': route['config']['profile']})
    oracle.validate_route(q)
    assert q['config']['fingerprint'] == new_route['config']['fingerprint']
    actual = oracle.evaluate_receipt(shared, private, {**spec, 'assay': AFFINITY}, q)
    assert set(actual) == {'outcome', 'measurement'}
    assert set(first['measurement']) == {'binding_detected'}
    assert calls == [19, 43, 101]
    # A changed aggregation has a distinct identity, still no physical computation.
    trial = weighted_route(route, affinity_weights_worst_to_best=[.75, .25, 0])
    trial_id, trial_kd = oracle.score_reference(shared, private, spec, trial)
    assert trial_id not in (new_id, old_id)
    assert trial_kd == pytest.approx(10 ** -6.25, rel=1e-10, abs=0)
    assert trial['config']['fingerprint'] != new_route['config']['fingerprint']
    trial_receipt = oracle.evaluate_receipt(shared, private, spec, trial)
    assert trial_receipt == oracle.evaluate_receipt(shared, private, spec, trial)
    assert len(list(private.glob('detection/*/completed.json'))) == 3
    trial_q = dict(trial, evaluation=AFFINITY, result_unit='M', config={
        'profile': route['config']['profile'], 'affinity_weights_worst_to_best': [.75, .25, 0]})
    oracle.validate_route(trial_q)
    assert trial_q['config']['fingerprint'] == trial['config']['fingerprint']
    assert legacy.evaluate_receipt(shared, private, spec, route) == old_receipt
    assert oracle.evaluate_receipt(shared, private, spec, new_route) == first
    assert calls == [19, 43, 101]
    changed = weighted_route(route, affinity_weights_worst_to_best=[1, 0, 0])
    changed_id, kd = oracle.score_reference(shared, private, spec, changed)
    assert changed_id != new_id and kd == pytest.approx(old_kd)
    assert calls == [19, 43, 101]


def test_weighted_router_guards(tmp_path, route):
    from ldm_tts.hub.server import running
    new = weighted_route(route)
    with running(tmp_path / 'h') as (hub, _):
        cfg = {'routes': [new], 'mock_enabled': True}
        normalized = hub.validate_routes(cfg)
        assert hub.validate_routes(normalized) == normalized
        public = dict(target='target', evaluation='compute.affinity_prediction', provider='mock.affinity', result_unit='M', config={})
        assert len(hub.validate_routes({'routes': [new, public], 'mock_enabled': True})['routes']) == 2
        from experiment_service.service import Problem
        with pytest.raises(Problem, match='not available to this session'):
            hub.structure_owner('test', 'f'*64)
        q = dict(new, evaluation=AFFINITY, result_unit='M', config={'profile': route['config']['profile'], 'affinity_weights_worst_to_best': [.5, .3, .2]})
        with pytest.raises(ValueError, match='share the Boltz ensemble'):
            hub.validate_routes({'routes': [new, q], 'mock_enabled': True})
