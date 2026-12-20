import json
import math
import subprocess
from argparse import Namespace
from pathlib import Path

import pytest

from tasks.minibinder import boltz_prodigy_oracle as ensemble
from tasks.minibinder import boltz_weighted_oracle as weighted
from tasks.minibinder import no_contact_penalty as penalty
from tasks.minibinder.core import structure_scoring as scoring
from tasks.minibinder.feedback.contracts import FAST, AFFINITY
from tests.test_hub_boltz_prodigy import route
from tests.test_hub_boltz_weighted import weighted_route


def test_prodigy_explicit_no_contacts_only(tmp_path, monkeypatch):
    args = Namespace(prodigy=tmp_path / 'prodigy', binder_chain='B', target_chain='A',
                     temperature_c=25, prodigy_version='test')
    result = subprocess.CompletedProcess([], 0, 'Error processing model: No contacts found for selection\n', '')
    monkeypatch.setattr(scoring.subprocess, 'run', lambda *a, **k: result)
    with pytest.raises(scoring.NoInterfaceContactsError):
        scoring.predict_affinity(tmp_path / 'model.cif', args, tmp_path)
    assert 'No contacts' in (tmp_path / 'prodigy.stdout.txt').read_text()
    for text in ('', 'Error processing model: Missing chain B\n',
                 'Error processing model: No contacts found for selection\nError processing model: Invalid coordinates\n'):
        result.stdout = text
        with pytest.raises(ValueError) as caught:
            scoring.predict_affinity(tmp_path / 'model.cif', args, tmp_path)
        assert not isinstance(caught.value, scoring.NoInterfaceContactsError)
    def failed(*a, **k):
        raise subprocess.CalledProcessError(1, 'prodigy')
    monkeypatch.setattr(scoring.subprocess, 'run', failed)
    with pytest.raises(subprocess.CalledProcessError):
        scoring.predict_affinity(tmp_path / 'model.cif', args, tmp_path)


@pytest.mark.parametrize('value', [True, None, '0', math.nan, math.inf, -math.inf, 1e6, -1e6])
def test_invalid_penalty_rejected_at_route_registration(route, value):
    with pytest.raises(ValueError):
        weighted_route(route, **{penalty.FIELD: value})


def test_energy_conversion():
    assert penalty.parameters({}, 25) is None
    zero = penalty.parameters({penalty.FIELD: 0}, 25)
    assert zero['effective_kd_molar'] == 1
    assert zero['effective_pkd'] == 0
    value = penalty.parameters({penalty.FIELD: -4.093}, 25)
    assert value['effective_pkd'] == pytest.approx(3, abs=.001)


def test_frozen_zero_energy_configuration():
    source = Path(__file__).resolve().parents[1] / 'config/hub/no-contact-penalty.zero-energy.json'
    config = json.loads(source.read_text())
    policy = penalty.parameters(config['config_patch'], config['historical_reference']['temperature_c'])
    assert policy['effective_kd_molar'] == 1.0
    assert policy['effective_pkd'] == 0.0
    assert config['config_patch'][penalty.FIELD] > config['historical_reference']['historical_max_delta_g_kcal_mol']
    result = weighted.weighted_affinity([policy['effective_kd_molar'], 1e-8, 1e-9], [.75, .25, 0])
    assert result['pkd'] == pytest.approx(.75 * policy['effective_pkd'] + .25 * 8)


def test_hub_requires_same_penalty_for_b_and_q(tmp_path, route):
    from ldm_tts.hub.server import running
    b = weighted_route(route, **{penalty.FIELD: 0.0})
    q = dict(b, evaluation=AFFINITY, result_unit='M', config={'profile': route['config']['profile']})
    with running(tmp_path / 'hub') as (hub, _):
        with pytest.raises(ValueError, match='share the Boltz ensemble'):
            hub.validate_routes({'routes': [b, q], 'mock_enabled': True})
        q['config'][penalty.FIELD] = 0.0
        assert len(hub.validate_routes({'routes': [b, q], 'mock_enabled': True})['routes']) == 2


def install_mock(monkeypatch, failure=scoring.NoInterfaceContactsError):
    folds, scores = [], []
    def fold(a, sequence, p, seed, gpu):
        folds.append(seed)
        (a / 'model.cif').write_text(str(seed))
        return dict(directory=str(a), structure_sha256=str(seed))
    def score(a, directory, p):
        seed = int((directory / 'model.cif').read_text())
        scores.append(seed)
        if seed == 43:
            raise failure('no contacts' if failure is scoring.NoInterfaceContactsError else 'system failure')
        return {'prediction': {'kd_molar': {19: 1e-8, 101: 1e-9}[seed]}}
    monkeypatch.setattr(ensemble, 'run_conformer', fold)
    monkeypatch.setattr(ensemble, 'run_affinity', score)
    monkeypatch.setattr(ensemble, 'validate_chains', lambda *a: None)
    return folds, scores


def test_penalty_continues_ensemble_cache_protocol_and_receipt(tmp_path, monkeypatch, route):
    folds, scores = install_mock(monkeypatch)
    s, p = tmp_path / 'shared', tmp_path / 'private'
    spec = dict(target_construct_id='target', sequence='A' * 40, assay=FAST)
    legacy = weighted_route(route, affinity_weights_worst_to_best=[.75, .25, 0])
    with pytest.raises(scoring.NoInterfaceContactsError):
        weighted.score_reference(s, p, spec, legacy)
    assert folds == [19, 43]
    new = weighted_route(route, affinity_weights_worst_to_best=[.75, .25, 0],
                         **{penalty.FIELD: 0})
    identity, kd = weighted.score_reference(s, p, spec, new)
    assert kd == pytest.approx(.01)  # 0.75 * 0 + 0.25 * 8 = pKd 2.
    assert folds == [19, 43, 101]  # Cached structures reused; third seed now evaluated.
    saved_counts = (len(folds), len(scores))
    assert weighted.score_reference(s, p, spec, new) == (identity, kd)
    assert (len(folds), len(scores)) == saved_counts
    assert new['config']['fingerprint'] != legacy['config']['fingerprint']
    assert weighted.validate_route(new) is None  # Normalization is idempotent.
    reports = [json.loads(f.read_text()) for f in p.glob('boltz-prodigy-policy/*/completed.json')]
    penalized = [r['value']['prediction'] for r in reports if r['value']['prediction'].get('status') == 'no_contact']
    assert len(penalized) == 1 and penalized[0]['delta_g_kcal_mol'] is None
    assert penalized[0]['kd_source'] == 'configured_penalty'
    b = weighted.evaluate_receipt(s, p, spec, new)
    qroute = dict(new, evaluation=AFFINITY, result_unit='M', config={
        'profile': route['config']['profile'], 'affinity_weights_worst_to_best': [.75, .25, 0], penalty.FIELD: 0})
    weighted.validate_route(qroute)
    q = weighted.evaluate_receipt(s, p, {**spec, 'assay': AFFINITY}, qroute)
    assert b['outcome'] == q['outcome'] == 'valid'
    assert set(b['measurement']) == {'binding_detected'}
    assert q['measurement']['kd']['relation'] == 'gt'
    assert 'penalty' not in json.dumps([b, q])
    changed = weighted_route(route, affinity_weights_worst_to_best=[.75, .25, 0], **{penalty.FIELD: -4.093})
    changed_id, changed_kd = weighted.score_reference(s, p, spec, changed)
    assert changed_id != identity and changed_kd < kd
    assert folds == [19, 43, 101]
    with pytest.raises(scoring.NoInterfaceContactsError):
        weighted.score_reference(s, p, spec, legacy)  # Old policy never reads penalty cache.


@pytest.mark.parametrize('failure', [RuntimeError, ValueError])
def test_penalty_does_not_mask_other_failures(tmp_path, monkeypatch, route, failure):
    install_mock(monkeypatch, failure)
    new = weighted_route(route, **{penalty.FIELD: 0})
    with pytest.raises(failure, match='system failure'):
        weighted.score_reference(tmp_path / 's', tmp_path / 'p',
            dict(target_construct_id='target', sequence='A' * 40), new)


def test_invalid_structure_cannot_receive_penalty(tmp_path, monkeypatch, route):
    install_mock(monkeypatch)
    def invalid(*a):
        raise ValueError('invalid structure')
    monkeypatch.setattr(ensemble, 'validate_chains', invalid)
    with pytest.raises(ValueError, match='invalid structure'):
        weighted.score_reference(tmp_path / 's', tmp_path / 'p',
            dict(target_construct_id='target', sequence='A' * 40), weighted_route(route, **{penalty.FIELD: 0}))
