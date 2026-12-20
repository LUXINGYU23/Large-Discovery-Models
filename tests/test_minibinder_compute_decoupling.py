"""Public C pKd and independent structure tools must not share observation semantics."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tasks.minibinder import structure_provider as provider
from tasks.minibinder.compute_protocol import pkd, check_route
from tasks.minibinder.bo.modeling.priors import sequence_prior_means
from tasks.minibinder.structure_artifacts import file_ref, resolve_file


def profile(tmp_path, *, predictor=True):
    assets = tmp_path / 'assets'; assets.mkdir(exist_ok=True)
    for name in ('prodigy', 'ipsae.py', 'python', 'model.safetensors.index.json', 'ccd.pkl', 'config.json'):
        (assets / name).write_text(name)
    value = dict(target='target', target_sequence='A'*40, prodigy=str(assets/'prodigy'),
                 prodigy_version='test', ipsae_script=str(assets/'ipsae.py'))
    if predictor:
        value.update(python=str(assets/'python'), model_dir=str(assets), model_version='test', gpu=0)
    path = tmp_path / ('fold-profile.json' if predictor else 'score-profile.json')
    path.write_text(json.dumps(value))
    return path


def route(profile, operation='compute.score', backend='local.esmfold2_prodigy', unit='pKd'):
    row = dict(evaluation=operation, provider=backend, result_unit=unit, target='target',
               delivery='automatic', feedback_source='external', config=dict(profile=str(profile)))
    provider.validate_route(row)
    return row


def specimen():
    return dict(sequence='G'*40, target_construct_id='target', candidate_id='c1', round=1)


def fake_prediction(attempt, *_):
    out = attempt / 'prediction'; out.mkdir()
    (out/'model.cif').write_text('test pose')
    (out/'native-confidence.npz').write_bytes(b'test confidence')
    return str(out)


@pytest.mark.parametrize('kd,expected', [(1e-6, 6.), (1e-8, 8.), (1e-9, 9.)])
def test_pkd_units(kd, expected):
    assert pkd(kd) == expected


@pytest.mark.parametrize('kd', [0., -1., float('nan'), float('inf'), None, True])
def test_invalid_kd(kd):
    with pytest.raises(ValueError, match='kd_molar'):
        pkd(kd)


def test_prior_and_protocol_boundaries():
    assert sequence_prior_means(SimpleNamespace())[0] == .5
    with pytest.raises(ValueError, match='bo-prior-compute-mean'):
        sequence_prior_means(SimpleNamespace(compute_score_protocol='esmfold2_prodigy'))
    args = SimpleNamespace(compute_score_protocol='esmfold2_prodigy', bo_prior_compute_mean=5.8)
    assert sequence_prior_means(args)[0] == 5.8
    with pytest.raises(ValueError, match='mismatch'):
        check_route(args, dict(provider='local.ipsae', result_unit='ipSAE'))
    from tasks.minibinder.ldm_task.procedure import parse_args
    with pytest.raises(SystemExit):
        parse_args(['--backend','mock','--llm-agent','pure','--compute-score-protocol','esmfold2_prodigy'])


def test_predict_then_affinity_then_formal_reuses_stages(tmp_path, monkeypatch):
    p = profile(tmp_path); base = tmp_path/'public'; base.mkdir()
    calls = dict(fold=0, affinity=0)
    def fold(*args):
        calls['fold'] += 1
        return fake_prediction(*args)
    def affinity(*args):
        calls['affinity'] += 1
        return dict(kd_molar=1e-8, delta_g_kcal_mol=-10.9, temperature_c=25.)
    monkeypatch.setattr(provider, 'run_prediction', fold)
    monkeypatch.setattr(provider, 'predict_affinity', affinity)
    monkeypatch.setattr(provider, 'run_score', lambda *_: pytest.fail('C must not run ipSAE'))
    folded = provider.evaluate(base, specimen(), route(p, 'compute.structure', 'local.structure', 'structure'))
    spec = dict(specimen(), structure_id=folded['structure_id'])
    cpu_route = route(profile(tmp_path, predictor=False), 'compute.affinity_prediction', 'local.prodigy', 'M')
    cpu_route.update(structure_artifact=folded['structure_artifact'], structure_executions=folded['physical_executions'])
    predicted = provider.evaluate(base, spec, cpu_route)
    formal = provider.evaluate(base, specimen(), route(p))
    retry = provider.evaluate(base, specimen(), route(p))
    assert calls == dict(fold=1, affinity=1)
    assert 'compute_score' not in predicted and 'compute_score' not in folded
    assert formal['compute_score'] == 8. and formal['unit'] == 'pKd'
    assert formal['direction'] == 'maximize' and formal['score_protocol'] == 'esmfold2-prodigy-pkd-v1'
    assert set(formal['reused_stages']) == {'esmfold2', 'prodigy'}
    assert formal['physical_executions'] == retry['physical_executions']


def test_boltz_pose_scores_without_esm_config_or_prediction(tmp_path, monkeypatch):
    base = tmp_path/'public'; base.mkdir()
    structure = base/'boltz.cif'; structure.write_text('public Boltz pose')
    descriptor = dict(model='boltz2', model_version='v2', target_chain='T', binder_chain='L',
                      structure=file_ref(base, structure))
    r = route(profile(tmp_path, predictor=False), 'compute.affinity_prediction', 'local.prodigy', 'M')
    r['structure_artifact'] = descriptor
    monkeypatch.setattr(provider, 'load_fold', lambda *_a, **_k: pytest.fail('must not predict/load ESMFold'))
    def score(path, args, work):
        assert path == structure and (args.target_chain, args.binder_chain) == ('T', 'L')
        return dict(kd_molar=4e-8)
    monkeypatch.setattr(provider, 'predict_affinity', score)
    result = provider.evaluate(base, dict(specimen(), structure_id='b'*64), r)
    assert result['affinity_prediction']['kd_molar'] == 4e-8
    assert 'compute_score' not in result
    r = route(profile(tmp_path, predictor=False), 'compute.ipsae', 'local.ipsae_tool', 'ipSAE')
    r['structure_artifact'] = descriptor
    with pytest.raises(ValueError, match='pae'):
        provider.evaluate(base, dict(specimen(), structure_id='b'*64), r)


def test_descriptor_rejects_private_paths_and_changed_files(tmp_path):
    public = tmp_path/'public'; public.mkdir()
    hidden = tmp_path/'private.cif'; hidden.write_text('hidden')
    descriptor = {'structure': {'ref':'../private.cif', 'sha256':provider.hash_file(hidden)}}
    with pytest.raises(ValueError, match='out-of-public'):
        resolve_file(public, descriptor, 'structure')
    pose = public/'pose.cif'; pose.write_text('old')
    descriptor = dict(structure=file_ref(public, pose))
    pose.write_text('new')
    with pytest.raises(ValueError, match='content changed'):
        resolve_file(public, descriptor, 'structure')


def test_ipsae_only_is_not_a_compute_observation(tmp_path, monkeypatch):
    from tasks.minibinder import structure_artifacts
    base = tmp_path/'public'; base.mkdir()
    pose = base/'pose.cif'; pose.write_text('public pose')
    descriptor = dict(model='boltz2', model_version='v2', target_chain='A', binder_chain='B', structure=file_ref(base, pose))
    def score(attempt, *_):
        report = attempt/'scores.json'; report.write_text('{}')
        return dict(scores={'max': {'ipSAE': .4}}, report=str(report))
    monkeypatch.setattr(structure_artifacts, 'score_registered', score)
    monkeypatch.setattr(provider, 'load_fold', lambda *_a, **_k: pytest.fail('must not fold'))
    r = route(profile(tmp_path, predictor=False), 'compute.ipsae', 'local.ipsae_tool', 'ipSAE')
    r['structure_artifact'] = descriptor
    result = provider.evaluate(base, dict(specimen(), structure_id='a'*64), r)
    assert result['interface_scores']['max']['ipSAE'] == .4
    assert 'compute_score' not in result


def test_research_cannot_bypass_formal_compute_control():
    from tasks.minibinder.research.structure_tools import ResearchStructureTools
    calls = []
    bridge = ResearchStructureTools(SimpleNamespace(dispatch=lambda *a: calls.append(a)), 2)
    with pytest.raises(ValueError, match='cannot submit'):
        bridge.dispatch('simulate_binding', {'candidate_ids':['a']})
    with pytest.raises(ValueError, match='current research round'):
        bridge.dispatch('register_candidates', {'candidates':[dict(round=1)]})
    bridge.dispatch('score_ipsae', {'structure_ids':['a'*64]})
    assert len(calls) == 1


def test_hub_decoupled_tools_freeze_restart_and_protocol_guard(tmp_path, monkeypatch):
    from ldm_tts.hub.client import HubClient, SimulationTools
    from ldm_tts.hub.server import running
    from tasks.minibinder.core.schedule import Schedule
    from test_hub_tool_requests import finished
    from tasks.minibinder import structure_artifacts
    p = profile(tmp_path)
    monkeypatch.setattr(provider, 'run_prediction', fake_prediction)
    monkeypatch.setattr(provider, 'predict_affinity', lambda *_: dict(kd_molar=1e-8, delta_g_kcal_mol=-10.9))
    def ipsae(attempt, *_):
        report = attempt/'scores.json'; report.write_text('{}')
        return dict(scores={'max': {'ipSAE': .61}}, report=str(report))
    monkeypatch.setattr(structure_artifacts, 'score_registered', ipsae)
    routes = [route(p), route(p, 'compute.structure', 'local.structure', 'structure'),
              route(p, 'compute.affinity_prediction', 'local.prodigy', 'M'),
              route(p, 'compute.ipsae', 'local.ipsae_tool', 'ipSAE')]
    for row in routes:
        row['config'].pop('fingerprint')
    with running(tmp_path/'hub', token='test') as (hub, server):
        client = HubClient(server.url, 'test')
        client.request('POST', '/api/v1/routes/apply', dict(routes=routes, mock_enabled=False))
        run = tmp_path/'run'; run.mkdir()
        client.request('POST', '/api/v1/sessions/register', dict(id='new', run_dir=str(run),
            config=dict(target='target', compute_score_protocol='esmfold2_prodigy')))
        def execute(service, job, spec, r):
            base = hub.local_compute.artifacts; base.mkdir(parents=True, exist_ok=True)
            output = provider.evaluate(base, spec, r)
            with service.store.tx() as db:
                db.execute('UPDATE hub_jobs SET result=?,executions=1 WHERE id=?', (json.dumps(output), job))
            return {'result':output}
        monkeypatch.setattr(hub.local_compute, 'poll', execute)
        tools = SimulationTools(run/'tools.json', client=client, session_id='new', target='target',
                                schedule=Schedule((('supernatant_binding', 1),)))
        tools.register([dict(candidate_id='a', sequence='G'*40, round=1)])
        call = tools.dispatch('predict_complex', {'candidate_ids':['a']})
        folded = finished(client, call['request_id'])['jobs'][0]
        sid = folded['structure_id']
        for name in ('predict_affinity', 'score_ipsae'):
            call = tools.dispatch(name, {'structure_ids':[sid]})
            result = finished(client, call['request_id'])['jobs'][0]
            assert result['status'] == 'completed' and 'compute_score' not in result
        assert not tools.state['jobs']
        call = tools.dispatch('simulate_binding', {'candidate_ids':['a']})
        result = finished(client, call['request_id'])['jobs'][0]
        assert result['unit'] == 'pKd' and result['compute_score'] == 8.
        assert tools.freeze(1)['scores'] == {'G'*40:8.}
        request_id = call['request_id']
        # Unknown private IDs, including guesses by the owning session, fail admission.
        with pytest.raises(ValueError, match='not available'):
            tools.dispatch('predict_affinity', {'structure_ids':['f'*64]})
        legacy = dict(routes[0], provider='local.ipsae', result_unit='ipSAE')
        client.request('POST', '/api/v1/routes/apply', dict(routes=[legacy, *routes[1:]], mock_enabled=False))
        tools.register([dict(candidate_id='b', sequence='A'*40, round=2)])
        rejected = tools.dispatch('simulate_binding', {'candidate_ids':['b']})
        assert not rejected['jobs'][0]['admitted'] and 'protocol changed' in rejected['jobs'][0]['error']
    with running(tmp_path/'hub', token='test') as (hub, server):
        client = HubClient(server.url, 'test')
        assert finished(client, request_id)['jobs'][0]['compute_score'] == 8.
        assert hub.store.row('SELECT COUNT(*) AS n FROM experiments')['n'] == 4


def test_public_boltz_tool_selection_and_registered_descriptor(tmp_path, monkeypatch):
    from tasks.minibinder import public_boltz, hub_adapter
    from tasks.antibody.tools.complex_screening import boltz
    for name in ('boltz', 'boltz2_conf.ckpt'):
        (tmp_path/name).write_text(name)
    p = dict(target='target', target_sequence='A'*40, boltz=str(tmp_path/'boltz'), cache=str(tmp_path),
             model_version='test', gpu_pool=[0], seed=43, timeout_s=30)
    path = tmp_path/'boltz.json'; path.write_text(json.dumps(p))
    r = route(path, 'compute.structure.boltz2', 'local.boltz_structure', 'structure')
    calls = []
    def predict(source, output, *_):
        calls.append(source)
        output.mkdir()
        for file in ('model.cif', 'pae.npz', 'plddt.npz'):
            (output/file).write_text(file)
        return {'predictions':[dict(structure='model.cif', pae='pae.npz', plddt='plddt.npz')]}
    monkeypatch.setattr(boltz, 'predict', predict)
    monkeypatch.setattr(public_boltz, 'validate_sequences', lambda *_: None)
    base = tmp_path/'public'; base.mkdir()
    result = provider.evaluate(base, specimen(), r)
    assert provider.evaluate(base, specimen(), r)['structure_id'] == result['structure_id']
    assert len(calls) == 1 and result['structure_artifact']['model'] == 'boltz2'
    declaration = {'name':'predict_complex', 'input':'candidates', 'evaluation':'compute.structure'}
    jobs = list(hub_adapter.tool_evaluations({'id':'s', 'config':{'target':'target'}}, declaration,
                {'candidates':[dict(candidate_id='a', sequence='G'*40, round=1)], 'model':'boltz2'}, None))
    assert jobs[0][1]['spec']['evaluation'] == 'compute.structure.boltz2'
