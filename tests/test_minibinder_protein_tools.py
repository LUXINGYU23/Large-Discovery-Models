import json
import sys
import time
from pathlib import Path

import pytest

from experiment_service.service import canonical
from ldm_tts.hub.client import HubClient
from ldm_tts.hub.server import running
from tasks.minibinder.protein_tools.catalog import BACKENDS, EVALUATIONS, operation
from tasks.minibinder.protein_tools.contracts import arguments, evaluations, validate_spec
from tasks.minibinder.protein_tools.agent import DesignTools


def test_agent_design_extension_waits_for_complete_batch():
    import subprocess
    subprocess.run(['node', 'tests/minibinder_design_sync.mjs'], check=True)


def test_pending_design_refresh_and_submission_guard(tmp_path):
    from types import SimpleNamespace
    from tasks.minibinder.research.harness import candidate_validator
    class Client:
        done = False
        def request(self, method, path):
            assert method == 'GET' and path.endswith('/design-existing')
            return dict(id='design-existing', session_id='session', tool='design_binder',
                        jobs=[dict(status='completed' if self.done else 'pending')])
    client = Client()
    bridge = DesignTools(client, 'session', {}, tmp_path, mode='sync')
    bridge.remember('request:design-existing',dict(id='design-existing',session_id='session',
        tool='design_binder',jobs=[dict(status='pending')]))
    assert bridge.pending_requests() == ['design-existing']
    validate = candidate_validator(tmp_path,dict(excluded=[],channel=1,history=[]),1,{},
                                   design_readiness=bridge.pending_requests)
    # Even partial-admission retries cannot bypass incomplete design batches.
    for review in (False, True):
        result=validate(SimpleNamespace(),review=review,allow_partial=True)
        assert result.decision == 'retry'
        assert result.errors[0].code == 'resource_design_pending'
        assert 'design-existing' in result.errors[0].message
    client.done = True
    assert bridge.pending_requests() == []
    assert json.loads(bridge.visible_path.read_text())['request:design-existing']['jobs'][0]['status']=='completed'


def test_async_keeps_nonblocking_submission_behavior(tmp_path):
    class Client:
        def request(self, *args):
            raise AssertionError('async submission must not wait or query Hub')
    bridge = DesignTools(Client(), 'session', {}, tmp_path, mode='async')
    bridge.remember('request:design-existing',dict(id='design-existing',session_id='session',
        tool='design_binder',jobs=[dict(status='pending')]))
    assert bridge.pending_requests() == []


def test_design_mode_configuration_freezing_and_templates(tmp_path):
    from types import SimpleNamespace
    import yaml
    from tasks.minibinder.ldm_task.procedure import parse_args
    from tasks.minibinder.protein_tools import interaction
    assert parse_args([]).protein_design_mode == 'async'
    for name in ('sync', 'async'):
        args = parse_args(['--protein-design-mode', name])
        assert interaction.mode(args) == name
        root = tmp_path/name
        saved = interaction.pin(args,root)
        assert interaction.pin(args,root) == saved
        interaction.write_extension_config(root,args)
        assert json.loads((root/'interface.json').read_text()) == saved
        with pytest.raises(ValueError,match='changed on resume'):
            interaction.pin(SimpleNamespace(protein_design_mode='async' if name=='sync' else 'sync'),root)
    legacy=tmp_path/'legacy';legacy.mkdir();(legacy/'llm-budget.json').write_text('{}')
    with pytest.raises(ValueError,match='legacy session'):
        interaction.pin(SimpleNamespace(protein_design_mode='sync'),legacy)
    assert interaction.pin(SimpleNamespace(protein_design_mode='async'),legacy)['mode']=='async'
    with pytest.raises(SystemExit):
        parse_args(['--protein-design-mode','invalid'])
    for template in ('gated4_ldm_affinity.yaml','gated4_bo_affinity.yaml','pure_deepseek_affinity.yaml'):
        assert yaml.safe_load((Path('config/minibinder')/template).read_text())['args']['protein-design-mode']=='sync'
    from tasks.minibinder.session_adapter import STATE_FILES
    assert interaction.RECORD in STATE_FILES


def test_generation_contract_has_no_fake_sequence():
    session = {'id':'s', 'config':{'target':'IL7RA'}}
    request = dict(backend='rfd3', count=3, seed=42, length=60, round=1)
    rows = list(evaluations(session, 'design_binder', request))
    assert len(rows) == 3
    assert [r[1]['spec']['design']['seed'] for r in rows] == [42,43,44]
    assert len({r[0] for r in rows}) == 3
    for _, body, _ in rows:
        validate_spec(body['spec'])
        assert 'sequence' not in body['spec']
    assert rows == list(evaluations(session, 'design_binder', request))
    with pytest.raises(ValueError) as exc:
        arguments('design_binder', dict(backend='wrong', count=0, seed=-1, length=11, round=0, command='bad'))
    for field in ('backend','count','seed','length','round','command'):
        assert '/'+field in str(exc.value)


def test_every_backend_has_distinct_route():
    assert len(EVALUATIONS) == len(BACKENDS) == 10


@pytest.mark.parametrize('body', ['{corrupt', '[]', '{"route":null}'])
def test_corrupt_worker_request_still_records_failure(tmp_path, body):
    from tasks.minibinder.structure_provider import execute_job
    (tmp_path/'request.json').write_text(body)
    execute_job(tmp_path)
    terminal = json.loads((tmp_path/'terminal.json').read_text())
    assert terminal['failure'] == 'execution_error'
    assert 'corrupt' not in terminal['message']


def test_installing_design_route_preserves_scoring_and_other_targets():
    from tasks.minibinder.protein_tools.__main__ import merge_routes
    score = dict(evaluation='compute.score',target='IL7RA',provider='local.ipsae')
    old = dict(evaluation=operation('rfd3'),target='IL7RA',config={'version':1})
    other = dict(old,target='another-task')
    new = dict(old,config={'version':2})
    assert merge_routes([score,old,other],[new]) == [score,other,new]


def test_design_evidence_must_match_sequence_and_owner():
    from tasks.minibinder.research.expander import inspect_candidates
    sequence='ACDEFGHIKLMNPQRSTVWY'*3
    row=dict(sequence=sequence,parent_sequence=None,hypothesis_id='h',modification='designed',
             evidence='native model output',artifact_refs=['design:'+'a'*64])
    lookup=lambda identity: dict(sequence=sequence) if identity=='a'*64 else {}
    valid,errors=inspect_candidates([row],count=1,artifact_lookup=lookup)
    assert len(valid)==1 and not errors
    valid,errors=inspect_candidates([dict(row,sequence='A'+sequence[1:])],count=1,
                                   artifact_lookup=lambda _:dict(sequence=None))
    assert not valid and errors[0].code=='design_artifact_mismatch'
    assert errors[0].path=='/candidates/0/artifact_refs/0'
    def foreign(_):raise ValueError('Design artifact is not available to this session')
    assert not inspect_candidates([row],count=1,artifact_lookup=foreign)[0]
    parent=dict(row,sequence='V'+sequence[1:],parent_sequence=sequence,artifact_refs=['design-parent:'+'a'*64])
    assert inspect_candidates([parent],count=1,artifact_lookup=lookup)[0]


def test_backend_argument_boundaries():
    good=dict(backend='proteinmpnn',artifact_id='a'*64,count=1,seed=42,round=1)
    for change in [dict(count=True),dict(temperature=float('nan')),dict(fixed_positions=[1,1]),
                   dict(artifact_id='../hidden'),dict(command='echo hello')]:
        with pytest.raises(ValueError):arguments('design_sequence',dict(good,**change))
    request=dict(backend='genie3',length=60,count=2,seed=2**32-1,round=1)
    rows=list(evaluations({'id':'s','config':{'target':'IL7RA'}},'design_binder',request))
    assert [row[1]['spec']['design']['seed'] for row in rows]==[2**32-1,0]


def test_hub_design_artifacts_budget_and_restart(tmp_path, monkeypatch):
    profile = tmp_path/'profile.json'; asset = tmp_path/'weights'; asset.write_text('test fixture')
    profile.write_text(json.dumps(dict(backend='rfd3', target='IL7RA', target_pdb=str(asset), target_chain='A',
        python=sys.executable, source_root=str(tmp_path), gpu_pool=[0], assets={'checkpoint':str(asset)}, version='fixture')))
    def fake_poll(local, hub, job, spec, route):
        value = dict(status='completed', artifact_id='a'*64,
            design=dict(sequence=None, length=60, target_construct_id='IL7RA'),
            physical_executions=[dict(id=job,stage='design')])
        with hub.store.tx() as db:
            db.execute('UPDATE hub_jobs SET result=?, executions=1 WHERE id=?', (canonical(value), job))
        return {'result':value}
    monkeypatch.setattr('ldm_tts.hub.local_compute.LocalCompute.poll', fake_poll)
    root=tmp_path/'run'; root.mkdir()
    with running(tmp_path/'hub') as (service, server):
        c=HubClient(server.url,'')
        c.request('POST','/api/v1/routes/apply',{'routes':[dict(evaluation=operation('rfd3'),target='IL7RA',
            provider='local.protein_design',config={'profile':str(profile)})]})
        for sid in ('test','other'):
            run_dir = root/sid; run_dir.mkdir()
            c.request('POST','/api/v1/sessions/register',dict(id=sid,run_dir=str(run_dir),
                config=dict(target='IL7RA',protein_design_budget=1,protein_design_backends=['rfd3'])))
        bridge=DesignTools(c,'test',dict(round=1,phase='expand_wet'),tmp_path/'branch')
        payload=dict(request_id='first',backend='rfd3',count=2,seed=42,length=60,round=1)
        result=bridge.dispatch('design_binder',payload)
        for _ in range(100):
            result=bridge.dispatch('tool_status',{'request_id':result['id']})
            if result['jobs'][0]['status']!='pending':break
            time.sleep(.05)
        assert result['jobs'][0]['status']=='completed'
        assert result['jobs'][1]['status']=='failed'
        assert 'budget' in result['jobs'][1]['error']
        assert bridge.dispatch('design_binder',payload)['id']==result['id']
        capacity=bridge.dispatch('list_design_tools',{})
        assert capacity['used']==1 and capacity['remaining']==0
        assert bridge.dispatch('get_artifact',{'artifact_id':'a'*64})['length']==60
        with pytest.raises(ValueError,match='not available'):
            DesignTools(c,'other',{},tmp_path/'other-branch').dispatch('get_artifact',{'artifact_id':'a'*64})
        denied=bridge.dispatch('design_binder',dict(payload,request_id='second',seed=43))
        assert denied['jobs'][0]['status']=='failed'
        assert 'budget' in denied['jobs'][0]['error']
        with pytest.raises(ValueError,match='409'):
            bridge.dispatch('design_binder',dict(payload,length=80))
        assert not any(x.get('compute_score') for x in result['jobs'])
        # A completed backbone-generation job has no input sequence. It must
        # not break subsequent scoring or wet submission in the same session.
        from ldm_tts.hub.service import preset
        from ldm_tts.hub.demo import wait_for
        c.request('POST', '/api/v1/routes/apply', {**preset('mock'), 'mock_enabled': True})
        seq = 'ACDEFGHIKLMNPQRSTVWY' * 3
        spec = dict(candidate_id='designed', sequence=seq, round=1, target_construct_id='IL7RA')
        c.request('PUT', '/v1/experiments/score', dict(campaign_id='test.compute',
            kind='minibinder.compute', kind_version='1', spec=spec))
        wait_for(c, lambda: c.request('GET', '/v1/experiments/score')['state']=='SUCCEEDED', timeout=10)
        sources = service.design_sources('test', seq)
        assert len(sources) == 1 and sources[0]['provider'] == 'mock.compute'
        assert service.design_sources('test', 'V' + seq[1:]) == []
        body = dict(campaign_id='test', kind='minibinder.assay', kind_version='1',
                    spec=dict(spec, assay='supernatant_binding'))
        c.request('PUT', '/v1/experiments/wet', body)
        wait_for(c, lambda: c.request('GET', '/v1/experiments/wet')['state']=='SUCCEEDED', timeout=10)
        assert service.binding('wet')['route']['design_sources'] == sources
        assert c.request('PUT', '/v1/experiments/wet', body)['state'] == 'SUCCEEDED'
        rid=result['id']
    with running(tmp_path/'hub') as (_,server):
        c=HubClient(server.url,'')
        assert c.request('GET','/api/v1/tool-requests/'+rid)['jobs'][0]['status']=='completed'
