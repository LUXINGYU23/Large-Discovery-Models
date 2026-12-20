import json
import socketserver
from pathlib import Path
from types import SimpleNamespace

import pytest

from ldm_tts.engine.run_store import atomic_json_write
from ldm_tts.session import Checkpoints, decode
from tasks.minibinder.session_adapter import initialize, capture, inherited_observations
from tasks.minibinder.core.schedule import Schedule, FAST, AFFINITY


def source(root, adapter='minibinder_pure'):
    root.mkdir()
    args = SimpleNamespace(out_dir=root, campaign_id='parent', backend='prodigy',
                           seed=42, schedule=None, agent_profile=None)
    cp = initialize(args, adapter)
    atomic_json_write(root/'hub-tools.json', dict(candidates={'a': {'sequence':'A'*40,'round':1}},
        jobs={'parent.compute.1':'a'}, snapshots={'1': {'candidates':[{'candidate_id':'a','sequence':'A'*40}],
        'scores':{'A'*40:.5}, 'configurations':['p']}}, public_job_results={'parent.compute.1':{'compute_score':.5}}))
    atomic_json_write(root/'llm-budget.json', dict(calls={'call1':'digest'}, started_at=1))
    return cp


def test_fork_is_immutable_paused_and_no_future_state(tmp_path):
    cp = source(tmp_path/'parent')
    record = capture(cp, 1, 'wet_frozen', state={'frozen_candidates':['a']})
    atomic_json_write(cp.root/'hub-tools.json', {'future_hidden_answer':'must not inherit'})
    child = tmp_path/'child'
    b = cp.fork(record['id'], 'child', child)
    assert b['state'] == 'paused' and b['completed_rounds'] == 0
    assert not b['contains_simulated_history']
    tools = json.loads((child/'hub-tools.json').read_text())
    assert tools['jobs'] == {} and tools['inherited_jobs'] == {'parent.compute.1':'a'}
    assert tools['snapshots']['1']['scores']['A'*40] == .5
    assert 'future_hidden_answer' not in tools
    assert json.loads((child/'llm-budget.json').read_text())['calls'] == {}
    args = decode(json.loads((child/'session-runtime.json').read_text())['args'])
    assert args['campaign_id'] == 'child' and args['backend'] == 'wet' and args['out_dir'] == child
    assert b['inherited_costs'] == {'model_calls':1,'compute_requests':1}
    assert not (child/'controller.sqlite3').exists()
    with pytest.raises(ValueError, match='exists'):
        cp.fork(record['id'], 'child', child)


def test_integrity_and_missing_checkpoint(tmp_path):
    cp = source(tmp_path/'parent')
    r = capture(cp, 1, 'design_start')
    with pytest.raises(ValueError, match='unavailable'):
        cp.get('round-02-wet_frozen')
    digest = r['files']['hub-tools.json']
    (cp.directory/'objects'/digest).write_text('corrupt')
    with pytest.raises(ValueError, match='integrity'):
        cp.fork(r['id'], 'child', tmp_path/'child')
    assert not (tmp_path/'child').exists()


def test_later_branch_has_explicit_simulated_prefix_and_budget_offset(tmp_path):
    cp = source(tmp_path/'parent')
    r = capture(cp, 4, 'wet_frozen')
    b = cp.fork(r['id'], 'child', tmp_path/'child')
    assert b['contains_simulated_history'] and b['completed_rounds'] == 3
    schedule = Schedule(((FAST,32),)*3 + ((AFFINITY,32),)*3, 96)
    assert schedule.next_round(0) == 4 and schedule.next_round(32) == 5
    assert schedule.boundaries[-1] == 96


def test_research_frozen_list_preserved_pending_ids_not_inherited(tmp_path):
    cp = source(tmp_path/'parent', 'minibinder_research')
    atomic_json_write(cp.root/'research-progress.json', dict(completed_rounds=[], compute_attempts=32,
        current={'phase':'wet_wait','pending_wet':dict(sequences=['A'*40],ids={},results={})}))
    r = capture(cp, 1, 'wet_frozen')
    cp.fork(r['id'], 'child', tmp_path/'child')
    state = json.loads((tmp_path/'child/research-progress.json').read_text())
    assert state['current']['pending_wet']['sequences'] == ['A'*40]
    assert state['compute_attempts'] == 0 and state['inherited_compute_attempts'] == 32


def test_fork_route_is_manual_and_does_not_change_parent(hub):
    from test_hub import register, submit, set_mock
    from ldm_tts.hub.service import preset
    service, client, root = hub
    parent = root/'source'
    cp = source(parent)
    r = capture(cp, 1, 'wet_frozen')
    service.apply_routes({**preset('mock'), 'mock_enabled':True})
    service.register_session(dict(id='parent', run_dir=str(parent), method='pure', config={}))
    before = service.routes()
    result = client.request('POST', '/api/v1/sessions/parent/fork',
        dict(checkpoint=r['id'],new_session='child',assay_backend='wet'))
    assert result['config']['launch_state'] == 'paused'
    assert service.routes() == before
    submit(client, 'child-assay', sid='child')
    submit(client, 'parent-assay', sid='parent')
    assert service.binding('child-assay')['route']['provider'] == 'manual.cro'
    assert service.binding('parent-assay')['route']['provider'] == 'mock.lab'
    assert len(client.request('GET','/api/v1/sessions/parent/checkpoints')['items']) == 1
    assert not (Path(result['run_dir'])/'runner.log').exists()
    from test_hub import settled
    parent_result = settled(client, 'parent-assay')['result']
    pending = client.request('GET', '/v1/experiments/child-assay')
    assert pending['state'] not in {'SUCCEEDED', 'FAILED'}
    exported = client.request('POST', '/api/v1/export', {
        'batch_id':'child-batch', 'experiment_ids':['child-assay']})
    sample = exported['manifest']['samples'][0]['cro_sample_id']
    client.request('POST', '/api/v1/batches/child-batch/mark-sent', {})
    client.request('POST', '/api/v1/imports/commit', {'batch_id':'child-batch',
        'text':f'cro_sample_id,outcome,binding_detected\n{sample},valid,false\n'})
    assert settled(client, 'child-assay')['result']['receipt']['measurement']['binding_detected'] is False
    assert client.request('GET','/v1/experiments/parent-assay')['result'] == parent_result


from test_hub import hub


@pytest.mark.skipif(not hasattr(socketserver, 'UnixStreamServer'),
                    reason='Pure Agent tool bridge requires Unix-domain socket server support')
def test_pure_six_round_checkpoint_and_resume_frozen_list(hub, monkeypatch):
    from tasks.minibinder.core.real_agent import RealAgentPanel
    from tasks.minibinder.core.campaign import run
    from tasks.minibinder.ldm_task.procedure import parse_args, describe_ldm_task
    from ldm_tts.hub.service import preset
    from test_minibinder_online_batch import sequence
    service, client, root = hub
    service.apply_routes({**preset('mock'), 'mock_enabled':True})
    args = parse_args(['--llm-agent','pure','--backend','mock','--method','pure',
                      '--hub-url',client.url,'--target-construct','target-v1','--per-round','2'])
    args.out_dir=root/'parent-run';args.campaign_id='pure-parent';args.wait_seconds=30
    args.agent_profile=root/'profile.json'
    atomic_json_write(args.agent_profile, dict(model='fixture',max_provider_calls=100,wall_time_seconds=60,
                                              optional_public_compute=True))
    proposed=[]
    def research(self, number):
        proposed.append((self.args.campaign_id,number))
        rows=[dict(candidate_id=f'r{number}-{i}',sequence=sequence(number*10+i),round=number) for i in range(2)]
        self.tools.register(rows)
        return self.freeze_proposals(number,[r['candidate_id'] for r in rows])
    monkeypatch.setattr(RealAgentPanel,'research',research)
    # Hub auth uses the established environment contract.
    monkeypatch.setenv('LDM_HUB_TOKEN','test-token')
    assert run(args,describe_ldm_task(args)) == 0
    cp=Checkpoints(args.out_dir)
    frozen=cp.get('round-01-wet_frozen')
    assert frozen['state'].get('observations',[]) == []
    assert 'round-2-agent-context.json' not in frozen['files']
    cp.fork(frozen['id'],'pure-child',root/'child-run','mock')
    child_args=SimpleNamespace(**decode(json.loads((root/'child-run/session-runtime.json').read_text())['args']))
    assert run(child_args,describe_ldm_task(child_args)) == 0
    assert ('pure-child',1) not in proposed
    assert [n for sid,n in proposed if sid=='pure-child']==[2,3,4,5,6]
    count=service.store.row('SELECT COUNT(*) AS n FROM hub_bindings')['n']
    assert run(child_args,describe_ldm_task(child_args)) == 0
    assert service.store.row('SELECT COUNT(*) AS n FROM hub_bindings')['n']==count


def test_research_six_round_fork_keeps_first_list(tmp_path, monkeypatch):
    from test_minibinder_research import options
    from test_minibinder_online_batch import Hub,sequence
    from tasks.minibinder.bo.runtime import research
    from tasks.minibinder.simulation.research import FixtureResearcher
    args=options(tmp_path/'parent');args.campaign_id='research-parent'
    initialize(args,'minibinder_research')
    monkeypatch.setattr(research,'fit_posterior',lambda *a:SimpleNamespace(model=SimpleNamespace(state_dict=lambda:{})))
    calls=[]
    def optimizer(ctx,args):
        calls.append((args.campaign_id,ctx.round,ctx.channel))
        chosen=[s for s in ctx.candidates if s not in ctx.seen[ctx.channel]][:32]
        return dict(selected_sequences=chosen,selected_policy='fixture',mean_gain_hits=-.2,
                    confirmed=True,decision='advisory')
    initial=[SimpleNamespace(sequence=sequence(i),round=1) for i in range(64)]
    schedule=Schedule(((FAST,32),)*3+((AFFINITY,32),)*3)
    research.run(args,schedule,initial,Hub(crash=False),researcher=FixtureResearcher(42),optimizer=optimizer)
    cp=Checkpoints(args.out_dir)
    node=next(r for r in cp.list() if r['round']==1 and r['phase']=='wet_frozen')
    cp.fork(node['id'],'research-child',tmp_path/'child','mock')
    child=SimpleNamespace(**decode(json.loads((tmp_path/'child/session-runtime.json').read_text())['args']))
    result=research.run(child,schedule,initial,Hub(crash=False),researcher=FixtureResearcher(42),optimizer=optimizer)
    assert len(result['rounds'])==6
    assert not any(sid=='research-child' and n==1 for sid,n,ch in calls)
    assert len(result['rounds'][0]['wet'])==32


def test_pure_agent_receipt_excludes_host_backend():
    from tasks.minibinder.core.real_agent import public_receipt
    r={'assay':'supernatant_binding','outcome':'valid','measurement':{'binding_detected':False},
       'details':{'hub':{'provider':'mock.prodigy'},'private_probability':.8},'source':'mock'}
    assert public_receipt(r)=={'assay':'supernatant_binding','outcome':'valid','measurement':{'binding_detected':False}}


def test_pure_prodigy_arguments_and_compute_ceiling():
    from tasks.minibinder.ldm_task.procedure import parse_args
    a=parse_args(['--method','pure','--backend','prodigy','--llm-agent','pure',
                  '--hub-url','http://127.0.0.1:1','--compute-ceiling','100000','--bo-hit-kd-nm','10'])
    assert a.compute_ceiling==100000 and a.bo_hit_kd_nm==10
    with pytest.raises(SystemExit):
        parse_args(['--method','pure','--compute-ceiling','-1'])
