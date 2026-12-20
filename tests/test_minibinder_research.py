import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tasks.minibinder.bo.policies import batch_search as bs, portfolio as p
from tasks.minibinder.bo.runtime import research as runtime
from tasks.minibinder.bo.settings import ExperimentSettings
from tasks.minibinder.core.schedule import Schedule, FAST, AFFINITY
from tasks.minibinder.ldm_task.procedure import parse_args
from tasks.minibinder.research.evidence import public_history, recommendation
from tasks.minibinder.research.expander import validate_candidates
from tasks.minibinder.simulation.research import FixtureResearcher
from test_minibinder_online_batch import Hub, sequence
from test_minibinder_portfolio import problem


def options(directory):
    args = parse_args(['--method','sequence_bo','--backend','mock','--compute-acquisition','mfkg',
        '--compute-stop-rule','remaining_rounds_batch','--rollout-utility','purified_hit_fraction',
        '--batch-gain-threshold-hits','.1','--bo-final-policy','hit_probability',
        '--bo-candidate-source','research','--bo-batch-optimizer','local_search',
        '--bo-compute-controller','agent','--research-driver','fixture'])
    args.out_dir = directory
    return args


def test_explicit_configuration(tmp_path):
    assert options(tmp_path).research_candidates_per_branch == 128
    with pytest.raises(SystemExit):
        parse_args(['--method','sequence_bo','--backend','mock','--compute-acquisition','mfkg',
                    '--bo-candidate-source','research'])
    assert parse_args(['--backend','mock','--llm-agent','pure']).llm_agent == 'pure'


def test_public_evidence_never_exposes_evaluator():
    record = dict(round=4, assay=AFFINITY, calls=[dict(sequence=sequence(1), score=.4, source='mock')],
        wet=[dict(sequence=sequence(2), measurement={'kd':{'relation':'le','unit':'nM','value':10},
                'oracle':'PRODIGY', 'binding_probability':.8}, request_id='mock.prodigy', source='simulated')])
    value = public_history(dict(completed_rounds=[record], current=None))
    encoded = json.dumps(value).lower()
    assert all(word not in encoded for word in ('mock','prodigy','simulated','binding_probability','oracle'))
    assert value[1]['measurement']['kd']['relation'] == 'le'
    advice = recommendation(dict(selected_sequences=[sequence(1)], mean_gain_hits=-.2, confirmed=True,
                                oracle='secret', raw_score=12, artifact='/oracle/private.json'),
                            compute=True, settings=ExperimentSettings())
    assert 'oracle' not in json.dumps(advice) and advice['compute_gain_hits'] == -.2
    text = Path('tasks/minibinder/resources/harness/skills/minibinder-research/SKILL.md').read_text(encoding='utf-8')
    # PRODIGY now names a public prediction tool, not the wet-assay source.
    assert 'ESMFold2 + PRODIGY' in text
    assert not any(word in text.lower() for word in ('hidden prodigy','mock','simulated assay','模拟'))


def test_candidate_fields_and_cross_branch_collisions():
    item = dict(sequence=sequence(1), parent_sequence=None, hypothesis_id='h1', modification='one change',
                evidence='public receipt', artifact_refs=[])
    assert validate_candidates([item], count=1)[0]['sequence'] == sequence(1)
    with pytest.raises(ValueError, match='duplicate'):
        validate_candidates([item], count=1, blocked={sequence(1)})
    with pytest.raises(ValueError):
        validate_candidates([dict(item, scaffold_id='invented')], count=1)
    with pytest.raises(ValueError, match='replenishment'):
        bs.capacity([sequence(i) for i in range(64)], {c:set() for c in range(3)}, 1, 0)


def test_batch_search_keeps_C_even_when_independent():
    x = problem(n=96, channel=0, number=4)
    x['blocked'] = set()
    result = bs.optimize(x, {'mfkg':list(range(32)), 'ucb':list(range(32,64))}, seed=42,
        deadline=time.monotonic()+30, screen_paths=4, confirm_paths=8, max_batches=8, generations=1, neighbors=6)
    assert result['confirmed'] and len(result['selected_indices']) == 32
    assert result['mean_gain_hits'] == 0
    assert result['decision'] == 'advisory'   # main can override +0.1
    assert all(len(set(r['indices'])) == 32 for r in result['search'])
    assert len(result['search']) <= 8 and result['confirmation_seed'] != result['screen_seed']


def test_exchange_and_confirmation_no_second_pick(monkeypatch):
    x = problem(n=96, channel=2, number=4)
    x['blocked'] = {95}
    def values(problem, actions, draws, deadline):
        # Search favors large indices; held-out confirmation disfavors the winner.
        count = len(draws[0])
        return {name:[sum(batch or [])*(1 if count == 4 else -1)]*count for name,batch in actions.items()}
    monkeypatch.setattr(p,'values',values)
    result = bs.optimize(x, {'ucb':list(range(32))}, seed=42, deadline=time.monotonic()+30,
                         screen_paths=4, confirm_paths=8, max_batches=12)
    assert any(row['name'].startswith('exchange') for row in result['search'])
    assert all(95 not in row['indices'] for row in result['search'])
    assert result['selected_policy'] == 'ucb' and result['mean_gain_hits'] < 0


def test_terminal_top32_avoids_worlds(monkeypatch):
    x = problem(channel=2, number=6)
    from tasks.minibinder.bo.modeling.conditioning import GaussianState
    ids, _ = p.propose(GaussianState(x['mean'], x['covariance']), x['size'], 2, 'hit_probability')
    monkeypatch.setattr(p, 'worlds', lambda *a: pytest.fail('terminal needs no rollout'))
    result = bs.optimize(x, {'hit_probability':ids}, seed=42, deadline=time.monotonic()+1)
    assert result['selected_indices'] == ids and result['fantasy'] == 'none'


def test_research_six_round_resume_and_main_override(tmp_path, monkeypatch):
    args = options(tmp_path)
    args.compute_ceiling = 64
    monkeypatch.setattr(runtime, 'fit_posterior', lambda *a: object())
    decisions = []
    def select(ctx, args):
        assert ctx.candidates == ctx.representers and ctx.candidates != ctx.sequences
        decisions.append((ctx.round, ctx.channel, len(ctx.observations)))
        selected = [s for s in ctx.candidates if s not in ctx.seen[ctx.channel]][:32]
        return dict(selected_sequences=selected, selected_policy='test', mean_gain_hits=-.2,
                    confirmed=True, decision='advisory')
    researcher = FixtureResearcher(42)
    contexts = []
    original = researcher.decide
    def decide(context):
        contexts.append(context)
        return original(context)
    researcher.decide = decide
    initial = [SimpleNamespace(sequence=sequence(i), round=1) for i in range(64)]
    schedule = Schedule(((FAST,32),)*3+((AFFINITY,32),)*3)
    hub = Hub()
    with pytest.raises(ConnectionError):
        runtime.run(args, schedule, initial, hub, researcher=researcher, optimizer=select)
    frozen = json.loads((tmp_path/'research-progress.json').read_text())
    assert len(frozen['current']['pending_c']['ids']) == 32
    result = runtime.run(args, schedule, initial, hub, researcher=researcher, optimizer=select)
    assert result['compute_attempts'] == 64 and len(hub.jobs) == 256
    assert [len(r['wet']) for r in result['rounds']] == [32]*6
    assert [len(r['calls']) for r in result['rounds']] == [32,32,0,0,0,0]
    reviews = [r for r in contexts if r['phase']=='compute_review']
    assert [r['round'] for r in reviews] == list(range(1, 7))
    assert reviews[0]['recommendation']['compute_gain_hits'] < 0
    assert all(r['recommendation']['status']=='insufficient_budget' for r in reviews[2:])
    assert sum(r['phase']=='target_review' for r in contexts) == 1
    assert any(r['round'] == 2 and r['history'] for r in contexts)
    prior = len(contexts), len(decisions), hub.count
    runtime.run(args, schedule, initial, hub, researcher=researcher, optimizer=select)
    assert (len(contexts), len(decisions), hub.count) == prior


def test_review_then_compute_then_wet_one_pool_each_round(tmp_path, monkeypatch):
    args = options(tmp_path)
    args.compute_ceiling = 100000
    hub = Hub(crash=False)
    submit = hub.submit
    submitted, events, pools = [], [], {}
    def track(s, e):
        submitted.append((hub.number, e))
        return submit(s, e)
    hub.submit = track
    collect = hub.collect
    hub.collect = lambda k,s,e: None if e == 'compute.score' else collect(k,s,e)
    review = dict(status='reviewed', facts=[dict(claim='background', source='https://example.org/paper')],
                  data=[], hypotheses=['uncertain'])
    class Agent(FixtureResearcher):
        def decide(self, c):
            phase, n = c['phase'], c['round']
            events.append((n, phase))
            if phase == 'target_review':
                assert not submitted and not c['history']
                return dict(action='submit_target_review', reason='read sources', review=review)
            if phase == 'plan':
                assert c['allowed_actions'] == ['prepare_pool']
            if phase == 'compute_review':
                assert not any(i == n for i, _ in submitted)
                assert c['recommendation']['kind'] == 'compute_advice'
                return dict(action='execute_compute' if n in (2,6) else 'skip_compute', reason='explicit choice')
            if phase == 'wet_review':
                assert c['recommendation']['kind'] == 'wet_recommendation'
                assert 'suggested_threshold_hits' not in c['recommendation']
                if n in (2,6):
                    assert c['compute_results'] == dict(valid=0, failed=32)
                if n == 2 and events.count((2, phase)) == 1:
                    return dict(action='research_wet', reason='expand again')
            return super().decide(c)

        def expand(self, c):
            assert c['target_review'] == review
            rows = super().expand(c)
            pools[c['round']] = tuple(r['sequence'] for r in rows)
            return rows

    monkeypatch.setattr(runtime, 'fit_posterior', lambda *a: object())
    def select(ctx, args):
        assert pools[ctx.round] == ctx.candidates == ctx.representers
        assert len(ctx.observations) == (ctx.round-1)*32  # no review or failed score leakage
        return dict(selected_sequences=ctx.candidates[:32], confirmed=True,
                    decision='advisory', mean_gain_hits=.2)
    result = runtime.run(args, Schedule(((FAST,32),)*3+((AFFINITY,32),)*3), [], hub,
                         researcher=Agent(42), optimizer=select)
    assert result['target_review'] == review
    assert [n for n,p in events if p == 'compute_review'] == list(range(1,7))
    assert [n for n,e in submitted if e == 'compute.score'] == [2]*32+[6]*32
    assert len(submitted) == 256


def test_compute_timeout_and_insufficient_pool(tmp_path, monkeypatch):
    args = options(tmp_path)
    monkeypatch.setattr(runtime, 'fit_posterior', lambda *a: object())
    class Agent(FixtureResearcher):
        def expand(self, context):
            return [dict(sequence=sequence(i)) for i in range(32)]
    def select(ctx, args):
        if ctx.channel == 0 and ctx.round == 1:
            raise TimeoutError
        if ctx.channel == 0:
            return dict(selected_sequences=ctx.candidates, confirmed=False, decision='unconfirmed')
        return dict(selected_sequences=ctx.candidates, confirmed=True, decision='terminal_probability')
    result = runtime.run(args, Schedule(((FAST,32),(AFFINITY,32))), [], Hub(crash=False),
                         researcher=Agent(42), optimizer=select)
    assert result['compute_attempts'] == 0
    assert result['rounds'][0]['compute_advice']['status'] == 'timeout'
    assert result['rounds'][0]['compute_advice']['compute_gain_hits'] is None
    assert result['rounds'][1]['compute_advice']['status'] == 'unconfirmed'
    args.bo_compute_batch_size = 64
    args.out_dir = tmp_path/'larger'
    result = runtime.run(args, Schedule(((FAST,32),(AFFINITY,32))), [], Hub(crash=False),
                         researcher=Agent(42), optimizer=select)
    assert all(r['compute_advice']['status'] == 'insufficient_candidates' for r in result['rounds'])


@pytest.mark.parametrize('gain', [-.12, .57])
def test_r4_wet_comparisons_cannot_be_used_as_compute_advice(gain):
    from tasks.minibinder.research.harness import action_validation
    record = dict(mean_gain_hits=gain, selected_gain_hits=max(0,gain), confirmed=True,
                  decision='keep_baseline' if gain<0 else 'replace_baseline')
    wet = recommendation(record, compute=False, settings=ExperimentSettings())
    assert wet['challenger_gain_hits'] == gain and wet['comparison'] == 'challenger_vs_baseline'
    assert not {'mean_gain_hits','compute_gain_hits','suggested_threshold_hits'} & wet.keys()
    for action in ('research_wet','consider_compute'):
        assert action_validation(dict(action=action,reason='too early'), 'plan').decision == 'retry'
    assert action_validation(dict(action='execute_compute', reason='late'), 'wet_review').decision == 'retry'


def test_target_review_sources_and_status():
    from tasks.minibinder.research.harness import action_validation
    review = dict(status='reviewed', facts=[dict(claim='evidence',source='file:///private')],
                  data=[dict(claim='missing')], hypotheses=['test'])
    value = dict(action='submit_target_review',reason='review',review=review)
    errors = action_validation(value, 'target_review', web_enabled=False).errors
    assert {e.path for e in errors} == {'/review/facts/0/source','/review/data/0/source','/review/status'}
    review.update(status='unavailable', facts=[], data=[])
    assert action_validation(value, 'target_review', web_enabled=False).decision == 'accept'


def test_collect_new_candidate_after_restart_without_resubmission(tmp_path):
    from threading import Lock
    from tasks.minibinder.bo.runtime.feedback import StructureFeedback
    adapter = object.__new__(StructureFeedback)
    adapter.args = SimpleNamespace(out_dir=tmp_path,simulation_wait_seconds=5)
    adapter.rows, adapter.receipts, adapter.receipt_lock = [], [], Lock()
    adapter.routes = {'compute.score':{'provider':'fixture'}}
    adapter.begin_round(2)
    candidate_id = adapter._row(sequence(10)).candidate_id
    adapter.begin_round(2)
    assert not adapter.by_sequence
    adapter.detail = lambda _: dict(state='FAILED',provenance=adapter.routes['compute.score'])
    assert adapter.collect('frozen-id', sequence(10),'compute.score') is None
    assert adapter.receipts[0]['candidate_id'] == candidate_id


def test_no_Gp_batch_replacement_by_main():
    from tasks.minibinder.research.harness import validate_action
    with pytest.raises(ValueError):
        validate_action({'action':'accept_wet','reason':'ok','sequences':[sequence(1)]}, 'wet_review')


def test_timeout_publishes_unconfirmed_baseline_not_zero_gain():
    x=problem(channel=2,number=4)
    progress=[]
    with pytest.raises(TimeoutError):
        bs.optimize(x, {'ucb':list(range(32))}, seed=42, deadline=time.monotonic()-1,
                    publish=progress.append)
    assert progress[0]['selected_indices']==list(range(32))
    assert progress[0]['mean_gain_hits'] is None and not progress[0]['confirmed']


@pytest.mark.parametrize('web_enabled', [True, False])
@pytest.mark.parametrize('benchmark_enabled', [True, False])
@pytest.mark.parametrize('affinity_compute', [False, True])
@pytest.mark.parametrize('design_mode', [None, 'sync', 'async'])
def test_pi_profiles_tools_and_action_contract_are_public_only(tmp_path,monkeypatch,web_enabled,benchmark_enabled,affinity_compute,design_mode):
    from tasks.minibinder.research import harness as h
    args=options(tmp_path)
    if affinity_compute or design_mode:
        import sys
        from contextlib import contextmanager
        args.hub_url='http://unused.invalid'
        @contextmanager
        def socket(bridge):
            yield tmp_path/'socket'/'simulation.sock'
        monkeypatch.setitem(sys.modules, 'tasks.minibinder.core.simulation_bridge', SimpleNamespace(simulation_socket=socket))
    if affinity_compute:
        args.compute_score_protocol='esmfold2_prodigy'
        args.bo_prior_compute_mean=5.5
    if design_mode:
        args.protein_design_mode=design_mode
        args.protein_design_backends=['rfd3']
        args.protein_design_budget=64
    args.agent_profile=tmp_path/'provider.json'
    if web_enabled:
        monkeypatch.setenv('DEEPSEEK_API_KEY','fixture-web-secret')
    else:
        monkeypatch.delenv('DEEPSEEK_API_KEY', raising=False)
    args.agent_profile.write_text(json.dumps(dict(research_task={'target':'IL7RA','description':'design binders',
        'target_sequence':'private-input','construct':'private-construct'},
        max_provider_calls=1000,wall_time_seconds=3600,turn_seconds=180,research_tool_budgets={'bash':48},
        base_url='https://provider.invalid/v1',model='test',thinking='off',max_output_tokens=4096,
        sidecar_image='test-sidecar',cache_root=str(tmp_path/'cache'),
        guest_runtime=dict(image_ref='ldm/minibinder:0123456789ab',recipe_sha256='1'*64,
                           rootfs_size='4G',install_policy='session_overlay'))),encoding='utf-8')
    if benchmark_enabled:
        profile = json.loads(args.agent_profile.read_text())
        profile['research_benchmark_context'] = {'models': ['test']}
        args.agent_profile.write_text(json.dumps(profile), encoding='utf-8')
    captured={}
    monkeypatch.setattr(h,'credential',lambda _: 'test-credential')
    def command(root,image,**kw):
        captured['mounts']=kw['mounts'];return ['unused-test-command']
    monkeypatch.setattr(h,'pi_sidecar_command',command)
    class Client:
        def __init__(self,command,**kw):
            captured['config']=kw['config'];self.config=kw['config']
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def run_turn(self,turns,**kw):
            captured['turns']=turns
            value=dict(action='prepare_pool',reason='use current laboratory evidence')
            if json.loads(turns[0].message)['phase']=='target_review':
                value=dict(action='submit_target_review',reason='no sources',
                           review=dict(status='no_sources' if web_enabled else 'unavailable',
                                       facts=[],data=[],hypotheses=[]))
            request=SimpleNamespace(submission=value)
            assert kw['submission_validator'](request).decision=='accept'
            return [SimpleNamespace(submission_status='accepted',submission=value)]
    monkeypatch.setattr(h,'HarnessClient',Client)
    researcher=h.PiResearcher(args)
    researcher.decide(dict(decision_id='epoch_00000',epoch=1,round=1,phase='target_review',history=[]))
    root = researcher.root/'tree/main'
    public = json.loads((root/'public-context.json').read_text())
    assert public['web_enabled'] is web_enabled
    assert public['task']['accession'] == 'not provided'
    assert public['task']['target_sequence'] == 'private-input'
    if design_mode:
        assert public['protein_design']['mode'] == design_mode
        assert json.loads((root/'design-extension/interface.json').read_text())['mode']==design_mode
        assert json.loads((tmp_path/'protein-design-interface.json').read_text())['mode']==design_mode
    assert 'private-' not in captured['turns'][0].message
    assert 'fixture-web-secret' not in json.dumps(public)
    assert ('benchmark_context' in public) == benchmark_enabled
    assert ('benchmark_context' in json.loads(captured['turns'][0].message)) == benchmark_enabled
    budgets = captured['config'].limits.tool_call_budgets
    assert bool(budgets['web_search']) == bool(budgets['web_fetch']) == web_enabled
    value=researcher.decide(dict(decision_id='epoch_00001',epoch=2,round=1,phase='plan',history=[]))
    assert not json.loads((root/'public-context.json').read_text())['web_enabled']
    assert captured['config'].limits.tool_call_budgets == budgets
    assert value['action']=='prepare_pool'
    config=captured['config']
    assert config.profiles[0].skill_dirs and config.profiles[0].skill_dir_sha256
    assert config.submission_contract.tool_name=='submit_research_action'
    assert config.limits.tool_call_budgets['bash']==48
    instructions=(researcher.root/'tree/main/main-research.md').read_text(encoding='utf-8')
    assert 'finish with submit_research_action, not submit_research' in instructions
    assert '/workspace/.ldm-resources/skills/0/minibinder-research/SKILL.md' in instructions
    names=set(config.tool_extensions[0].tool_names)
    assert names=={'get_public_observations','get_gp_recommendation','get_research_status'}
    assert all('oracle' not in str(source) and source != tmp_path for source,_,_ in captured['mounts'])
    assert 'mock' not in captured['turns'][0].message.lower()
    if not affinity_compute:
        assert 'prodigy' not in captured['turns'][0].message.lower()
    else:
        assert public['public_compute']['unit']=='pKd'
        exposed={name for extension in config.tool_extensions for name in extension.tool_names}
        assert {'predict_complex','predict_affinity','score_ipsae'} <= exposed
        assert 'simulate_binding' not in exposed
    first=config.profiles
    assert researcher.main_profiles(researcher.root/'tree/main')==first
    assert len({h.action_contract(phase).sha256 for phase in h.ACTIONS})==1
    branch_root = tmp_path/'branch'
    researcher.client(branch_root, researcher.profiles(branch_root,h.ROLES), h.action_contract('plan'),
                      public_context={'phase':'target_review'})
    assert not json.loads((branch_root/'public-context.json').read_text())['web_enabled']
    assert captured['config'].limits.tool_call_budgets['web_search'] == 0
    assert captured['config'].limits.tool_call_budgets['web_fetch'] == 0
    branch_public = json.loads((branch_root/'public-context.json').read_text())
    if design_mode:
        assert json.loads((branch_root/'design-extension/interface.json').read_text())['mode']==design_mode
        assert researcher.context({'history': []})['protein_design']['mode']==design_mode
    if benchmark_enabled:
        assert branch_public['benchmark_context'] == public['benchmark_context']
        assert 'simulated oracle' in (branch_root/'AGENTS.md').read_text()
        assert 'simulated oracle' in instructions
        assert researcher.context({'history': []})['benchmark_context'] == public['benchmark_context']
        assert json.loads((researcher.root/'benchmark-context.json').read_text())['context'] == public['benchmark_context']
        profile['research_benchmark_context']['models'] = []
        args.agent_profile.write_text(json.dumps(profile))
        with pytest.raises(ValueError, match='changed on resume'):
            h.PiResearcher(args)


def test_main_brief_uses_stable_action_contract(tmp_path):
    from dataclasses import dataclass
    from tasks.minibinder.research.harness import MainSessionClient
    from ldm_tts.harness import HarnessTurn, canonical_sha256
    @dataclass
    class Result:
        submission_status:str='accepted'
        submission:object=None
    class Client:
        config=None
        def run_turn(self,turns,**kw):
            payload=json.loads(turns[0].message)
            assert 'submit_research_action' in payload['instructions']
            value={'action':'research_brief','reason':'allocate diverse hypotheses','brief':'four branches'}
            assert kw['submission_validator'](SimpleNamespace(submission=value)).decision=='accept'
            return (Result(submission=value),)
    adapter=MainSessionClient(Client(),tmp_path/'cursor.json',[],research_protocol=True)
    turn=HarnessTurn('main_research','main_round_0001',1,0,0,canonical_sha256([]),'{}')
    result,=adapter.run_turn((turn,))
    assert result.submission=={'brief':'four branches'}


def test_candidate_repairs_only_rejected_branch_with_replayable_ids():
    from dataclasses import dataclass
    from ldm_tts.harness import HarnessTurn, HarnessSubmissionError, canonical_sha256
    from tasks.minibinder.research.harness import run_candidate_turns
    @dataclass
    class Result:
        profile_id:str
        submission_status:str
        validation_errors:tuple=()
    class Client:
        def __init__(self):self.calls=[]
        def run_turn(self,turns,**kwargs):
            self.calls.append(turns)
            return tuple(Result(t.profile_id,'accepted' if t.profile_id=='good' or '_repair_1' in t.turn_id
                else 'rejected',(HarnessSubmissionError('/artifact_path','duplicate','replace indices 2 and 5'),)) for t in turns)
    turns=[HarnessTurn(role,role+'_expansion_1',1,0,2,canonical_sha256([1,2]),'{}') for role in ('good','bad')]
    client=Client()
    result=run_candidate_turns(client,turns,validator=None,authorizer=None,recovery_timeout=1)
    assert all(r.submission_status=='accepted' for r in result)
    assert [t.profile_id for t in client.calls[1]]==['good','bad']
    assert client.calls[1][0]==turns[0]
    retry=client.calls[1][1]
    assert retry.turn_id=='bad_expansion_1_repair_1'
    assert (retry.history_from_seq,retry.history_to_seq,retry.history_digest)==(2,2,canonical_sha256([]))


def test_main_decisions_and_coordinator_briefs_share_cursor(tmp_path):
    from tasks.minibinder.research.harness import MainSessionClient
    from ldm_tts.harness import HarnessTurn
    from ldm_tts.harness import canonical_sha256
    calls=[]
    class Client:
        config=None
        def run_turn(self,turns,**kw):
            calls.append(turns[0])
            return [SimpleNamespace(submission_status='accepted')]
    def invoke(name, history):
        client=MainSessionClient(Client(),tmp_path/'main-cursor.json',history)
        turn=HarnessTurn('main_research',name,1,0,len(history),canonical_sha256(history),json.dumps(history))
        client.run_turn((turn,))
    invoke('decision_0',[])
    invoke('main_round_0001',[])
    invoke('decision_5',[{'result':1}])
    invoke('main_round_0002',[{'result':1}])
    invoke('main_round_0002',[{'result':1}])
    assert [t.round_index for t in calls]==[1,2,3,4,4]
    assert [(t.history_from_seq,t.history_to_seq) for t in calls]==[(0,0),(0,0),(0,1),(1,1),(1,1)]
