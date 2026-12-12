import json
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from ldm_tts.harness import HarnessError, HarnessTurn, canonical_sha256
from tasks.minibinder.bo.settings import ExperimentSettings, resolve
from tasks.minibinder.bo.policies import portfolio
from tasks.minibinder.bo.policies.rollout import trajectory
from tasks.minibinder.bo.modeling.conditioning import GaussianState
from tasks.minibinder.core.schedule import Schedule, FAST, AFFINITY
from tasks.minibinder.research.harness import run_candidate_turns
from test_minibinder_research import options


def test_nondefault_contract_and_rollout(tmp_path):
    args = options(tmp_path)
    args.research_candidates_per_branch = 96
    args.bo_compute_batch_size = 16
    args.bo_wet_group = 5
    args.batch_oracle_count = 12
    schedule = Schedule(((FAST,24),)*3+((AFFINITY,24),)*3)
    cfg = resolve(args, schedule)
    assert (cfg.pool_size, cfg.compute_batch, cfg.purified_slots, cfg.group, cfg.oracle_count) == (384,16,72,5,12)
    n = 80
    state = GaussianState(np.r_[np.zeros(n), np.full(n,8.), np.zeros(n)], np.eye(3*n))
    ids, details = portfolio.propose(state,n,0,'ucb',quota=cfg.compute_batch,group=cfg.group)
    assert len(set(ids)) == 16
    assert [len(g['indices']) for g in details['groups']] == [5,5,5,1]
    trace = trajectory(state,state.mean.copy(),np.zeros((6,n)),n,1,
                       schedule=cfg.rounds,group=cfg.group,final_policy='hit_probability')
    assert [len(x) for x in trace['lists']] == [24]*6
    assert sum(trace['purified_hits_by_round'].values()) == 72
    assert trace['purified_hit_fraction'] == 1
    assert portfolio.summary([1,1],cfg.purified_slots)['gain_fraction'] == 1/72


def test_invalid_zero_is_not_replaced(tmp_path):
    args = options(tmp_path)
    args.research_candidates_per_branch = 0
    with pytest.raises(ValueError):
        resolve(args, Schedule(((FAST,32),(AFFINITY,32))))


@pytest.mark.parametrize('error', ['Submission recovery exhausted', 'tool_budget_exhausted',
    'Error: Session wall-time limit reached: 1800s; explicit repair is required before resuming this turn.'])
def test_exception_repairs_only_uncommitted_branch_and_resume(tmp_path, error):
    turns = [HarnessTurn(r,r+'_expansion_3',3,32,64,canonical_sha256(list(range(32))),
                         json.dumps({'required_count':128,'research_request':'assay panel 32'})) for r in ('good','bad')]
    path = tmp_path/'turns/good_expansion_3/turn_committed.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'submissionStatus':'accepted'}))
    class Client:
        def __init__(self): self.calls=[]
        def run_turn(self, frame, **kw):
            self.calls.append(frame)
            if frame[1].turn_id == 'bad_expansion_3':
                raise HarnessError(error)
            assert frame[0] == turns[0]
            assert frame[1].history_from_seq == 32
            payload=json.loads(frame[1].message)
            assert payload['repair']['required_count'] == 128
            assert payload['repair']['bash_timeout_seconds'] == 300
            return tuple(SimpleNamespace(profile_id=t.profile_id,submission_status='accepted') for t in frame)
    client = Client()
    kwargs=dict(validator=None,authorizer=None,recovery_timeout=0,artifact_root=tmp_path)
    run_candidate_turns(client,turns,**kwargs)
    assert client.calls[-1][1].turn_id == 'bad_expansion_3_repair_1'
    resumed=Client()
    run_candidate_turns(resumed,turns,**kwargs)
    assert len(resumed.calls)==1 and resumed.calls[0]==client.calls[-1]


def test_timeout_repair_budget_is_durable(tmp_path):
    from tasks.minibinder.research.harness import ResearchNeedsRecovery
    class Client:
        def __init__(self): self.ids=[]
        def run_turn(self, turns, **kw):
            self.ids.append(turns[0].turn_id)
            raise HarnessError('Session wall-time limit reached: 1800s')
    turn=HarnessTurn('bad','bad',1,0,0,canonical_sha256([]),json.dumps({'required_count':128}))
    kwargs=dict(validator=None,authorizer=None,recovery_timeout=0,artifact_root=tmp_path)
    first=Client()
    with pytest.raises(ResearchNeedsRecovery): run_candidate_turns(first,[turn],**kwargs)
    assert first.ids == ['bad','bad_repair_1','bad_repair_2','bad_repair_3']
    state=json.loads((tmp_path/'candidate-recovery.json').read_text())
    assert state['status']=='needs_recovery' and state['attempts']=={'bad':3}
    second=Client()
    with pytest.raises(ResearchNeedsRecovery): run_candidate_turns(second,[turn],**kwargs)
    assert second.ids == ['bad_repair_3']


def test_execution_settings_and_protocol():
    from tasks.minibinder.research.harness import execution_settings
    from ldm_tts.harness import HarnessLimits
    cfg=execution_settings({})
    assert cfg == dict(bash_timeout_seconds=300,branch_repairs=3)
    assert HarnessLimits(bash_timeout_seconds=cfg['bash_timeout_seconds']).to_dict()['bashTimeoutSeconds']==300
    assert 'bashTimeoutSeconds' not in HarnessLimits().to_dict()
    for value in (0,-1,True,2.5):
        with pytest.raises(ValueError): execution_settings({'bash_timeout_seconds':value})
        with pytest.raises(ValueError): HarnessLimits(bash_timeout_seconds=value)


def test_asset_resume_matches_each_pool_instead_of_using_old_assets_for_all(tmp_path, monkeypatch):
    from tasks.minibinder.research import harness
    from ldm_tts.harness import file_sha256, directory_sha256
    current, old=tmp_path/'current',tmp_path/'old'
    for root in (current,old):
        (root/'skills/minibinder-research').mkdir(parents=True)
        (root/'research.mjs').write_text(root.name)
        (root/'skills/minibinder-research/SKILL.md').write_text(root.name)
    monkeypatch.setattr(harness,'SKILLS',current/'skills')
    researcher=object.__new__(harness.PiResearcher)
    researcher.profile={'research_resume_assets':str(old)}
    for assets in (old,current):
        pool=tmp_path/('pool-'+assets.name);pool.mkdir()
        (pool/'manifest.json').write_text(json.dumps({'toolExtensions':[{'sha256':file_sha256(assets/'research.mjs')}],
            'profiles':[{'skills':[{'sha256':directory_sha256(assets/'skills/minibinder-research')}]}]}))
        assert researcher.assets(pool)==assets


def test_waiting_recovery_is_not_reported_as_completed(tmp_path, monkeypatch):
    from tasks.minibinder.bo.runtime import runner, research
    from tasks.minibinder.research.harness import ResearchNeedsRecovery
    args=options(tmp_path)
    args.campaign_id='recovery-fixture'
    def blocked(*a, **kw): raise ResearchNeedsRecovery('branch repairs exhausted')
    monkeypatch.setattr(research,'run',blocked)
    assert runner.run_campaign(args)==0
    status=json.loads((tmp_path/'hub-status.json').read_text())
    assert status['state']=='needs_recovery'
    assert not (tmp_path/'sequence-bo-result.json').exists()


def test_budget_exhaustion_keeps_recovery_state(tmp_path, monkeypatch):
    from tasks.minibinder.bo.runtime import research
    from tasks.minibinder.research.harness import ResearchNeedsRecovery
    from test_minibinder_online_batch import Hub, sequence
    args=options(tmp_path)
    class Researcher:
        def decide(self,context): raise ResearchNeedsRecovery('research budget exhausted')
    with pytest.raises(ResearchNeedsRecovery):
        research.run(args,Schedule(((FAST,32),(AFFINITY,32))),
            [SimpleNamespace(sequence=sequence(i),round=1) for i in range(64)],Hub(crash=False),researcher=Researcher())
    state=json.loads((tmp_path/'research-progress.json').read_text())
    assert state['recovery']['status']=='needs_recovery'
    assert state['current']['phase']=='target_review' and state['history']==[]


def test_unknown_harness_error_is_not_retried(tmp_path):
    class Client:
        def run_turn(self,*a,**k): raise HarnessError('initialization identity changed')
    t=HarnessTurn('bad','bad',1,0,0,canonical_sha256([]),'{}')
    with pytest.raises(HarnessError,match='identity'):
        run_candidate_turns(Client(),[t],validator=None,authorizer=None,recovery_timeout=0,artifact_root=tmp_path)


def test_short_pool_pauses_before_freezing_without_using_budget(tmp_path):
    from tasks.minibinder.bo.runtime import research
    from tasks.minibinder.research.harness import ResearchNeedsRecovery
    from test_minibinder_online_batch import Hub, sequence
    args = options(tmp_path)
    hub = Hub(crash=False)
    from tasks.minibinder.simulation.research import FixtureResearcher
    class Researcher(FixtureResearcher):
        def expand(self, context):
            return [dict(sequence=sequence(0))]
    with pytest.raises(ResearchNeedsRecovery, match='replenishment'):
        research.run(args, Schedule(((FAST,32),(AFFINITY,32))), [], hub, researcher=Researcher(42))
    state = json.loads((tmp_path/'research-progress.json').read_text())
    assert state['recovery']['status'] == 'needs_recovery' and not hub.jobs
    decision, = (tmp_path/'research-decisions').glob('*-candidates.json')
    assert 'result' not in json.loads(decision.read_text())


def test_nondefault_six_round_runtime_and_recovery(tmp_path, monkeypatch):
    from tasks.minibinder.bo.runtime import research
    from tasks.minibinder.simulation.research import FixtureResearcher
    from test_minibinder_online_batch import Hub, sequence
    args = options(tmp_path)
    args.research_candidates_per_branch = 96
    args.bo_compute_batch_size = 16
    args.compute_ceiling = 32
    schedule = Schedule(((FAST,24),)*3+((AFFINITY,24),)*3)
    monkeypatch.setattr(research, 'fit_posterior', lambda *a: object())
    def select(ctx, args):
        assert len(ctx.candidates) == 384
        assert ctx.settings.purified_slots == 72
        quota = ctx.settings.quota(ctx.round,ctx.channel)
        chosen=[s for s in ctx.candidates if s not in ctx.seen[ctx.channel]][:quota]
        return dict(selected_sequences=chosen,selected_policy='fixture',confirmed=True,
                    mean_gain_hits=0.,decision='advisory')
    initial=[SimpleNamespace(sequence=sequence(i),round=1) for i in range(64)]
    oracle=Hub()
    kwargs=dict(researcher=FixtureResearcher(42,96),optimizer=select)
    with pytest.raises(ConnectionError):
        research.run(args,schedule,initial,oracle,**kwargs)
    state=json.loads((tmp_path/'research-progress.json').read_text())
    assert len(state['current']['pending_c']['sequences']) == 16
    result=research.run(args,schedule,initial,oracle,**kwargs)
    assert result['compute_attempts'] == 32
    assert [len(r['wet']) for r in result['rounds']] == [24]*6
    assert len(oracle.jobs) == 32+144
