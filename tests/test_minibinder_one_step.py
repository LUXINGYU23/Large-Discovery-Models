import itertools
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import ndtr

from tasks.minibinder.bo.modeling.conditioning import GaussianState
from tasks.minibinder.bo.policies import one_step as s, batch_search as bs, portfolio as p
from tasks.minibinder.bo.settings import ExperimentSettings
from tasks.minibinder.core.schedule import FAST, AFFINITY, Schedule
from tasks.minibinder.ldm_task.procedure import parse_args
from tasks.minibinder.research.evidence import recommendation, research_contract


def problem(channel=0, rho=.6, n=4, quota=2):
    # Block order B,Q,C, same as the production posterior projection.
    matrix = np.eye(3)
    other = 2 if channel == 0 else 0
    matrix[other, 1] = matrix[1, other] = rho
    covariance = np.kron(matrix, np.eye(n))
    return dict(size=n, channel=channel, number=1, mean=np.r_[np.zeros(n),np.full(n,7.),np.zeros(n)],
                covariance=covariance, factor=np.linalg.cholesky(covariance),
                seen={1:set(),2:set()}, blocked=set(), recommendation_quota=quota,
                settings=ExperimentSettings(rounds=((FAST,quota),)*3+((AFFINITY,quota),)*3))


def options(directory):
    args = parse_args(['--method','sequence_bo','--backend','mock',
        '--bo-acquisition-horizon','one_step','--bo-candidate-source','research',
        '--bo-batch-optimizer','local_search','--bo-compute-controller','agent',
        '--research-driver','fixture','--bo-final-policy','hit_probability'])
    args.out_dir=directory
    return args


def test_configuration_is_explicit_and_not_old_gate(tmp_path):
    args=options(tmp_path)
    assert args.compute_stop_rule=='agent' and args.compute_acquisition=='one_step_hits'
    with pytest.raises(SystemExit):
        parse_args(['--method','sequence_bo','--backend','mock','--bo-acquisition-horizon','one_step'])
    with pytest.raises(SystemExit):
        parse_args(['--method','sequence_bo','--backend','mock','--compute-stop-rule','agent'])


@pytest.mark.parametrize('channel',[0,1])
def test_independent_and_same_list_exact_zero(channel):
    x=problem(channel,rho=0)
    draws=s.worlds(x,100,42)
    result=s.values(x,{'a':[0,1],'b':[1,0],'none':None},draws,time.monotonic()+10)
    np.testing.assert_array_equal(result['a'],result['none'])
    np.testing.assert_array_equal(result['a'],result['b'])


@pytest.mark.parametrize('channel',[0,1])
@pytest.mark.parametrize('rho',[-.7,.7])
def test_either_correlation_sign_can_help(channel,rho):
    x=problem(channel,rho)
    result=s.values(x,{'a':[0,1],'none':None},s.worlds(x,1000,42),time.monotonic()+20)
    assert np.mean(result['a']-result['none'])>.05


def test_C_matches_dense_conditioning_and_enumerated_recommendation():
    x=problem();draws=s.worlds(x,8,42);batch=[0,2]
    vals=s.values(x,{'a':batch},draws,time.monotonic()+10)['a']
    for k,row in enumerate(draws):
        state=GaussianState(x['mean'],x['covariance'])
        for j in batch:state.condition(8+j,value=row[j],noise=.2)
        probs=s.hit_probabilities(state.mean[4:8],state.variance[4:8],7.)
        exact=max(sum(probs[list(ids)]) for ids in itertools.combinations(range(4),2))
        assert vals[k]==pytest.approx(exact,abs=1e-12)


def test_binary_enumeration_and_marginalization():
    x=problem(channel=1);draws=np.array(list(itertools.product([False,True],repeat=4)))
    vals=s.values(x,{'a':[0,2]},draws,time.monotonic()+10)['a']
    dense=[]
    for row in draws:
        state=GaussianState(x['mean'],x['covariance'])
        for j in [0,2]:state.condition(j,kind='binary',value=int(row[j]))
        dense.append(s.top_value(state.mean[4:8],state.variance[4:8],2,7.))
    np.testing.assert_allclose(vals,dense,atol=1e-12)
    # Independent zero-mean B sites make the sixteen readout patterns equiprobable.
    assert np.mean(vals)>1.


def test_public_context_never_contains_gate_or_acquisition_gain():
    settings=ExperimentSettings()
    raw=dict(selected_sequences=['A'*40],confirmed=True,decision='keep_baseline',
             mean_gain_hits=100,one_step_information_gain={'mean_gain_hits':999},
             prediction_summary=[{'quantitative_hit_probability':.4}])
    for compute in (True,False):
        out=recommendation(raw,compute=compute,settings=settings,horizon='one_step')
        text=json.dumps(out)
        assert all(k not in text for k in ['gain_hits','suggested','interval95','oracle'])
        assert out['executable']
    assert 'gain_threshold_hits' not in research_contract(settings,'one_step')
    raw['time_protection']=True
    assert recommendation(raw,compute=True,settings=settings,horizon='one_step')['executable']


def test_one_step_search_never_uses_trajectory_and_confirms_baseline(monkeypatch):
    x=problem(n=12,quota=4)
    monkeypatch.setattr(p,'values',lambda *a:pytest.fail('future trajectory called'))
    monkeypatch.setattr(p,'worlds',lambda *a:pytest.fail('future worlds called'))
    result=bs.optimize(x,{'base':[0,1,2,3],'other':[4,5,6,7]},seed=42,deadline=time.monotonic()+20,
        screen_paths=4,confirm_paths=8,max_batches=6,generations=1,
        value_function=s.values,draw_function=s.worlds,one_step=True)
    assert result['denominator']==4
    assert len(result['selected_indices'])==4
    assert len(result['search'])<=6


@pytest.mark.parametrize('number,policy',[(4,'ucb'),(5,'ucb'),(6,'hit_probability')])
def test_quantitative_fixed_and_terminal_policies(monkeypatch,number,policy):
    x=problem(n=40,quota=32);x.update(channel=2,number=number)
    x['mean'][40:80]=np.linspace(6,8,40)
    x['seen'][2]={0,1}
    actions={name:p.propose(GaussianState(x['mean'],x['covariance']),40,2,name,{0,1})[0]
             for name in ('ucb','hit_probability')}
    seq=[str(i) for i in range(40)]
    monkeypatch.setattr(p,'prepare',lambda *a,**kw:(x,seq,actions,{},{}))
    monkeypatch.setattr(s,'worlds',lambda *a:pytest.fail('no fantasies for Q acquisition valuation'))
    ctx=SimpleNamespace(settings=x['settings'],candidates=seq,posterior=None,representation=None,
                        sequences=(),seen={0:set(),1:set(),2:{'0','1'}},round=number,channel=2,seed=42)
    result=s.decide(ctx,SimpleNamespace())
    assert result['selected_indices']==actions[policy]
    assert result['selected_policy']==policy


def test_six_round_agent_choice_and_resume(tmp_path,monkeypatch):
    from tasks.minibinder.bo.runtime import research as runtime
    from tasks.minibinder.simulation.research import FixtureResearcher
    from test_minibinder_online_batch import Hub,sequence
    args=options(tmp_path)
    monkeypatch.setattr(runtime,'fit_posterior',lambda *a:None)
    contexts=[]
    class Agent(FixtureResearcher):
        def decide(self,c):
            contexts.append(c)
            assert 'gain_threshold_hits' not in c['experiment']
            if c['phase']=='compute_review':
                assert 'compute_gain_hits' not in c['recommendation']
                return dict(action='execute_compute' if c['round'] in (2,6) else 'skip_compute',reason='independent choice')
            return super().decide(c)
    def select(ctx,args):
        return dict(acquisition_horizon='one_step',selected_sequences=[v for v in ctx.candidates if v not in ctx.seen[ctx.channel]][:32],
                    selected_policy='fixture',confirmed=True,decision='keep_baseline',mean_gain_hits=999)
    initial=[SimpleNamespace(sequence=sequence(i),round=1) for i in range(64)]
    hub=Hub()
    schedule=Schedule(((FAST,32),)*3+((AFFINITY,32),)*3)
    with pytest.raises(ConnectionError):
        runtime.run(args,schedule,initial,hub,researcher=Agent(42),optimizer=select)
    result=runtime.run(args,schedule,initial,hub,researcher=Agent(42),optimizer=select)
    assert [len(r['calls']) for r in result['rounds']]==[0,32,0,0,0,32]
    assert [len(r['wet']) for r in result['rounds']]==[32]*6
    before=hub.count,len(contexts)
    runtime.run(args,schedule,initial,hub,researcher=Agent(42),optimizer=select)
    assert before==(hub.count,len(contexts))
    args.bo_acquisition_horizon='remaining_rounds'
    with pytest.raises(ValueError,match='identity'):
        runtime.run(args,schedule,initial,hub,researcher=Agent(42),optimizer=select)


def test_deadline_is_not_zero_gain():
    x=problem()
    with pytest.raises(TimeoutError):
        s.values(x,{'a':[0,1]},s.worlds(x,2,42),time.monotonic()-1)


def test_one_step_skill_and_asset_pin(tmp_path):
    from tasks.minibinder.research.harness import PiResearcher
    researcher=object.__new__(PiResearcher)
    researcher.args=options(tmp_path)
    researcher.root=tmp_path/'agent'
    researcher.profile={}
    assets=researcher.assets(tmp_path/'pool')
    text=(assets/'skills/minibinder-research/SKILL.md').read_text(encoding='utf-8')
    assert 'no host gain threshold' in text
    assert all(word not in text for word in ['compute_gain_hits','gain_threshold_hits','PRODIGY','Rollout assumes'])
    assert 'target_review' in text and 'Each branch submits exactly required_count' in text
    assert researcher.assets(tmp_path/'pool')==assets
