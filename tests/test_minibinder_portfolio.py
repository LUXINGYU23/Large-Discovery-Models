import time
from types import SimpleNamespace

import numpy as np
import pytest

from tasks.minibinder.bo.policies import portfolio as p
from tasks.minibinder.bo.modeling.conditioning import GaussianState
from tasks.minibinder.bo.policies.rollout import select_batch, trajectory


def problem(n=100, channel=0, number=4):
    rng = np.random.default_rng(17)
    a = rng.normal(size=(n, 8)) / 8
    kernel = a @ a.T + np.eye(n)*.5
    covariance = np.kron(np.eye(3), kernel)
    mean = np.r_[np.linspace(-2, 1, n), np.linspace(6, 8, n), np.linspace(0, 1, n)]
    return dict(size=n, channel=channel, number=number, mean=mean, covariance=covariance,
                factor=np.linalg.cholesky(covariance), seen={1:set(), 2:set()})


@pytest.mark.parametrize('channel', [0, 1, 2])
def test_first_mini_batch_ucb_then_conditional_variance(channel):
    x = problem()
    state = GaussianState(x['mean'], x['covariance'])
    original = state.mean.copy(), state.variance.copy()
    ids, record = p.propose(state, 100, channel, 'ucb_then_variance')
    offset = {0:200,1:0,2:100}[channel]
    expected = np.argsort(-(state.mean[offset:offset+100]+np.sqrt(state.variance[offset:offset+100])),kind='stable')[:4]
    assert ids[:4] == expected.tolist()
    assert record['groups'][0]['policy'] == 'ucb'
    assert all(r['policy'] == 'variance' and len(r['indices']) == 4 for r in record['groups'][1:])
    assert len(ids) == len(set(ids)) == 32
    np.testing.assert_array_equal(state.mean, original[0])
    np.testing.assert_array_equal(state.variance, original[1])
    temporary = state.clone()
    for i in ids[:4]:
        if channel == 1:
            from scipy.special import ndtr
            m = original[0][offset+i]
            prob = np.clip(ndtr(m), 1e-8, 1-1e-8)
            noise = np.sqrt(prob*(1-prob)/max(np.exp(-m*m)/(2*np.pi),1e-12))
        else:
            noise = .2 if channel == 0 else .25
        temporary.condition(offset+i,value=temporary.mean[offset+i],noise=noise)
    scores=temporary.variance[offset:offset+100].copy();scores[ids[:4]]=-np.inf
    assert ids[4:8] == np.argsort(-scores,kind='stable')[:4].tolist()


def test_probability_has_no_fantasy_and_baseline_matches(monkeypatch):
    x = problem(); state = GaussianState(x['mean'],x['covariance'])
    for c,policy in [(1,'positivity'),(2,'ucb')]:
        ids,_=p.propose(state,100,c,policy,{0,1})
        assert ids==select_batch(state,100,c,32,{0,1})
    def forbidden(*a,**k):raise AssertionError('no fantasy allowed')
    monkeypatch.setattr(GaussianState,'condition',forbidden)
    ids,_=p.propose(state,100,2,'hit_probability')
    assert ids==np.argsort(-p.priority(state.mean[100:200],state.variance[100:200],'hit_probability'),kind='stable')[:32].tolist()


def test_independent_C_gain_zero_and_identical_wet_lists():
    x=problem()
    result=p.compare(x,{'mfkg':list(range(32)),'ucb':list(range(31,-1,-1))},8,42,.1,time.monotonic()+30)
    assert result['mean_gain_hits']==0 and result['selected_policy']=='no_compute'
    assert result['aliases']=={'ucb':'mfkg'}
    x['channel']=2
    result=p.compare(x,{'ucb':list(range(32)),'variance':list(range(32))},8,42,0,time.monotonic()+30)
    assert result['mean_gain_hits']==0 and result['selected_policy']=='ucb'


@pytest.mark.parametrize('gain,accepted',[(.09,False),(.10,False),(.11,True)])
def test_independent_confirmation_threshold(monkeypatch,gain,accepted):
    x=problem();calls=[]
    def fake_values(problem,actions,draws,deadline):
        calls.append(draws[0].copy())
        return {name:[0. if name=='no_compute' else .5 if len(calls)==1 else gain]*100 for name in actions}
    monkeypatch.setattr(p,'values',fake_values)
    result=p.compare(x,{'mfkg':list(range(32))},100,42,.1,time.monotonic()+30)
    assert result['accepted'] is accepted
    assert not np.array_equal(calls[0],calls[1])
    assert result['screened_winner']=='mfkg'


def test_frozen_root_contributes_Q_but_not_B():
    x=problem(number=6); n=x['size'];truth=np.r_[np.zeros(n),np.r_[np.ones(32)*8,np.zeros(n-32)],np.zeros(n)]
    state=GaussianState(x['mean'],x['covariance'])
    result=trajectory(state,truth,np.zeros((6,n)),n,6,first_batch=list(range(32)),final_policy='hit_probability')
    assert result['purified_hits_by_round']=={'6':32}
    assert result['purified_hit_fraction']==32/96
    result=trajectory(state,truth,np.zeros((6,n)),n,1,first_batch=list(range(32)),remaining=False)
    assert result['purified_hit_fraction']==0


def test_invalid_frozen_root_and_deadline():
    x=problem();n=x['size']
    with pytest.raises(ValueError):
        trajectory(GaussianState(x['mean'],x['covariance']),x['mean'],np.zeros((6,n)),n,4,first_batch=[0]*32)
    with pytest.raises(TimeoutError):
        p.compare(x,{'mfkg':list(range(32))},8,42,.1,time.monotonic()-1)


def test_parser_rejects_portfolio_in_old_runner():
    from tasks.minibinder.ldm_task.procedure import parse_args
    with pytest.raises(SystemExit):
        parse_args(['--method','sequence_bo','--backend','mock','--bo-wet-policy','rollout_portfolio'])


def test_informative_binary_batch_can_improve_future_hits():
    # Lower-positive B measures an uncertain Q family; higher-positive B is uninformative.
    n=192
    mean=np.r_[np.full(n,.7),np.full(n,7.4),np.zeros(n)]
    mean[32:96]=-.5;mean[n+32:n+96]=6.8
    cov=np.eye(3*n)*.01
    direction=np.zeros(3*n);direction[32:96]=1.;direction[n+32:n+96]=1.2
    cov+=np.outer(direction,direction)
    x=dict(size=n,channel=1,number=3,mean=mean,covariance=cov,factor=np.linalg.cholesky(cov),seen={1:set(),2:set()})
    result=p.compare(x,{'baseline':list(range(32)),'informative':list(range(32,64))},100,42,0,time.monotonic()+60)
    assert result['selected_policy']=='informative' and result['mean_gain_hits']>0


def test_terminal_expected_hits_matches_all_batch_enumeration():
    from itertools import combinations
    from scipy.special import ndtr
    n=5
    mean=np.r_[np.zeros(n),[6.,7.,7.4,8.,6.8],np.zeros(n)]
    variance=np.r_[np.ones(n),[1.,.1,2.,.2,.8],np.ones(n)]
    ids,_=p.propose(GaussianState(mean,np.diag(variance)),n,2,'hit_probability',quota=2)
    probs=ndtr((mean[n:2*n]-7)/np.sqrt(variance[n:2*n]))
    expected=max(float(probs[list(batch)].sum()) for batch in combinations(range(n),2))
    assert float(probs[ids].sum())==pytest.approx(expected)


def test_portfolio_online_recovery_and_metadata(tmp_path,monkeypatch):
    from tasks.minibinder.bo.runtime import batch as online
    from tasks.minibinder.core.schedule import Schedule, FAST, AFFINITY
    from tasks.minibinder.ldm_task.procedure import parse_args
    from test_minibinder_online_batch import Hub,sequence
    args=parse_args(['--method','sequence_bo','--backend','mock','--compute-acquisition','mfkg',
        '--compute-stop-rule','remaining_rounds_batch','--rollout-utility','purified_hit_fraction',
        '--batch-gain-threshold-hits','.1','--bo-final-policy','hit_probability',
        '--bo-compute-list-policy','rollout_portfolio','--bo-wet-policy','rollout_portfolio'])
    args.out_dir=tmp_path
    model=SimpleNamespace(correlations=lambda:[],covariance_diagnostics=lambda:{})
    monkeypatch.setattr(online,'fit_posterior',lambda *a:SimpleNamespace(model=model))
    support=[sequence(i) for i in range(512)]
    def decide(posterior,rep,history,seen,number,channel,args,seed):
        selected=[s for s in support if s not in seen[channel]][:32]
        execute=channel==0 and number==1 and len(seen[0])<32
        return dict(support=support,accepted=execute,selected_sequences=selected,
                    decision='execute' if execute else 'keep_baseline',mean_gain_hits=.2 if execute else 0.,
                    paired_se_hits=0.,selected_policy='ucb',round=number,channel=channel)
    monkeypatch.setattr(p,'bounded_decide',decide)
    monkeypatch.setattr(online,'choose_wet',lambda post,rep,s,seen,n,a,q:[x for x in s if x not in seen[2]][:q])
    events=[];args.bo_event_log=lambda event,**kw:events.append((event,kw))
    schedule=Schedule(((FAST,32),)*3+((AFFINITY,32),)*3)
    initial=[SimpleNamespace(sequence=s,round=1) for s in support[:64]]
    hub=Hub()
    with pytest.raises(ConnectionError):online.run(args,schedule,initial,hub)
    result=online.run(args,schedule,initial,hub)
    assert len(hub.jobs)==224 and result['decision_version']==p.VERSION
    assert len([e for e in events if e[0]=='wet_portfolio_decision'])==5
    assert all(len(r['wet'])==32 for r in result['rounds'])
    q=[x['sequence'] for r in result['rounds'][3:] for x in r['wet']]
    assert len(set(q))==96
    assert (tmp_path/'portfolio/round-1-wet.json').exists()
    online.run(args,schedule,initial,hub)
    assert len(hub.jobs)==224
