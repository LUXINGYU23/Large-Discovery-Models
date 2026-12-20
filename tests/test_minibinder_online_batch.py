import json
from types import SimpleNamespace

import numpy as np
import pytest

from tasks.minibinder.bo.runtime import batch as online
from tasks.minibinder.core.schedule import Schedule, FAST, AFFINITY
from tasks.minibinder.ldm_task.procedure import parse_args


@pytest.mark.parametrize('gain,execute', [(.09,False),(.10,False),(.11,True)])
def test_whole_batch_threshold(gain, execute):
    assert online.decision_summary([gain]*100,.1)['execute'] is execute


def test_last_round_probability_no_fantasy(monkeypatch):
    from scipy.special import ndtr
    n=64
    mean=np.r_[np.zeros(n),np.linspace(6,8,n)]
    var=np.r_[np.ones(n),np.linspace(.01,2,n)]
    monkeypatch.setattr(online.light,'joint',lambda *a:(mean,np.diag(var)))
    def forbidden(*a,**k):raise AssertionError('final probability must not condition fantasies')
    monkeypatch.setattr(online.GaussianState,'condition',forbidden)
    support=[str(i) for i in range(n)]
    args=SimpleNamespace(bo_wet_group=4,bo_final_policy='hit_probability',bo_pessimistic_quantile=.1)
    result=online.choose_wet(None,None,support,{1:set(),2:{'63'}},6,args)
    prob=ndtr((mean[n:]-7)/np.sqrt(var[n:]));prob[63]=-np.inf
    assert result==[support[i] for i in np.argsort(-prob,kind='stable')[:32]]


def sequence(i):
    from tasks.minibinder.bo.modeling.representations import ALPHABET
    chars=[]
    for _ in range(4):chars.append(ALPHABET[i%20]);i//=20
    return ''.join(chars)+'A'*36


class Hub:
    def __init__(self, crash=True):
        self.jobs={};self.crash=crash;self.receipts=[];self.count=0
    def begin_round(self,n):self.number=n
    def submit(self,s,e):
        key=f'{self.number}:{e}:{s}'
        self.jobs.setdefault(key,(s,e));return key
    def collect(self,key,s,e):
        self.count+=1
        if self.crash and self.count==13:
            self.crash=False;raise ConnectionError('simulated crash after remote submission')
        if e=='compute.score':return None if s==sequence(100) else .4
        if e==FAST:return {'binding_detected':False}
        return {'kd':{'relation':'eq','unit':'nM','value':50}}


def test_multiple_C32_failure_and_recovery(tmp_path,monkeypatch):
    args=parse_args(['--method','sequence_bo','--backend','mock','--compute-acquisition','mfkg',
                     '--compute-stop-rule','remaining_rounds_batch','--rollout-utility','purified_hit_fraction',
                     '--batch-gain-threshold-hits','.1','--bo-final-policy','hit_probability'])
    args.out_dir=tmp_path
    seen_training=[]
    def fit(seqs,history,*a):
        seen_training.append(sum(r[1]==0 for r in history))
        return SimpleNamespace(model=SimpleNamespace(correlations=lambda:[],covariance_diagnostics=lambda:{}))
    monkeypatch.setattr(online,'fit_posterior',fit)
    def batch(p,r,starts,blocked,args,seed):
        result=[sequence(i) for i in range(100,300) if sequence(i) not in blocked][:32]
        return result,[],{},result
    monkeypatch.setattr(online.light,'kg_batch',batch)
    monkeypatch.setattr(online.light,'representatives',lambda *a,**k:[sequence(i) for i in range(512)])
    def problem(p,r,s,b,seen,n,a):return {'number':n,'computed':len(seen[0])}
    monkeypatch.setattr(online.light,'build_problem',problem)
    def estimate(p,*a,**k):
        gain=.11 if p['number']==1 and p['computed']<64 else .10
        return [{'gain_hits':gain}]*100,.01
    monkeypatch.setattr(online.light,'bounded_evaluate',estimate)
    def wet(p,r,s,seen,n,args,quota):
        channel=1 if n<=3 else 2
        return [x for x in s if x not in seen[channel]][:quota]
    monkeypatch.setattr(online,'choose_wet',wet)
    schedule=Schedule(((FAST,32),)*3+((AFFINITY,32),)*3)
    initial=[SimpleNamespace(sequence=sequence(i),round=1) for i in range(64)]
    hub=Hub()
    with pytest.raises(ConnectionError):online.run(args,schedule,initial,hub)
    saved=json.loads((tmp_path/'sequence-bo-progress.json').read_text())
    assert len(saved['current']['pending_c']['ids'])==32
    assert saved['compute_attempts']==12
    result=online.run(args,schedule,initial,hub)
    assert result['compute_attempts']==64
    assert len(hub.jobs)==64+192
    assert [len(r['calls']) for r in result['rounds']]==[64,0,0,0,0,0]
    assert 31 in seen_training and 63 in seen_training
    saved=json.loads((tmp_path/'sequence-bo-progress.json').read_text())
    assert sum(r[1]==0 for r in saved['history'])==63  # Failure booked once, not trained.
    q=[w['sequence'] for r in result['rounds'][3:] for w in r['wet']]
    assert len(q)==len(set(q))==96
    assert result['rounds'][5]['final_policy']=='hit_probability'
    assert result['rounds'][5]['final_fantasy'] is None
    before=len(hub.jobs)
    online.run(args,schedule,initial,hub)
    assert len(hub.jobs)==before


def test_requires_explicit_whole_batch_threshold():
    with pytest.raises(SystemExit):
        parse_args(['--method','sequence_bo','--backend','mock','--compute-acquisition','mfkg',
                    '--compute-stop-rule','remaining_rounds_batch','--rollout-utility','purified_hit_fraction'])


def test_scripted_mock_runner_uses_durable_feedback(tmp_path, monkeypatch):
    from tasks.minibinder.bo.runtime import runner
    from tasks.minibinder.simulation.research import DurableMockFeedback
    args=parse_args(['--method','sequence_bo','--backend','mock','--compute-acquisition','mfkg',
                    '--compute-stop-rule','remaining_rounds_batch','--rollout-utility','purified_hit_fraction',
                    '--batch-gain-threshold-hits','.1','--bo-final-policy','hit_probability'])
    args.out_dir=tmp_path
    observed=[]
    def run(args,schedule,initial,oracle,features):
        assert isinstance(oracle,DurableMockFeedback)
        oracle.begin_round(1)
        seq=initial[0].sequence
        key=oracle.submit(seq,'compute.score')
        score=oracle.collect(key,seq,'compute.score')
        assert oracle.submit(seq,'compute.score')==key
        assert oracle.collect(key,seq,'compute.score')==score
        observed.append((key,score,len(oracle.jobs)))
        return dict(rounds=[],compute_attempts=1)
    monkeypatch.setattr(online,'run',run)
    assert runner.run_campaign(args)==0
    assert runner.run_campaign(args)==0
    assert observed[0]==observed[1] and observed[0][2]==1
    config_path = tmp_path/'sequence-bo-config.json'
    recorded = json.loads(config_path.read_text())
    assert recorded['kernel_specification']['configured_kernel'] == args.bo_kernel
    # A historical run has no new audit field. Resume may append diagnostics,
    # but must not rewrite the original configuration or duplicate evaluations.
    recorded.pop('kernel_specification')
    config_path.write_text(json.dumps(recorded), encoding='utf-8')
    original = config_path.read_bytes()
    assert runner.run_campaign(args) == 0
    assert config_path.read_bytes() == original
    assert observed[-1] == observed[0]
    events = [json.loads(line) for line in (tmp_path/'bo-events.jsonl').read_text().splitlines()]
    assert [e for e in events if e['event'] == 'kernel_startup'][-1]['original_config_has_specification'] is False


def test_timeout_continues_scheduled_assays(tmp_path,monkeypatch):
    args=parse_args(['--method','sequence_bo','--backend','mock','--compute-acquisition','mfkg',
                    '--compute-stop-rule','remaining_rounds_batch','--rollout-utility','purified_hit_fraction',
                    '--batch-gain-threshold-hits','.1','--bo-final-policy','hit_probability'])
    args.out_dir=tmp_path
    model=SimpleNamespace(correlations=lambda:[],covariance_diagnostics=lambda:{})
    monkeypatch.setattr(online,'fit_posterior',lambda *a:SimpleNamespace(model=model))
    support=[sequence(i) for i in range(512)]
    monkeypatch.setattr(online.light,'kg_batch',lambda *a:(support[:32],[],{},support))
    monkeypatch.setattr(online.light,'representatives',lambda *a,**k:support)
    monkeypatch.setattr(online.light,'build_problem',lambda *a:{})
    def timeout(*a,**k):raise TimeoutError('deliberate deadline')
    monkeypatch.setattr(online.light,'bounded_evaluate',timeout)
    def wet(p,r,s,seen,n,args,quota):return [x for x in s if x not in seen[1 if n<=3 else 2]][:quota]
    monkeypatch.setattr(online,'choose_wet',wet)
    hub=Hub(False)
    result=online.run(args,Schedule(((FAST,32),)*3+((AFFINITY,32),)*3),
                      [SimpleNamespace(sequence=s,round=1) for s in support[:64]],hub)
    assert result['compute_attempts']==0 and len(hub.jobs)==192
    assert all(r['stop']=='time_protection_not_convergence' for r in result['rounds'])
    assert all(r['decisions'][0]['mean_gain_hits'] is None for r in result['rounds'])
