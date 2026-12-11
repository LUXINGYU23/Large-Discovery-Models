from types import SimpleNamespace
import math

import numpy as np
import pytest
import torch

from tasks.minibinder.core import rollout_stop
from tasks.minibinder.ldm_task.procedure import parse_args


@pytest.mark.parametrize('gain,se,decision', [(.02,0,'compute'),(.001,0,'rollout_below_cost'),
    (0,0,'rollout_below_cost'),(-.01,.01,'rollout_below_cost'),
    (.011,.1,'compute'),(.009,.1,'rollout_below_cost')])
def test_cost_gate_mean_fallback(gain,se,decision):
    a=rollout_stop.cost_gate(dict(gain=gain,paired_se=se),1,.01)
    assert a['decision']==decision
    assert a['compute_gain']==gain
    assert a['net_gain']==pytest.approx(gain-.01)
    b=rollout_stop.cost_gate(dict(gain=gain,paired_se=se),10,.001)
    assert a['decision']==b['decision']


def test_invalid_gain_is_not_reported_as_convergence():
    for gain in (math.nan,math.inf):
        with pytest.raises(ArithmeticError):
            rollout_stop.cost_gate(dict(gain=gain,paired_se=.1),1,.01)


def test_estimate_uses_independent_confirmation_and_escalates():
    calls=[];events=[]
    class Problem:
        def evaluate(self,paths,seed,roots=None,horizons=()):
            calls.append((paths,seed,roots))
            return [dict(root=i,gain=.011-i*.001,paired_se=.02,paths=paths) for i in (roots or range(8))]
    result=rollout_stop.estimate(Problem(),'remaining_rounds',[32,128,512],42,1,.01,
                                 lambda **r:events.append(r))
    assert [c[0] for c in calls]==[32,128,512]
    assert len({c[1] for c in calls})==3
    assert calls[1][2]==[0,1] and calls[2][2]==[0,1]
    assert result['used_mean_fallback'] and result['decision']=='compute'


@pytest.mark.parametrize('acquisition',['mfkg','mfmes'])
@pytest.mark.parametrize('horizon',['next_batch','remaining_rounds'])
def test_common_entry_options(acquisition,horizon):
    args=parse_args(['--method','sequence_bo','--backend','mock','--compute-acquisition',acquisition,
                     '--compute-stop-rule',horizon,'--rollout-stop-sizes','512','--rollout-stop-sizes','1024'])
    assert args.compute_stop_rule==horizon and args.rollout_stop_sizes==[512,1024]
    assert args.rollout_cost_threshold==.01
    assert args.rollout_stop_paths==[32,128,512]


def test_old_entry_unchanged_and_invalid_schedule_rejected():
    base=['--method','sequence_bo','--backend','mock']
    assert parse_args(base).compute_stop_rule=='mf_ratio'
    with pytest.raises(SystemExit):
        parse_args(base+['--compute-stop-rule','remaining_rounds'])
    with pytest.raises(SystemExit):
        parse_args(base+['--compute-acquisition','mfkg','--compute-stop-rule','remaining_rounds','--per-round','2'])


def test_online_independent_posterior_stops_and_second_search(tmp_path,monkeypatch):
    # Real paired rollouts on a tiny independent-channel posterior, no Hub.
    def candidates(*args):
        return ['root'],['new'],[str(i) for i in range(100)],[]
    monkeypatch.setattr(rollout_stop,'candidates',candidates)
    class Rep:
        def hard(self,s):return torch.tensor([0. if s=='root' else float(s)],dtype=torch.float64)
    class Posterior:
        def joint(self,query):
            n=len(query)
            return query[:,-1]*2,torch.eye(n,dtype=torch.float64)
    args=SimpleNamespace(rollout_stop_paths=[2,2,2],compute_cost=1,rollout_cost_threshold=.01,
                         compute_stop_rule='remaining_rounds',bo_wet_group=4)
    events=[]
    seq,result=rollout_stop.choose(Posterior(),Rep(),['0'],set(),{},args,6,42,
                                  lambda event,**r:events.append((event,r)))
    assert seq=='root' and result['decision']=='rollout_below_cost'
    assert result['compute_gain']==0 and result['refinement']==1
    assert len([e for e,r in events if e=='rollout_search'])==2


@pytest.mark.parametrize('final_policy',['mean','hit_probability','pessimistic_hit'])
def test_runner_sends_only_accepted_compute_and_moves_through_assays(tmp_path,monkeypatch,final_policy):
    from threading import Event
    from tasks.minibinder.core import adaptive_sequence_bo as live
    from tasks.minibinder.core.schedule import Schedule
    from tasks.minibinder.repro.synthetic_mf.world import random_families
    args=parse_args(['--method','sequence_bo','--backend','mock','--compute-acquisition','mfkg',
        '--compute-stop-rule','remaining_rounds','--compute-ceiling','2','--bo-compute-workers','2','--bo-fit-steps','1',
        '--out-dir',str(tmp_path),'--bo-final-policy',final_policy])
    calls=[];observed_pending=[];first_dispatched=Event()
    def choose(posterior,rep,sequences,blocked,seen,args,number,seed,emit):
        observed_pending.append(len(posterior.extra))
        if len(observed_pending)==2:
            assert first_dispatched.wait(2), 'first accepted request must dispatch before next gate completes'
        d=rollout_stop.cost_gate(dict(gain=.02,paired_se=0,paths=2),1,.01)
        d['paths']=2
        return ('A' if len(observed_pending)==1 else 'C')*40,d
    monkeypatch.setattr(rollout_stop,'choose',choose)
    counter=[0]
    def search(acq,rep,sequences,**kw):
        # Distinct hard sequences without expensive optimization; the actual GP is fitted.
        candidates=[]
        for _ in range(4):
            counter[0]+=1; n=counter[0]
            s=''.join(live.ALPHABET[(n//20**i)%20] for i in range(4))+'A'*36
            candidates.append((s,0.))
        return candidates,[]
    monkeypatch.setattr(live,'search',search)
    class Oracle:
        def compute(self,s):calls.append(s);first_dispatched.set();return .5
        def measurements(self,seqs,assay):return [None]*len(seqs)
    result=live.run(args,Schedule.load(None,32),random_families(42,4,rounds=6),Oracle())
    assert calls==['A'*40,'C'*40] and result['compute_attempts']==2
    assert len(result['rounds'])==6 and all(len(r['wet'])==32 for r in result['rounds'])
    assert observed_pending==[0,1]
    records=result['rounds'][-1]['final_selection']
    assert len(records)==32 and len({r['sequence'] for r in records})==32
    assert all((r['fantasy_value'] is not None)==(final_policy=='pessimistic_hit') for r in records)
    assert all('original_hit_probability' in r for r in records)
    assert all('final_selection' not in r for r in result['rounds'][:-1])
