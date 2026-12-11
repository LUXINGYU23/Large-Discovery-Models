from types import SimpleNamespace
import math

import numpy as np
import pytest
import torch

from tasks.minibinder.repro.legacy import rollout_stop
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
    with pytest.raises(SystemExit):
        parse_args(['--method','sequence_bo','--backend','mock','--compute-acquisition',acquisition,
                    '--compute-stop-rule',horizon])


def test_old_entry_unchanged_and_invalid_schedule_rejected():
    base=['--method','sequence_bo','--backend','mock','--compute-acquisition','mfkg']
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
