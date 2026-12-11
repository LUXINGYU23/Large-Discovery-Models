import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tasks.minibinder.bo.modeling.posterior import ConditionalPosterior
from tasks.minibinder.repro.legacy.policy_simulation import SampledOracle, apply_report
from tasks.minibinder.bo.modeling.conditioning import GaussianState
from tasks.minibinder.repro.diagnostics.batch_compute_diagnostic import summarize, save_oracle, restore_oracle
from tasks.minibinder.repro.benchmarks.final_policy_experiment import manifest_hash, validate_manifest


class ToyPosterior:
    def __init__(self, independent=False):
        self.model = torch.nn.Linear(1,1).double()
        self.matrix = torch.eye(3,dtype=torch.float64) if independent else torch.tensor(
            [[1,.15,.25],[.15,1,.7],[.25,.7,1]],dtype=torch.float64)

    def joint(self,x):
        z=x[...,0];c=x[...,-1].long()
        cov=torch.exp(-.5*(z[..., :,None]-z[...,None,:]).square())*self.matrix[c[..., :,None],c[...,None,:]]
        return torch.tensor([.5,-1.8123876049,6.],dtype=x.dtype)[c]+0*z,cov


class ToyRep:
    def hard(self,s):return torch.tensor([float(s)],dtype=torch.float64)


@pytest.mark.parametrize('kind,value,lo,hi',[
    ('exact',.8,-math.inf,math.inf),('binary',0,-math.inf,math.inf),
    ('binary',1,-math.inf,math.inf),('interval',None,-math.inf,.2),
    ('interval',None,.5,math.inf),('interval',None,-.3,.7)])
def test_dynamic_conditioning_agrees_with_dense_moments(kind,value,lo,hi):
    base=ToyPosterior();x=torch.tensor([[0.,0.],[.5,1.],[.7,2.]],dtype=torch.float64)
    mu,cov=base.joint(x);dense=GaussianState(mu.numpy(),cov.numpy())
    dynamic=ConditionalPosterior(base)
    dense.condition(0,kind,value,lo,hi);dynamic.condition(x[0],kind,value,lo,hi)
    a,b=dynamic.joint(x)
    assert np.allclose(a.detach(),dense.mean,atol=1e-8)
    assert np.allclose(b.detach(),np.column_stack([dense.column(i) for i in range(3)]),atol=1e-8)
    probe=x.clone().requires_grad_(True)
    m,k=dynamic.joint(probe);(m.sum()+k.sum()).backward()
    assert torch.isfinite(probe.grad).all()


def test_independent_c_does_not_update_wet_channels():
    base=ToyPosterior(True);dynamic=ConditionalPosterior(base)
    query=torch.tensor([[0.,1.],[1.,2.]],dtype=torch.float64)
    before=base.joint(query)
    for i in range(32):dynamic.condition(torch.tensor([i/32,0.],dtype=torch.float64),value=50.)
    after=dynamic.joint(query)
    assert torch.equal(before[0],after[0]);assert torch.equal(before[1],after[1])


def test_oracle_repeat_and_resume_preserve_function_and_noise():
    base,rep=ToyPosterior(),ToyRep();oracle=SampledOracle(base,rep,42)
    first=oracle.report('0',0,1);second=oracle.report('1',1,2)
    assert oracle.report('0',0,1)==first
    restored=restore_oracle(save_oracle(oracle),base,rep)
    assert restored.report('1',1,2)==second
    assert restored.report('2',2,4)==oracle.report('2',2,4)


def test_batch_decision_cost_and_uncertainty():
    a=summarize([{'gain_hits':10},{'gain_hits':-9}],0,compute_cost=2)
    assert a['execute'] and a['uncertain'] and a['batch_cost']==64
    assert a['gain_fraction']==pytest.approx(.5/96)
    assert not summarize([{'gain_hits':1},{'gain_hits':-1}],0)['execute']
    assert not summarize([{'gain_hits':-1},{'gain_hits':-1}],0)['execute']


def test_exhausted_seeds_are_replenished_reproducibly():
    from tasks.minibinder.repro.legacy.policy_simulation import ensure_eligible
    seeds=['A'*40,'C'*40]
    a=ensure_eligible(seeds,set(seeds),4,42,[40,60])
    assert a==ensure_eligible(seeds,set(seeds),4,42,[40,60])
    assert len(set(a)-set(seeds))==4
    assert set(map(len,a))<={40,60}


def test_freeze_manifest_integrity_and_cross_policy_overlap_allowed():
    seqs=[str(i) for i in range(32)]
    record=dict(methods=[dict(policy=p,selections=[{'sequence':s} for s in seqs])
                        for p in ('mean','hit_probability','pessimistic_hit')],excluded_purified=[])
    envelope=dict(payload=record,sha256=manifest_hash(record));validate_manifest(envelope)
    record['methods'][0]['selections'][0]['sequence']='changed'
    with pytest.raises(ValueError,match='hash'):validate_manifest(envelope)


def test_entrypoints_enforce_separation():
    from tasks.minibinder.ldm_task.procedure import parse_args
    plain=parse_args(['--backend','mock'])
    assert plain.bo_diagnostic is None
    args=parse_args(['--method','sequence_bo','--backend','mock','--bo-diagnostic','batch_compute',
                     '--compute-acquisition','mfkg','--rollout-utility','purified_hit_fraction'])
    assert args.batch_oracle_count==100 and args.batch_gain_threshold_hits==0
    with pytest.raises(SystemExit):
        parse_args(['--method','sequence_bo','--backend','mock','--bo-diagnostic','batch_compute',
                    '--hub-url','http://localhost:1234'])
    with pytest.raises(SystemExit):
        parse_args(['--method','sequence_bo','--backend','prodigy','--bo-diagnostic','final_policy_score'])


def test_frozen_moments_equal_gpytorch_and_have_search_gradients():
    from tasks.minibinder.bo.modeling.gp import fit, inputs
    from tasks.minibinder.bo.modeling.posterior import FrozenPosterior
    rows=[[0,0,.2,-math.inf,math.inf],[1,1,1,-math.inf,math.inf],[2,2,6.5,-math.inf,math.inf]]
    gp=fit(rows,1,4,input_values=torch.tensor([[.1],[.5],[.8]],dtype=torch.float64),channel_means=[.5,-1.8,6.])
    x=torch.tensor([[.3,0.],[.7,1.],[.8,2.]],dtype=torch.float64,requires_grad=True)
    expected=gp(x);frozen=FrozenPosterior(gp);mu,cov=frozen.joint(x)
    assert torch.allclose(mu,expected.mean,atol=1e-7)
    assert torch.allclose(cov,expected.covariance_matrix,atol=1e-7)
    (mu.sum()+cov.sum()).backward();assert torch.isfinite(x.grad).all()


def test_paired_world_same_lists_zero_and_counts_all_three_purified_rounds(monkeypatch):
    from tasks.minibinder.repro.legacy import policy_simulation as policy
    from tasks.minibinder.repro.diagnostics.batch_compute_diagnostic import paired_world
    def fixed(posterior,rep,starts,blocked,number,args,**kwargs):
        seqs=[str(i) for i in range(96) if str(i) not in blocked][:32]
        return seqs,[]
    monkeypatch.setattr(policy,'wet_batch',fixed)
    args=SimpleNamespace(seed=42)
    row=paired_world((ToyPosterior(),ToyRep(),[str(i) for i in range(96)],{},1,
                      [str(i/100) for i in range(32)],args),0)
    assert row['gain_hits']==row['gain_fraction']==0
    assert set(row['direct']['hits_by_round'])=={'4','5','6'}
    assert len(set(sum([row['direct']['lists'][str(i)] for i in (4,5,6)],[])))==96
    assert row['direct']['fraction']==row['direct']['hits']/96


def test_outer_runner_executes_full_batches_and_books_only_observed_rows(monkeypatch,tmp_path):
    from tasks.minibinder.repro.diagnostics import batch_compute_diagnostic as runner
    from tasks.minibinder.ldm_task.procedure import parse_args
    args=parse_args(['--method','sequence_bo','--backend','mock','--bo-diagnostic','batch_compute',
                     '--compute-acquisition','mfkg','--batch-oracle-count','2','--out-dir',str(tmp_path)])
    post=ToyPosterior();post.model.covariance_diagnostics=lambda: {}
    monkeypatch.setattr(runner,'fit_model',lambda *a:post)
    class Oracle:
        def __init__(self,*a):self.reads=[]
        def report(self,s,c,r):
            self.reads.append((s,c,r))
            return ('binary' if c==1 else 'exact',1. if c==1 else 7.5,-math.inf,math.inf)
        def latent(self,*a):return 7.5
    monkeypatch.setattr(runner,'SampledOracle',Oracle)
    monkeypatch.setattr(runner,'save_oracle',lambda oracle:dict(reads=oracle.reads))
    monkeypatch.setattr(runner,'apply_report',lambda *a:None)
    monkeypatch.setattr(runner,'compute_batch',lambda *a,seed,**k:([f'C{seed}-{j}' for j in range(32)],[]))
    monkeypatch.setattr(runner,'wet_batch',lambda *a,seed,**k:([f'W{seed}-{j}' for j in range(32)],[]))
    monkeypatch.setattr(runner,'paired_world',lambda payload,j:dict(index=j,gain_hits=1))
    monkeypatch.setattr(runner,'render',lambda *a:None)
    assert runner.legacy_run(args)==0
    import json
    result=json.loads((tmp_path/'batch-diagnostic.json').read_text())
    assert len(result['rounds'])==6 and all(r['executed_compute_count']==32 for r in result['rounds'])
    assert len(result['history'])==384
    assert sum(r[1]==0 for r in result['history'])==192
    assert sum(r[1]==1 for r in result['history'])==96
    assert sum(r[1]==2 for r in result['history'])==96
    assert len(result['outer_oracle']['reads'])==384
    assert result['new_evaluation_requests']==0
