import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tasks.minibinder.repro.diagnostics import lightweight_batch_diagnostic as light
from tasks.minibinder.bo.modeling.conditioning import GaussianState


def problem(size=8, independent=False, round_number=6):
    corr=np.array([[1.,.25,.15],[.25,1.,.7],[.15,.7,1.]])
    # Order here B,Q,C; zeroing C coupling must leave B/Q decisions unchanged.
    base=np.eye(2*size+2)*.6+np.ones((2*size+2,2*size+2))*.1
    if independent:base[:2*size,2*size:]=0; base[2*size:,:2*size]=0
    mu=np.r_[np.full(size,-1.8),np.linspace(6,8,size),[.5,.5]]
    return dict(mean=mu,covariance=base,factor=np.linalg.cholesky(base),size=size,batch_size=2,
                seen={1:set(),2:set()},number=round_number,group=4,final_policy='pessimistic_hit',quantile=.1)


def test_finite_rollout_cannot_optimize_fit_encode_or_evaluate(monkeypatch):
    from tasks.minibinder.bo.search import sequences as sequence_search
    from tasks.minibinder.repro.diagnostics import batch_compute_diagnostic
    import socket
    def forbidden(*a,**k):raise AssertionError('forbidden work inside finite rollout')
    monkeypatch.setattr('botorch.optim.optimize_acqf',forbidden)
    monkeypatch.setattr('tasks.minibinder.bo.modeling.representations.SequenceRepresentation.hard',forbidden)
    monkeypatch.setattr(batch_compute_diagnostic,'fit_model',forbidden)
    monkeypatch.setattr(socket.socket,'connect',forbidden)
    rows,_=light.evaluate(problem(100,True,1),100,42)
    assert len(rows)==100
    assert all(r['gain_hits']==0 and r['direct']['lists']==r['computed']['lists'] for r in rows)
    for row in rows:
        q=row['direct']['purified_lists']
        assert set(q)=={'4','5','6'}
        assert len(set(sum(q.values(),[])))==96
        assert row['direct']['purified_hit_fraction']==sum(row['direct']['purified_hits_by_round'].values())/96


def test_nested_support_reuses_latents_and_noise():
    p=problem(100);rng=np.random.default_rng(42)
    draws=(rng.normal(size=(5,202)),rng.normal(size=(5,6,100)),rng.normal(size=(5,2)))
    sub,d=light.nested_problem(p,64,draws)
    assert np.array_equal(d[0][:,64:128],draws[0][:,100:164])
    assert np.array_equal(d[0][:,-2:],draws[0][:,-2:])
    assert np.array_equal(d[1],draws[1][:,:,:64])
    assert np.array_equal(sub['covariance'][:64,:64],p['covariance'][:64,:64])


def test_whole_c_batch_condition_matches_dense_solve():
    p=problem(40);n=80;state=GaussianState(p['mean'],p['covariance'])
    values=np.array([1.5,-2.])
    for j in range(2):state.condition(n+j,value=values[j])
    cross=p['covariance'][:,:][:,n:];measured=p['covariance'][n:,n:]+np.eye(2)*.04
    expected=p['mean']+cross@np.linalg.solve(measured,values-p['mean'][n:])
    cov=p['covariance']-cross@np.linalg.solve(measured,cross.T)
    assert np.allclose(state.mean,expected)
    assert np.allclose(np.column_stack([state.column(i) for i in range(82)]),cov)


def test_last_round_same_list_exact_enumeration():
    # Quota exhausts all 32 candidates, so changing their ranking cannot change hits.
    p=problem(32);rows,_=light.evaluate(p,12,42)
    for r in rows:
        assert r['gain_hits']==0
        assert set(r['direct']['lists'][0])==set(range(32))
        assert r['direct']['purified_hit_fraction']==r['computed']['purified_hit_fraction']
        assert r['direct']['purified_hit_fraction']<=32/96


def test_hard_timeout_does_not_return_a_zero_gain():
    with pytest.raises(TimeoutError):light.bounded_evaluate(problem(100),100,42,deadline_seconds=.001)


def test_discrete_search_limits_and_no_lbfgs(monkeypatch):
    from tasks.minibinder.bo.search import sequences as ss
    from botorch.acquisition import AcquisitionFunction
    class Value(AcquisitionFunction):
        def __init__(self):super().__init__(None)
        def forward(self,x):return x[...,0,0]
    def forbidden(*a,**k):raise AssertionError('L-BFGS forbidden')
    monkeypatch.setattr('botorch.optim.optimize_acqf',forbidden)
    from tasks.minibinder.bo.modeling.representations import SequenceRepresentation
    rep=SequenceRepresentation('kmer_tk')
    ranking,diag=ss.search(Value(),rep,['A'*40],seed=42)
    assert len(ranking)>32 and diag[0]['local_proposals']<=192 and diag[0]['global_proposals']==64
    assert all(40<=len(s)<=100 for s,v in ranking)
    assert not rep.features # No invented backbone/alignment metadata.


def test_fast_kg_uses_same_formula_as_botorch_acquisition():
    from tasks.minibinder.bo.policies.multi_fidelity import MultiFidelityValue
    from test_minibinder_batch_policy import ToyPosterior
    from tasks.minibinder.bo.modeling.gp import inputs
    from scipy.special import ndtri
    post=ToyPosterior();refs=torch.tensor([[.3],[.8]],dtype=torch.float64)
    x=torch.tensor([[[.5]]],dtype=torch.float64)
    acq=MultiFidelityValue(post,'mfkg',0,refs,integration=32)
    query=torch.cat((inputs(x[0],0,vector=True),inputs(x[0],2,vector=True),inputs(refs,2,vector=True)))
    mu,cov=post.joint(query);mu=mu.numpy();cov=cov.numpy()
    a,w=np.polynomial.legendre.leggauss(32);z=ndtri((a+1)/2)
    pred=mu[1:,None]+cov[1:,0,None]/np.sqrt(cov[0,0]+.04)*z
    expected=max(0.,np.dot(pred.max(0),w/2)-mu[1:].max())
    assert float(acq(x))==pytest.approx(expected,abs=1e-12)
