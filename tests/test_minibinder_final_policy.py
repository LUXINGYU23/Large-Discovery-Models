from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tasks.minibinder.bo.search.acquisition import WetAcquisition
from tasks.minibinder.bo.modeling.conditioning import GaussianState
from tasks.minibinder.bo.policies.rollout import select_batch
from tasks.minibinder.ldm_task.procedure import parse_args


class Posterior:
    model = SimpleNamespace(target_sd=.2)
    def __init__(self):
        self.mean=torch.tensor([7.6,7.5,7.2,7.1],dtype=torch.float64)
        self.cov=torch.tensor([[1.,.8,0,0],[.8,1.,0,0],[0,0,.02,0],[0,0,0,.1]],dtype=torch.float64)
    def joint(self,x):
        # Smooth interpolation permits real acquisition-gradient checks.
        s=x[...,0]; locations=torch.arange(4,dtype=s.dtype)
        w=(1-(s.unsqueeze(-1)-locations).abs()).clamp_min(0)
        return w@self.mean,w@self.cov@w.transpose(-1,-2)


def test_hit_probability_is_not_mean_order():
    p=Posterior();x=torch.arange(4,dtype=torch.float64)[:,None,None]
    mean=WetAcquisition(p,2,final=True)
    hit=WetAcquisition(p,2,final=True,final_policy='hit_probability')
    assert int(mean(x).argmax())==0 and int(hit(x).argmax())==2


def test_pessimistic_conditioning_matches_gaussian_and_gradients():
    p=Posterior();first=WetAcquisition(p,2,final=True,final_policy='pessimistic_hit')
    fantasy=first.fantasy(torch.tensor([0.],dtype=torch.float64))
    a=WetAcquisition(p,2,final=True,final_policy='pessimistic_hit',pending=[fantasy])
    x=torch.arange(4,dtype=torch.float64)[:,None,None]
    mu,var=a.moments(x)
    expected=p.mean+p.cov[:,0]*(fantasy[2]-p.mean[0])/1.04
    assert torch.allclose(mu,expected)
    assert torch.allclose(var,p.cov.diag()-p.cov[:,0]**2/1.04)
    assert mu[1]<p.mean[1] and mu[2]==p.mean[2]
    v=torch.tensor([[[.3]]],dtype=torch.float64,requires_grad=True)
    a(v).sum().backward()
    assert torch.isfinite(v.grad).all()
    assert torch.equal(p.mean,Posterior().mean)
    row=a.selection_record(torch.tensor([1.],dtype=torch.float64))
    assert row['original_mean']==7.5 and row['mean']<7.5


@pytest.mark.parametrize('policy',['mean','hit_probability','pessimistic_hit'])
def test_rollout_and_online_select_identically(policy):
    p=Posterior();pending=[];chosen=[]
    x=torch.arange(4,dtype=torch.float64)[:,None,None]
    for _ in range(3):
        a=WetAcquisition(p,2,final=True,final_policy=policy,pending=pending)
        values=a(x);values[chosen]=-torch.inf
        i=int(values.argmax());chosen.append(i)
        if policy!='hit_probability':pending.append(a.fantasy(x[i,0]))
    mean=np.r_[np.zeros(4),p.mean.numpy()]
    cov=np.zeros((8,8));cov[:4,:4]=np.eye(4);cov[4:,4:]=p.cov.numpy()
    state=GaussianState(mean,cov)
    other=select_batch(state,4,2,3,final=True,final_policy=policy,group=4)
    assert chosen==other
    assert np.array_equal(state.mean,mean) and state.used==0


def test_parameters_and_default_compatibility():
    base=['--method','sequence_bo','--backend','mock','--compute-acquisition','mfkg']
    a=parse_args(base);assert a.bo_final_policy=='mean'
    a=parse_args(base+['--bo-final-policy','pessimistic_hit'])
    assert a.bo_hit_kd_nm==100 and a.bo_pessimistic_quantile==.1
    for tail in [['--bo-hit-kd-nm','0'],['--bo-pessimistic-quantile','.5']]:
        with pytest.raises(SystemExit):parse_args(base+tail)
