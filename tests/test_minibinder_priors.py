import math
from statistics import NormalDist
from types import SimpleNamespace

import pytest
import torch

from tasks.minibinder.bo.modeling.priors import probit_prior_mean, sequence_prior_means
from tasks.minibinder.ldm_task.procedure import parse_args
from tasks.minibinder.bo.modeling.gp import NumericGP


@pytest.mark.parametrize('components',[1,2,3])
def test_marginal_binary_prior_is_ten_percent_with_icm_or_lmc(components):
    args=SimpleNamespace(bo_prior_binding_probability=.1,bo_prior_pkd=6.)
    means=sequence_prior_means(args)
    gp=NumericGP(components,channel_means=means,active_channels=[])
    prior=gp(torch.tensor([[.5,1.]],dtype=torch.float64))
    mean,var=prior.mean.item(),prior.variance.item()
    assert means[0]==.5 and means[2]==6.
    assert mean==pytest.approx(-1.8123876048736465)
    assert var==pytest.approx(1.)
    assert NormalDist().cdf(mean/math.sqrt(1+var))==pytest.approx(.1,abs=1e-8)
    assert 'channel_means' not in dict(gp.named_parameters())


def test_legacy_fifty_percent_prior_is_exactly_zero():
    assert probit_prior_mean(.5)==0.
    assert sequence_prior_means(SimpleNamespace(bo_prior_binding_probability=.5,bo_prior_pkd=6.))==[.5,0.,6.]


@pytest.mark.parametrize('probability',[0,1,-.1,1.1,float('nan'),float('inf')])
def test_invalid_prior_probability_rejected_before_running(probability):
    with pytest.raises(ValueError):probit_prior_mean(probability)
    with pytest.raises(SystemExit):
        parse_args(['--method','sequence_bo','--backend','mock','--compute-acquisition','mfkg','--bo-prior-binding-probability',str(probability)])


def test_same_prior_for_online_and_offline_defaults():
    online=parse_args(['--method','sequence_bo','--backend','mock','--compute-acquisition','mfkg'])
    offline=parse_args(['--method','sequence_bo','--backend','prodigy','--bo-diagnostic','rollout','--rollout-snapshot','s.json'])
    assert online.bo_prior_binding_probability==offline.bo_prior_binding_probability==.1
    assert sequence_prior_means(online)==sequence_prior_means(offline)


@pytest.mark.parametrize('active',[[],[0],[0,1]])
def test_requested_correlation_prior_preserves_unobserved_channels(active):
    from pathlib import Path
    from tasks.minibinder.bo.modeling.covariance import ChannelCovariance
    path=Path(__file__).parents[1]/'config/minibinder/prior_cq025_cb015_bq070.json'
    args=parse_args(['--method','sequence_bo','--backend','mock','--compute-acquisition','mfkg','--bo-prior-matrix',str(path)])
    p=torch.tensor(args.bo_prior_matrix,dtype=torch.float64)
    assert p[0,2]==.25 and p[0,1]==.15 and p[1,2]==.7
    assert torch.linalg.eigvalsh(p).min().item()==pytest.approx(.29231775297561424)
    cov=ChannelCovariance(p,active)
    if active:
        optimizer=torch.optim.Adam(cov.parameters(),lr=.05)
        for _ in range(10):
            optimizer.zero_grad()
            loss=(cov.correlation()[0,1]+.2).square()+(cov.scales()[0]-.5).square()
            loss.backward();optimizer.step()
    inactive=[i for i in range(3) if i not in active]
    torch.testing.assert_close(cov.correlation()[inactive],p[inactive],rtol=0,atol=1e-12)
    torch.testing.assert_close(cov.scales()[inactive],torch.ones(len(inactive),dtype=torch.float64))
    assert torch.linalg.eigvalsh(cov.correlation()).min()>cov.epsilon
    if len(active)==2:assert not torch.allclose(cov.correlation()[0,1],p[0,1])
