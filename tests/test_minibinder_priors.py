import math
from pathlib import Path
from statistics import NormalDist
from types import SimpleNamespace

import pytest
import torch

from tasks.minibinder.bo.modeling.priors import (
    DEFAULT_PRIOR_BINDING_PROBABILITY, DEFAULT_PRIOR_PKD,
    probit_prior_mean, sequence_prior_means, sequence_prior_metadata,
)
from tasks.minibinder.ldm_task.procedure import parse_args
from tasks.minibinder.bo.modeling.gp import NumericGP


@pytest.mark.parametrize('components',[1,2,3])
@pytest.mark.parametrize('probability,pkd',[(.05,5.5),(.1,6.),(.2,5.75)])
def test_marginal_prior_with_icm_or_lmc(components,probability,pkd):
    args=SimpleNamespace(bo_prior_binding_probability=probability,bo_prior_pkd=pkd)
    means=sequence_prior_means(args)
    gp=NumericGP(components,channel_means=means,active_channels=[])
    prior=gp(torch.tensor([[.5,1.]],dtype=torch.float64))
    mean,var=prior.mean.item(),prior.variance.item()
    assert means[0]==.5 and means[2]==pkd
    assert mean==pytest.approx(math.sqrt(2)*NormalDist().inv_cdf(probability))
    assert var==pytest.approx(1.)
    assert NormalDist().cdf(mean/math.sqrt(1+var))==pytest.approx(probability,abs=1e-8)
    quantitative=gp(torch.tensor([[.5,2.]],dtype=torch.float64))
    assert quantitative.mean.item()==pytest.approx(pkd)
    assert quantitative.variance.item()==pytest.approx(1.)
    if pkd==5.5:
        assert 1-NormalDist(pkd,1).cdf(8)==pytest.approx(.006209665325776,abs=1e-12)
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
    assert online.bo_prior_binding_probability==offline.bo_prior_binding_probability==.05
    assert online.bo_prior_pkd==offline.bo_prior_pkd==5.5
    assert sequence_prior_means(online)==sequence_prior_means(offline)


def test_defaults_and_explicit_values_recorded_without_duplicate_fallbacks():
    means=sequence_prior_means(SimpleNamespace())
    assert means==sequence_prior_means(SimpleNamespace(bo_prior_pkd=None,bo_prior_binding_probability=None))
    assert means==[.5,probit_prior_mean(DEFAULT_PRIOR_BINDING_PROBABILITY),DEFAULT_PRIOR_PKD]
    args=parse_args(['--method','sequence_bo','--backend','mock','--compute-acquisition','mfkg',
                     '--bo-prior-binding-probability','.13','--bo-prior-pkd','5.8','--bo-hit-kd-nm','10'])
    metadata=sequence_prior_metadata(args)
    assert metadata['prior_binding_probability']==.13
    assert metadata['prior_channel_means']==sequence_prior_means(args)
    assert metadata['prior_channel_means'][2]==5.8
    assert args.bo_hit_kd_nm==10


@pytest.mark.parametrize('name',['research','research_one_step','research_protein_tools','rollout_batch','rollout_portfolio'])
def test_current_templates_inherit_defaults_and_allow_standard_overrides(name):
    from ldm_tts.cli.runner import load_config, apply_override, build_plan
    path=Path(__file__).parents[1]/f'config/minibinder/{name}.yaml'
    config=load_config(path)
    assert 'bo-prior-binding-probability' not in config['args']
    assert 'bo-prior-pkd' not in config['args']
    apply_override(config,'args.bo-prior-binding-probability=0.07')
    apply_override(config,'args.bo-prior-pkd=5.7')
    argv=build_plan(config,path)['argv']
    assert argv[argv.index('--bo-prior-binding-probability')+1]=='0.07'
    assert argv[argv.index('--bo-prior-pkd')+1]=='5.7'


@pytest.mark.parametrize('name',['batch_compute_diagnostic','compute_history_replay','final_policy_compare','rollout_hits_diagnostic'])
def test_historical_templates_pin_both_old_priors(name):
    from ldm_tts.cli.runner import load_config
    config=load_config(Path(__file__).parents[1]/f'config/minibinder/{name}.yaml')
    assert config['args']['bo-prior-binding-probability']==.1
    assert config['args']['bo-prior-pkd']==6


@pytest.mark.parametrize('probability,pkd',[(.05,5.5),(.1,6.)])
def test_checkpoint_retains_resolved_prior_values(tmp_path,probability,pkd):
    from ldm_tts.session import Checkpoints, decode
    args=SimpleNamespace(campaign_id='prior-test',out_dir=tmp_path,
                         bo_prior_binding_probability=probability,bo_prior_pkd=pkd)
    manager=Checkpoints(tmp_path).initialize(args,'minibinder_research')
    manager.save('round-01-design_start',phase='design_start',round_number=1,files=[],state={})
    saved=manager.get('round-01-design_start')
    restored=SimpleNamespace(**decode(saved['runtime']['args']))
    assert sequence_prior_metadata(restored)==sequence_prior_metadata(args)
    gp=NumericGP(channel_means=sequence_prior_means(args),active_channels=[])
    restored_gp=NumericGP(channel_means=sequence_prior_means(SimpleNamespace()),active_channels=[])
    restored_gp.load_state_dict(gp.state_dict())
    torch.testing.assert_close(restored_gp.channel_means,gp.channel_means)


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
