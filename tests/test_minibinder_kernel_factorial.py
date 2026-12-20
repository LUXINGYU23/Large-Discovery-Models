import copy
import numpy as np
import pytest
import torch

from tasks.minibinder.bo.modeling.composite import IntegerPower, PanelSimilarity
from tasks.minibinder.bo.modeling.gp import NumericGP
from tasks.minibinder.repro.diagnostics.kernel_factorial import (
    CHANNEL_MODELS, MEANS, PRIOR, SEQUENCE_KERNELS, component_kernels,
    fit_models, predict_models,
)


def base_factory():
    features=np.array([[1.,0.],[.8,.2],[0.,1.],[.2,.8]])
    features/=np.linalg.norm(features,axis=1)[:,None]
    return PanelSimilarity(2*(1-features@features.T),radial=True)


@pytest.mark.parametrize('components',[2,3])
def test_matched_icm_and_lmc_have_same_initial_covariance(components):
    x=torch.tensor([[i,c] for i in range(4) for c in range(3)],dtype=torch.float64)
    priors=[]
    for name in [f'icm_ms{components}',f'lmc{components}']:
        base=base_factory();ks,powers=component_kernels(base,name)
        gp=NumericGP(len(ks),base_kernels=ks,inducing_sites=torch.arange(4).double(),
                     channel_means=MEANS,prior_matrix=PRIOR)
        matrix=gp.forward(x).covariance_matrix
        assert torch.linalg.eigvalsh(matrix).min()>-1e-10
        torch.testing.assert_close(matrix.diag(),torch.ones(12,dtype=torch.float64))
        matrix.sum().backward()
        assert torch.isfinite(base.raw_bandwidth.grad)
        priors.append(matrix.detach())
        assert powers==[1,2,4][:components]
        if name.startswith('lmc'):
            assert all(k.base is base for k in ks)
    torch.testing.assert_close(*priors)


def test_integer_powers_reject_fractional_and_nonpositive():
    for power in [.5,0,-1]:
        with pytest.raises(ValueError):IntegerPower(base_factory(),power)


def example_rows():
    return [[i,c,([.1,.4,.7,.8] if c==0 else [0.,0.,1.,1.] if c==1 else [6.,7.,8.,8.5])[i],
             -float('inf'),float('inf')] for c in range(3) for i in range(4)]


def test_independent_models_do_not_share_training_or_parameters():
    torch.set_num_threads(1)
    rows=example_rows()
    test=[dict(index=i,channel=c) for c in range(3) for i in range(4)]
    first=fit_models(rows,base_factory,'independent',np.arange(4),5)
    changed=copy.deepcopy(rows)
    for r in changed:
        if r[1]==0:r[2]+=10
    second=fit_models(changed,base_factory,'independent',np.arange(4),5)
    a,av=predict_models(first,test);b,bv=predict_models(second,test)
    np.testing.assert_array_equal(a[4:],b[4:]);np.testing.assert_array_equal(av[4:],bv[4:])
    assert not np.allclose(a[:4],b[:4])
    parameter_sets=[{id(p) for p in f['gp'].parameters()} for f in first]
    assert all(parameter_sets[i].isdisjoint(parameter_sets[j]) for i in range(3) for j in range(i))


@pytest.mark.parametrize('model',CHANNEL_MODELS)
def test_every_channel_model_fits_mixed_and_censored_observations(model):
    torch.set_num_threads(1)
    rows=example_rows()
    rows[-1][2:]=[float('nan'),8.5,float('inf')]
    fitted=fit_models(rows,base_factory,model,np.arange(4),2)
    mu,var=predict_models(fitted,[dict(index=i,channel=c) for c in range(3) for i in range(4)])
    assert np.isfinite(mu).all() and np.isfinite(var).all() and (var>0).all()
    assert all(np.isfinite(f['loss']).all() for f in fitted)


def test_factorial_has_orthogonal_identifiers():
    assert len(SEQUENCE_KERNELS)==12 and len(CHANNEL_MODELS)==6
    assert 'mixture_lmc' not in SEQUENCE_KERNELS
    assert 'mixture' in SEQUENCE_KERNELS and 'product' in SEQUENCE_KERNELS
