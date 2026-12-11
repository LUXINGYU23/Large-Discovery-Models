import math

import gpytorch
import pytest
import torch

from tasks.minibinder.core.channel_covariance import ChannelCovariance, UnitDiagonalKernel
from tasks.minibinder.repro.synthetic_mf.numeric_information_gp import fit, inputs, DTYPE

torch.set_num_threads(1)


def prior(n, rho=.1):
    r = torch.full((n, n), rho, dtype=DTYPE)
    r.fill_diagonal_(1)
    return r


@pytest.mark.parametrize("n", [3, 4, 5])
@pytest.mark.parametrize("active", [[], [0], [0, 1]])
def test_schur_constraints_survive_learning(n, active):
    p = prior(n)
    c = ChannelCovariance(p, active)
    inactive = [i for i in range(n) if i not in active]
    if active:
        opt = torch.optim.Adam(c.parameters(), lr=.05)
        for _ in range(30):
            opt.zero_grad()
            loss = (c.correlation()[0, 1] + .6).square() + (c.scales()[0] - 2).square()
            loss.backward()
            assert all(t.grad is None or t.grad.isfinite().all() for t in c.parameters())
            opt.step()
    r = c.correlation()
    torch.testing.assert_close(r.diag(), torch.ones(n, dtype=DTYPE), atol=1e-12, rtol=0)
    torch.testing.assert_close(r[inactive], p[inactive], atol=1e-12, rtol=0)
    torch.testing.assert_close(c.scales()[inactive], torch.ones(len(inactive), dtype=DTYPE))
    assert torch.linalg.eigvalsh(r).min() > c.epsilon
    assert torch.linalg.eigvalsh(c.covar_matrix).min() > 0
    if len(active) > 1:
        assert r[0, 1] < -.1


@pytest.mark.parametrize("n", [3, 4, 5])
def test_minimal_parameter_count_and_new_channel(n):
    c = ChannelCovariance(prior(n), range(n))
    assert sum(p.numel() for p in c.parameters()) == n*(n+1)//2
    old = c.correlation().detach()
    bigger = prior(n+1)
    bigger[:n, :n] = old
    new = ChannelCovariance(bigger, range(n))
    torch.testing.assert_close(new.correlation()[:n, :n], old)
    assert new.active.tolist() == list(range(n))


def test_invalid_prior_and_near_boundary():
    for r in (prior(3, -.6), prior(3, 1), torch.zeros((3, 3)), prior(3).fill_(float("nan"))):
        with pytest.raises(ValueError):
            ChannelCovariance(r, [0])
    c = ChannelCovariance(prior(3, .999), [0, 1])
    c.raw_correlation.data.fill_(4)
    assert torch.linalg.eigvalsh(c.correlation()).min() > 1e-6


def test_normalized_kernel_has_unit_diagonal_and_finite_gradient():
    base = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel()).double()
    base.outputscale = 5
    k = UnitDiagonalKernel(base)
    x = torch.tensor([[0.], [.5], [.5]], dtype=DTYPE, requires_grad=True)
    cov = k(x).to_dense()
    torch.testing.assert_close(cov.diag(), torch.ones(3, dtype=DTYPE))
    cov.sum().backward()
    assert x.grad.isfinite().all()
    assert torch.linalg.eigvalsh(cov).min() > -1e-10


@pytest.mark.parametrize("components", [1, 2, 3])
def test_observed_inducing_channels_and_censored_unlock(components):
    rows = [[x, 0, math.sin(x*6), -math.inf, math.inf] for x in (.1, .3, .6, .9)]
    gp = fit(rows, components, 8)
    assert gp.active_channels == [0]
    for c in gp.channels:
        torch.testing.assert_close(c.correlation(), prior(3))
        assert c.scales()[2] == pytest.approx(1/math.sqrt(components))
    rows += [[.2, 1, 0, -math.inf, math.inf], [.7, 1, 1, -math.inf, math.inf]]
    gp2 = fit(rows, components, 8, development_gp=gp)
    assert gp2.active_channels == [0, 1]
    for c in gp2.channels:
        torch.testing.assert_close(c.correlation()[2], prior(3)[2])
    rows += [[.4, 2, math.nan, 6., math.inf]]
    gp3 = fit(rows, components, 4, development_gp=gp2)
    assert gp3.active_channels == [0, 1, 2]
    prediction = gp3(inputs(torch.tensor([.2, .2], dtype=DTYPE), 2))
    assert prediction.mean.isfinite().all() and prediction.variance.isfinite().all()
    with pytest.raises(ValueError):
        fit([[.4, 2, math.nan, -math.inf, math.inf]], components, 1)


def test_general_likelihood_registration_and_prior_only():
    gp = fit([], 1, 4, channel_kinds=("gaussian", "binary", "quantitative", "gaussian"))
    assert gp.active_channels == []
    p = gp(inputs(torch.tensor([.2], dtype=DTYPE), 3))
    torch.testing.assert_close(p.variance, torch.ones(1, dtype=DTYPE))
    g = fit([[.2, 3, .8, -math.inf, math.inf]], 1, 2,
            channel_kinds=("gaussian", "binary", "quantitative", "gaussian"))
    assert g.active_channels == [3]


@pytest.mark.parametrize("rho", [-.7, .7])
def test_marginal_likelihood_learns_correlation_direction(rho):
    # Fit exact empirical covariance from balanced synthetic observations;
    # tests the parameterization and likelihood gradients, not an assignment.
    c = ChannelCovariance(torch.eye(2, dtype=DTYPE), [0, 1])
    target = torch.tensor([[1., rho], [rho, 1.]], dtype=DTYPE)
    opt = torch.optim.Adam(c.parameters(), lr=.06)
    for _ in range(100):
        opt.zero_grad()
        cov = c.covar_matrix + .01*torch.eye(2, dtype=DTYPE)
        loss = torch.logdet(cov) + torch.trace(torch.linalg.solve(cov, target))
        loss.backward()
        opt.step()
    assert c.correlation()[0, 1].item() == pytest.approx(rho, abs=.05)
