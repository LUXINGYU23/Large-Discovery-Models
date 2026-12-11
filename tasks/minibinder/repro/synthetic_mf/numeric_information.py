"""Information per single proxy measurement on a non-biological 1D test problem."""

import math

import numpy as np
import torch
from botorch.acquisition import AcquisitionFunction
from botorch.optim import optimize_acqf

from .numeric_information_gp import COMPUTE, DTYPE, TARGET, inputs


def local_information(covariance, proxy_noise):
    cross = covariance[..., 0, 1]
    rho2 = cross.square() / ((covariance[..., 0, 0] + proxy_noise) * covariance[..., 1, 1])
    return -0.5 * torch.log1p(-rho2.clamp(0, 1 - 1e-12))


class Information(AcquisitionFunction):
    def __init__(self, gp, strategy, seed, observations=(), *, samples=256, proxy_sd=0.2, draw_seed=None,
                 target_sites=None, vector_inputs=False):
        super().__init__(gp)
        self.strategy = strategy
        self.vector_inputs = vector_inputs
        self.noise = proxy_sd ** 2
        # A missing proxy result means pending. Mean fantasy changes covariance only.
        self.extra = (torch.stack([torch.as_tensor(p[0], dtype=DTYPE) for p in observations])
                      if observations else torch.empty(0, dtype=DTYPE))
        self.values = torch.tensor([math.nan if p[1] is None else p[1] for p in observations], dtype=DTYPE)
        if strategy not in {"local", "mes", "pes"}:
            raise ValueError(strategy)
        if strategy == "local":
            return
        rng = torch.Generator().manual_seed(seed)
        # Numerical integration mesh for the optimum on [0,1]. Queries can be anywhere.
        if target_sites is None:
            mesh = (torch.arange(24, dtype=DTYPE) + torch.rand(24, generator=rng, dtype=DTYPE)) / 24
            target_sites = torch.cat((mesh.new_tensor([0, 1]), mesh))
        self.grid = inputs(target_sites, TARGET, vector=self.vector_inputs)
        mean, cov = self.joint(self.grid)
        self.factor = torch.linalg.cholesky(cov + 1e-8 * torch.eye(len(mean), dtype=DTYPE))
        if draw_seed is not None:
            rng.manual_seed(draw_seed)
        self.normal = torch.randn(samples, len(mean), generator=rng, dtype=DTYPE)
        draws = mean + self.normal @ self.factor.T
        maxima, locations = draws.max(-1)
        if strategy == "mes":
            # A quantized maximum gives a lower-information target than the continuous maximum.
            cuts = torch.quantile(maxima, torch.arange(1, 8, dtype=DTYPE) / 8)
            labels = torch.bucketize(maxima, cuts)
        else:
            labels = locations
        _, labels = torch.unique(labels, return_inverse=True)
        self.members = torch.nn.functional.one_hot(labels).to(DTYPE)
        self.prior = self.members.mean(0)
        nodes, weights = np.polynomial.hermite.hermgauss(16)
        self.nodes = torch.tensor(nodes * math.sqrt(2), dtype=DTYPE)
        self.weights = torch.tensor(weights / math.sqrt(math.pi), dtype=DTYPE)

    def joint(self, query):
        n = query.shape[-2]
        if not len(self.extra):
            pred = self.model(query)
            return pred.mean, pred.covariance_matrix
        extra = inputs(self.extra, COMPUTE, vector=self.vector_inputs).expand(*query.shape[:-2], -1, -1)
        pred = self.model(torch.cat((query, extra), dim=-2))
        mean, cov = pred.mean, pred.covariance_matrix
        if not len(self.extra):
            return mean, cov
        cross = cov[..., :n, n:]
        observed = cov[..., n:, n:] + self.noise * torch.eye(len(self.extra), dtype=DTYPE)
        # Conditioning on pending and completed values together: use the conditional
        # mean for pending after incorporating actual observations.
        residual = self.values - mean[..., n:]
        known = self.values.isfinite()
        shift = 0
        if known.any():
            alpha = torch.linalg.solve(observed[..., known, :][..., known], residual[..., known, None])
            shift = (cross[..., known] @ alpha).squeeze(-1)
        solved = torch.linalg.solve(observed, cross.transpose(-1, -2))
        return mean[..., :n] + shift, cov[..., :n, :n] - cross @ solved

    def forward(self, X):
        x = X if self.vector_inputs else X[..., 0, 0].unsqueeze(-1)
        query = inputs(x, COMPUTE, vector=self.vector_inputs)
        if self.strategy == "local":
            _, cov = self.joint(torch.cat((query, inputs(x, TARGET, vector=self.vector_inputs)), dim=-2))
            return local_information(cov, self.noise)
        grid = self.grid.expand(*query.shape[:-2], -1, -1)
        _, cov = self.joint(torch.cat((query, grid), dim=-2))
        corr = cov[..., 1:, 0] / (cov[..., 0, 0] + self.noise).sqrt().unsqueeze(-1)
        coeff = torch.linalg.solve_triangular(self.factor, corr.unsqueeze(-1), upper=False).squeeze(-1)
        conditional_mean = coeff @ self.normal.T
        conditional_var = (1 - coeff.square().sum(-1)).clamp_min(1e-9)
        # For each prospective standardized proxy result, reweight optimum draws
        # by its conditional Gaussian likelihood. Integrate KL with quadrature.
        residual = self.nodes[:, None] - conditional_mean.unsqueeze(-2)
        logits = -0.5 * residual.square() / conditional_var[..., None, None]
        conditional = logits.softmax(-1) @ self.members
        kl = conditional * (conditional.clamp_min(1e-300).log() - self.prior.log())
        return (kl.sum(-1) @ self.weights).clamp_min(0)


def best_query(acquisition, seed):
    starts = torch.quasirandom.SobolEngine(1, scramble=True, seed=seed).draw(8).to(DTYPE)
    starts = torch.cat((starts, starts.new_tensor([[0], [1]])))[:, None, :]
    x, gain = optimize_acqf(acquisition, bounds=starts.new_tensor([[0], [1]]), q=1,
                            num_restarts=len(starts), raw_samples=None, batch_initial_conditions=starts,
                            options={"method": "L-BFGS-B", "maxiter": 40})
    return x.item(), gain.item()
