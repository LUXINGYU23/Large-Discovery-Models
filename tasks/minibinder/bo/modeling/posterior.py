"""Frozen variational posterior and temporary conditioning; no acquisition objective."""
import math
import numpy as np
import torch
from tasks.minibinder.bo.modeling.conditioning import report_moments
from tasks.minibinder.bo.modeling.gp import inputs, DTYPE, COMPUTE
class FrozenPosterior:
    """Explicit whitened SVGP moments, avoiding repeated O(n_observed虏) kernels.

Uses the fitted GPyTorch variational parameters without refitting or changing
the model. A cross-covariance primitive keeps sequence search differentiable.
"""
    def __init__(self, model):
        self.model = model
        self.active = bool(model.active_channels)
        if self.active:
            strategy = model.variational_strategy
            self.inducing = strategy.inducing_points.detach()
            with torch.no_grad():
                prior = self._kernel(self.inducing,self.inducing)
                self.jitter = strategy.jitter_val
                self.cholesky = torch.linalg.cholesky(prior+self.jitter*torch.eye(len(prior),dtype=prior.dtype))
                variational = strategy.variational_distribution
                self.vmean = variational.mean.detach()
                self.correction = variational.covariance_matrix.detach()-torch.eye(len(prior),dtype=prior.dtype)

    def _kernel(self,a,b):
        return sum(k(a,b).to_dense()*c(a,b).to_dense() for k,c in zip(self.model.kernels,self.model.channels))

    def _projection(self,x):
        return torch.linalg.solve_triangular(self.cholesky,self._kernel(x,self.inducing).transpose(-1,-2),upper=False).transpose(-1,-2)

    def cross(self,a,b):
        result=self._kernel(a,b)
        if self.active:result=result+self._projection(a)@self.correction@self._projection(b).transpose(-1,-2)
        return result

    def joint(self,query):
        mean=self.model.channel_means[query[...,-1].long()]+0*query[...,0]
        cov=self._kernel(query,query)
        if self.active:
            projection=self._projection(query)
            mean=mean+projection@self.vmean
            cov=cov+projection@self.correction@projection.transpose(-1,-2)
            cov=cov+self.jitter*torch.eye(query.shape[-2],dtype=query.dtype,device=query.device)
        return mean,cov


class ConditionalPosterior:
    """Gaussian/ADF updates represented by Gaussian sites, with fixed hyperparameters."""
    def __init__(self, base):
        self.base, self.model = base, base.model
        self.sites, self.values, self.noises = [], [], []
        self._cached = None

    def clone(self):
        out = ConditionalPosterior(self.base)
        out.sites, out.values, out.noises = self.sites.copy(), self.values.copy(), self.noises.copy()
        out._cached = self._cached
        return out

    def _prepare(self):
        if self._cached is None:
            with torch.no_grad():
                sites=torch.stack(self.sites);mean,cov=self.base.joint(sites)
                chol=torch.linalg.cholesky(cov+torch.diag(sites.new_tensor(self.noises)))
                alpha=torch.cholesky_solve((sites.new_tensor(self.values)-mean)[:,None],chol)
            self._cached=(sites,chol,alpha)
        return self._cached

    def cross(self,a,b):
        if not hasattr(self.base,'cross'):
            n=a.shape[-2]
            return self.joint(torch.cat((a,b.expand(*a.shape[:-2],-1,-1)),-2))[1][...,:n,n:]
        value=self.base.cross(a,b)
        if self.sites:
            sites,chol,_=self._prepare()
            left=self.base.cross(a,sites);right=self.base.cross(b,sites)
            value=value-left@torch.cholesky_solve(right.transpose(-1,-2),chol)
        return value

    def joint(self, query):
        if not self.sites:
            return self.base.joint(query)
        if hasattr(self.base,'cross'):
            sites,chol,alpha=self._prepare()
            mu,cov=self.base.joint(query);cross=self.base.cross(query,sites)
            return mu+(cross@alpha).squeeze(-1),cov-cross@torch.cholesky_solve(cross.transpose(-1,-2),chol)
        n = query.shape[-2]
        sites = torch.stack(self.sites).expand(*query.shape[:-2], -1, -1)
        mu, cov = self.base.joint(torch.cat((query, sites), -2))
        cross = cov[..., :n, n:]
        measured = cov[..., n:, n:] + torch.diag(query.new_tensor(self.noises))
        residual = query.new_tensor(self.values) - mu[..., n:]
        solved = torch.linalg.solve(measured, cross.transpose(-1, -2))
        return (mu[..., :n] + (cross @ torch.linalg.solve(measured, residual[..., None])).squeeze(-1),
                cov[..., :n, :n] - cross @ solved)

    def condition(self, site, kind='exact', value=None, lower=-math.inf, upper=math.inf, noise=.2):
        with torch.no_grad():
            mu, cov = self.joint(site[None])
            mean, var = float(mu[0]), max(0., float(cov[0, 0]))
            m, v, total = report_moments(mean, var, kind, value, lower, upper, noise)
            fraction = 1-v/total
            if fraction < 1e-12:
                return
            pseudo_noise = max(1e-10, total/fraction-var)
            pseudo_value = mean+(m-mean)/fraction
            if not np.isfinite([pseudo_noise, pseudo_value]).all():
                raise ArithmeticError('nonfinite ADF site')
            self.sites.append(site.detach().clone())
            self.values.append(pseudo_value)
            self.noises.append(pseudo_noise)
            self._cached = None


class GaussianPosterior:
    """Condition on completed and mean-fantasy pending C observations."""
    def __init__(self, model, observations=(), *, proxy_sd=.2, vector_inputs=False):
        self.model = model
        self.vector_inputs = vector_inputs
        self.noise = proxy_sd ** 2
        self.extra = (torch.stack([torch.as_tensor(p[0], dtype=DTYPE) for p in observations])
                      if observations else torch.empty(0, dtype=DTYPE))
        self.values = torch.tensor([math.nan if p[1] is None else p[1] for p in observations], dtype=DTYPE)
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
