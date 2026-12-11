"""Dynamic posterior conditioning and sequence policies for paired simulations.

No evaluator imports. Oracles sample latent functions lazily at actually queried
sequences; acquisition optimization never sees those latent samples.
"""
import hashlib
import math

import numpy as np
import torch

from .rollout import report_moments
from .sequence_search import ALPHABET, WetAcquisition, search
from .multi_fidelity import MultiFidelityValue
from ..repro.synthetic_mf.numeric_information_gp import inputs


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


class SampledOracle:
    """One coherent joint function draw; noise is keyed to measurement identity."""
    def __init__(self, posterior, representation, seed):
        self.state = ConditionalPosterior(posterior)
        self.rep, self.seed = representation, seed
        self.rng = np.random.default_rng(seed)
        self.cache = {}

    def latent(self, sequence, channel):
        key = (sequence, channel)
        if key not in self.cache:
            site = inputs(self.rep.hard(sequence), channel, vector=True)
            with torch.no_grad():
                mu, cov = self.state.joint(site[None])
                value = float(mu[0]) + math.sqrt(max(0., float(cov[0, 0]))) * self.rng.normal()
            self.state.condition(site, value=value, noise=0.)
            self.cache[key] = value
        return self.cache[key]

    def report(self, sequence, channel, number):
        key = f'{self.seed}:{sequence}:{channel}:{number}'.encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], 'little'))
        value = self.latent(sequence, channel)
        if channel == 1:
            return ('binary', float(value+rng.normal() > 0), -math.inf, math.inf)
        value += .2*rng.normal()
        if channel == 2 and value < 5.5:
            return ('interval', None, -math.inf, 5.5)
        if channel == 2 and value > 8.5:
            return ('interval', None, 8.5, math.inf)
        return ('exact', value, -math.inf, math.inf)


def apply_report(posterior, rep, sequence, channel, report):
    kind, value, low, high = report
    posterior.condition(inputs(rep.hard(sequence), channel, vector=True), kind, value, low, high)


def wet_batch(posterior, rep, starts, blocked, number, args, *, seed, quota=32, policy=None):
    """Actual sequence search and WetAcquisition, not a precomputed candidate pool."""
    channel = 1 if number <= 3 else 2
    pending, chosen, records = [], [], []
    final = number == 6
    policy = policy or args.bo_final_policy
    while len(chosen) < quota:
        group = 1 if final and policy == 'pessimistic_hit' else args.bo_wet_group
        search_starts = ensure_eligible(list(starts)+chosen, set(blocked)|set(chosen),
                                       min(group,quota-len(chosen)), seed+len(chosen), args.bo_search_lengths)
        acquisition = WetAcquisition(posterior, channel, final=final, pending=pending,
            final_policy=policy, hit_pkd=9-math.log10(args.bo_hit_kd_nm),
            pessimistic_quantile=args.bo_pessimistic_quantile)
        ranking, _ = search(acquisition, rep, search_starts, blocked=set(blocked)|set(chosen),
            seed=seed+len(chosen), restarts=args.bo_restarts, maxiter=args.bo_maxiter,
            lengths=args.bo_search_lengths, optimizer=getattr(args,'bo_acquisition_optimizer','discrete_local'))
        take = ranking[:min(group, quota-len(chosen))]
        if not take:
            raise RuntimeError('sequence search cannot fill batch')
        for sequence, value in take:
            vector = rep.hard(sequence)
            records.append(dict(sequence=sequence, acquisition=float(value),
                                **acquisition.selection_record(vector)))
            if not (final and policy == 'hit_probability'):
                pending.append(acquisition.fantasy(vector))
            chosen.append(sequence)
    return chosen, records


def ensure_eligible(starts, blocked, count, seed, lengths):
    """Deterministic search starts keep sequence search open when history exhausts seeds."""
    out=list(dict.fromkeys(starts));rng=np.random.default_rng(seed)
    eligible=set(out)-set(blocked)
    while len(eligible)<count:
        s=''.join(rng.choice(list(ALPHABET),int(rng.choice(lengths))))
        if s not in blocked and s not in out:out.append(s);eligible.add(s)
    return out


def compute_batch(posterior, rep, starts, blocked, args, *, seed, quota=32):
    """Choose C locations with the existing MF acquisition; never decide execution."""
    temporary = ConditionalPosterior(posterior)
    chosen, records = [], []
    ranking, _ = search(WetAcquisition(posterior, 2, final=True), rep, starts,
        seed=seed, restarts=args.bo_restarts, maxiter=args.bo_maxiter, lengths=args.bo_search_lengths, optimizer=getattr(args,'bo_acquisition_optimizer','discrete_local'))
    references = list(dict.fromkeys([s for s,_ in ranking[:16]] + list(starts)[:16]))
    sites = torch.stack([rep.hard(s) for s in references])
    for j in range(quota):
        acquisition = MultiFidelityValue(temporary, args.compute_acquisition, 0, sites,
            seed=seed, integration=args.bo_mf_quadrature, samples=args.bo_mf_samples)
        search_starts=ensure_eligible(list(starts)+chosen,set(blocked)|set(chosen),1,seed+j,args.bo_search_lengths)
        ranking, _ = search(acquisition, rep, search_starts, blocked=set(blocked)|set(chosen),
            seed=seed+j, restarts=args.bo_restarts, maxiter=args.bo_maxiter, lengths=args.bo_search_lengths, optimizer=getattr(args,'bo_acquisition_optimizer','discrete_local'))
        if not ranking:
            raise RuntimeError('sequence search cannot fill compute batch')
        sequence, gain = ranking[0]
        site = inputs(rep.hard(sequence), 0, vector=True)
        with torch.no_grad():
            mean, _ = temporary.joint(site[None])
        temporary.condition(site, value=float(mean[0]))
        chosen.append(sequence); records.append(dict(sequence=sequence, acquisition=float(gain)))
    return chosen, records


def simulate_future(posterior, oracle, rep, starts, seen, number, args, *, seed):
    """No recursive compute decisions, no C requests, no latent truth in policy."""
    state = ConditionalPosterior(posterior)
    seen = {c:set(seen.get(c, ())) for c in (1,2)}
    starts = list(starts)
    lists, reports = {}, []
    for r in range(number, 7):
        channel = 1 if r <= 3 else 2
        chosen, _ = wet_batch(state, rep, starts, seen[channel], r, args, seed=seed+r*1000)
        seen[channel].update(chosen); starts = list(dict.fromkeys(starts+chosen)); lists[str(r)] = chosen
        if r < 6:
            for sequence in chosen:
                receipt = oracle.report(sequence, channel, r)
                apply_report(state, rep, sequence, channel, receipt)
                reports.append((sequence, channel, receipt))
    # Terminal utility is evaluated only after all decisions have finished.
    hits = {r:sum(oracle.latent(s,2) >= 7 for s in seqs) for r,seqs in lists.items() if int(r)>=4}
    return dict(lists=lists, hits_by_round=hits, hits=sum(hits.values()), fraction=sum(hits.values())/96)
