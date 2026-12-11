"""Cost-aware one-observation KG and continuous max-value entropy search.

The target representers are rebuilt by sequence-space search at each decision;
they are a numerical approximation, not an admissible candidate file. KG uses
exact Gaussian conditional means, including conditional means of censored
readouts. MES uses the standard Gaussian max-value truncation approximation
(Takeno et al., 2020), integrated over continuous readouts and censoring atoms.
No binning of maximum values is used. Neither is a global stopping certificate.
"""
import math

import numpy as np
import torch
from botorch.acquisition import AcquisitionFunction

from ..repro.synthetic_mf.numeric_information_gp import COMPUTE, TARGET, DTYPE, inputs

DECISION_VERSION = "paired-refinement-fallback-v2"


def quadrature(n, device):
    x, w = np.polynomial.legendre.leggauss(n)
    return (torch.as_tensor((x + 1) / 2, dtype=DTYPE, device=device),
            torch.as_tensor(w / 2, dtype=DTYPE, device=device))


def normal_logpdf(z):
    return -.5 * z.square() - .5 * math.log(2 * math.pi)


def outcome_nodes(mean, sd, n, bounds=None):
    """Integration nodes for E[Y | report]; two tail reports are single atoms."""
    u, weights = quadrature(n, mean.device)
    if bounds is None:
        z = torch.special.ndtri(u).expand(*mean.shape, n)
        return z, weights.expand_as(z)
    a, b = (bounds[0] - mean) / sd, (bounds[1] - mean) / sd
    pl, ph = torch.special.ndtr(a), torch.special.ndtr(-b)
    width = (1 - pl - ph).clamp_min(0)
    z = torch.special.ndtri((pl[..., None] + width[..., None] * u).clamp(1e-14, 1-1e-14))
    zl = -torch.exp(normal_logpdf(a) - torch.special.log_ndtr(a))
    zh = torch.exp(normal_logpdf(b) - torch.special.log_ndtr(-b))
    return (torch.cat((zl[..., None], z, zh[..., None]), -1),
            torch.cat((pl[..., None], width[..., None]*weights, ph[..., None]), -1))


class MultiFidelityValue(AcquisitionFunction):
    def __init__(self, posterior, strategy, channel, target_sites, *, seed=42,
                 samples=128, integration=32, noise=.2, bounds=(5.5, 8.5)):
        super().__init__(posterior.model)
        if strategy not in {"mfkg", "mfmes"} or channel not in {COMPUTE, TARGET}:
            raise ValueError("expected mfkg/mfmes and computation/quantitative channel")
        self.posterior, self.strategy, self.channel = posterior, strategy, channel
        self.sites, self.integration, self.noise = target_sites, integration, noise
        self.bounds = bounds if channel == TARGET else None
        self.target_inputs = inputs(target_sites, TARGET, vector=True)
        with torch.no_grad():
            mu, cov = posterior.joint(self.target_inputs)
            self.current_value = mu.max()
            if strategy == "mfmes":
                # Common random numbers: both fidelities use exactly the same maxima.
                eigenvalues, eigenvectors = torch.linalg.eigh(cov)
                factor = eigenvectors * eigenvalues.clamp_min(1e-10).sqrt()
                rng = torch.Generator(device=mu.device).manual_seed(seed)
                z = torch.randn(samples, len(mu), dtype=DTYPE, device=mu.device, generator=rng)
                self.maxima = (mu + z @ factor.T).amax(-1)

    def _kg(self, X, n):
        query = inputs(X, self.channel, vector=True)
        refs = self.target_inputs.expand(*query.shape[:-2], -1, -1)
        # Include the queried sequence as a possible recommendation after observing it.
        target = inputs(X, TARGET, vector=True)
        mu, cov = self.posterior.joint(torch.cat((query, target, refs), -2))
        sd = (cov[..., 0, 0] + self.noise**2).clamp_min(1e-12).sqrt()
        z, weight = outcome_nodes(mu[..., 0], sd, n, self.bounds)
        conditional = mu[..., 1:, None] + (cov[..., 1:, 0] / sd[..., None])[..., None] * z[..., None, :]
        value = (conditional.amax(-2) * weight).sum(-1)
        baseline = torch.maximum(self.current_value, mu[..., 1:].amax(-1))
        return (value - baseline).clamp_min(0)

    def _mes(self, X, n):
        query = torch.cat((inputs(X, self.channel, vector=True), inputs(X, TARGET, vector=True)), -2)
        mu, cov = self.posterior.joint(query)
        sd = (cov[..., 0, 0] + self.noise**2).clamp_min(1e-12).sqrt()
        target_sd = cov[..., 1, 1].clamp_min(1e-12).sqrt()
        rho = (cov[..., 0, 1] / (sd * target_sd)).clamp(-1+1e-8, 1-1e-8)
        alpha = (self.maxima - mu[..., 1, None]) / target_sd[..., None]
        log_z = torch.special.log_ndtr(alpha)
        u, weights = quadrature(n, X.device)
        if self.bounds is None:
            pl, ph = torch.zeros_like(sd), torch.zeros_like(sd)
        else:
            pl = torch.special.ndtr((self.bounds[0]-mu[..., 0])/sd)
            ph = torch.special.ndtr((mu[..., 0]-self.bounds[1])/sd)
        intervals = [(torch.zeros_like(pl), pl), (pl, 1-ph), (1-ph, torch.ones_like(ph))]
        kl_terms, masses = [], []
        for i, (lower, upper) in enumerate(intervals):
            width = (upper-lower).clamp_min(0)
            z = torch.special.ndtri((lower[..., None]+width[..., None]*u).clamp(1e-14, 1-1e-14))
            log_ratio = (torch.special.log_ndtr((alpha[..., :, None]-rho[..., None, None]*z[..., None, :]) /
                         (1-rho.square()).sqrt()[..., None, None]) - log_z[..., :, None])
            rw = log_ratio.exp() * (width[..., None]*weights)[..., None, :]
            mass = rw.sum(-1)
            masses.append(mass)
            if i != 1:
                kl_terms.append(mass * (mass.clamp_min(1e-300).log()-width[...,None].clamp_min(1e-300).log()))
            else:
                kl_terms.append((rw*log_ratio).sum(-1))
        normalizer = sum(masses).clamp_min(1e-300)
        # Integrate KL directly. Coarsening a readout into censoring atoms cannot
        # increase KL (data processing), unlike subtracting inconsistent mixed
        # discrete/differential entropy approximations.
        per_maximum = sum(kl_terms)/normalizer - normalizer.log()
        return per_maximum.mean(-1).clamp_min(0), per_maximum

    def forward(self, X):
        return self._kg(X, self.integration) if self.strategy == "mfkg" else self._mes(X, self.integration)[0]

    def estimate(self, X):
        """Numerical error estimate; not a confidence bound on global optimization."""
        with torch.no_grad():
            fine = self(X)
            if self.strategy == "mfkg":
                coarse = self._kg(X, max(8, self.integration//2))
                error = (fine-coarse).abs()
            else:
                coarse, _ = self._mes(X, max(8, self.integration//2))
                _, values = self._mes(X, self.integration)
                error = (fine-coarse).abs() + 2*values.std(-1)/math.sqrt(values.shape[-1])
            return fine, error


def cost_decision(compute_gain, target_gain, compute_error=0., target_error=0., *,
                  compute_cost=1., target_cost=1000., ratio_threshold=1., tolerance=1e-10,
                  difference_error=None):
    numbers = [compute_gain, target_gain, compute_error, target_error, compute_cost, target_cost]
    if not all(math.isfinite(v) and v >= 0 for v in numbers) or min(compute_cost,target_cost) <= 0:
        raise ArithmeticError("invalid gain or cost; no request may be submitted")
    if not math.isfinite(ratio_threshold) or ratio_threshold <= 0:
        raise ArithmeticError("ratio threshold must be positive and finite")
    difference = target_cost*compute_gain - ratio_threshold*compute_cost*target_gain
    error = target_cost*compute_error + ratio_threshold*compute_cost*target_error
    if difference_error is not None:
        if not math.isfinite(difference_error) or difference_error < 0:
            raise ArithmeticError("invalid paired error estimate")
        error = difference_error
    ratio = target_cost*compute_gain/(compute_cost*target_gain) if target_gain > tolerance else None
    if compute_gain+compute_error <= tolerance and target_gain+target_error <= tolerance:
        decision = "zero_value"
    elif difference-error > tolerance:
        decision = "compute"
    elif difference+error <= tolerance:
        decision = "below_reference"
    else:
        decision = "uncertain"
    return dict(compute_gain=compute_gain,target_gain=target_gain,compute_error=compute_error,
                target_error=target_error,compute_cost=compute_cost,target_cost=target_cost,
                ratio=ratio,ratio_threshold=ratio_threshold,ratio_denominator_zero=target_gain<=tolerance,difference=difference,
                error_estimate=error,decision=decision)


def resolve_uncertain(decision, policy="midpoint"):
    """Resolve a finite ambiguous estimate, never hide nonfinite computation."""
    if policy not in {"midpoint", "optimistic", "pessimistic"}:
        raise ValueError("unknown uncertainty policy")
    if decision["decision"] != "uncertain":
        return decision
    delta, error = decision["difference"], decision["error_estimate"]
    if not math.isfinite(delta) or not math.isfinite(error):
        raise ArithmeticError("nonfinite MF comparison")
    value = delta + {"midpoint": 0, "optimistic": error, "pessimistic": -error}[policy]
    return dict(decision, decision="compute" if value > 0 else "below_reference",
                fallback_policy=policy, fallback_value=value, numerical_uncertainty=True,
                reason="finite_uncertainty_fallback")


def paired_estimate(compute, target, compute_x, target_x, *, compute_cost=1., target_cost=1000., ratio_threshold=1.):
    """Error of the paired cost-weighted difference at fixed hard sequences.

    Sampling error is twice the standard error across shared maximum samples;
    integration error is the fine/coarse difference. Neither covers search error.
    """
    if compute.strategy != target.strategy or compute.integration != target.integration:
        raise ValueError("incompatible paired acquisitions")
    n = compute.integration
    with torch.no_grad():
        if compute.strategy == "mfmes":
            if not torch.equal(compute.maxima, target.maxima):
                raise ValueError("MES comparisons require common maximum samples")
            gc, vc = compute._mes(compute_x, n)
            gq, vq = target._mes(target_x, n)
            cc, _ = compute._mes(compute_x, max(8, n//2))
            cq, _ = target._mes(target_x, max(8, n//2))
            differences = target_cost * vc - ratio_threshold * compute_cost * vq
            sampling = 2 * differences.std(-1, unbiased=True) / math.sqrt(differences.shape[-1])
            if differences.shape[-1] < 2:
                raise ValueError("paired MES requires at least two samples")
        else:
            gc, gq = compute._kg(compute_x, n), target._kg(target_x, n)
            cc, cq = compute._kg(compute_x, max(8, n//2)), target._kg(target_x, max(8, n//2))
            sampling = gc.new_zeros(gc.shape)
        integration = (target_cost*(gc-cc) - ratio_threshold*compute_cost*(gq-cq)).abs()
        # Keep marginal quadrature diagnostics separate from the paired MC error.
        decision = cost_decision(float(gc), float(gq), float((gc-cc).abs()), float((gq-cq).abs()),
            compute_cost=compute_cost, target_cost=target_cost, ratio_threshold=ratio_threshold,
            difference_error=float(sampling + integration))
        return dict(decision, sampling_error=float(sampling), integration_error=float(integration),
                    decision_version=DECISION_VERSION, error_scope="fixed_candidates_and_representers_only")


def refine_comparison(posterior, strategy, sites, compute_x, target_x, *, seed=42,
                      samples=128, integration=32, policy="midpoint", compute_cost=1.,
                      target_cost=1000., ratio_threshold=1., on_estimate=None):
    """Freeze the problem; increase only Monte Carlo and integration accuracy."""
    estimates = []
    for level in range(3):
        count, nodes = samples * 4**level, integration * 2**level
        c = MultiFidelityValue(posterior, strategy, COMPUTE, sites, seed=seed,
                              samples=count, integration=nodes)
        q = MultiFidelityValue(posterior, strategy, TARGET, sites, seed=seed,
                              samples=count, integration=nodes)
        result = paired_estimate(c, q, compute_x, target_x, compute_cost=compute_cost,
                                 target_cost=target_cost, ratio_threshold=ratio_threshold)
        result.update(precision_level=level, samples=count, quadrature=nodes)
        estimates.append(result)
        if on_estimate is not None:
            on_estimate(dict(result))
        if result["decision"] != "uncertain":
            break
    result = resolve_uncertain(result, policy)
    return dict(result, precision_history=estimates)
