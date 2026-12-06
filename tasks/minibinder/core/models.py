"""Sequence GPs with binary, quantitative, censored and auxiliary observations."""

from dataclasses import dataclass
from math import log10

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.special import expit, log_ndtr

from .protocol import MOLAR
from .schedule import AFFINITY, FAST

COMPUTE = "compute_score"
CHANNELS = (FAST, AFFINITY, COMPUTE)
PKD_CENTER = 7.0
MODELS = ("independent", "calibrated", "shared")


@dataclass(frozen=True)
class Datum:
    sequence: str
    channel: str
    value: float | None = None
    lower: float = -np.inf
    upper: float = np.inf


def assay_datum(observation):
    receipt = observation.evaluation.metadata.get("receipt") or {}
    if observation.evaluation.status != "succeeded" or receipt.get("outcome") != "valid":
        return None
    return measurement_datum(observation.candidate.payload["sequence"], receipt["assay"], receipt["measurement"])


def measurement_datum(sequence, assay, measurement):
    if assay == FAST:
        return Datum(sequence, FAST, float(measurement["binding_detected"]))
    kd = measurement["kd"]
    offset = -log10(MOLAR[kd["unit"]]) - PKD_CENTER
    relation = kd["relation"]
    if relation == "interval":
        return Datum(sequence, AFFINITY, lower=offset - log10(kd["upper"]), upper=offset - log10(kd["lower"]))
    value = offset - log10(kd["value"])
    if relation == "eq":
        return Datum(sequence, AFFINITY, value)
    if relation in ("lt", "le"):
        return Datum(sequence, AFFINITY, lower=value)
    return Datum(sequence, AFFINITY, upper=value)


def interval_likelihood(f, lower, upper, sigma):
    """Log normal interval probability, gradient and negative curvature in f."""
    a, b = (lower - f) / sigma, (upper - f) / sigma
    # Reflect right-tail intervals to evaluate the difference of two small CDFs.
    log_big = log_ndtr(np.where(a > 0, -a, b))
    log_small = log_ndtr(np.where(a > 0, -b, a))
    log_mass = log_big + np.log(-np.expm1(log_small - log_big))
    log_normalizer = 0.5 * np.log(2 * np.pi)
    ratio_a = np.exp(-0.5 * a ** 2 - log_normalizer - log_mass)
    ratio_b = np.exp(-0.5 * b ** 2 - log_normalizer - log_mass)
    gradient = (ratio_a - ratio_b) / sigma
    a_phi = np.where(np.isfinite(a), a, 0) * ratio_a
    b_phi = np.where(np.isfinite(b), b, 0) * ratio_b
    curvature = gradient ** 2 - (a_phi - b_phi) / sigma ** 2
    return log_mass, gradient, np.maximum(curvature, 0)


class Likelihood:
    def __init__(self, data, affinity_noise, compute_noise):
        self.binary = np.array([row.channel == FAST for row in data])
        self.censored = np.array([row.value is None for row in data])
        self.exact = ~(self.binary | self.censored)
        self.value = np.array([row.value if row.value is not None else 0.0 for row in data])
        self.lower = np.array([row.lower for row in data])[self.censored]
        self.upper = np.array([row.upper for row in data])[self.censored]
        self.sigma = np.array([compute_noise if row.channel == COMPUTE else affinity_noise for row in data])

    def terms(self, latent):
        logp, gradient, curvature = (np.empty_like(latent) for _ in range(3))
        binary, exact, censored = self.binary, self.exact, self.censored
        z = latent[binary]
        p = expit(z)
        logp[binary] = self.value[binary] * z - np.logaddexp(0, z)
        gradient[binary] = self.value[binary] - p
        curvature[binary] = p * expit(-z)
        residual = self.value[exact] - latent[exact]
        precision = 1 / self.sigma[exact] ** 2
        logp[exact] = -0.5 * residual ** 2 * precision
        gradient[exact] = residual * precision
        curvature[exact] = precision
        logp[censored], gradient[censored], curvature[censored] = interval_likelihood(
            latent[censored], self.lower, self.upper, self.sigma[censored],
        )
        return logp, gradient, curvature

    def curvature_derivative(self, latent):
        derivative = np.zeros_like(latent)
        z = latent[self.binary]
        p = expit(z)
        derivative[self.binary] = p * expit(-z) * (1 - 2 * p)
        sigma = self.sigma[self.censored]
        step = 1e-4 * sigma
        censored = latent[self.censored]
        upper = interval_likelihood(censored + step, self.lower, self.upper, sigma)[2]
        lower = interval_likelihood(censored - step, self.lower, self.upper, sigma)[2]
        derivative[self.censored] = (upper - lower) / (2 * step)
        return derivative


def fit_laplace(covariance, mean, likelihood, *, initial_latent=None, evidence=False):
    """Find the latent MAP and factor its negative Hessian in whitened coordinates."""
    prior = cholesky(covariance + 1e-7 * np.eye(len(mean)), lower=True)
    initial = (np.zeros(len(mean)) if initial_latent is None else
               solve_triangular(prior, initial_latent - mean, lower=True))

    def objective(white):
        logp, gradient, _ = likelihood.terms(mean + prior @ white)
        return 0.5 * (white @ white) - logp.sum(), white - prior.T @ gradient

    options = {"maxiter": 300}
    if evidence:
        options.update(ftol=1e-12, gtol=1e-8)
    fit = minimize(objective, initial, jac=True, method="L-BFGS-B", options=options)
    if not fit.success or not np.isfinite(fit.fun):
        raise RuntimeError(f"sequence GP fit failed: {fit.message}")
    latent = mean + prior @ fit.x
    _, _, curvature = likelihood.terms(latent)
    hessian = np.eye(len(mean)) + prior.T @ (curvature[:, None] * prior)
    return prior, fit.x, cho_factor(hessian, lower=True), latent


class MixedSequenceGP:
    """Laplace posterior on a sequence GP with a configurable coregionalization prior."""

    def __init__(self, model, kernel, scores, *, transfer=(0.5, 0.5, 0.5), affinity_noise=0.5, compute_noise=0.5,
                 coregionalization=None):
        self.model, self.kernel = model, kernel
        self.affinity_noise, self.compute_noise = affinity_noise, compute_noise
        if coregionalization is not None and model != "shared":
            raise ValueError("coregionalization is only valid for the shared model")
        self.coregionalization = coregionalization
        self.set_scores(scores)
        loading = np.array(transfer if model == "shared" else (0, 0, 0))
        self.output_covariance = np.outer(loading, loading) + np.diag(1 - loading ** 2)
        self.channels = {channel: i for i, channel in enumerate(CHANNELS)}

    def set_scores(self, scores):
        self.scores = {}
        if scores and self.model != "independent":
            values = np.array(list(scores.values()))
            center, scale = values.mean(), max(values.std(), 1e-12)
            self.scores = {x: (score - center) / scale for x, score in scores.items()}

    def covariance(self, left, left_channels, right, right_channels):
        base = self.kernel.matrix(left, right)
        if self.coregionalization is not None:
            return self.coregionalization.covariance(base, left_channels, right_channels)
        return base * self.output_covariance[np.ix_(left_channels, right_channels)]

    def mean(self, sequences, channel):
        if channel == AFFINITY and self.calibration is not None:
            intercept, slope = self.calibration
            return np.array([intercept + slope * self.scores[x] if x in self.scores else intercept for x in sequences])
        return np.zeros(len(sequences))

    def fit(self, data):
        data = list(data)
        self.calibration = None
        if self.model == "calibrated":
            pairs = [(self.scores[row.sequence], row.value) for row in data
                     if row.channel == AFFINITY and row.value is not None and row.sequence in self.scores]
            if len({score for score, _ in pairs}) >= 2:
                x, y = np.array(pairs).T
                centered = x - x.mean()
                slope = (centered @ (y - y.mean())) / (centered @ centered + 1.0)
                self.calibration = (y.mean() - slope * x.mean(), slope)
        if self.model == "shared":
            data.extend(Datum(x, COMPUTE, score) for x, score in self.scores.items())
        self.sequences = [row.sequence for row in data]
        self.outputs = [self.channels[row.channel] for row in data]
        if not data:
            return self

        cov = self.covariance(self.sequences, self.outputs, self.sequences, self.outputs)
        mean = np.array([self.mean([row.sequence], row.channel)[0] for row in data])
        likelihood = Likelihood(data, self.affinity_noise, self.compute_noise)
        self.prior, self.mode, self.hessian, _ = fit_laplace(cov, mean, likelihood)
        return self

    def joint(self, queries):
        """Posterior means and cross-output covariances in query order."""
        sequences, channels = zip(*queries)
        outputs = [self.channels[channel] for channel in channels]
        mean = np.array([self.mean([x], channel)[0] for x, channel in queries])
        covariance = self.covariance(sequences, outputs, sequences, outputs)
        if self.sequences:
            cross = self.covariance(self.sequences, self.outputs, sequences, outputs)
            white = solve_triangular(self.prior, cross, lower=True)
            mean += white.T @ self.mode
            covariance -= white.T @ (white - cho_solve(self.hessian, white))
        return mean, (covariance + covariance.T) / 2

    def predict(self, sequences, channel):
        mean = self.mean(sequences, channel)
        variance = self.kernel.diagonal(sequences)
        if self.coregionalization is not None:
            variance = self.coregionalization.diagonal(variance)
        if self.sequences:
            cross = self.covariance(self.sequences, self.outputs, sequences, [self.channels[channel]] * len(sequences))
            whitened = solve_triangular(self.prior, cross, lower=True)
            mean += whitened.T @ self.mode
            variance -= np.sum(whitened * (whitened - cho_solve(self.hessian, whitened)), axis=0)
        return mean, np.maximum(variance, 0)
