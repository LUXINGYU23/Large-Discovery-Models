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
    sequence = observation.candidate.payload["sequence"]
    assay = receipt["assay"]
    measurement = receipt["measurement"]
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


class MixedSequenceGP:
    """Laplace posterior on a sequence GP with a configurable coregionalization prior."""

    def __init__(self, model, kernel, scores, *, transfer=(0.5, 0.5, 0.5), affinity_noise=0.5, compute_noise=0.5):
        self.model, self.kernel = model, kernel
        self.affinity_noise, self.compute_noise = affinity_noise, compute_noise
        self.scores = {}
        if scores and model != "independent":
            values = np.array(list(scores.values()))
            center, scale = values.mean(), max(values.std(), 1e-12)
            self.scores = {x: (score - center) / scale for x, score in scores.items()}
        loading = np.array(transfer if model == "shared" else (0, 0, 0))
        self.output_covariance = np.outer(loading, loading) + np.diag(1 - loading ** 2)
        self.channels = {channel: i for i, channel in enumerate(CHANNELS)}

    def covariance(self, left, left_channels, right, right_channels):
        return self.kernel.matrix(left, right) * self.output_covariance[np.ix_(left_channels, right_channels)]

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
        self.prior = cholesky(cov + 1e-7 * np.eye(len(data)), lower=True)
        mean = np.array([self.mean([row.sequence], row.channel)[0] for row in data])
        likelihood = Likelihood(data, self.affinity_noise, self.compute_noise)

        def objective(white):
            logp, gradient, _ = likelihood.terms(mean + self.prior @ white)
            return 0.5 * (white @ white) - logp.sum(), white - self.prior.T @ gradient

        fit = minimize(objective, np.zeros(len(data)), jac=True, method="L-BFGS-B", options={"maxiter": 300})
        if not fit.success or not np.isfinite(fit.fun):
            raise RuntimeError(f"sequence GP fit failed: {fit.message}")
        self.mode = fit.x
        _, _, curvature = likelihood.terms(mean + self.prior @ self.mode)
        hessian = np.eye(len(data)) + self.prior.T @ (curvature[:, None] * self.prior)
        self.hessian = cho_factor(hessian, lower=True)
        return self

    def predict(self, sequences, channel):
        mean = self.mean(sequences, channel)
        variance = self.kernel.diagonal(sequences)
        if self.sequences:
            cross = self.covariance(self.sequences, self.outputs, sequences, [self.channels[channel]] * len(sequences))
            whitened = solve_triangular(self.prior, cross, lower=True)
            mean += whitened.T @ self.mode
            variance -= np.sum(whitened * (whitened - cho_solve(self.hessian, whitened)), axis=0)
        return mean, np.maximum(variance, 0)
