"""Regularized Laplace marginal likelihood for labeled, independent mock worlds."""

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import softmax

from tasks.minibinder.repro.legacy.coregionalization import Coregionalization, OUTPUT_PAIRS, PARTIAL_CORRELATION_LIMIT, correlations_and_jacobian
from tasks.minibinder.bo.modeling.observations import CHANNELS, COMPUTE, Datum
from tasks.minibinder.repro.legacy.models import Likelihood, fit_laplace


class EvidenceWorld:
    """Cache the sequence covariances for repeated fits on one campaign history."""

    def __init__(self, kernel, observations, scores, powers, *, affinity_noise=0.5, compute_noise=0.5):
        observations = sorted(observations, key=lambda row: CHANNELS.index(row.channel))
        if scores:
            values = np.array(list(scores.values()))
            mean, scale = values.mean(), max(values.std(), 1e-12)
            observations.extend(Datum(x, COMPUTE, (score - mean) / scale) for x, score in scores.items())
        self.likelihood = Likelihood(observations, affinity_noise, compute_noise)
        sequences = [row.sequence for row in observations]
        outputs = np.array([CHANNELS.index(row.channel) for row in observations])
        groups = [np.flatnonzero(outputs == channel) for channel in range(len(CHANNELS))]
        self.blocks = [np.ix_(groups[i], groups[j]) for i, j in OUTPUT_PAIRS]
        base = kernel.matrix(sequences, sequences)
        components = [base ** power for power in powers]
        same_output = outputs[:, None] == outputs[None, :]
        self.diagonal_blocks = [component * same_output for component in components]
        self.cross = [[component[block] for block in self.blocks] for component in components]
        self.mean = np.zeros(len(observations))
        self.latent = None

    def evaluate(self, values, weights):
        covariance = sum(weight * block for weight, block in zip(weights, self.diagonal_blocks))
        for j, block in enumerate(self.blocks):
            cross_covariance = sum(weight * value[j] * cross[j]
                                   for weight, value, cross in zip(weights, values, self.cross))
            covariance[block] = cross_covariance
            left, right = block
            covariance[right.T, left.T] = cross_covariance.T

        prior, white, hessian, self.latent = fit_laplace(
            covariance, self.mean, self.likelihood, initial_latent=self.latent, evidence=True,
        )
        logp, gradient, curvature = self.likelihood.terms(self.latent)
        log_determinant_half = np.log(np.diag(hessian[0])).sum()
        loss = 0.5 * (white @ white) - logp.sum() + log_determinant_half

        # Include the change of site curvature as the MAP moves with the kernel.
        root = solve_triangular(hessian[0], prior.T, lower=True)
        posterior = root.T @ root
        backprop = 0.5 * posterior.diagonal() * self.likelihood.curvature_derivative(self.latent)
        backprop -= curvature * (posterior @ backprop)
        derivative = np.diag(0.5 * curvature) - 0.5 * (
            curvature[:, None] * posterior * curvature[None, :] + np.outer(gradient, gradient)
        ) + np.outer(backprop, gradient)
        derivative = (derivative + derivative.T) / 2
        pairs = [2 * derivative[block] for block in self.blocks]
        cross_gradient = np.array([[np.sum(g * k) for g, k in zip(pairs, cross)] for cross in self.cross])
        weight_gradient = np.array([np.sum(derivative * block) for block in self.diagonal_blocks])
        weight_gradient += np.sum(cross_gradient * values, axis=1)
        return float(loss), cross_gradient * np.asarray(weights)[:, None], weight_gradient


def fit_coregionalization(worlds, prior, shrinkage, *, initial=None):
    """Fit one shared correlation profile without correlating observations between worlds."""
    if not worlds or not np.isfinite(shrinkage) or shrinkage < 0:
        raise ValueError("use at least one evidence world and finite nonnegative shrinkage")
    center = np.array([correlations_and_jacobian(row)[0] for row in prior.partials])
    initial = initial or prior
    if initial.powers != prior.powers:
        raise ValueError("initial and prior kernel powers must agree")
    q = len(prior.powers)
    initial_weights = np.array(initial.component_weights)
    weight_logits = np.log(initial_weights[:-1] / initial_weights[-1])

    def objective(flat):
        values, jacobians = zip(*(correlations_and_jacobian(partials) for partials in flat[:3 * q].reshape(-1, 3)))
        weights = softmax(np.r_[flat[3 * q:], 0])
        terms = [world.evaluate(values, weights) for world in worlds]
        loss = np.mean([value for value, _, _ in terms])
        gradient = np.mean([value for _, value, _ in terms], axis=0)
        weight_gradient = np.mean([value for _, _, value in terms], axis=0)
        offset = np.array(values) - center
        weight = shrinkage / len(values)
        loss += 0.5 * weight * np.sum(offset ** 2)
        gradient += weight * offset
        jac = np.concatenate([row @ jacobian for row, jacobian in zip(gradient, jacobians)])
        weight_jac = weights * (weight_gradient - weight_gradient @ weights)
        return float(loss), np.r_[jac, weight_jac[:-1]]

    result = minimize(objective, np.r_[np.ravel(initial.partials), weight_logits], jac=True, method="L-BFGS-B",
                      bounds=[(-PARTIAL_CORRELATION_LIMIT, PARTIAL_CORRELATION_LIMIT)] * (3 * q) + [(-3, 3)] * (q - 1),
                      options={"maxiter": 100, "ftol": 1e-9, "gtol": 1e-5})
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"coregionalization fit failed: {result.message}")
    fitted = Coregionalization(prior.powers, tuple(map(tuple, result.x[:3 * q].reshape(-1, 3))),
                               tuple(softmax(np.r_[result.x[3 * q:], 0])))
    return fitted, int(result.nfev)
