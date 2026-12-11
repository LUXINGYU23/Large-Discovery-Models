"""Positive-definite output correlations for ICM and LMC sequence kernels."""

from dataclasses import dataclass

import numpy as np


OUTPUT_PAIRS = ((0, 1), (0, 2), (1, 2))
PARTIAL_CORRELATION_LIMIT = 0.98


def correlations_and_jacobian(partials):
    """Off-diagonal correlations of a normalized Cholesky factor and their Jacobian."""
    a, b, c = partials
    s_a, s_b = np.sqrt(1 - a * a), np.sqrt(1 - b * b)
    correlations = np.array([a, b, a * b + c * s_a * s_b])
    jacobian = np.array([[1, 0, 0], [0, 1, 0],
                         [b - c * a * s_b / s_a, a - c * b * s_a / s_b, s_a * s_b]])
    return correlations, jacobian


@dataclass(frozen=True)
class Coregionalization:
    powers: tuple[int, ...]
    partials: tuple[tuple[float, float, float], ...]
    weights: tuple[float, ...] = ()

    def __post_init__(self):
        if (not self.powers or len(self.powers) != len(self.partials) or
                len(set(self.powers)) != len(self.powers) or
                any(type(power) is not int or power < 1 for power in self.powers)):
            raise ValueError("use one set of output correlations per distinct positive integer kernel power")
        params = np.asarray(self.partials, dtype=float)
        if (params.shape != (len(self.powers), 3) or not np.all(np.isfinite(params)) or
                np.any(np.abs(params) > PARTIAL_CORRELATION_LIMIT)):
            raise ValueError("expected three finite, bounded partial correlations per component")
        if self.weights and (len(self.weights) != len(self.powers) or
                             any(not np.isfinite(w) or w <= 0 for w in self.weights) or
                             not np.isclose(sum(self.weights), 1)):
            raise ValueError("component weights must be positive and sum to one")

    @classmethod
    def independent(cls, powers):
        return cls(tuple(powers), ((0.0, 0.0, 0.0),) * len(powers))

    def matrices(self):
        matrices = []
        for partials in self.partials:
            matrix = np.eye(3)
            values, _ = correlations_and_jacobian(partials)
            for (left, right), value in zip(OUTPUT_PAIRS, values):
                matrix[left, right] = matrix[right, left] = value
            matrices.append(matrix)
        return matrices

    @property
    def component_weights(self):
        return self.weights or (1 / len(self.powers),) * len(self.powers)

    def covariance(self, sequence_covariance, left, right):
        return sum(weight * sequence_covariance ** power * matrix[np.ix_(left, right)]
                   for weight, power, matrix in zip(self.component_weights, self.powers, self.matrices()))

    def diagonal(self, sequence_diagonal):
        return sum(weight * sequence_diagonal ** power for weight, power in zip(self.component_weights, self.powers))
