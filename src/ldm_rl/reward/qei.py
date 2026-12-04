"""Monte Carlo batch expected improvement with fixed normal base samples."""

import logging

import numpy as np

logger = logging.getLogger(__name__)
_BASE_JITTER = 1.0e-12


def joint_samples(mean, cov, z) -> np.ndarray:
    """Transform standard normal rows using a Cholesky factor of the covariance."""
    mean = np.asarray(mean, dtype=float)
    cov = np.asarray(cov, dtype=float)
    z = np.asarray(z, dtype=float)
    cov = (cov + cov.T) / 2.0
    jitter = 0.0
    while True:
        try:
            factor = np.linalg.cholesky(cov + jitter * np.eye(len(mean)))
            break
        except np.linalg.LinAlgError:
            jitter = _BASE_JITTER if jitter == 0.0 else jitter * 10.0
    if jitter > _BASE_JITTER:
        logger.warning("Joint posterior Cholesky required jitter %g", jitter)
    return mean + z @ factor.T


def sample_improvement(samples, incumbent) -> np.ndarray:
    """Return one maximum positive improvement for each sample row."""
    if samples.shape[1] == 0:
        return np.zeros(samples.shape[0])
    return np.maximum(np.max(samples - incumbent, axis=1), 0.0)


def qei(mean, cov, incumbent, z) -> float:
    """Estimate qEI on the given fixed standard-normal base samples."""
    if len(mean) == 0:
        return 0.0
    return float(sample_improvement(joint_samples(mean, cov, z), incumbent).mean())
