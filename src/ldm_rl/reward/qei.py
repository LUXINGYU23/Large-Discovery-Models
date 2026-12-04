"""Monte Carlo batch expected improvement with fixed normal base samples."""

import numpy as np


def joint_samples(mean, cov, z) -> np.ndarray:
    """Transform standard normal rows using a positive semidefinite factor."""
    mean = np.asarray(mean, dtype=float)
    cov = np.asarray(cov, dtype=float)
    z = np.asarray(z, dtype=float)
    cov = (cov + cov.T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    factor = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0.0))
    # Equal covariance rows describe the same random variable. Preserve that
    # identity even if roundoff creates a tiny positive eigenvalue.
    for i in range(len(mean)):
        for j in range(i):
            if np.array_equal(cov[i], cov[j]):
                factor[i] = factor[j]
                break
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
