"""Monte Carlo batch expected improvement with fixed normal base samples."""
import numpy as np


def joint_samples(mean, cov, z) -> np.ndarray:
    """Transform standard normal rows using a positive semidefinite factor."""
    mean, cov, z = np.asarray(mean, dtype=float), np.asarray(cov, dtype=float), np.asarray(z, dtype=float)
    if (n := len(mean)) == 0:
        return np.empty((z.shape[0], 0), dtype=float)
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    factor = eigvecs * np.sqrt(np.maximum(eigvals, 0.0))
    # Equal covariance rows describe the same random variable. Preserve that
    # identity even if roundoff creates a tiny positive eigenvalue.
    first_row, cov_norm = {}, np.ascontiguousarray(cov + 0.0)
    for i in range(n):
        key = cov_norm[i].tobytes()
        if (first := first_row.get(key)) is None:
            first_row[key] = i
        else:
            factor[i] = factor[first]
    return mean + z @ factor.T

def sample_improvement(samples, incumbent) -> np.ndarray:
    return np.zeros(samples.shape[0]) if samples.shape[1] == 0 else np.maximum(np.max(samples, axis=1) - incumbent, 0.0)


def qei(mean, cov, incumbent, z) -> float:
    return 0.0 if len(mean) == 0 else float(sample_improvement(joint_samples(mean, cov, z), incumbent).mean())
