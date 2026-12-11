"""Monte Carlo batch expected improvement with fixed normal base samples."""
import numpy as np


def joint_samples(mean, cov, z) -> np.ndarray:
    """Transform standard normal rows using a positive semidefinite factor."""
    mean, cov, z = np.asarray(mean, dtype=float), np.asarray(cov, dtype=float), np.asarray(z, dtype=float)
    if (n := len(mean)) == 0:
        return np.empty((z.shape[0], 0), dtype=float)
    cov = 0.5 * (cov + cov.T)
    row_map, unique_idx, inv, cov_norm = {}, [], np.empty(n, dtype=np.intp), np.ascontiguousarray(cov + 0.0)
    for i in range(n):
        if (grp := row_map.get(key := cov_norm[i].tobytes())) is None:
            row_map[key] = grp = len(unique_idx)
            unique_idx.append(i)
        inv[i] = grp
    cov_u = cov if (u := len(unique_idx)) == n else cov[np.ix_(unique_idx, unique_idx)]
    try:
        factor_u = np.linalg.cholesky(cov_u)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(cov_u)
        factor_u = eigvecs * np.sqrt(np.maximum(eigvals, 0.0))
    projected = z[:, :u] @ factor_u.T
    return mean + (projected if u == n else projected[:, inv])

sample_improvement = lambda samples, inc: np.zeros(samples.shape[0]) if samples.shape[1] == 0 else np.maximum(np.max(samples, axis=1) - inc, 0.0)
qei = lambda mean, cov, inc, z: 0.0 if len(mean) == 0 else float(sample_improvement(joint_samples(mean, cov, z), inc).mean())
