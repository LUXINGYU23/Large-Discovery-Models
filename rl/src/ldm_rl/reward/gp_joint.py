"""Reconstruct the joint latent posterior from a DS posterior_snapshot."""
from collections import defaultdict

import numpy as np

from ldm_rl.cases.gp import kernel_matrix


def gp_joint(gp: dict, features) -> tuple[np.ndarray, np.ndarray]:
    """Return mean and covariance of latent utility for rows of raw features."""
    if not gp["available"]:
        raise ValueError("joint posterior requires an available GP")
    xz = (np.asarray(features, dtype=float) - np.asarray(gp["x_mean"], dtype=float)) / np.asarray(gp["x_scale"], dtype=float)
    spec = gp.get("kernel") or {"type": "rbf", "lengthscale": gp["lengthscale"]}
    cross = kernel_matrix(xz, np.asarray(gp["training_features"], dtype=float), spec)
    projected = gp["_l_inv"] @ cross.T if gp.get("_l_inv") is not None else np.linalg.solve(np.asarray(gp["cholesky"], dtype=float), cross.T)
    target_scale = float(gp["target_scale"])
    mean = float(gp["target_mean"]) + (cross @ np.asarray(gp["alpha"], dtype=float)) * target_scale
    cov_z = kernel_matrix(xz, xz, spec) - projected.T @ projected
    cov_z = 0.5 * (cov_z + cov_z.T)
    diag = np.maximum(np.diag(cov_z), 1.0e-9)
    np.fill_diagonal(cov_z, diag)
    groups, xz_norm = defaultdict(list), np.ascontiguousarray(xz + 0.0)
    for idx, row in enumerate(xz_norm):
        if np.isfinite(row).all():
            groups[row.tobytes()].append(idx)
    for idxs in groups.values():
        if len(idxs) > 1:
            ix = np.asarray(idxs)
            cov_z[ix[:, None], ix[None, :]] = diag[idxs[0]]
    return mean, cov_z * (target_scale * target_scale)
