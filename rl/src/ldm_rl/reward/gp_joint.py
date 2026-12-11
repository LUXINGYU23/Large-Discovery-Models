"""Reconstruct the joint latent posterior from a DS posterior_snapshot."""

import numpy as np

from ldm_rl.cases.gp import kernel_matrix


def gp_joint(gp: dict, features) -> tuple[np.ndarray, np.ndarray]:
    """Return mean and covariance of latent utility for rows of raw features.

    DS ScienceGPSelector applies the direction sign *before* GP fitting, so
    target_mean and alpha in its snapshot are already on the utility scale.
    The saved Cholesky includes observation noise and fitting jitter; no noise
    is added at query points. Match the upstream 1e-9 marginal variance floor.
    """
    if not gp["available"]:
        raise ValueError("joint posterior requires an available GP")
    x = np.asarray(features, dtype=float)
    xz = (x - np.asarray(gp["x_mean"])) / np.asarray(gp["x_scale"])
    train = np.asarray(gp["training_features"])
    spec = gp.get("kernel") or {"type": "rbf", "lengthscale": gp["lengthscale"]}
    cross = kernel_matrix(xz, train, spec)
    projected = np.linalg.solve(np.asarray(gp["cholesky"]), cross.T)
    mean = gp["target_mean"] + (cross @ np.asarray(gp["alpha"])) * gp["target_scale"]
    cov_z = kernel_matrix(xz, xz, spec) - projected.T @ projected
    diagonal = np.diag_indices_from(cov_z)
    cov_z[diagonal] = np.maximum(cov_z[diagonal], 1.0e-9)
    # Identical query features represent the same latent variable, including
    # when the upstream marginal variance floor is active.
    identical = np.all(xz[:, None, :] == xz[None, :, :], axis=2)
    cov_z = np.where(identical, np.diag(cov_z)[:, None], cov_z)
    return mean, cov_z * gp["target_scale"] ** 2
