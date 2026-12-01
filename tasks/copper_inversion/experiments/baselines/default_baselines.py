"""Fixed-default wrappers for basic geometric baselines (REF3).

Kept outside ``tasks/copper_inversion/v2/baselines.py`` so the candidate-visible
pilot ``v2/baselines.py`` module stays byte-for-byte identical to the pilot release.
"""

import numpy as np
from scipy.spatial import cKDTree

from ...v2.baselines import (
    _binary_observations,
    _enforce_legal,
    _grid_centers,
    deterministic,
    ellipsoid_fit,
    layered_horizon,
)
from ...v2.contract import validate

DEFAULT_Z_STRETCH = 2.0


def stretched_nearest_class_default(problem, budget=None, seed=0):
    """Default stretched nearest-class solver: fixed z_stretch=2.0 and native sign (dp < dn), no CV."""
    del budget, seed
    validate(problem)
    xyz = _grid_centers(problem)
    feasible = problem["domain_mask"] & ~problem["forbidden_mask"]
    pts, lab = _binary_observations(problem)
    if not lab.any():
        center = np.asarray(problem["origin"]) + 0.5 * np.asarray(problem["shape"]) * problem["spacing"]
        rank = -np.linalg.norm(xyz - center, axis=-1)
        return _enforce_legal(problem, np.zeros(tuple(problem["shape"]), bool), rank)
    sc = np.array([1.0, 1.0, DEFAULT_Z_STRETCH])
    G = xyz[feasible] * sc
    X = pts * sc
    dp = cKDTree(X[lab]).query(G)[0]
    if (~lab).any():
        dn = cKDTree(X[~lab]).query(G)[0]
        score_f = (dn - dp) / (dn + dp + 1e-9)
    else:
        score_f = np.ones(len(G), dtype=float) - 1e-4 * dp
    rank = np.full(tuple(problem["shape"]), -np.inf, dtype=float)
    rank[feasible] = score_f
    mask = (rank > 0.0) & feasible
    return _enforce_legal(problem, mask, rank)


initial_default = deterministic
layered_horizon_default = layered_horizon
ellipsoid_fit_default = ellipsoid_fit

DEFAULT_BASIC_SOLVERS = {
    "initial_default": initial_default,
    "stretched_nearest_class_default": stretched_nearest_class_default,
    "layered_horizon_default": layered_horizon_default,
    "ellipsoid_fit_default": ellipsoid_fit_default,
}
