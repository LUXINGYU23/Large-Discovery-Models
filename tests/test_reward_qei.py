"""Numerical checks and comparison with the upstream LDM surrogate."""

import ast
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ldm_rl.reward.gp_joint import gp_joint
from ldm_rl.reward.qei import qei


def _upstream_gp():
    # Unmodified origin/main gp.py (3580273b); only its unrelated LDM imports
    # are replaced with small record/acquisition adapters for this test.
    path = Path(__file__).parent / "fixtures/reward/upstream_gp.py.txt"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [
        node for node in tree.body
        if not (isinstance(node, ast.ImportFrom) and (node.module or "").startswith("ldm_tts"))
    ]
    record = SimpleNamespace(scalar=lambda candidate_id, **kw: SimpleNamespace(**kw))
    acquisition = SimpleNamespace(score=lambda mean, std: 0.0)
    namespace = {"BOPrediction": record, "make_acquisition": lambda *args, **kw: acquisition}
    exec(compile(tree, str(path), "exec"), namespace)  # noqa: S102
    return namespace["RBFGPSurrogate"]


def _snapshot(gp, direction):
    return {
        "available": True, "direction": direction,
        "x_mean": gp.x_mean.tolist(), "x_scale": gp.x_std.tolist(),
        "training_features": gp.Xz.tolist(), "alpha": gp.alpha.tolist(),
        "cholesky": gp.L.tolist(), "lengthscale": gp.lengthscale,
        "target_mean": gp.y_mean, "target_scale": gp.y_std,
    }


@pytest.mark.parametrize("direction,sign", [("maximize", 1), ("minimize", -1)])
def test_matches_official_gp_and_detects_wrong_lengthscale(direction, sign):
    x = [[0.0, 0.3], [0.4, 0.3], [1.0, 0.5], [0.7, 0.9]]
    y = [2.0, 1.3, 3.2, 2.4]
    observations = [
        SimpleNamespace(objectives=(sign * score,), feature=object(), feature_vector=vector,
                        scalar_score=sign * score)
        for vector, score in zip(x, y)
    ]
    gp = _upstream_gp()(observations, lengthscale=math.sqrt(2), feature_scale_floor=0.2)
    assert gp.ready
    queries = np.array([[0.1, 0.5], [0.5, 0.2], [0.9, 0.7]])
    reference = [gp.predict_record(str(i), row) for i, row in enumerate(queries)]
    expected_mean = [prediction.mean for prediction in reference]
    expected_variance = np.square([prediction.std for prediction in reference])
    snapshot = _snapshot(gp, direction)
    mean, cov = gp_joint(snapshot, queries)
    np.testing.assert_allclose(mean, expected_mean, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.diag(cov), expected_variance, rtol=1e-12, atol=1e-12)
    snapshot["lengthscale"] *= 1.7
    wrong_mean, wrong_cov = gp_joint(snapshot, queries)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(wrong_mean, expected_mean, rtol=1e-12, atol=1e-12)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(np.diag(wrong_cov), expected_variance, rtol=1e-12, atol=1e-12)


def test_qei_single_analytic_ei():
    mean, std, incumbent = 0.3, 1.2, 0.5
    d = (mean - incumbent) / std
    phi = math.exp(-d * d / 2) / math.sqrt(2 * math.pi)
    cdf = (1 + math.erf(d / math.sqrt(2))) / 2
    expected = (mean - incumbent) * cdf + std * phi
    z = np.random.default_rng(4).standard_normal((400_000, 1))
    assert qei([mean], [[std**2]], incumbent, z) == pytest.approx(expected, abs=0.004)


def test_qei_two_independent_against_integral():
    # E[max(X,Y,0)] = integral_0^infinity [1 - Phi(x-mu1) Phi(x-mu2)] dx.
    mu = [0.3, -0.2]
    xs = np.linspace(0, 8, 20_001)
    normal_cdf = lambda x: (1 + math.erf(x / math.sqrt(2))) / 2
    survival = np.array([1 - normal_cdf(x - mu[0]) * normal_cdf(x - mu[1]) for x in xs])
    expected = np.trapezoid(survival, xs) if hasattr(np, "trapezoid") else np.trapz(survival, xs)
    z = np.random.default_rng(7).standard_normal((400_000, 2))
    assert qei(mu, np.eye(2), 0, z) == pytest.approx(expected, abs=0.004)


def test_duplicate_and_negative_improvements():
    z = np.random.default_rng(12).standard_normal((100_000, 2))
    single = qei([0.2], [[1.0]], 0.0, z[:, :1])
    duplicate = qei([0.2, 0.2], [[1.0, 1.0], [1.0, 1.0]], 0.0, z)
    assert duplicate == pytest.approx(single, abs=2e-6)
    assert qei([-10, -20], np.eye(2), 0, np.zeros((10, 2))) == 0
