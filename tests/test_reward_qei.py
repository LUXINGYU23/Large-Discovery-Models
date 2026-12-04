"""Numerical checks and comparison with the upstream LDM surrogate."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
from discovery_suite import posterior
from discovery_suite.features import ScienceEncoder
from discovery_suite.selection import ScienceGPSelector
from ldm_tts.optimization.gp import RBFGPSurrogate
from ldm_tts.optimization.records import BOObservation

from ldm_rl.reward.gp_joint import gp_joint
from ldm_rl.reward.qei import joint_samples, qei


def assert_duplicate_query_covariance(gp, queries):
    _, cov = gp_joint(gp, queries)
    assert cov[0, 1] == cov[0, 0]


@pytest.mark.parametrize("direction", ["maximize", "minimize"])
def test_matches_official_gp_and_detects_wrong_lengthscale(direction, monkeypatch):
    monkeypatch.setattr(posterior, "case_metadata", lambda case_id: {"metric": "score", "direction": direction})
    encoder = ScienceEncoder("D070")
    y = [2.0, 1.3, 3.2, 2.4]
    observations = []
    for i, score in enumerate(y):
        candidate_id = str(i)
        payload = json.dumps({"rings": [[10 + 30 * i, 2 + i, 0.4, -1, -1]],
                              "shapes": [], "asymmetries": []})
        candidate = SimpleNamespace(candidate_id=candidate_id, payload=payload, metadata={})
        observations.append(SimpleNamespace(candidate_id=candidate_id, candidate=candidate,
                                            metrics={"score": score},
                                            evaluation=SimpleNamespace(succeeded=True)))
    snapshot = posterior.posterior_snapshot("D070", observations)
    selector = ScienceGPSelector(objective_name="score", direction=direction,
                                 dimension=encoder.dimension, feature_version=encoder.version,
                                 pool_size=1, seed=0)
    selector.fit([BOObservation.from_observation(o, objective_names=("score",),
                                                 feature=encoder.encode(o.candidate))
                  for o in observations])
    gp = selector.gp
    assert isinstance(gp, RBFGPSurrogate)
    assert gp.ready
    assert snapshot["available"] and snapshot["training_count"] == len(observations)
    queries = np.array([encoder.encode(o.candidate).values for o in observations[:3]])
    reference = [gp.predict_record(str(i), row) for i, row in enumerate(queries)]
    expected_mean = [prediction.scalar_mean for prediction in reference]
    expected_variance = np.square([prediction.scalar_std for prediction in reference])
    mean, cov = gp_joint(snapshot, queries)
    np.testing.assert_allclose(mean, expected_mean, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.diag(cov), expected_variance, rtol=1e-12, atol=1e-12)
    duplicate_queries = np.repeat(queries[:1], 2, axis=0)
    assert_duplicate_query_covariance(snapshot, duplicate_queries)

    real_gp_joint = gp_joint

    def diagonal_only(gp, features):
        mean, covariance = real_gp_joint(gp, features)
        return mean, np.diag(np.diag(covariance))

    with monkeypatch.context() as patch:
        patch.setitem(globals(), "gp_joint", diagonal_only)
        with pytest.raises(AssertionError):
            assert_duplicate_query_covariance(snapshot, duplicate_queries)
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
    assert duplicate == pytest.approx(single, abs=0.01)
    samples = joint_samples([0.2, 0.2], [[1.0, 1.0], [1.0, 1.0]], z)
    np.testing.assert_array_equal(samples[:, 0], samples[:, 1])
    assert qei([-10, -20], np.eye(2), 0, np.zeros((10, 2))) == 0


def test_duplicate_queries_preserve_variance_floor():
    gp = {"available": True, "x_mean": [0.0], "x_scale": [1.0],
          "training_features": [[0.0]], "alpha": [0.0], "cholesky": [[1.0]],
          "lengthscale": 1.0, "target_mean": 0.0, "target_scale": 1.0}
    assert_duplicate_query_covariance(gp, [[0.0], [0.0]])
