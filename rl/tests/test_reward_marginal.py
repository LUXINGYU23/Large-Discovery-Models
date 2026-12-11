"""Equation 6/7 candidate attribution, shared sampling and status checks."""

import numpy as np
import pytest

from ldm_rl.reward.qei import joint_samples, sample_improvement
from ldm_rl.reward.rewards import reward_marginal, reward_single


def snapshot():
    return {
        "snapshot_id": "case/run/r1", "group_id": "g", "incumbent": {"I_t": 0.0},
        "gp": {"available": True, "x_mean": [0.0], "x_scale": [1.0],
               "training_features": [[0.0], [1.0]], "alpha": [0.2, -0.2],
               "cholesky": [[1.1, 0.0], [0.4, 1.0]], "lengthscale": 1.0,
               "target_mean": 0.5, "target_scale": 2.0},
    }


def episode(name, ids=(), status="ok"):
    return {"episode_id": name, "rollout_id": name, "status": status,
            "admission": [{"canonical_id": candidate, "reason": None} for candidate in ids],
            "features_by_canonical_id": {"a": [0.2], "b": [0.8], "c": [1.8]}}


def test_identical_paths_are_fully_covered():
    rewards = reward_marginal(snapshot(), [episode("1", ["a", "b"]),
                                           episode("2", ["b", "a"])], n_mc=1000, seed=2)
    assert [(r.status, r.value) for r in rewards] == [("fully_covered", 0), ("fully_covered", 0)]
    assert rewards[0].incumbent == 0 and rewards[0].y_std == 2


def test_shared_samples_reduce_difference_variance():
    # Path 1 has one weak unique candidate; independent estimates of full and
    # remainder are dominated by noise from the same strong shared candidate.
    shared, independent = [], []
    mean, cov = np.array([1.0, -0.4]), np.eye(2)
    for seed in range(200):
        rng = np.random.default_rng(seed)
        full = joint_samples(mean, cov, rng.standard_normal((256, 2)))
        extra = joint_samples(mean[:1], cov[:1, :1], rng.standard_normal((256, 1)))
        full_value = sample_improvement(full, 0).mean()
        shared.append(full_value - sample_improvement(full[:, :1], 0).mean())
        independent.append(full_value - sample_improvement(extra, 0).mean())
    assert np.var(shared) < 0.1 * np.var(independent)


def test_single_path_and_excluded_infrastructure():
    ep = episode("1", ["a", "a", "b"])
    single = reward_single(snapshot(), ep, n_mc=3000, seed=9)
    marginal, = reward_marginal(snapshot(), [episode("0", status="infra_failure"), ep,
                                             episode("2", status="infra_failure")],
                                n_mc=3000, seed=9)
    assert marginal.status == "single_path_degenerate"
    assert marginal.value == pytest.approx(single.value, abs=1e-15)


def test_admission_and_empty_paths():
    ep = episode("1", ["a", "a"])
    ep["admission"] += [{"canonical_id": "b", "reason": "already_measured"},
                        {"canonical_id": None, "reason": "invalid"}]
    assert reward_single(snapshot(), ep, n_mc=1000, seed=8).value == reward_single(
        snapshot(), episode("1", ["a"]), n_mc=1000, seed=8).value
    empty = episode("empty")
    assert reward_single(snapshot(), empty, n_mc=100, seed=1).value == 0
    rewards = reward_marginal(snapshot(), [empty, episode("2", ["a"])], n_mc=100, seed=1)
    assert rewards[0].value == 0 and rewards[0].status == "ok"
    assert reward_marginal(snapshot(), [empty], n_mc=100, seed=1)[0].status == "single_path_degenerate"


def test_failure_and_unavailable_gp():
    s = snapshot()
    s["failure_reward"] = -2.0
    policy = episode("policy", status="policy_failure")
    infra = episode("infra", status="infra_failure")
    for reward_fn in (lambda ep: reward_single(s, ep, n_mc=10, seed=3),
                      lambda ep: reward_marginal(s, [ep], n_mc=10, seed=3)[0]):
        assert (reward_fn(policy).status, reward_fn(policy).value) == ("episode_not_ok", -2)
    assert reward_single(s, infra, n_mc=10, seed=3) is None
    assert reward_marginal(s, [infra], n_mc=10, seed=3) == []
    combined = reward_marginal(s, [infra, policy, infra], n_mc=10, seed=3)
    assert [(r.episode_id, r.status, r.value) for r in combined] == [("policy", "episode_not_ok", -2)]
    s["gp"] = {"available": False}
    for reward in (reward_single(s, episode("ok", ["a"]), n_mc=10, seed=3),
                   reward_marginal(s, [episode("ok", ["a"])], n_mc=10, seed=3)[0]):
        assert (reward.status, reward.value) == ("gp_unavailable", None)
        assert reward.n_mc == 10 and reward.seed == 3


def test_marginal_draws_pool_once_and_reuses_columns(monkeypatch):
    import ldm_rl.reward.rewards as rewards_module

    draws = []
    samples = np.array([[3.0, 1.0], [0.0, 2.0], [1.0, -1.0]])

    def draw(snapshot, ids, features, n_mc, seed):
        draws.append(ids)
        return samples

    monkeypatch.setattr(rewards_module, "_draw", draw)
    result = reward_marginal(snapshot(), [episode("1", ["a"]), episode("2", ["b"])],
                             n_mc=3, seed=1)
    assert draws == [["a", "b"]]
    assert result[0].value == pytest.approx((2 + 0 + 1) / 3)
    assert result[1].value == pytest.approx((0 + 2 + 0) / 3)


def test_tiny_duplicate_covariance_has_zero_marginal_reward(monkeypatch):
    import ldm_rl.reward.rewards as rewards_module

    variance = 2.0**-60
    monkeypatch.setattr(rewards_module, "gp_joint", lambda gp, features: (
        np.zeros(2), np.full((2, 2), variance)
    ))
    monkeypatch.setattr(rewards_module.np.random, "default_rng", lambda seed: type(
        "FixedRng", (), {"standard_normal": lambda self, shape: np.array([[0.0, 1.0]])}
    )())
    result = reward_marginal(snapshot(), [episode("1", ["a"]), episode("2", ["b"])],
                             n_mc=1, seed=1)
    assert [reward.value for reward in result] == [0.0, 0.0]
