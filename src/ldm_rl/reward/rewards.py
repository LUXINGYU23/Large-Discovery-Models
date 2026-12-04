"""Single-trajectory and shared-sample marginal qEI rewards."""

import numpy as np

from ldm_rl.reward.gp_joint import gp_joint
from ldm_rl.reward.qei import joint_samples, sample_improvement
from ldm_rl.reward.types import Reward


def _ids(ep):
    if ep["status"] != "ok":
        return []
    return list(dict.fromkeys(
        row["canonical_id"] for row in ep["admission"]
        if row["canonical_id"] is not None and not row.get("reason")
    ))


def _record(snapshot, ep, kind, value, status, n_mc, seed):
    gp = snapshot.get("gp")
    incumbent = snapshot.get("incumbent")
    return Reward(
        episode_id=ep["episode_id"], rollout_id=ep.get("rollout_id"),
        snapshot_id=snapshot["snapshot_id"], group_id=snapshot.get("group_id"),
        type=kind, value=value, status=status, n_mc=n_mc, seed=seed,
        utility=snapshot.get("utility", "improvement_over_incumbent"),
        incumbent=None if incumbent is None else incumbent["I_t"],
        y_std=None if gp is None else gp.get("target_scale"),
    )


def _early(snapshot, ep, kind, n_mc, seed):
    if ep["status"] == "policy_failure":
        return _record(snapshot, ep, kind, snapshot.get("failure_reward", 0.0),
                       "episode_not_ok", n_mc, seed)
    if not snapshot.get("gp") or not snapshot["gp"]["available"]:
        return _record(snapshot, ep, kind, None, "gp_unavailable", n_mc, seed)
    return None


def _draw(snapshot, ids, features, n_mc, seed):
    mean, cov = gp_joint(snapshot["gp"], [features[candidate_id] for candidate_id in ids])
    z = np.random.default_rng(seed).standard_normal((n_mc, len(ids)))
    return joint_samples(mean, cov, z)


def reward_single(snapshot, ep, *, n_mc, seed) -> Reward | None:
    """Compute equation 6 for one episode.

    snapshot is {snapshot_id, group_id, gp, incumbent: {I_t}, utility,
    failure_reward}; group_id, utility and failure_reward are optional. gp is
    the posterior_snapshot output. An episode is {episode_id, rollout_id,
    status, admission: [{canonical_id, reason}], features_by_canonical_id:
    {id: raw feature vector}}. Passed admissions have an ID and no reason;
    already_measured and other rejected positions are excluded. Policy failures
    receive failure_reward (default 0); infrastructure failures return None,
    so the caller does not write a reward row for them.
    """
    if n_mc < 1:
        raise ValueError("n_mc must be positive")
    if ep["status"] == "infra_failure":
        return None
    early = _early(snapshot, ep, "qei_single", n_mc, seed)
    if early is not None:
        return early
    ids = _ids(ep)
    if not ids:
        return _record(snapshot, ep, "qei_single", 0.0, "ok", n_mc, seed)
    samples = _draw(snapshot, ids, ep["features_by_canonical_id"], n_mc, seed)
    value = float(sample_improvement(samples, snapshot["incumbent"]["I_t"]).mean())
    return _record(snapshot, ep, "qei_single", value, "ok", n_mc, seed)


def reward_marginal(snapshot, eps, *, n_mc, seed) -> list[Reward]:
    """Compute equation 7 using one joint draw for the deduplicated group.

    snapshot and episodes use reward_single's schema. Removing a path removes
    only candidates absent from every other path. Infrastructure failures are
    omitted from the returned rows and actual group size; policy failures remain
    empty paths. Returned rows follow the order of non-infrastructure episodes.
    """
    if n_mc < 1:
        raise ValueError("n_mc must be positive")
    eps = [ep for ep in eps if ep["status"] != "infra_failure"]
    ids_by_ep = [_ids(ep) for ep in eps]
    pool = list(dict.fromkeys(candidate_id for ids in ids_by_ep for candidate_id in ids))
    early = [_early(snapshot, ep, "qei_marginal", n_mc, seed) for ep in eps]
    group_size = len(eps)
    if not pool or all(result is not None for result in early):
        return [result if result is not None else _record(
            snapshot, ep, "qei_marginal", 0.0,
            "single_path_degenerate" if group_size == 1 else "ok", n_mc, seed,
        ) for ep, result in zip(eps, early)]
    features = {}
    for ep, ids in zip(eps, ids_by_ep):
        for candidate_id in ids:
            features.setdefault(candidate_id, ep["features_by_canonical_id"][candidate_id])
    samples = _draw(snapshot, pool, features, n_mc, seed)
    incumbent = snapshot["incumbent"]["I_t"]
    full = sample_improvement(samples, incumbent)
    rewards = []
    for i, (ep, ids, result) in enumerate(zip(eps, ids_by_ep, early)):
        if result is not None:
            rewards.append(result)
            continue
        other_ids = {candidate_id for j, path in enumerate(ids_by_ep) if j != i for candidate_id in path}
        remaining = [j for j, candidate_id in enumerate(pool) if candidate_id in other_ids]
        value = float((full - sample_improvement(samples[:, remaining], incumbent)).mean())
        if group_size == 1:
            status = "single_path_degenerate"
        elif ids and set(ids).issubset(other_ids):
            status = "fully_covered"
        else:
            status = "ok"
        rewards.append(_record(snapshot, ep, "qei_marginal", value, status, n_mc, seed))
    return rewards
