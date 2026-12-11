"""Single-trajectory and shared-sample marginal qEI rewards."""

from collections import Counter

import numpy as np

from ldm_rl.reward.gp_joint import gp_joint
from ldm_rl.reward.qei import joint_samples, sample_improvement
from ldm_rl.reward.types import Reward


def _ids(ep):
    return [] if ep["status"] != "ok" else list(dict.fromkeys(r["canonical_id"] for r in ep["admission"] if r["canonical_id"] is not None and not r.get("reason")))


def _record(snapshot, ep, kind, value, status, n_mc, seed):
    gp, inc = snapshot.get("gp"), snapshot.get("incumbent")
    return Reward(ep["episode_id"], ep.get("rollout_id"), snapshot["snapshot_id"], snapshot.get("group_id"),
                  kind, value, status, n_mc, seed, snapshot.get("utility", "improvement_over_incumbent"),
                  None if inc is None else inc["I_t"], None if gp is None else gp.get("target_scale"))


def _early(snapshot, ep, kind, n_mc, seed):
    if ep["status"] == "policy_failure":
        return _record(snapshot, ep, kind, snapshot.get("failure_reward", 0.0), "episode_not_ok", n_mc, seed)
    if not snapshot.get("gp") or not snapshot["gp"]["available"]:
        return _record(snapshot, ep, kind, None, "gp_unavailable", n_mc, seed)
    return None


def _draw(snapshot, ids, features, n_mc, seed):
    mean, cov = gp_joint(snapshot["gp"], [features[cid] for cid in ids])
    return joint_samples(mean, cov, np.random.default_rng(seed).standard_normal((n_mc, len(ids))))


def reward_single(snapshot, ep, *, n_mc, seed) -> Reward | None:
    if n_mc < 1:
        raise ValueError("n_mc must be positive")
    if ep["status"] == "infra_failure":
        return None
    if (early := _early(snapshot, ep, "qei_single", n_mc, seed)) is not None:
        return early
    if not (ids := _ids(ep)):
        return _record(snapshot, ep, "qei_single", 0.0, "ok", n_mc, seed)
    val = float(sample_improvement(_draw(snapshot, ids, ep["features_by_canonical_id"], n_mc, seed), snapshot["incumbent"]["I_t"]).mean())
    return _record(snapshot, ep, "qei_single", val, "ok", n_mc, seed)


def reward_marginal(snapshot, eps, *, n_mc, seed) -> list[Reward]:
    """Compute equation 7 in O(n_mc * (|pool| + m)) using top-2 owner partitioning."""
    if n_mc < 1:
        raise ValueError("n_mc must be positive")
    eps = [ep for ep in eps if ep["status"] != "infra_failure"]
    ids_by_ep = [_ids(ep) for ep in eps]
    pool = list(dict.fromkeys(cid for ids in ids_by_ep for cid in ids))
    early, n_eps = [_early(snapshot, ep, "qei_marginal", n_mc, seed) for ep in eps], len(eps)
    if not pool or all(r is not None for r in early):
        return [r if r is not None else _record(snapshot, ep, "qei_marginal", 0.0, "single_path_degenerate" if n_eps == 1 else "ok", n_mc, seed)
                for ep, r in zip(eps, early)]
    feats = {cid: ep["features_by_canonical_id"][cid] for ep, ids in zip(eps, ids_by_ep) for cid in ids}
    samples, inc = _draw(snapshot, pool, feats, n_mc, seed), snapshot["incumbent"]["I_t"]
    col_of, freq = {cid: i for i, cid in enumerate(pool)}, Counter(cid for ids in ids_by_ep for cid in ids)
    shared = [col_of[cid] for cid in pool if freq[cid] > 1]
    uniq = [[col_of[cid] for cid in ids if freq[cid] == 1] for ids in ids_by_ep]
    active = [i for i, cols in enumerate(uniq) if cols and early[i] is None]
    n_rows, k = samples.shape[0], len(active)
    owner_max = np.full((n_rows, k + 1), -np.inf, dtype=float)
    if shared:
        owner_max[:, 0] = np.max(samples[:, shared], axis=1)
    for slot, ep_i in enumerate(active, start=1):
        cols = uniq[ep_i]
        owner_max[:, slot] = samples[:, cols[0]] if len(cols) == 1 else np.max(samples[:, cols], axis=1)
    rows = np.arange(n_rows)
    best = np.argmax(owner_max, axis=1)
    full_imp = np.maximum(owner_max[rows, best] - inc, 0.0)
    owner_max[rows, best] = -np.inf
    slot_means = np.bincount(best, weights=full_imp - np.maximum(np.max(owner_max, axis=1) - inc, 0.0), minlength=k + 1) / n_rows
    slot_of = {ep_i: slot for slot, ep_i in enumerate(active, start=1)}
    return [res if res is not None else _record(snapshot, ep, "qei_marginal", float(slot_means[slot_of[i]]) if i in slot_of else 0.0,
                                                "single_path_degenerate" if n_eps == 1 else ("fully_covered" if ids and i not in slot_of else "ok"), n_mc, seed)
            for i, (ep, ids, res) in enumerate(zip(eps, ids_by_ep, early))]
