"""Measured attribution and group closure (plan equations 8–10).

Episodes are mappings with episode_id, rollout_id, status and admission, where
an admitted position has canonical_id and reason=None. The close snapshot is a
mapping with data_root, run_id, snapshot_id, group_id and selector_config; it
may also contain failure_reward (default 0) and y_std.

select receives the ordered list of canonical IDs and returns selected IDs.
evaluate receives an ID and returns a history-shaped private receipt with
status and, for a successful measurement, utility on the maximization scale.
A caller adapting CaseAdapter's public/private pair must supply that utility.
close.json is private: it includes complete receipts, including error text.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ldm_rl.cases.scorer import ScorerInfraError

from .types import Reward


@dataclass
class GroupClose:
    run_id: str
    snapshot_id: str
    group_id: str
    C_t: list[str]
    X_t: list[str]
    selector_config: dict
    receipts: dict[str, dict] = field(default_factory=dict)
    Y_t: dict[str, float] = field(default_factory=dict)
    status: str = "pending"
    failure_reward: float = 0.0
    y_std: float | None = None
    scorer: dict | None = None


def _positions(ep: dict) -> list[str]:
    if ep["status"] != "ok":
        return []
    return [
        position["canonical_id"]
        for position in ep["admission"]
        if position.get("canonical_id") is not None and position.get("reason") is None
    ]


def _phi(value: float, utility: str, incumbent: float | None) -> float:
    if utility == "improvement_over_incumbent":
        if incumbent is None:
            raise ValueError("improvement_over_incumbent requires an incumbent")
        return max(float(value) - incumbent, 0.0)
    raise ValueError(f"unknown utility: {utility}")


def close_group(
    snapshot: dict,
    eps: list[dict],
    *,
    select: Callable[[list[str]], list[str]],
    evaluate: Callable[[str], dict],
    k: int,
    remaining: int,
) -> GroupClose:
    """Close a group, resuming only explicitly recorded infrastructure failures.

    An interrupted call leaves unreturned evaluations marked unknown. Resolving
    or retrying an unknown result is a human decision, not an automatic retry.
    """
    path = (
        Path(snapshot["data_root"]) / "groups" / snapshot["run_id"]
        / snapshot["snapshot_id"] / snapshot["group_id"] / "close.json"
    )
    existing = path.exists()
    if existing:
        close = GroupClose(**json.loads(path.read_text(encoding="utf-8")))
    else:
        close = GroupClose(
            run_id=snapshot["run_id"], snapshot_id=snapshot["snapshot_id"],
            group_id=snapshot["group_id"], C_t=list(dict.fromkeys(
                candidate for ep in eps for candidate in _positions(ep)
            )), X_t=[], selector_config=snapshot["selector_config"],
            failure_reward=snapshot.get("failure_reward", 0.0), y_std=snapshot.get("y_std"),
            scorer=snapshot.get("scorer"),
        )

    def save() -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(asdict(close), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)

    if existing:
        if close.status != "pending" or not any(
            close.receipts.get(candidate, {}).get("status") in ("infra_error", "not_started")
            for candidate in close.X_t
        ):
            return close
        candidates = [candidate for candidate in close.X_t
                      if close.receipts.get(candidate, {}).get("status") in ("infra_error", "not_started")]
    else:
        if remaining < k:
            close.status = "insufficient_budget"
            save()
            return close
        close.X_t = list(select(close.C_t))
        if len(close.X_t) > k or len(set(close.X_t)) != len(close.X_t) or set(close.X_t) - set(close.C_t):
            raise ValueError("selector must return at most k distinct candidates from the pool")
        close.receipts = {candidate: {"status": "unknown"} for candidate in close.X_t}
        save()
        candidates = close.X_t
    for candidate in candidates:
        if existing:
            close.receipts[candidate] = {"status": "unknown"}
            save()
        try:
            receipt = evaluate(candidate)
        except ScorerInfraError as exc:
            close.receipts[candidate] = {"status": "infra_error", "error": f"{type(exc).__name__}: {exc}"}
            for later in close.X_t[close.X_t.index(candidate) + 1:]:
                if not existing and close.receipts.get(later) == {"status": "unknown"}:
                    close.receipts[later] = {"status": "not_started"}
            save()
            raise
        except Exception as exc:  # noqa: BLE001 - all evaluator errors leave the outcome unknown
            receipt = {"status": "unknown", "error": f"{type(exc).__name__}: {exc}"}
        close.receipts[candidate] = receipt
        if receipt["status"] in ("ok", "succeeded"):
            close.Y_t[candidate] = float(receipt["utility"])
        save()
    if all(receipt["status"] not in ("unknown", "pending", "infra_error", "not_started") for receipt in close.receipts.values()):
        close.status = "complete"
    save()
    return close


def reward_measured(
    eps: list[dict], close: GroupClose, *, utility: str, incumbent: float | None
) -> list[Reward]:
    """Compute position-weighted rewards and check conservation once settled."""
    positions = [_positions(ep) for ep in eps]
    counts = Counter(candidate for path in positions for candidate in path)
    missing = close.Y_t.keys() - counts.keys()
    if missing:
        raise ValueError(f"measured candidates without admitted positions: {sorted(missing)}")

    if utility != "improvement_over_incumbent":
        raise ValueError(f"unknown utility: {utility}")
    rewards = []
    for ep, path in zip(eps, positions, strict=True):
        if ep["status"] == "infra_failure":
            continue
        if ep["status"] == "policy_failure":
            status, value = "episode_not_ok", close.failure_reward
        elif close.status != "complete":
            status, value = "pending", None
        elif not any(candidate in close.Y_t for candidate in path):
            status, value = "no_measurement", 0.0
        else:
            status = "ok"
            value = sum(_phi(close.Y_t[candidate], utility, incumbent) / counts[candidate]
                        for candidate in path if candidate in close.Y_t)
        rewards.append(Reward(
            episode_id=ep["episode_id"], rollout_id=ep["rollout_id"],
            snapshot_id=close.snapshot_id, group_id=close.group_id,
            type="measured_attribution", value=value, status=status, n_mc=0, seed=0,
            utility=utility, incumbent=incumbent, y_std=close.y_std,
        ))
    if close.status == "complete":
        check_conservation(rewards, close)
    return rewards


def check_conservation(rewards: list[Reward], close: GroupClose) -> None:
    """Check equation 10 on equation 9 rewards, excluding policy failure penalties."""
    measured = [reward for reward in rewards if reward.type == "measured_attribution"]
    if close.status != "complete" or any(reward.status == "pending" for reward in measured):
        raise ValueError("cannot check conservation while receipts are pending")
    missing = close.Y_t.keys() - set(close.C_t)
    if missing:
        raise ValueError(f"measured candidates without admitted positions: {sorted(missing)}")
    attributed = [reward for reward in measured if reward.status in ("ok", "no_measurement")]
    if not attributed:
        if close.Y_t:
            raise ValueError("measured candidates without rewarded episodes")
        return
    expected = math.fsum(_phi(value, attributed[0].utility, attributed[0].incumbent)
                         for value in close.Y_t.values())
    actual = math.fsum(reward.value for reward in attributed)
    if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f"measured reward conservation failed: difference {actual - expected}")
