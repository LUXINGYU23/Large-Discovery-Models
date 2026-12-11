"""Frozen reward record shared by all reward formulas (plan §14.1-14.2)."""
from __future__ import annotations

from dataclasses import make_dataclass
from typing import Literal

RewardType = Literal["qei_single", "qei_marginal", "measured_attribution"]
RewardStatus = Literal["ok", "gp_unavailable", "single_path_degenerate", "fully_covered", "no_measurement", "pending", "episode_not_ok"]
NULL_VALUE_STATUSES = frozenset({"gp_unavailable", "pending"})
Reward = make_dataclass("Reward", [
    ("episode_id", str), ("rollout_id", str | None), ("snapshot_id", str), ("group_id", str | None),
    ("type", RewardType), ("value", float | None), ("status", RewardStatus), ("n_mc", int),
    ("seed", int), ("utility", str), ("incumbent", float | None, None), ("y_std", float | None, None),
], namespace={"__module__": __name__})
