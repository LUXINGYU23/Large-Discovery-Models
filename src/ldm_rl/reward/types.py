"""Frozen reward record shared by all reward formulas (plan §14.1-14.2). Change only via Lead."""

from __future__ import annotations

import fcntl
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

RewardType = Literal["qei_single", "qei_marginal", "measured_attribution"]
RewardStatus = Literal[
    "ok",
    "gp_unavailable",
    "single_path_degenerate",
    "fully_covered",
    "no_measurement",
    "pending",
    "episode_not_ok",
]
# value must be None exactly for these statuses; None is never read as 0.
NULL_VALUE_STATUSES = frozenset({"gp_unavailable", "pending"})


@dataclass
class Reward:
    episode_id: str
    rollout_id: str | None
    snapshot_id: str
    group_id: str | None
    type: RewardType
    value: float | None
    status: RewardStatus
    n_mc: int
    seed: int
    utility: str
    # scale of the snapshot, so D2 can normalise within a snapshot (plan §14.5)
    incumbent: float | None = None
    y_std: float | None = None


def append_rewards(path: Path, rewards: list[Reward]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with path.open("a", encoding="utf-8") as fh:
            for r in rewards:
                fh.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
