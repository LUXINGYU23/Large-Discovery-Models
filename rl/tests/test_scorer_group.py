import json

import pytest

from ldm_rl.cases.scorer import ScorerInfraError
from ldm_rl.reward.measured import check_conservation, close_group, reward_measured


def test_infra_recovery_preserves_receipts_and_conservation(tmp_path):
    snapshot = {"data_root": tmp_path, "run_id": "run", "snapshot_id": "snapshot",
                "group_id": "group", "selector_config": {},
                "scorer": {"runner": "sandbox", "image": "mapped"}}
    episodes = [{"episode_id": "e", "rollout_id": "r", "status": "ok",
                 "admission": [{"canonical_id": c, "reason": None} for c in "xyz"]}]
    calls = []

    def select(pool):
        calls.append("select")
        return pool

    def evaluate(candidate):
        calls.append(candidate)
        if candidate == "y":
            raise ScorerInfraError("offline")
        return {"status": "succeeded", "utility": 3.0}

    with pytest.raises(ScorerInfraError):
        close_group(snapshot, episodes, select=select, evaluate=evaluate, k=3, remaining=3)
    path = tmp_path / "groups/run/snapshot/group/close.json"
    state = json.loads(path.read_text())
    assert state["status"] == "pending" and state["Y_t"] == {"x": 3.0}
    assert state["receipts"] == {"x": {"status": "succeeded", "utility": 3.0},
                                 "y": {"status": "infra_error", "error": "ScorerInfraError: offline"},
                                 "z": {"status": "not_started"}}
    assert state["scorer"] == snapshot["scorer"]

    def resume(candidate):
        calls.append(candidate)
        return {"status": "succeeded", "utility": 4.0}

    close = close_group(snapshot, episodes, select=select, evaluate=resume, k=3, remaining=0)
    assert calls == ["select", "x", "y", "y", "z"]
    assert close.status == "complete" and close.Y_t == {"x": 3.0, "y": 4.0, "z": 4.0}
    rewards = reward_measured(episodes, close, utility="improvement_over_incumbent", incumbent=1.0)
    check_conservation(rewards, close)


def test_resume_does_not_retry_unknown_or_reclassify_it(tmp_path):
    snapshot = {"data_root": tmp_path, "run_id": "run", "snapshot_id": "snapshot",
                "group_id": "group", "selector_config": {}}
    episodes = [{"episode_id": "e", "rollout_id": "r", "status": "ok",
                 "admission": [{"canonical_id": c, "reason": None} for c in "xyz"]}]
    calls = []

    def first(c):
        calls.append(c)
        if c == "x":
            raise RuntimeError("unknown")
        raise ScorerInfraError("offline")

    with pytest.raises(ScorerInfraError):
        close_group(snapshot, episodes, select=lambda pool: pool, evaluate=first, k=3, remaining=3)

    def interrupt(c):
        calls.append(c)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        close_group(snapshot, episodes, select=lambda _: pytest.fail("selected again"),
                    evaluate=interrupt, k=3, remaining=3)
    close = close_group(snapshot, episodes, select=lambda _: pytest.fail("selected again"),
                        evaluate=lambda c: {"status": "succeeded", "utility": 1}, k=3, remaining=3)
    assert calls == ["x", "y", "y"]
    assert close.status == "pending"
    assert close.receipts["x"]["status"] == close.receipts["y"]["status"] == "unknown"
    assert close.receipts["z"]["status"] == "succeeded"
