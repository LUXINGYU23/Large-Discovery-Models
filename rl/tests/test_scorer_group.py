import json
from concurrent.futures import ThreadPoolExecutor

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
    assert state["status"] == "pending" and state["Y_t"] == {"x": 3.0, "z": 3.0}
    assert state["receipts"] == {"x": {"status": "succeeded", "utility": 3.0},
                                 "y": {"status": "infra_error", "error": "ScorerInfraError: offline"},
                                 "z": {"status": "succeeded", "utility": 3.0}}
    assert state["scorer"] == snapshot["scorer"]

    def resume(candidate):
        calls.append(candidate)
        return {"status": "succeeded", "utility": 4.0}

    close = close_group(snapshot, episodes, select=select, evaluate=resume, k=3, remaining=0)
    assert calls == ["select", "x", "y", "z", "y"]
    assert close.status == "complete" and close.Y_t == {"x": 3.0, "y": 4.0, "z": 3.0}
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
    assert calls == ["x", "y", "z", "y"]
    assert close.status == "pending"
    assert close.receipts["x"]["status"] == close.receipts["y"]["status"] == "unknown"
    assert close.receipts["z"]["status"] == "succeeded"


def test_parallel_results_are_saved_before_reraising_first_infra_error(tmp_path):
    snapshot = {"data_root": tmp_path, "run_id": "run", "snapshot_id": "snapshot",
                "group_id": "group", "selector_config": {}}
    episodes = [{"episode_id": "e", "rollout_id": "r", "status": "ok",
                 "admission": [{"canonical_id": c, "reason": None} for c in ("a", "b")]}]
    failure = ScorerInfraError("a unavailable")
    calls = []

    def fail():
        raise failure

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = {"b": executor.submit(lambda: {"status": "succeeded", "utility": 5.0})}
        # Ensure b is complete before a's exception is consumed.
        assert futures["b"].result()["utility"] == 5.0
        futures["a"] = executor.submit(fail)
        with pytest.raises(ScorerInfraError) as raised:
            close_group(snapshot, episodes, select=lambda pool: pool,
                        evaluate=lambda c: futures[c].result(), k=2, remaining=2)
    assert raised.value is failure
    path = tmp_path / "groups/run/snapshot/group/close.json"
    state = json.loads(path.read_text())
    assert state["status"] == "pending"
    assert state["receipts"] == {
        "a": {"status": "infra_error", "error": "ScorerInfraError: a unavailable"},
        "b": {"status": "succeeded", "utility": 5.0},
    }
    assert state["Y_t"] == {"b": 5.0}

    def resume(candidate):
        calls.append(candidate)
        return {"status": "succeeded", "utility": 3.0}

    close = close_group(snapshot, episodes, select=lambda _: pytest.fail("selected again"),
                        evaluate=resume, k=2, remaining=0)
    assert calls == ["a"] and close.status == "complete" and close.Y_t == {"a": 3.0, "b": 5.0}
    rewards = reward_measured(episodes, close, utility="improvement_over_incumbent", incumbent=1.0)
    check_conservation(rewards, close)


def test_legacy_not_started_is_resumed_without_retrying_unknown(tmp_path):
    snapshot = {"data_root": tmp_path, "run_id": "run", "snapshot_id": "snapshot",
                "group_id": "group", "selector_config": {}}
    path = tmp_path / "groups/run/snapshot/group/close.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({**{k: snapshot[k] for k in ("run_id", "snapshot_id", "group_id")},
                                "C_t": ["a", "b"], "X_t": ["a", "b"], "selector_config": {},
                                "receipts": {"a": {"status": "unknown"}, "b": {"status": "not_started"}},
                                "Y_t": {}, "status": "pending"}))
    calls = []

    def evaluate(candidate):
        calls.append(candidate)
        return {"status": "succeeded", "utility": 5}

    close = close_group(snapshot, [], select=lambda _: pytest.fail("selected again"),
                        evaluate=evaluate, k=2, remaining=0)
    assert calls == ["b"] and close.status == "pending"
    assert close.receipts["a"] == {"status": "unknown"} and close.Y_t == {"b": 5.0}
