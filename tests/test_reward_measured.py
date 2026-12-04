import json
from dataclasses import replace

import pytest

from ldm_rl.reward.measured import GroupClose, check_conservation, close_group, reward_measured


def ep(name, *candidates, status="ok"):
    return {
        "episode_id": name,
        "rollout_id": f"rollout-{name}",
        "status": status,
        "admission": [{"canonical_id": candidate, "reason": None} for candidate in candidates],
    }


def closed(**kwargs):
    values = {
        "run_id": "run", "snapshot_id": "case/run/r1", "group_id": "group",
        "C_t": ["x"], "X_t": ["x"], "selector_config": {"name": "test", "k": 1},
        "receipts": {"x": {"status": "succeeded", "utility": 5.0}},
        "Y_t": {"x": 5.0}, "status": "complete",
    }
    values.update(kwargs)
    return GroupClose(**values)


def snapshot(tmp_path, **kwargs):
    return {
        "data_root": tmp_path, "run_id": "run", "snapshot_id": "case/run/r1",
        "group_id": "group", "selector_config": {"name": "test", "k": 1}, **kwargs,
    }


def test_repeated_positions_and_conservation():
    close = closed()
    rewards = reward_measured([ep("a", "x", "x"), ep("b", "x")], close,
                              utility="improvement_over_incumbent", incumbent=2.0)
    assert [r.value for r in rewards] == pytest.approx([2.0, 1.0])
    assert [r.status for r in rewards] == ["ok", "ok"]
    check_conservation(rewards, close)

    # Broken attribution that counts each route once instead of each position.
    broken = [replace(rewards[0], value=3.0), replace(rewards[1], value=1.5)]
    with pytest.raises(ValueError, match="difference"):
        check_conservation(broken, close)


def test_statuses_and_actual_group_size():
    already = ep("old", "x")
    already["admission"][0]["reason"] = "already_measured"
    episodes = [ep("a", "x", "x"), ep("b", "x"), already,
                ep("failed", status="policy_failure"), ep("infra", "x", status="infra_failure")]
    rewards = reward_measured(episodes, closed(), utility="improvement_over_incumbent", incumbent=0.0)
    assert [r.episode_id for r in rewards] == ["a", "b", "old", "failed"]
    assert [r.status for r in rewards] == ["ok", "ok", "no_measurement", "episode_not_ok"]
    assert [r.value for r in rewards] == pytest.approx([10 / 3, 5 / 3, 0, 0])
    check_conservation(rewards, closed())


def test_pending_never_becomes_zero_and_policy_failure_is_recorded():
    close = closed(snapshot_id="case/run/r0", status="pending", Y_t={},
                   receipts={"x": {"status": "unknown"}})
    rewards = reward_measured([ep("a", "x"), ep("b"), ep("bad", status="policy_failure")], close,
                              utility="improvement_over_incumbent", incumbent=None)
    assert [(r.status, r.value) for r in rewards] == [
        ("pending", None), ("pending", None), ("episode_not_ok", 0.0)
    ]
    assert rewards[0].snapshot_id == "case/run/r0"
    with pytest.raises(ValueError, match="pending"):
        check_conservation(rewards, close)


def test_orphan_measurement_fails_conservation():
    with pytest.raises(ValueError, match="without admitted positions"):
        reward_measured([ep("a", "other")], closed(), utility="improvement_over_incumbent", incumbent=None)
    with pytest.raises(ValueError, match="without admitted positions"):
        check_conservation([], closed(C_t=[]))


def test_nonzero_failure_reward_does_not_affect_conservation():
    close = closed(failure_reward=-1)
    rewards = reward_measured([ep("bad", status="policy_failure"), ep("a", "x"), ep("empty")],
                              close, utility="improvement_over_incumbent", incumbent=0.0)
    assert [(reward.status, reward.value) for reward in rewards] == [
        ("episode_not_ok", -1), ("ok", 5), ("no_measurement", 0)
    ]
    # Other reward formulas (including null values) do not participate either.
    other = replace(rewards[1], type="qei_single", status="gp_unavailable", value=None,
                    utility="unrelated")
    check_conservation([other, *rewards], close)


def test_close_group_records_pool_receipts_and_does_not_retry_unknown(tmp_path):
    calls = []

    def select(pool):
        assert pool == ["x", "y"]
        return pool

    def evaluate(candidate):
        calls.append(candidate)
        if candidate == "y":
            raise RuntimeError("result unavailable")
        return {"status": "succeeded", "utility": 3.0, "metrics": {"m": 3.0}}

    old = ep("old", "z")
    old["admission"][0]["reason"] = "already_measured"
    episodes = [ep("a", "x", "x"), ep("b", "x", "y"), old,
                ep("infra", "z", status="infra_failure")]
    close = close_group(snapshot(tmp_path), episodes, select=select, evaluate=evaluate, k=2, remaining=2)
    assert calls == ["x", "y"]
    assert close.X_t == ["x", "y"]
    assert close.Y_t == {"x": 3.0}
    assert close.receipts["y"] == {"status": "unknown", "error": "RuntimeError: result unavailable"}
    assert close.status == "pending"
    path = tmp_path / "groups/run/case/run/r1/group/close.json"
    saved = json.loads(path.read_text())
    assert saved["C_t"] == ["x", "y"]
    assert saved["selector_config"] == {"name": "test", "k": 1}
    assert saved["receipts"] == close.receipts
    assert close_group(snapshot(tmp_path), episodes, select=select, evaluate=evaluate, k=2, remaining=2) == close
    assert calls == ["x", "y"]


def test_close_group_budget_and_terminal_failure(tmp_path):
    def never(_):
        pytest.fail("insufficient budget must not call selector or evaluator")

    close = close_group(snapshot(tmp_path), [ep("a", "x")], select=never, evaluate=never, k=2, remaining=1)
    assert close.status == "insufficient_budget"
    assert close.C_t == ["x"] and close.X_t == []
    assert reward_measured([ep("a", "x")], close, utility="improvement_over_incumbent", incumbent=None)[0].value is None

    completed = close_group(snapshot(tmp_path, group_id="another"), [ep("a", "x")],
                            select=lambda pool: pool, evaluate=lambda _: {"status": "failed"},
                            k=1, remaining=1)
    assert completed.status == "complete" and completed.Y_t == {}
    assert reward_measured([ep("a", "x")], completed, utility="improvement_over_incumbent", incumbent=None)[0].status == (
        "no_measurement"
    )


def test_improvement_is_nonnegative_and_requires_incumbent_only_for_measurement():
    close = closed(Y_t={"x": -2.0}, receipts={"x": {"status": "succeeded", "utility": -2.0}})
    rewards = reward_measured([ep("a", "x"), ep("b")], close,
                              utility="improvement_over_incumbent", incumbent=-1.0)
    assert [(reward.status, reward.value) for reward in rewards] == [("ok", 0.0), ("no_measurement", 0.0)]
    with pytest.raises(ValueError, match="requires an incumbent"):
        reward_measured([ep("a", "x")], close, utility="improvement_over_incumbent", incumbent=None)
    with pytest.raises(ValueError, match="unknown utility"):
        reward_measured([ep("a", "x")], close, utility="raw_utility", incumbent=None)


def test_interrupted_evaluation_stays_unknown_on_reentry(tmp_path):
    calls = []

    def interrupted(candidate):
        calls.append(candidate)
        raise KeyboardInterrupt

    episodes = [ep("a", "x")]
    with pytest.raises(KeyboardInterrupt):
        close_group(snapshot(tmp_path), episodes, select=lambda pool: pool, evaluate=interrupted,
                    k=1, remaining=1)
    close = close_group(snapshot(tmp_path), episodes, select=lambda pool: pool, evaluate=interrupted,
                        k=1, remaining=1)
    assert calls == ["x"]
    assert close.status == "pending" and close.receipts == {"x": {"status": "unknown"}}


@pytest.mark.parametrize("selected", [["x", "y"], ["x", "x"], ["other"]])
def test_selector_cannot_exceed_budget_or_select_outside_pool(tmp_path, selected):
    with pytest.raises(ValueError, match="selector"):
        close_group(snapshot(tmp_path), [ep("a", "x", "y")], select=lambda _: selected,
                    evaluate=lambda _: pytest.fail("must reject selection before evaluation"), k=1, remaining=1)
