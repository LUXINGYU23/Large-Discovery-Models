"""Regression tests for H6a/H6b: abnormal/malformed scorer outcomes must raise ScorerInfraError."""

import json
from types import SimpleNamespace

import pytest

from ldm_rl.cases.db.evaluator import db_evaluate
from ldm_rl.cases.scorer import ScorerInfraError


def _fake_case():
    return SimpleNamespace(
        root=None,
        metric="objective",
        images={"scorer": "bio-verifier-absolut:v1"},
        scorer={
            "argv": ["python3", "/opt/bench/ldm_grade.py", "--candidate", "{candidate}", "--report", "{report}"],
            "static_ro_mounts": [],
            "infra_exit_codes": [2],
            "timeout_sec": 30,
        },
        public={
            "failure_reasons": ["invalid_candidate", "scorer_failed", "timeout"],
            "metric_keys": ["objective"],
        },
    )


class _StubScorer:
    def __init__(self, *, rc=0, report=None, raw_report=None, exc=None):
        self.rc = rc
        self.report = report
        self.raw_report = raw_report
        self.exc = exc

    def descriptor(self, image):
        return {"image": image}

    def run(self, image, mounts, argv, timeout_sec, env, resources=None):
        if self.exc is not None:
            raise self.exc
        out_dir = next(p for p, target, ro in mounts if target == "/output")
        if self.raw_report is not None:
            (out_dir / "report.json").write_text(self.raw_report, encoding="utf-8")
        elif self.report is not None:
            (out_dir / "report.json").write_text(json.dumps(self.report), encoding="utf-8")
        return self.rc


@pytest.mark.parametrize(
    "kwargs,expected_ambiguous",
    [
        ({"rc": 2}, False),
        ({"rc": 137}, True),
        ({"rc": 143}, True),
        ({"rc": 143, "report": {"status": "failed", "error": "sigterm"}}, True),
        ({"rc": -9}, True),
        ({"rc": -15}, True),
        ({"rc": 125}, False),
        ({"rc": 127}, False),
        ({"rc": 0}, False),  # missing report.json
        ({"rc": 0, "raw_report": "{broken"}, False),
        ({"rc": 0, "report": {"status": None}}, False),
        ({"rc": 0, "report": {"status": "unknown_state"}}, False),
        ({"rc": 0, "report": {"status": "succeeded", "metrics": {}}}, False),
        ({"rc": 0, "report": {"status": "succeeded", "metrics": {"objective": True}}}, False),
        ({"rc": 0, "report": {"status": "succeeded", "metrics": {"objective": float("nan")}}}, False),
        ({"rc": 0, "report": {"status": "succeeded", "metrics": {"objective": 10**400}}}, False),
        ({"rc": 1, "report": {"status": "succeeded", "metrics": {"objective": 1.2}}}, False),
        ({"rc": 0, "report": {"status": "infra_error", "error": "missing asset"}}, False),
        ({"exc": TimeoutError("timed out")}, True),
        ({"exc": FileNotFoundError("docker not found")}, True),
        ({"exc": PermissionError("permission denied")}, True),
    ],
)
def test_abnormal_or_malformed_scorer_raises_infra_error(kwargs, expected_ambiguous):
    case = _fake_case()
    scorer = _StubScorer(**kwargs)
    with pytest.raises(ScorerInfraError) as exc_info:
        db_evaluate(case, scorer, {"cdrh3": "ACDEFGHIKL"})
    assert exc_info.value.ambiguous is expected_ambiguous


def test_infra_error_keeps_group_pending_and_never_settles_zero(tmp_path):
    """H02: infra failures through close_group + reward_measured must stay pending, never 0.0."""
    from ldm_rl.reward.measured import close_group, reward_measured

    case = _fake_case()
    eps = [{
        "episode_id": "episodes/r/s/g/p0-a0",
        "rollout_id": "r0",
        "status": "ok",
        "admission": [{"canonical_id": "c1", "reason": None}],
    }]
    snap = {
        "data_root": tmp_path,
        "run_id": "r",
        "snapshot_id": "s",
        "group_id": "g",
        "selector_config": {"k": 1},
        "failure_reward": 0.0,
        "y_std": 1.0,
        "scorer": {"image": "bio-verifier-absolut:v1"},
    }
    for kwargs in (
        {"rc": 143, "report": {"status": "failed", "error": "sigterm"}},
        {"rc": 134, "report": {"status": "failed", "error": "sigabrt"}},
        {"rc": -6, "report": {"status": "failed", "error": "sigabrt-neg"}},
        {"exc": FileNotFoundError("docker missing")},
        {"exc": PermissionError("denied")},
        {"rc": 0, "report": {"status": "succeeded", "metrics": {"objective": 10**400}}},
    ):
        scorer = _StubScorer(**kwargs)
        with pytest.raises(ScorerInfraError):
            close_group(
                snap,
                eps,
                select=lambda ids: list(ids),
                evaluate=lambda cid: {"status": db_evaluate(case, scorer, {"cdrh3": "ACDEFGHIKL"})[0]["status"]},
                k=1,
                remaining=1,
                defer_dispatch_mark=True,
            )
        from ldm_rl.reward.measured import GroupClose
        close_path = tmp_path / "groups" / "r" / "s" / "g" / "close.json"
        loaded = GroupClose(**json.loads(close_path.read_text(encoding="utf-8")))
        assert loaded.status == "pending"
        rewards = reward_measured(eps, loaded, utility="improvement_over_incumbent", incumbent=0.0)
        assert len(rewards) == 1
        assert rewards[0].status == "pending"
        assert rewards[0].value is None
        close_path.unlink()


def test_valid_invalid_and_succeeded_outcomes_preserved():
    case = _fake_case()
    pub_ok, rec_ok = db_evaluate(
        case,
        _StubScorer(rc=0, report={"status": "succeeded", "metrics": {"objective": -3.5}}),
        {"cdrh3": "ACDEFGHIKL"},
    )
    assert pub_ok["status"] == "succeeded" and pub_ok["metrics"]["objective"] == -3.5
    assert rec_ok["status"] == "succeeded"

    pub_inv, rec_inv = db_evaluate(
        case,
        _StubScorer(rc=0, report={"status": "invalid", "reason": "invalid_candidate", "metrics": {}}),
        {"cdrh3": "BAD"},
    )
    assert pub_inv["status"] == "invalid" and pub_inv["reason"] == "invalid_candidate"
    assert rec_inv["status"] == "invalid"
