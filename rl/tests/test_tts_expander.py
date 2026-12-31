"""Unit tests for empty-pool retry and transient infra handling in TeacherTreeExpander."""
import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from ldm_rl.index import Task
from ldm_rl.scheduler import RunContext
from ldm_rl.scheduler.backend import LocalDockerBackend
from ldm_rl.tts import expander as ex_mod


def _make_expander(tmp_path, name):
    rdir = tmp_path / name
    root = rdir / "harness" / "branches" / "round_0001"
    (root / "fork-sources").mkdir(parents=True)
    (root / "fork-source").mkdir(parents=True)
    (root / "fork-plan.json").write_text("{}")

    def admit(files, history):
        return [{"canonical_id": f"cid-{i}", "reason": None} for i, _ in enumerate(files)]

    adapter = SimpleNamespace(
        case=SimpleNamespace(
            direction="minimize",
            metric="objective",
            campaign={"rounds": 2},
            candidate={"submit_max": 2, "suffixes": [".json"], "max_bytes": 1000},
            public={"metric_keys": ["objective"]},
        ),
        admit=admit,
        fit_gp=lambda h: None,
        gp_snapshot=lambda: {},
    )
    run_calls = []

    def make_client(*a, **kw):
        def run_turn(turns, **kwargs):
            run_calls.append([t.turn_id for t in turns])
            for turn in turns:
                tdir = root / "sessions" / turn.profile_id / "turns" / turn.turn_id
                tdir.mkdir(parents=True, exist_ok=True)
                (tdir / "provider_index.jsonl").write_text(
                    json.dumps({"type": "provider_exchange", "requestId": f"{turn.turn_id}-provider-1"}) + "\n"
                )
            (root / "turns").mkdir(parents=True, exist_ok=True)
            (root / "manifest.json").write_text("{}")

        return nullcontext(
            SimpleNamespace(
                config=SimpleNamespace(limits=SimpleNamespace(wall_time_seconds=10)),
                run_turn=run_turn,
            )
        )

    runtime = SimpleNamespace(run_dir=rdir, profiles=lambda: (), client=make_client)
    exp = ex_mod.TeacherTreeExpander(runtime, adapter)
    exp._EMPTY_POOL_RETRY_DELAY_SEC = 0.0
    exp._snapshot = lambda t, h: {"instruction": "task", "remaining_evaluations": 4, "inputs": rdir}
    commits = []
    assignments = [
        {"profile_id": "research_01", "parent_id": "main_0001"},
        {"profile_id": "research_02", "parent_id": "main_0001"},
    ]
    sources = {
        "research_01": SimpleNamespace(history_cursor=0),
        "research_02": SimpleNamespace(history_cursor=0),
    }
    exp.coordinator = SimpleNamespace(
        profiles=(),
        prepare=lambda *a: {"root": root, "plan": {"assignments": assignments}, "sources": sources},
        commit=lambda *a: commits.append(1),
    )
    return root, exp, run_calls, commits


def test_empty_pool_retries_once_and_succeeds(tmp_path, monkeypatch):
    root, exp, run_calls, commits = _make_expander(tmp_path, "retry_ok")
    calls = {"n": 0}

    def fake_classify(rr, prof, tid, err):
        calls["n"] += 1
        if calls["n"] <= 2:
            return SimpleNamespace(status="infra_failure", failure="provider_error", resumed=False, submission=[])
        cand_file = rr / "sessions" / prof / "turns" / tid / "cand.json"
        cand_file.parent.mkdir(parents=True, exist_ok=True)
        cand_file.write_text('{"x": 1}')
        if prof == "research_01":
            return SimpleNamespace(
                status="ok",
                failure=None,
                resumed=False,
                submission=[{"ordinal": 0, "relative_path": "cand.json", "file": "cand.json"}],
            )
        return SimpleNamespace(status="policy_failure", failure="timeout", resumed=False, submission=[])

    monkeypatch.setattr(ex_mod, "classify_leaf", fake_classify)
    res = exp.expand(SimpleNamespace(round_idx=0, observations=()))
    assert run_calls == [
        ["round_0001_research_01", "round_0001_research_02"],
        ["round_0001_research_01_a1", "round_0001_research_02_a1"],
    ]
    assert len(res.proposals) == 1
    assert (root / "retry_0_leaves.json").is_file()
    assert (root / "failed_attempts" / "attempt_00" / "sessions" / "research_01" / "turns" / "round_0001_research_01" / "provider_index.jsonl").is_file()
    assert (root / "failed_attempts" / "attempt_00" / "sessions" / "research_02" / "turns" / "round_0001_research_02" / "provider_index.jsonl").is_file()
    assert (root / "failed_attempts" / "attempt_00" / "leaves.json").is_file()
    assert (root / "fork-plan.json").is_file()
    assert (root / "leaves.json").is_file()
    assert commits == [1]


def test_persistent_all_infra_failure_raises_transient_and_backend_retries(tmp_path, monkeypatch):
    root, exp, run_calls, commits = _make_expander(tmp_path, "all_infra")
    monkeypatch.setattr(
        ex_mod,
        "classify_leaf",
        lambda *a: SimpleNamespace(status="infra_failure", failure="provider_error", resumed=False, submission=[]),
    )
    with pytest.raises(ex_mod.TransientExpansionError, match="infra_failure"):
        exp.expand(SimpleNamespace(round_idx=0, observations=()))
    assert run_calls == [
        ["round_0001_research_01", "round_0001_research_02"],
        ["round_0001_research_01_a1", "round_0001_research_02_a1"],
    ]
    assert not (root / "leaves.json").exists()
    assert not (root / "sessions").exists()
    assert not (root / "turns").exists()
    assert not (root / "manifest.json").exists()
    assert (root / "failed_attempts" / "attempt_00" / "sessions" / "research_01" / "turns" / "round_0001_research_01" / "provider_index.jsonl").is_file()
    assert (root / "failed_attempts" / "attempt_01" / "sessions" / "research_01" / "turns" / "round_0001_research_01_a1" / "provider_index.jsonl").is_file()
    assert (root / "fork-plan.json").is_file()
    assert commits == []

    # Verify LocalDockerBackend converts TransientExpansionError into retryable pending.
    import ldm_rl.cases.config as cfg_mod
    import ldm_rl.tts.campaign as camp_mod

    case_stub = SimpleNamespace(case_id="c1", campaign={"rounds": 2}, backend="discovery_bench")
    monkeypatch.setattr(cfg_mod, "load_case", lambda p, **kw: case_stub)
    monkeypatch.setattr(
        camp_mod,
        "run_tts_campaign",
        lambda *a, **kw: (_ for _ in ()).throw(ex_mod.TransientExpansionError("all leaves infra down")),
    )
    backend = LocalDockerBackend({"campaign": 1})
    run_dir = tmp_path / "data" / "campaigns" / "c1" / "r1"
    run_dir.mkdir(parents=True)
    ctx = RunContext(
        tmp_path / "data",
        SimpleNamespace(exists=lambda *a: False, get_tree=lambda *a: None, put_tree=lambda *a, **kw: None),
        SimpleNamespace(upsert=lambda *a, **kw: None),
        {},
        "http://gateway",
        {"scheduler": {"campaign_infra_retries": 3}},
    )
    task = Task(
        "campaign:c1/r1",
        "campaign",
        "r1",
        "deepseek",
        {"case": "case.yaml", "run_dir": str(run_dir), "teacher": "p/m"},
    )
    out = backend.run(task, ctx)
    assert out.state == "done"
    assert out.result["status"] == "pending"
    assert out.result["failure"] == "transient_expansion"


def test_quota_error_raises_immediately_without_retry(tmp_path, monkeypatch):
    root, exp, run_calls, commits = _make_expander(tmp_path, "quota_no_retry")

    def fake_classify(rr, prof, tid, err):
        tdir = rr / "sessions" / prof / "turns" / tid
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "provider_index.jsonl").write_text(
            json.dumps({"type": "provider_exchange", "response": {"status": 402, "artifact": "r.bin"}}) + "\n"
        )
        return SimpleNamespace(status="infra_failure", failure="provider_error", resumed=False, submission=[])

    monkeypatch.setattr(ex_mod, "classify_leaf", fake_classify)
    with pytest.raises(RuntimeError, match="quota/auth"):
        exp.expand(SimpleNamespace(round_idx=0, observations=()))
    assert len(run_calls) == 1
    assert not (root / "leaves.json").exists()
    assert commits == []


def test_persistent_policy_failure_commits_after_one_retry(tmp_path, monkeypatch):
    root, exp, run_calls, commits = _make_expander(tmp_path, "policy_commit")
    monkeypatch.setattr(
        ex_mod,
        "classify_leaf",
        lambda *a: SimpleNamespace(status="policy_failure", failure="timeout", resumed=False, submission=[]),
    )
    res = exp.expand(SimpleNamespace(round_idx=0, observations=()))
    assert len(run_calls) == 2
    assert res.proposals == ()
    assert (root / "leaves.json").is_file()
    assert commits == [1]


def test_resume_saved_leaves_from_retry_turn_id(tmp_path):
    root, exp, run_calls, commits = _make_expander(tmp_path, "resume_retry")
    cand_file = root / "sessions" / "research_01" / "turns" / "round_0001_research_01_a1" / "cand.json"
    cand_file.parent.mkdir(parents=True, exist_ok=True)
    cand_file.write_text('{"x": 42}')
    (root / "leaves.json").write_text(json.dumps({
        "round": 0,
        "main_node_id": "main_0001",
        "history_cursor": 0,
        "leaves": [
            {
                "leaf_id": "leaf_0001_research_01",
                "profile_id": "research_01",
                "turn_id": "round_0001_research_01_a1",
                "leaf_index": 0,
                "role": "r0",
                "parent_node_id": "main_0001",
                "node_selection_rule": "latest_main",
                "status": "ok",
                "failure": None,
                "resumed": False,
                "submission": [{"ordinal": 0, "relative_path": "cand.json", "file": "cand.json"}],
                "admission": [{"ordinal": 0, "canonical_id": "cid-0", "reason": None}],
            },
            {
                "leaf_id": "leaf_0001_research_02",
                "profile_id": "research_02",
                "turn_id": "round_0001_research_02_a1",
                "leaf_index": 1,
                "role": "r1",
                "parent_node_id": "main_0001",
                "node_selection_rule": "measured_gain",
                "status": "policy_failure",
                "failure": "timeout",
                "resumed": False,
                "submission": [],
                "admission": [],
            },
        ],
    }))
    res = exp.expand(SimpleNamespace(round_idx=0, observations=()))
    assert run_calls == []
    assert len(res.proposals) == 1
    assert res.proposals[0].payload == '{"x": 42}'
    assert commits == [1]
