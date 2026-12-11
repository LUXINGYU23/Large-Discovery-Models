"""Six-round enrollment, compute budgets, and frozen screening inputs."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from ldm_tts.hub.client import SimulationTools
from ldm_tts.hub.service import preset
from tasks.minibinder.core.campaign import RoundDirPanel
from tasks.minibinder.core.schedule import Schedule
from tasks.minibinder.core.screening import ScreenedHandoff, frozen_round_history
from tasks.minibinder.feedback.contracts import AFFINITY, FAST
from tasks.minibinder.hub_adapter import mock_result, validate_route
from tasks.minibinder.repro.synthetic_mf.screening import calibrate_supernatant
from test_hub import hub, set_mock


SEQ = "A" * 40


def test_supernatant_rate_calibrates_on_independent_screened_candidates():
    calibration = calibrate_supernatant("positive", 64, 32, .15)
    assert calibration["expected_rate"] == pytest.approx(.15)
    assert calibration["development_count"] == 3 * 32 * len(calibration["development_seeds"])
    assert not {42, 43, 44}.intersection(calibration["development_seeds"])
    assert calibration["fast_logit_offset"] < 0


def test_mock_supernatant_offset_changes_only_qualitative_feedback():
    route = {"provider": "mock.lab", "evaluation": FAST, "config": {"fast_logit_offset": -100}}
    spec = {"target_construct_id": "case", "sequence": SEQ, "assay": FAST}
    validate_route(route)
    assert mock_result(spec, route)["measurement"] == {"binding_detected": False}
    route["config"]["fast_logit_offset"] = 100
    assert mock_result(spec, route)["measurement"] == {"binding_detected": True}
    with pytest.raises(ValueError, match="unknown provider configuration"):
        validate_route({**route, "evaluation": AFFINITY})
    with pytest.raises(ValueError, match="must be finite"):
        validate_route({**route, "config": {"fast_logit_offset": float("nan")}})


def test_hub_screen_budget_counts_only_distinct_formal_scores_per_round(hub):
    _, client, root = hub
    client.request("POST", "/api/v1/routes/apply", {**preset("mock"), "mock_enabled": True})
    registration = {"id": "study", "run_dir": str(root), "config": {"compute_screen_budget": 1, "target": "case"}}
    client.request("POST", "/api/v1/sessions/register", registration)

    def score(eid, seq, number=1):
        return client.request("PUT", f"/v1/experiments/{eid}", {
            "campaign_id": "study.compute", "kind": "minibinder.compute", "kind_version": "1",
            "spec": {"candidate_id": eid, "sequence": seq, "round": number, "target_construct_id": "case"},
        })

    score("first", SEQ)
    score("same-sequence", SEQ)
    score("first", SEQ)
    with pytest.raises(ValueError, match="HTTP 429"):
        score("over", "C" * 40)
    score("next", "C" * 40, 2)
    with pytest.raises(ValueError, match="already frozen"):
        client.request("POST", "/api/v1/sessions/register",
                       {**registration, "config": {"compute_screen_budget": 2}})


def test_training_scores_respect_protocol_and_cutoff(tmp_path):
    state = {"candidates": {}, "jobs": {}, "snapshots": {
        "1": {"scores": {SEQ: .2}, "configurations": ["v1"]},
        "2": {"scores": {SEQ: .2, "C" * 40: .4}, "configurations": ["v1"]},
        "3": {"scores": {}, "configurations": []},
        "4": {"scores": {"D" * 40: .8}, "configurations": ["v2"]},
    }}
    path = tmp_path / "tools.json"
    path.write_text(json.dumps(state), encoding="utf-8")
    tools = SimulationTools(path, client=None, session_id="fixture", target="target", schedule=None)
    assert tools.training_scores(1) == {SEQ: .2}
    assert tools.training_scores(3) == {SEQ: .2, "C" * 40: .4}
    assert tools.training_scores(4) == {"D" * 40: .8}

    def observation(eid, number):
        return SimpleNamespace(experiment_id=eid, candidate_id=eid,
                               candidate=SimpleNamespace(payload={"round": number}))

    rows = [observation("early", 1)]
    assert frozen_round_history(tmp_path, lambda: rows, 2) == rows
    rows.append(observation("late", 1))
    assert [r.experiment_id for r in frozen_round_history(tmp_path, lambda: rows, 2)] == ["early"]
    assert frozen_round_history(tmp_path, lambda: rows, 3) == rows


def test_handoff_waits_for_three_methods_and_fills_from_backups(tmp_path):
    schedule = Schedule.load(None, 2)
    methods = ("ldm", "pure", "third")
    seqs = {"ldm": "ACD", "pure": "AEF", "third": "GHI"}

    def runner(method):
        approved = RoundDirPanel(tmp_path / "approved", method, "case", schedule)
        def rank(_, number):
            rows = [{"candidate_id": method + str(i), "sequence": res * 40, "round": number}
                    for i, res in enumerate(seqs[method])]
            return rows, {"assay_options": {f"{method}0": {"conditions": {"protocol": "fixed"}}}}
        return ScreenedHandoff(tmp_path, method, methods, "case", schedule, 64,
                               lambda _: (), rank, approved)

    ldm, pure, third = (runner(method) for method in methods)
    view = SimpleNamespace(budget=SimpleNamespace(upper=0))
    assert not ldm.ready(view, 1)
    assert not pure.ready(view, 1)
    assert ldm.propose(view) == ()
    assert third.ready(view, 1)
    assert ldm.ready(view, 1)
    rows = [ldm.propose(view), pure.propose(view), third.propose(view)]
    assert [len(group) for group in rows] == [2, 2, 2]
    assert len({c.payload["sequence"] for group in rows for c in group}) == 6
    assert rows[0][0].payload["conditions"] == {"protocol": "fixed"}


def test_three_standard_runners_reconcile_six_screened_rounds(hub):
    from tasks.minibinder.ldm_task.procedure import main
    from tasks.minibinder.repro.synthetic_mf.world import random_families

    _, client, root = hub
    client.request("POST", "/api/v1/routes/apply", {**preset("mock"), "mock_enabled": True})
    quota = int(os.environ.get("LDM_SCREENING_TEST_QUOTA", "2"))
    pool_size = quota * 2
    schedule = root / "schedule.json"
    schedule.write_text(json.dumps(Schedule.load(None, quota).to_json()), encoding="utf-8")
    model = root / "model.json"
    model.write_text('{"model":"shared","kernel":"kmer"}', encoding="utf-8")
    methods = ("ldm", "pure", "third")
    shared = root / "handoff"
    common = random_families(140, 1)

    def run(index, method):
        panel = root / f"{method}.json"
        rows = random_families(80 + index, pool_size)
        panel.write_text(json.dumps([dict(row.panel_row(), sequence=common[row.round - 1].sequence)
                                     if slot % pool_size == 0 else row.panel_row() for slot, row in enumerate(rows)]),
                         encoding="utf-8")
        args = ["--backend", "wet", "--hub-url", client.url, "--campaign-id", method, "--method", method,
                "--out-dir", str(root / method), "--target-construct", "screened-fixture", "--schedule", str(schedule),
                "--candidates", str(panel), "--compute-screen-budget", str(pool_size), "--handoff-dir", str(shared),
                "--handoff-methods", *methods, "--wait-seconds", str(max(45, 8 * quota))]
        if method == "ldm":
            args += ["--model-config", str(model)]
        if method == "pure":
            args += ["--mock-agent", "pure"]
        return main(args)

    with ThreadPoolExecutor(max_workers=3) as workers:
        runs = [workers.submit(run, i, m) for i, m in enumerate(methods)]
        assert [p.result() for p in runs] == [0, 0, 0]
    seen = set()
    for number in range(1, 7):
        report = json.loads((shared / "approved" / f"round-{number}" / "reconcile-report.json").read_text())
        for method in methods:
            chosen = {row["sequence"] for row in report["selected"][method]}
            assert len(chosen) == quota and not (chosen & seen)
            seen.update(chosen)
    def decision(number):
        return json.loads((shared / "shortlists" / f"round-{number}" / "ldm-decision.json").read_text())
    assert [decision(n)["acquisition"] for n in range(1, 7)] == ["positivity"] * 3 + ["ucb", "ucb", "mean"]
    assert decision(4)["training_counts"]["supernatant_binding"] == quota * 3
    assert decision(4)["training_counts"]["compute_score"] > pool_size
    assert json.loads((root / "ldm" / "round-4-feedback.json").read_text())["round"] == 4


def test_throughput_preparation_reuses_result_and_sends_no_assays(hub):
    from tasks.minibinder.repro.prepare_screening import run

    _, client, root = hub
    client.request("POST", "/api/v1/routes/apply", preset("mock"))
    set_mock(client, True)
    schedule = root / "schedule.json"
    schedule.write_text(json.dumps(Schedule.load(None, 2).to_json()), encoding="utf-8")
    panel = root / "panel.json"
    panel.write_text(json.dumps([{"candidate_id": "candidate", "sequence": SEQ, "round": 1}]), encoding="utf-8")
    args = SimpleNamespace(schedule=schedule, round=1, panel=panel, budget=64, out=root / "prep",
                           hub_url=client.url, session_id="prep", target="fixture", wait_seconds=10)
    run(args)
    report = args.out / "round-1-throughput.json"
    first = json.loads(report.read_text(encoding="utf-8"))
    run(args)
    assert json.loads(report.read_text(encoding="utf-8")) == first
    requests = client.request("GET", "/api/v1/requests?session_id=prep")["items"]
    assert [row["kind"] for row in requests] == ["minibinder.compute"]
