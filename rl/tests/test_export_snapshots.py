import json
from pathlib import Path

from ldm_rl.cases.adapter import CaseAdapter
from ldm_rl.cases.config import load_case
from ldm_rl.index import SqliteIndex
from ldm_rl.snapshot.export_snapshots import export_snapshots

CASES = Path(__file__).parents[1] / "src/ldm_rl/cases"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")


def candidate(value):
    return {"model_weights": [1, 1, 1], "model_share": value, "memory": 1,
            "penetration": 1, "surface_share": 0, "mix": 1, "wind_power": 1,
            "strat": 1, "mix_depth": 1, "weather": 0}


def observation(i, status="succeeded"):
    return {"round_idx": i, "candidate": {"canonical_key": f"c{i}", "payload": json.dumps(candidate(i + 0.5))},
            "evaluation": {"status": status, "metrics": {"objective": 4 - i, "hidden": 99},
                           "error": "private scorer error"}}


def test_tts_copies_round_start_and_prior_receipts(tmp_path):
    run, out = tmp_path / "run-a", tmp_path / "data"
    write_json(run / "run.json", {"case_id": "dev_d085", "case_version": "1", "rounds": 4, "k": 2})
    write_json(run / "checkpoint.json", {"state": {"observations": []}})
    for t in range(5):
        history = [{"candidate_id": f"c{i}", "round": i, "status": "succeeded", "reason": None,
                    "metrics": {"objective": 4 - i}, "utility": i - 4, "candidate": candidate(i + 0.5)}
                   for i in range(t)]
        write_json(run / "inputs" / f"r{t}" / "history.json", {"observations": history})
        write_json(run / "inputs" / f"r{t}" / "state.json", {"round": t})
        (run / "inputs" / f"r{t}" / "task.md").write_text("public task")
        write_json(run / "gp" / f"r{t}.json", {"available": t >= 2, "round": t})
        (run / "receipts").mkdir(exist_ok=True)
        (run / "receipts" / f"r{t}.jsonl").write_text(json.dumps({"secret": f"error {t}"}) + "\n")
    assert export_snapshots(run, out) == ["dev_d085/run-a/r2", "dev_d085/run-a/r3"]
    root = out / "snapshots/dev_d085/run-a"
    for t in (2, 3):
        snapshot = root / f"r{t}"
        assert (snapshot / "private/gp.json").read_bytes() == (run / "gp" / f"r{t}.json").read_bytes()
        assert (snapshot / "private/receipts.jsonl").read_bytes() == b"".join(
            (run / "receipts" / f"r{i}.jsonl").read_bytes() for i in range(1, t + 1))
        assert all(row["round"] < t for row in json.loads((snapshot / "visible/history.json").read_text())["observations"])
        visible = "".join(p.read_text() for p in (snapshot / "visible").rglob("*") if p.is_file())
        assert "secret" not in visible and "posterior" not in visible
        assert json.loads((snapshot / "private/incumbent.json").read_text()) == {
            "I_t": t - 1 - 4, "candidate_id": f"c{t - 1}"}
    rows = SqliteIndex(out / "index/ldmrl.sqlite").query("snapshots", order_by="round")
    rows = [{key: row[key] for key in ("snapshot_id", "case_id", "round", "gp_available", "remaining_evaluations")} for row in rows]
    assert rows == [{"snapshot_id": f"dev_d085/run-a/r{t}", "case_id": "dev_d085", "round": t,
                     "gp_available": True, "remaining_evaluations": (4 - t) * 2} for t in (2, 3)]
    assert export_snapshots(run, out) == []
    assert len(SqliteIndex(out / "index/ldmrl.sqlite").query("snapshots")) == 2
    assert not (out / "snapshots/index.jsonl").exists()


def test_checkpoint_only_rebuilds_gp_and_filters_private_fields(tmp_path):
    run, out = tmp_path / "external", tmp_path / "data"
    raw = [observation(0), observation(1), observation(2, "failed"), observation(3)]
    write_json(run / "checkpoint.json", {"task": "discovery_d085", "state": {"next_round": 4, "observations": raw}})
    ids = export_snapshots(run, out)
    assert ids == [f"dev_d085/external/r{t}" for t in (2, 3, 4)]
    snapshot = out / "snapshots" / ids[1]
    history = json.loads((snapshot / "visible/history.json").read_text())["observations"]
    assert [row["round"] for row in history] == [0, 1, 2]
    assert history[2]["reason"] == "scorer_failed"
    assert all("hidden" not in row["metrics"] for row in history)
    visible = "".join(p.read_text() for p in (snapshot / "visible").rglob("*") if p.is_file())
    assert "private scorer error" not in visible and "posterior" not in visible
    private = (snapshot / "private/receipts.jsonl").read_text()
    assert "private scorer error" in private and '"round_idx": 3' not in private
    adapter = CaseAdapter(load_case(CASES / "dev_d085/case.yaml"))
    adapter.fit_gp(history)
    assert json.loads((snapshot / "private/gp.json").read_text()) == adapter.gp_snapshot()
    assert json.loads((snapshot / "private/incumbent.json").read_text()) == {"I_t": -3.0, "candidate_id": "c1"}


def test_checkpoint_export_respects_budget_json_and_skips_exhausted_campaign(tmp_path):
    # Exhausted 2-round x 1-eval campaign (remaining 0) must not be exported.
    exhausted = tmp_path / "exhausted"
    out_exhausted = tmp_path / "data-exhausted"
    write_json(exhausted / "checkpoint.json", {
        "task": "discovery_d085",
        "state": {"next_round": 2, "observations": [observation(0), observation(1)]},
    })
    write_json(exhausted / "budget.json", {
        "limits": {
            "outer_iterations": 2, "external_evaluations": 2,
            "selected_candidates": 2, "expensive_evaluation_attempts": 2,
            "successful_evaluations": 2, "benchmark_jobs": 2,
        },
        "counters": {
            "outer_iterations": 2, "external_evaluations": 2,
            "selected_candidates": 2, "expensive_evaluation_attempts": 2,
            "successful_evaluations": 2, "benchmark_jobs": 2,
        },
        "remaining": {
            "outer_iterations": 0, "external_evaluations": 0,
            "selected_candidates": 0, "expensive_evaluation_attempts": 0,
            "successful_evaluations": 0, "benchmark_jobs": 0,
        },
    })
    assert export_snapshots(exhausted, out_exhausted) == []
    assert SqliteIndex(out_exhausted / "index/ldmrl.sqlite").query("snapshots") == []

    # Tight evaluation budget exhausted while outer_iterations still remain must not export r2.
    tight = tmp_path / "tight"
    out_tight = tmp_path / "data-tight"
    write_json(tight / "checkpoint.json", {
        "task": "discovery_d085",
        "state": {"next_round": 2, "observations": [observation(0), observation(1)]},
    })
    write_json(tight / "budget.json", {
        "limits": {"outer_iterations": 10, "external_evaluations": 2},
        "counters": {"outer_iterations": 2, "external_evaluations": 2},
        "remaining": {"outer_iterations": 8, "external_evaluations": 0},
    })
    assert export_snapshots(tight, out_tight) == []

    # Partially completed 4-round x 1-eval campaign exports r2 with true remaining=2 and rounds=4.
    partial = tmp_path / "partial"
    out_partial = tmp_path / "data-partial"
    write_json(partial / "checkpoint.json", {
        "task": "discovery_d085",
        "state": {"next_round": 2, "observations": [observation(0), observation(1)]},
    })
    write_json(partial / "budget.json", {
        "limits": {"outer_iterations": 4, "external_evaluations": 4, "external_eval_extra": 99},
        "counters": {"outer_iterations": 2, "external_evaluations": 2},
        "remaining": {"outer_iterations": 2, "external_evaluations": 2},
    })
    assert export_snapshots(partial, out_partial) == ["dev_d085/partial/r2"]
    snap = out_partial / "snapshots/dev_d085/partial/r2"
    state = json.loads((snap / "visible/state.json").read_text())
    meta = json.loads((snap / "meta.json").read_text())
    assert state["rounds_total"] == 4 and state["remaining_evaluations"] == 2
    assert meta["remaining_evaluations"] == 2
    row = SqliteIndex(out_partial / "index/ldmrl.sqlite").query("snapshots")[0]
    assert row["remaining_evaluations"] == 2


def test_tts_export_waits_for_missing_receipts_and_reexports_after_backfill(tmp_path):
    run, out = tmp_path / "run-missing", tmp_path / "data"
    write_json(run / "run.json", {"case_id": "dev_d085", "case_version": "1", "rounds": 4, "k": 2})
    history = [
        {"candidate_id": "c0", "round": 0, "status": "succeeded", "reason": None,
         "metrics": {"objective": 4.0}, "utility": -4.0, "candidate": candidate(0.5)},
        {"candidate_id": "c1", "round": 0, "status": "succeeded", "reason": None,
         "metrics": {"objective": 3.0}, "utility": -3.0, "candidate": candidate(1.5)},
    ]
    write_json(run / "inputs/r1/history.json", {"observations": history})
    write_json(run / "inputs/r1/state.json", {"round": 1})
    (run / "inputs/r1/task.md").write_text("public task")
    write_json(run / "gp/r1.json", {"available": True, "round": 1})

    # Missing receipts/r1.jsonl must skip r1 without writing meta.json.
    assert export_snapshots(run, out) == []
    assert not (out / "snapshots/dev_d085/run-missing/r1/meta.json").exists()
    assert SqliteIndex(out / "index/ldmrl.sqlite").query("snapshots") == []

    # Backfilling receipts/r1.jsonl allows a subsequent export to publish complete receipts.
    (run / "receipts").mkdir()
    receipt_lines = (
        json.dumps({"candidate_id": "c0", "secret": "r0-a"}) + "\n"
        + json.dumps({"candidate_id": "c1", "secret": "r0-b"}) + "\n"
    )
    (run / "receipts/r1.jsonl").write_text(receipt_lines, encoding="utf-8")
    assert export_snapshots(run, out) == ["dev_d085/run-missing/r1"]
    exported = out / "snapshots/dev_d085/run-missing/r1/private/receipts.jsonl"
    assert exported.read_text(encoding="utf-8") == receipt_lines


def test_checkpoint_export_resolves_externalized_d313_artifact_store_payloads(tmp_path):
    from discovery_suite.artifact_store import REFERENCE, ArtifactStore

    case = load_case(CASES / "dev_d313/case.yaml")
    adapter = CaseAdapter(case)
    baseline = json.loads((CASES / "dev_d313/public/baseline.json").read_text(encoding="utf-8"))

    run, out = tmp_path / "d313-ext", tmp_path / "data"
    store = ArtifactStore(run / "science-store", adapter.ds_id, adapter.domain.case)

    raw_payloads = []
    obs = []
    for i in range(2):
        layout = json.loads(json.dumps(baseline))
        layout["turbines"][0][0] += float(i)
        # Pad valid JSON beyond ArtifactStore's 64 KiB INLINE_LIMIT so save() externalizes it.
        compact = json.dumps(layout)
        padded = compact[:-1] + (" " * 70_000) + compact[-1:]
        assert len(padded.encode("utf-8")) > 65_536
        ref = store.save(padded)
        assert ref.startswith(REFERENCE)
        c = adapter._candidate(padded)
        raw_payloads.append(padded)
        obs.append({
            "round_idx": i,
            "candidate": {"canonical_key": c.canonical_key, "payload": ref},
            "evaluation": {
                "status": "succeeded",
                "metrics": {case.metric: 700_000.0 + 1000.0 * i},
            },
        })

    write_json(run / "checkpoint.json", {
        "task": "discovery_d313",
        "state": {"next_round": 2, "observations": obs},
    })
    assert export_snapshots(run, out) == ["dev_d313/d313-ext/r2"]
    snapshot = out / "snapshots/dev_d313/d313-ext/r2"
    gp = json.loads((snapshot / "private/gp.json").read_text(encoding="utf-8"))
    history = json.loads((snapshot / "visible/history.json").read_text(encoding="utf-8"))["observations"]
    assert gp["available"] is True
    assert [row["candidate"] for row in history] == raw_payloads
    adapter.fit_gp(history)
    assert gp == adapter.gp_snapshot()
