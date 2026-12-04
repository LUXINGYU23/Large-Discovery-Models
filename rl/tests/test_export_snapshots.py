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
