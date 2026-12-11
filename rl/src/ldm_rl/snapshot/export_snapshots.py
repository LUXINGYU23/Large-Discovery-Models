"""Export campaign round starts into a data root's snapshots directory."""

import json
import shutil
from pathlib import Path

from ldm_rl.cases.adapter import CaseAdapter
from ldm_rl.cases.config import load_case, resolve_case_config_path
from ldm_rl.index import SqliteIndex
from ldm_rl.storage import LocalStorage

_CASES = Path(__file__).resolve().parents[1] / "cases"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _observations(checkpoint, case):
    sign = -1 if case.direction == "minimize" else 1
    rows = []
    for item in checkpoint["state"]["observations"]:
        candidate, evaluation = item["candidate"], item["evaluation"]
        status = evaluation["status"]
        public_receipt = evaluation.get("metadata", {}).get("public_receipt", {})
        reason = public_receipt.get("reason")
        if reason not in case.public["failure_reasons"]:
            reason = {"invalid": "invalid_candidate", "timed_out": "timeout", "failed": "scorer_failed"}.get(status)
        metrics = {key: value for key, value in evaluation["metrics"].items()
                   if key in case.public["metric_keys"]}
        rows.append({
            "candidate_id": candidate["canonical_key"], "round": item["round_idx"],
            "status": status, "reason": reason, "metrics": metrics,
            "utility": sign * float(metrics[case.metric]) if status == "succeeded" else None,
            "candidate": candidate["payload"],
        })
    return rows


def _incumbent(history):
    successful = [row for row in history if row["status"] == "succeeded"]
    best = max(successful, key=lambda row: row["utility"]) if successful else None
    return {"I_t": best["utility"] if best else None, "candidate_id": best["candidate_id"] if best else None}


def _write_rebuilt(snapshot, adapter, history, t, rounds, gp, receipts):
    case = adapter.case
    visible, private = snapshot / "visible", snapshot / "private"
    (visible / "public").mkdir(parents=True)
    (visible / "history").mkdir()
    private.mkdir()
    view = adapter.public_view()
    (visible / "task.md").write_text(view["instruction"], encoding="utf-8")
    for source in view["files"]:
        target = visible / "public" / source.relative_to(case.root / "public")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    _write(visible / "state.json", {
        "case_id": case.case_id, "metric": case.metric, "direction": case.direction,
        "round": t, "rounds_total": rounds,
        "remaining_evaluations": (rounds - t) * case.bo["selector"]["k"],
        "submit_max_candidates": case.candidate["submit_max"],
    })
    _write(visible / "history.json", {"observations": history})
    _write(private / "gp.json", gp)
    (private / "receipts.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in receipts), encoding="utf-8"
    )


def export_snapshots(run_dir, out_dir, *, ctx=None):
    """Export eligible rounds; out_dir is the data root, containing snapshots/.

    A checkpoint-only run uses its discovery task to select the bundled case and
    that case's campaign rounds and batch size. Its completed checkpoint may
    also provide the next round's start, subject to the remaining budget.
    Returns the snapshot IDs written by this call.
    """
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    tts = (run_dir / "run.json").is_file() and (run_dir / "inputs").is_dir()
    if tts:
        run = _read(run_dir / "run.json")
        case_id, version = run["case_id"], run["case_version"]
        rounds, k = run["rounds"], run["k"]
        case = load_case(resolve_case_config_path(case_id, cases_dir=_CASES))
    else:
        checkpoint = _read(run_dir / "checkpoint.json")
        raw_task = checkpoint["task"].removeprefix("discovery_").lower()
        try:
            case_path = resolve_case_config_path(raw_task, cases_dir=_CASES)
        except FileNotFoundError:
            case_path = resolve_case_config_path("dev_" + raw_task, cases_dir=_CASES)
        case = load_case(case_path)
        case_id = case.case_id
    if not tts:
        version, rounds, k = case.version, case.campaign["rounds"], case.bo["selector"]["k"]
        adapter = CaseAdapter(case)
        observations = _observations(checkpoint, case)
    snapshot_root = out_dir / "snapshots"
    snapshot_root.mkdir(parents=True, exist_ok=True)
    index = ctx.index if ctx else SqliteIndex(out_dir / "index/ldmrl.sqlite")
    storage = ctx.storage if ctx else LocalStorage(out_dir)
    source_run = run_dir.resolve().name
    written = []
    if tts:
        round_numbers = sorted(int(path.name[1:]) for path in (run_dir / "inputs").glob("r[0-9]*")
                               if path.is_dir())
    else:
        round_numbers = range(min(checkpoint["state"]["next_round"] + 1, rounds))
    for t in round_numbers:
        remaining = (rounds - t) * k
        if remaining < k:
            continue
        snapshot_id = f"{case_id}/{source_run}/r{t}"
        snapshot = snapshot_root / snapshot_id
        if (snapshot / "meta.json").exists():
            meta = _read(snapshot / "meta.json")
            storage.put_tree(f"snapshots/{snapshot_id}", snapshot,
                             plain=tuple(p.relative_to(snapshot).as_posix()
                                         for p in snapshot.rglob("*") if p.is_file()))
            index.upsert("snapshots", [{"snapshot_id": snapshot_id, **{k: meta[k] for k in
                         ("case_id", "source_run", "round", "gp_available", "remaining_evaluations", "parent_snapshot_id")
                         if k in meta}}])
            continue
        if tts:
            gp_path = run_dir / "gp" / f"r{t}.json"
            if not gp_path.exists():
                continue
            gp = _read(gp_path)
            history = _read(run_dir / "inputs" / f"r{t}" / "history.json")["observations"]
        else:
            history = [row for row in observations if row["round"] < t]
            adapter.fit_gp(history)
            gp = adapter.gp_snapshot()
        if not gp["available"]:
            continue
        snapshot = snapshot_root / snapshot_id
        if tts:
            shutil.copytree(run_dir / "inputs" / f"r{t}", snapshot / "visible")
            private = snapshot / "private"
            private.mkdir()
            shutil.copyfile(gp_path, private / "gp.json")
            with (private / "receipts.jsonl").open("wb") as output:
                for i in range(1, t + 1):
                    receipt_path = run_dir / "receipts" / f"r{i}.jsonl"
                    if receipt_path.exists():
                        output.write(receipt_path.read_bytes())
        else:
            receipts = [row for row in checkpoint["state"]["observations"] if row["round_idx"] < t]
            _write_rebuilt(snapshot, adapter, history, t, rounds, gp, receipts)
        _write(snapshot / "private/incumbent.json", _incumbent(history))
        _write(snapshot / "private/scorer.json", {"image": case.images["scorer"], **case.scorer})
        meta = {"case_id": case_id, "case_version": version, "source_run": source_run,
                "round": t, "gp_available": True, "remaining_evaluations": remaining}
        _write(snapshot / "meta.json", meta)
        storage.put_tree(f"snapshots/{snapshot_id}", snapshot,
                         plain=tuple(p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*") if p.is_file()))
        index.upsert("snapshots", [{"snapshot_id": snapshot_id, **{key: meta[key] for key in
                     ("case_id", "source_run", "round", "gp_available", "remaining_evaluations")}}])
        written.append(snapshot_id)
    return written
