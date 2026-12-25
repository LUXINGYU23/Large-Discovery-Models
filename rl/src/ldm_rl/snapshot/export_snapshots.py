"""Export campaign round starts into a data root's snapshots directory."""
import json
import shutil
from pathlib import Path

from ldm_rl._util import incumbent_of, publish_snapshot, read_json, write_json, write_visible_dir
from ldm_rl.cases.adapter import CaseAdapter
from ldm_rl.cases.config import load_case, resolve_case_config_path
from ldm_rl.index import SqliteIndex
from ldm_rl.storage import LocalStorage

_CASES = Path(__file__).resolve().parents[1] / "cases"


def _observations(checkpoint, case):
    sign, rows = -1 if case.direction == "minimize" else 1, []
    for item in checkpoint["state"]["observations"]:
        cand, ev = item["candidate"], item["evaluation"]
        status, pub = ev["status"], ev.get("metadata", {}).get("public_receipt", {})
        reason = pub.get("reason")
        if reason not in case.public["failure_reasons"]:
            reason = {"invalid": "invalid_candidate", "timed_out": "timeout", "failed": "scorer_failed"}.get(status)
        metrics = {k: v for k, v in ev["metrics"].items() if k in case.public["metric_keys"]}
        rows.append({"candidate_id": cand["canonical_key"], "round": item["round_idx"], "status": status, "reason": reason,
                     **({"feedback": pub["feedback"]} if isinstance(pub.get("feedback"), str) and pub["feedback"] else {}),
                     "metrics": metrics,
                     "utility": sign * float(metrics[case.metric]) if status == "succeeded" else None, "candidate": cand["payload"]})
    return rows

def export_snapshots(run_dir, out_dir, *, ctx=None):
    """Export eligible rounds; out_dir is the data root containing snapshots/."""
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    if tts := (run_dir / "run.json").is_file() and (run_dir / "inputs").is_dir():
        run = read_json(run_dir / "run.json")
        case_id, version, rounds, k, case = run["case_id"], run["case_version"], run["rounds"], run["k"], load_case(resolve_case_config_path(run["case_id"], cases_dir=_CASES))
    else:
        checkpoint = read_json(run_dir / "checkpoint.json")
        raw_task = checkpoint["task"].removeprefix("discovery_").lower()
        try:
            case_path = resolve_case_config_path(raw_task, cases_dir=_CASES)
        except FileNotFoundError:
            case_path = resolve_case_config_path("dev_" + raw_task, cases_dir=_CASES)
        case = load_case(case_path)
        case_id, version, rounds, k, adapter, observations = case.case_id, case.version, case.campaign["rounds"], case.bo["selector"]["k"], CaseAdapter(case), _observations(checkpoint, case)
    (snapshot_root := out_dir / "snapshots").mkdir(parents=True, exist_ok=True)
    index, storage = (ctx.index, ctx.storage) if ctx else (SqliteIndex(out_dir / "index/ldmrl.sqlite"), LocalStorage(out_dir))
    source_run, written = run_dir.resolve().name, []
    round_numbers = sorted(int(p.name[1:]) for p in (run_dir / "inputs").glob("r[0-9]*") if p.is_dir()) if tts else range(min(checkpoint["state"]["next_round"] + 1, rounds))
    for t in round_numbers:
        if (remaining := (rounds - t) * k) < k:
            continue
        snapshot_id, snapshot = f"{case_id}/{source_run}/r{t}", snapshot_root / f"{case_id}/{source_run}/r{t}"
        if (snapshot / "meta.json").exists():
            publish_snapshot(snapshot, storage, index, snapshot_id)
            continue
        if tts:
            if not (gp_path := run_dir / "gp" / f"r{t}.json").exists():
                continue
            gp, history = read_json(gp_path), read_json(run_dir / "inputs" / f"r{t}" / "history.json")["observations"]
        else:
            history = [row for row in observations if row["round"] < t]
            adapter.fit_gp(history)
            gp = adapter.gp_snapshot()
        if not gp["available"]:
            continue
        if tts:
            shutil.copytree(run_dir / "inputs" / f"r{t}", snapshot / "visible")
            (snapshot / "private").mkdir()
            shutil.copyfile(gp_path, snapshot / "private/gp.json")
            (snapshot / "private/receipts.jsonl").write_bytes(b"".join((run_dir / "receipts" / f"r{i}.jsonl").read_bytes() for i in range(1, t + 1) if (run_dir / "receipts" / f"r{i}.jsonl").exists()))
        else:
            write_visible_dir(snapshot / "visible", adapter, round_idx=t, rounds_total=rounds, history=history)
            write_json(snapshot / "private/gp.json", gp)
            (snapshot / "private/receipts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in checkpoint["state"]["observations"] if r["round_idx"] < t), encoding="utf-8")
        write_json(snapshot / "private/incumbent.json", incumbent_of(history))
        write_json(snapshot / "private/scorer.json", {"image": case.images["scorer"], **case.scorer})
        write_json(snapshot / "meta.json", {"case_id": case_id, "case_version": version, "source_run": source_run, "round": t, "gp_available": True, "remaining_evaluations": remaining})
        publish_snapshot(snapshot, storage, index, snapshot_id)
        written.append(snapshot_id)
    return written
