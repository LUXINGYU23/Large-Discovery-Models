"""Construct a round-start snapshot from completed observations."""
import json
from pathlib import Path

from ldm_rl._util import incumbent_of, publish_snapshot, read_json, write_json, write_visible_dir
from ldm_rl.index import SqliteIndex
from ldm_rl.storage import LocalStorage


def make_snapshot(case_adapter, observations, round, rounds_total, out_dir, *, private_receipts=None, parent_snapshot_id=None, ctx=None):
    """Materialize prior history and preserve separately supplied private receipts."""
    out_dir = Path(out_dir).resolve()
    def publish():
        if ctx:
            root, index, storage = Path(ctx.data_root).resolve(), ctx.index, ctx.storage
        else:
            if (ancestor := next((p for p in out_dir.parents if p.name == "snapshots"), None)) is None:
                return out_dir
            root, index, storage = ancestor.parent, SqliteIndex(ancestor.parent / "index/ldmrl.sqlite"), LocalStorage(ancestor.parent)
        if not (key := out_dir.relative_to(root).as_posix()).startswith("snapshots/"):
            raise ValueError("snapshot must be inside data_root/snapshots")
        publish_snapshot(out_dir, storage, index, key.removeprefix("snapshots/"))
        return out_dir
    if (out_dir / "meta.json").is_file():
        if read_json(out_dir / "meta.json").get("parent_snapshot_id") != parent_snapshot_id:
            raise ValueError(f"snapshot already exists with a different parent: {out_dir}")
        return publish()
    case, history = case_adapter.case, [item for item in observations if item["round"] < round]
    remaining = (rounds_total - round) * case.bo["selector"]["k"]
    if round == 0:
        case_adapter.r0_snapshot(out_dir)
        write_json(out_dir / "visible/state.json", {**read_json(out_dir / "visible/state.json"), "rounds_total": rounds_total, "remaining_evaluations": remaining})
        write_json(out_dir / "meta.json", {**read_json(out_dir / "meta.json"), "source_run": out_dir.parent.name, "remaining_evaluations": remaining})
        return publish()
    sign = 1 if case.direction == "maximize" else -1
    public_history = [
        {**{k: item[k] for k in ("candidate_id", "round", "status", "candidate")},
         "reason": item.get("reason") if item.get("reason") in case.public["failure_reasons"] else None,
         **({"feedback": item["feedback"]} if isinstance(item.get("feedback"), str) and item["feedback"] else {}),
         "metrics": (m := {k: v for k, v in item.get("metrics", {}).items() if k in case.public["metric_keys"]}),
         **({"utility": sign * float(m[case.metric])} if item["status"] == "succeeded" else {})}
        for item in history
    ]
    write_visible_dir(out_dir / "visible", case_adapter, round_idx=round, rounds_total=rounds_total, history=public_history)
    (private := out_dir / "private").mkdir(parents=True, exist_ok=True)
    receipts = history if private_receipts is None else private_receipts
    (private / "receipts.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in receipts), encoding="utf-8")
    write_json(private / "scorer.json", {"image": case.images["scorer"], **case.scorer})
    case_adapter.fit_gp(history)
    write_json(private / "gp.json", gp := case_adapter.gp_snapshot())
    write_json(private / "incumbent.json", incumbent_of(public_history))
    write_json(out_dir / "meta.json", {"case_id": case.case_id, "case_version": case.version, "source_run": out_dir.parent.name, "round": round,
                                       "gp_available": gp["available"], "remaining_evaluations": remaining,
                                       **({"parent_snapshot_id": parent_snapshot_id} if parent_snapshot_id is not None else {})})
    return publish()
