"""Construct a round-start snapshot from completed observations."""

import json
from pathlib import Path

from ldm_rl.index import SqliteIndex
from ldm_rl.storage import LocalStorage


def _json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def make_snapshot(case_adapter, observations, round, rounds_total, out_dir, *, private_receipts=None,
                  parent_snapshot_id=None, ctx=None):
    """Materialize prior history and preserve separately supplied private receipts."""
    out_dir = Path(out_dir).resolve()
    if ctx:
        root, index, storage = Path(ctx.data_root).resolve(), ctx.index, ctx.storage
        key = out_dir.relative_to(root).as_posix()
        if not key.startswith("snapshots/"):
            raise ValueError("snapshot must be inside data_root/snapshots")
        snapshot_id = key.removeprefix("snapshots/")
    else:
        ancestor = next((p for p in out_dir.parents if p.name == "snapshots"), None)
        if ancestor is None:
            root = index = storage = key = snapshot_id = None
        else:
            root = ancestor.parent
            index, storage = SqliteIndex(root / "index/ldmrl.sqlite"), LocalStorage(root)
            key = out_dir.relative_to(root).as_posix()
            snapshot_id = key.removeprefix("snapshots/")

    fields = ("case_id", "source_run", "round", "gp_available", "remaining_evaluations", "parent_snapshot_id")

    def index_row(meta):
        return {"snapshot_id": snapshot_id, **{name: meta[name] for name in fields if name in meta}}

    def check_existing_remote():
        if index is None:
            return None
        rows = index.query("snapshots", {"snapshot_id": snapshot_id})
        if rows and rows[0].get("parent_snapshot_id") != parent_snapshot_id:
            raise ValueError(f"snapshot already exists with a different parent: {snapshot_id}")
        meta_key = f"{key}/meta.json"
        if storage.exists(meta_key):
            remote_meta = json.loads(storage.read_bytes(meta_key).decode("utf-8"))
            if remote_meta.get("parent_snapshot_id") != parent_snapshot_id:
                raise ValueError(f"snapshot already exists with a different parent: {snapshot_id}")
            return remote_meta
        return None

    def publish():
        if index is None:
            return out_dir
        meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
        storage.put_tree(key, out_dir, plain=tuple(p.relative_to(out_dir).as_posix()
                                                   for p in out_dir.rglob("*") if p.is_file()))
        index.upsert("snapshots", [index_row(meta)])
        return out_dir

    if (out_dir / "meta.json").is_file():
        existing = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
        if existing.get("parent_snapshot_id") != parent_snapshot_id:
            raise ValueError(f"snapshot already exists with a different parent: {out_dir}")
        check_existing_remote()
        return publish()

    remote_meta = check_existing_remote()
    if remote_meta is not None:
        if storage.exists(f"{key}/_tree.tar.zst"):
            storage.get_tree(key, out_dir)
            index.upsert("snapshots", [index_row(remote_meta)])
            return out_dir
        try:
            storage.get_tree(key, out_dir)
        except Exception:
            pass
        else:
            index.upsert("snapshots", [index_row(remote_meta)])
            return out_dir
    case = case_adapter.case
    history = [item for item in observations if item["round"] < round]
    k = case.bo["selector"]["k"]
    remaining = (rounds_total - round) * k
    if round == 0:
        case_adapter.r0_snapshot(out_dir)
        state_path = out_dir / "visible/state.json"
        state = json.loads(state_path.read_text())
        state.update(rounds_total=rounds_total, remaining_evaluations=remaining)
        _json(state_path, state)
        meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
        meta.update(source_run=out_dir.parent.name, remaining_evaluations=remaining)
        if parent_snapshot_id is not None:
            meta["parent_snapshot_id"] = parent_snapshot_id
        _json(out_dir / "meta.json", meta)
        return publish()

    visible, private = out_dir / "visible", out_dir / "private"
    (visible / "public").mkdir(parents=True)
    (visible / "history").mkdir()
    private.mkdir()
    view = case_adapter.public_view()
    (visible / "task.md").write_text(view["instruction"], encoding="utf-8")
    for source in view["files"]:
        target = visible / "public" / source.relative_to(case.root / "public")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    public_history = []
    sign = 1 if case.direction == "maximize" else -1
    for item in history:
        metrics = {key: value for key, value in item.get("metrics", {}).items()
                   if key in case.public["metric_keys"]}
        public = {key: item[key] for key in ("candidate_id", "round", "status", "candidate")}
        public["reason"] = item.get("reason") if item.get("reason") in case.public["failure_reasons"] else None
        public["metrics"] = metrics
        if item["status"] == "succeeded":
            public["utility"] = sign * float(metrics[case.metric])
        public_history.append(public)
    _json(visible / "state.json", {
        "case_id": case.case_id, "metric": case.metric, "direction": case.direction,
        "round": round, "rounds_total": rounds_total, "remaining_evaluations": remaining,
        "submit_max_candidates": case.candidate["submit_max"],
    })
    _json(visible / "history.json", {"observations": public_history})
    receipts = history if private_receipts is None else private_receipts
    (private / "receipts.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in receipts), encoding="utf-8"
    )
    _json(private / "scorer.json", {"image": case.images["scorer"], **case.scorer})
    case_adapter.fit_gp(history)
    gp = case_adapter.gp_snapshot()
    _json(private / "gp.json", gp)
    successful = [item for item in public_history if item["status"] == "succeeded"]
    best = max(successful, key=lambda item: item["utility"]) if successful else None
    _json(private / "incumbent.json", {"I_t": best["utility"] if best else None,
                                       "candidate_id": best["candidate_id"] if best else None})
    meta = {
        "case_id": case.case_id, "case_version": case.version, "source_run": out_dir.parent.name,
        "round": round, "gp_available": gp["available"], "remaining_evaluations": remaining,
    }
    if parent_snapshot_id is not None:
        meta["parent_snapshot_id"] = parent_snapshot_id
    _json(out_dir / "meta.json", meta)
    return publish()
