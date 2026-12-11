"""Rebuild derived rows from data-root relative files."""
import json
from pathlib import PurePosixPath

from .queue import Task
from .schema import columns


def _json(storage, key, default=None):
    return json.loads(storage.read_bytes(key)) if storage.exists(key) else default


def _row(table, *sources):
    values = {}
    for source in sources:
        values.update(source or {})
    return {key: values[key] for key in columns(table) if key in values}


def group_close_fields(close):
    """Map a persisted group closure to its derived index fields."""
    return {"state": "closed" if close["status"] == "complete" else "closing",
            "pool_size": len(close["C_t"]), "selected": close["X_t"],
            "receipts_ok": sum(receipt.get("status") == "succeeded"
                               for receipt in close["receipts"].values())}


def rebuild_index(storage, index, run_id):
    """Upsert rows from stored artifacts. Return counts per table; safe to repeat."""
    counts = {name: 0 for name in ("snapshots", "episodes", "groups", "rewards", "campaigns")}
    keys = storage.list("")
    for key in keys:
        parts = PurePosixPath(key).parts
        if key.startswith("snapshots/") and key.endswith("/meta.json"):
            meta = _json(storage, key)
            snapshot_id = key[len("snapshots/"):-len("/meta.json")]
            index.upsert("snapshots", [_row("snapshots", meta, {"snapshot_id": snapshot_id})])
            counts["snapshots"] += 1
        elif key.startswith(f"episodes/{run_id}/") and key.endswith("/record.json"):
            base = key[:-len("/record.json")]
            record = _json(storage, key)
            spec = _json(storage, base + "/spec.json", {})
            segment = parts[-2]
            if ".interrupted-" in segment:
                continue
            snapshot_id = "/".join(parts[2:-3])
            fallback = {"episode_id": base, "run_id": run_id, "snapshot_id": snapshot_id,
                        "group_id": parts[-3], "case_id": parts[2] if len(parts) > 2 else None}
            endpoint = spec.get("endpoint") or {}
            record_fields = {name: record.get(name) for name in ("episode_id", "status", "failure") if name in record}
            row = _row("episodes", fallback, endpoint, spec, record.get("versions"), record.get("usage"), record_fields)
            index.upsert("episodes", [row])
            counts["episodes"] += 1
        elif key.startswith(f"groups/{run_id}/") and key.endswith("/group.json"):
            snapshot_id = "/".join(parts[2:-2])
            group_id = parts[-2]
            close = _json(storage, key[:-len("group.json")] + "close.json", {})
            fallback = {"run_id": run_id, "snapshot_id": snapshot_id, "group_id": group_id,
                        "case_id": parts[2], "state": "closed" if close.get("status") == "complete" else "sampling"}
            derived = group_close_fields(close) if close else {}
            index.upsert("groups", [_row("groups", fallback, _json(storage, key), derived)])
            counts["groups"] += 1
        elif key.startswith(f"groups/{run_id}/") and key.endswith("/rewards.jsonl"):
            for line in storage.read_bytes(key).decode().splitlines():
                if line.strip():
                    index.upsert("rewards", [_row("rewards", {"run_id": run_id}, json.loads(line))])
                    counts["rewards"] += 1
        elif key.startswith("campaigns/") and key.endswith("/run.json") and len(parts) == 4:
            case_id, campaign_run = parts[1:3]
            if campaign_run != run_id:
                continue
            run = _json(storage, key)
            checkpoint = _json(storage, key[:-len("run.json")] + "checkpoint.json", {})
            next_round = checkpoint.get("next_round", (checkpoint.get("state") or {}).get("next_round"))
            fallback = {"case_id": case_id, "run_id": campaign_run, "next_round": next_round}
            index.upsert("campaigns", [_row("campaigns", fallback, run)])
            counts["campaigns"] += 1
    # Older data roots used a run-level reward file.
    old_rewards = f"rewards/{run_id}.jsonl"
    if not counts["rewards"] and storage.exists(old_rewards):
        for line in storage.read_bytes(old_rewards).decode().splitlines():
            if line.strip():
                index.upsert("rewards", [_row("rewards", {"run_id": run_id}, json.loads(line))])
                counts["rewards"] += 1
    return counts


def rebuild_queue(storage, queue, run_id, tasks):
    """Restore planned tasks against their completion artifacts.

    The caller supplies its plan because unfinished work has no completion file.
    Existing task IDs are preserved by put; use an empty queue for a full rebuild.
    """
    rebuilt = []
    for task in tasks:
        if task.run_id != run_id:
            continue
        payload = task.payload
        result = None
        if task.kind == "episode":
            suffix = task.task_id.removeprefix("episode:")
            record = _json(storage, f"episodes/{suffix}/record.json")
            if record is not None:
                result = {"status": record.get("status"), "failure": record.get("failure")}
        elif task.kind == "close":
            suffix = task.task_id.removeprefix("close:")
            close = _json(storage, f"groups/{suffix}/close.json")
            reward_key = f"groups/{suffix}/rewards.jsonl"
            if close and close.get("status") == "complete" and storage.exists(reward_key):
                rows = [json.loads(line) for line in storage.read_bytes(reward_key).decode().splitlines() if line.strip()]
                required = {"measured_attribution" if item == "measured" else item
                            for item in payload.get("reward_types", [])}
                if required <= {row["type"] for row in rows}:
                    result = {"status": "complete", "failure": None}
        elif task.kind == "campaign":
            suffix = task.task_id.removeprefix("campaign:")
            checkpoint = _json(storage, f"campaigns/{suffix}/checkpoint.json", {})
            run = _json(storage, f"campaigns/{suffix}/run.json", {})
            next_round = checkpoint.get("next_round", (checkpoint.get("state") or {}).get("next_round", 0))
            rounds = run.get("rounds", payload.get("rounds"))
            if rounds is not None and next_round >= rounds:
                result = {"status": "completed", "failure": None}
        data = vars(task).copy()
        data.update(state="done" if result else "pending", result=result, lease_owner=None, lease_until=None)
        rebuilt.append(Task(**data))
    queue.put(rebuilt)
    return rebuilt
