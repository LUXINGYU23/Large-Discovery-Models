"""Rebuild derived rows from data-root relative files."""
import json

from .queue import Task
from .schema import columns

_json = lambda st, k, default=None, known=None: json.loads(st.read_bytes(k)) if (k in known if known is not None else st.exists(k)) else default
def _row(table, *srcs):
    vals = {k: v for s in srcs for k, v in (s or {}).items()}
    return {k: vals[k] for k in columns(table) if k in vals}
group_close_fields = lambda close: {"state": "closed" if close["status"] == "complete" else "closing", "pool_size": len(close["C_t"]),
                                    "selected": close["X_t"], "receipts_ok": sum(r.get("status") == "succeeded" for r in close["receipts"].values())}


def rebuild_index(storage, index, run_id):
    """Upsert rows from stored artifacts in batched table passes; safe to repeat."""
    tables = ("snapshots", "episodes", "groups", "rewards", "campaigns")
    batches, keys = {name: [] for name in tables}, storage.list("")
    known, ep_prefix, grp_prefix = set(keys), f"episodes/{run_id}/", f"groups/{run_id}/"
    for key in keys:
        if key.startswith("snapshots/") and key.endswith("/meta.json"):
            batches["snapshots"].append(_row("snapshots", _json(storage, key, known=known), {"snapshot_id": key[10:-10]}))
        elif key.startswith(ep_prefix) and key.endswith("/record.json") and ".interrupted-" not in (parts := key.split("/"))[-2]:
            base, rec = key[:-12], _json(storage, key, known=known)
            spec = _json(storage, base + "/spec.json", {}, known=known)
            fb = {"episode_id": base, "run_id": run_id, "snapshot_id": "/".join(parts[2:-3]), "group_id": parts[-3], "case_id": parts[2] if len(parts) > 2 else None}
            batches["episodes"].append(_row("episodes", fb, spec.get("endpoint") or {}, spec, rec.get("versions"), rec.get("usage"), {k: rec[k] for k in ("episode_id", "status", "failure") if k in rec}))
        elif key.startswith(grp_prefix) and key.endswith("/group.json"):
            parts, close = key.split("/"), _json(storage, key[:-10] + "close.json", {}, known=known)
            fb = {"run_id": run_id, "snapshot_id": "/".join(parts[2:-2]), "group_id": parts[-2], "case_id": parts[2], "state": "closed" if close.get("status") == "complete" else "sampling"}
            batches["groups"].append(_row("groups", fb, _json(storage, key, known=known), group_close_fields(close) if close else {}))
        elif key.startswith(grp_prefix) and key.endswith("/rewards.jsonl"):
            batches["rewards"].extend(_row("rewards", {"run_id": run_id}, json.loads(ln)) for ln in storage.read_bytes(key).decode().splitlines() if ln.strip())
        elif key.startswith("campaigns/") and key.endswith("/run.json") and len(parts := key.split("/")) == 4 and parts[2] == run_id:
            cp = _json(storage, key[:-8] + "checkpoint.json", {}, known=known)
            nr = cp.get("next_round", (cp.get("state") or {}).get("next_round"))
            batches["campaigns"].append(_row("campaigns", {"case_id": parts[1], "run_id": run_id, "next_round": nr}, _json(storage, key, known=known)))
    if not batches["rewards"] and ((old := f"rewards/{run_id}.jsonl") in known or storage.exists(old)):
        batches["rewards"].extend(_row("rewards", {"run_id": run_id}, json.loads(ln)) for ln in storage.read_bytes(old).decode().splitlines() if ln.strip())
    for name in tables:
        if batches[name]:
            index.upsert(name, batches[name])
    return {name: len(batches[name]) for name in tables}

def rebuild_queue(storage, queue, run_id, tasks):
    """Restore planned tasks against their completion artifacts."""
    from ldm_rl.gateway import assert_no_gateway_credential
    rebuilt = []
    for task in tasks:
        if task.run_id != run_id:
            continue
        payload, result = task.payload, None
        ep = ((payload.get("spec") or {}).get("endpoint")) if isinstance(payload, dict) else None
        if isinstance(ep, dict):
            for field in ("gateway_url", "url"):
                assert_no_gateway_credential(ep.get(field), label=f"{task.task_id}:endpoint.{field}")
        if task.kind == "episode":
            if (rec := _json(storage, f"episodes/{task.task_id.removeprefix('episode:')}/record.json")) is not None:
                result = {"status": rec.get("status"), "failure": rec.get("failure")}
        elif task.kind == "close":
            suf = task.task_id.removeprefix("close:")
            close, rkey = _json(storage, f"groups/{suf}/close.json"), f"groups/{suf}/rewards.jsonl"
            if close and close.get("status") == "complete" and storage.exists(rkey):
                rows = [json.loads(ln) for ln in storage.read_bytes(rkey).decode().splitlines() if ln.strip()]
                if set(payload.get("reward_types", [])) <= {r["type"] for r in rows}:
                    result = {"status": "complete", "failure": None}
        elif task.kind == "campaign":
            suf = task.task_id.removeprefix("campaign:")
            cp, run = _json(storage, f"campaigns/{suf}/checkpoint.json", {}), _json(storage, f"campaigns/{suf}/run.json", {})
            nr, rounds = cp.get("next_round", (cp.get("state") or {}).get("next_round", 0)), run.get("rounds", payload.get("rounds"))
            if rounds is not None and nr >= rounds:
                result = {"status": "completed", "failure": None}
        rebuilt.append(Task(**{**vars(task), "state": "done" if result else "pending", "result": result, "lease_owner": None, "lease_until": None}))
    queue.put(rebuilt)
    return rebuilt
