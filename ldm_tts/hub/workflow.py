"""Operator workflow, independent of scientific evaluation and engine lifecycle."""
import json
import time
from datetime import datetime
from experiment_service.service import canonical, digest


def delivery(route):
    return route.get("delivery", "manual" if route["provider"].startswith("manual.") else "automatic")


def destination(route):
    return route.get("destination", route["provider"])


def describe(hub, row):
    eid, route = row["experiment_id"], row["provenance"]
    link = hub.store.row("SELECT b.id,b.sent_at FROM hub_links l JOIN hub_samples s ON s.id=l.sample_id JOIN hub_batches b ON b.id=s.batch_id WHERE l.experiment_id=?", (eid,))
    saved = hub.store.row("SELECT received_at FROM hub_receipts WHERE experiment_id=?", (eid,))
    method = delivery(route)
    state, waiting = "pending_handoff", "administrator_selection" if method == "manual" else "automatic_dispatch"
    if row["state"] == "SUCCEEDED" or saved:
        state, waiting = "feedback_received", None
    elif row["state"] in {"FAILED", "CANCELED"}:
        state, waiting = ("failed" if row["state"] == "FAILED" else "canceled"), None
    elif method == "manual":
        if link:
            state, waiting = ("awaiting_feedback", "downstream_return") if link["sent_at"] else ("pending_handoff", "administrator_send")
    elif row["state"] == "RUNNING":
        state, waiting = ("awaiting_feedback", "downstream_return") if route.get("execution_id") else ("dispatching", "dispatch_confirmation")
    summary = hub.session(row["session_id"])["summary"]
    consumption = "unknown"
    if eid in summary.get("ingested_ids", []):
        consumption = "consumed"
    elif state == "feedback_received" and row["kind"] != hub.adapter.COMPUTE and not summary.get("stale", True) and "ingested_ids" in summary:
        consumption = "not_consumed"
    accepted = row.get("accepted_at", time.time())
    if isinstance(accepted, str):
        accepted = datetime.fromisoformat(accepted.replace("Z", "+00:00")).timestamp()
    return {"evaluation": hub.adapter.evaluation(row["kind"], row["spec"]), "delivery": method,
            "destination": destination(route), "state": state, "waiting_for": waiting,
            "batch_id": link["id"] if link else None, "consumption": consumption,
            "age_s": max(0, time.time()-accepted)}


def todos(hub):
    from .handoff import batch
    groups = {}
    for row in hub.requests():
        if row.get('read_only'):
            continue
        w, spec = row["workflow"], row["spec"]
        if w["waiting_for"] != "administrator_selection":
            continue
        identity = [row["session_id"], spec["round"], w["evaluation"], spec["target_construct_id"], spec.get("conditions"), w["destination"]]
        key = digest(identity)
        group = groups.setdefault(key, {"id": key, "session_id": row["session_id"], "round": spec["round"],
            "evaluation": w["evaluation"], "target": spec["target_construct_id"], "conditions": spec.get("conditions"),
            "destination": w["destination"], "items": []})
        group["items"].append(row)
    from .tracking import batch_scope
    scope, args = batch_scope(hub)
    batches = [batch(hub, r["id"]) for r in hub.store.rows(f"SELECT b.id FROM hub_batches b WHERE {scope} AND sent_at IS NULL ORDER BY created_at", args)]
    return {"groups": list(groups.values()), "pending_send": batches,
            "request_count": sum(len(g["items"]) for g in groups.values()), "pending_send_count": len(batches)}
