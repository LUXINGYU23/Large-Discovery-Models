"""Idempotent Agent tool calls backed by the existing evaluation scheduler."""

import json
import time

from experiment_service.service import ID_PATTERN, Problem, canonical, digest


def declarations(hub):
    return {"items": [{"task": task.task, **tool} for task in hub.tasks.values() for tool in task.tools]}


def _children(hub, task, session, declaration, arguments):
    def structure_lookup(structure_id):
        return hub.structure_owner(session["id"], structure_id)

    for eid, body, required_mock in task.adapter.tool_evaluations(session, declaration, arguments, structure_lookup):
        if not ID_PATTERN.fullmatch(eid):
            raise ValueError("generated evaluation ID is too long")
        stored = hub.store.row("SELECT route FROM hub_bindings WHERE experiment_id=?", (eid,))
        route = json.loads(stored["route"]) if stored else hub.resolve_route(
            body["kind"], body["spec"], session['config'].get('routing_version'))
        if required_mock is not None and required_mock != route["is_mock"]:
            raise Problem(422, "Structure source does not match the session route")
        yield eid, body, route


def submit(hub, request_id, body):
    if (not ID_PATTERN.fullmatch(request_id) or not isinstance(body, dict)
            or set(body) != {"session_id", "tool", "arguments"}
            or any(not isinstance(body[key], str) or not body[key] for key in ("session_id", "tool"))):
        raise ValueError("tool request requires an ID, session_id, tool and arguments")
    identity = digest(body)
    with hub.admission_lock:
        old = hub.store.row("SELECT body_digest FROM hub_tool_requests WHERE id=?", (request_id,))
        if old and old["body_digest"] != identity:
            raise Problem(409, "Tool request ID already has different arguments")
        if old is None:
            session = hub.session(body["session_id"])
            if session.get('read_only'):
                raise Problem(409, 'Linked sessions are read-only')
            name = session["config"].get("requirements", {}).get("task", "minibinder")
            task = hub.tasks.get(name)
            tool = next((t for t in task.tools if t["name"] == body["tool"]), None) if task else None
            if tool is None:
                raise Problem(422, "Tool is not declared by this task")
            children = list(_children(hub, task, session, tool, body["arguments"]))
            with hub.store.tx() as db:
                db.execute("INSERT INTO hub_tool_requests VALUES(?,?,?,?,?)",
                           (request_id, session["id"], tool["name"], identity, time.time()))
                for i, (eid, child, route) in enumerate(children):
                    existing = db.execute("SELECT 1 FROM experiments WHERE experiment_id=?", (eid,)).fetchone()
                    db.execute("INSERT INTO hub_tool_items(request_id,position,experiment_id,body,route,reused) VALUES(?,?,?,?,?,?)",
                               (request_id, i, eid, canonical(child), canonical(route), int(existing is not None)))
        recover(hub, request_id)
        return detail(hub, request_id)


def recover(hub, request_id=None):
    missing = hub.store.rows(
        "SELECT i.* FROM hub_tool_items i LEFT JOIN experiments e USING(experiment_id) "
        "WHERE e.experiment_id IS NULL AND i.error IS NULL AND (? IS NULL OR request_id=?) "
        "ORDER BY i.request_id,i.position", (request_id, request_id),
    )
    for row in missing:
        try:
            hub.submit(row["experiment_id"], json.loads(row["body"]), frozen_route=json.loads(row["route"]))
        except Problem as exc:
            if exc.status >= 500:
                raise
            with hub.store.tx() as db:
                db.execute("UPDATE hub_tool_items SET error=? WHERE request_id=? AND position=?",
                           (str(exc), row["request_id"], row["position"]))


def detail(hub, request_id):
    call = hub.store.row("SELECT id,session_id,tool,created_at FROM hub_tool_requests WHERE id=?", (request_id,))
    if not call:
        raise Problem(404, "Tool request not found")
    jobs = []
    for item in hub.store.rows("SELECT * FROM hub_tool_items WHERE request_id=? ORDER BY position", (request_id,)):
        body = json.loads(item["body"])
        spec = body["spec"]
        eid = item["experiment_id"]
        job = {"job_id": eid, "candidate_id": spec.get("candidate_id"), "status": "pending", "admitted": False,
               "evaluation": hub.adapter.evaluation(body["kind"], spec),
               "evaluation_ref": f"/v1/experiments/{eid}"}
        if item["error"]:
            job.update(status="failed", error=item["error"])
        else:
            try:
                row = hub.get(eid)
            except Problem as exc:
                if exc.status != 404:
                    raise
                jobs.append(job)
                continue
            result = row.get("result") or {}
            provenance = hub.provenance(eid)
            cache_hit = bool(item["reused"] or provenance["cache_hit"] or result.get("reused_stages"))
            job.update(admitted=True, is_mock=provenance["is_mock"], provider=provenance["provider"], cache_hit=cache_hit)
            if row["state"] == "SUCCEEDED":
                job["status"] = result.get("status", "completed")
                job.update({key: result[key] for key in ("compute_score", "structure_id", "affinity_prediction",
                            "artifact_ref", "report_ref", "interface_scores", "physical_executions",
                            "reused_stages", "execution_id", "artifact_id", "design", "elapsed_s",
                            'unit', 'direction', 'score_protocol', 'structure_artifact') if key in result})
            elif row["state"] in {"FAILED", "CANCELED"}:
                job.update(status="failed", error=row.get("failure") or row["state"])
        jobs.append(job)
    return {**call, "jobs": jobs}


SUMMARY = """
WITH counts AS (
 SELECT t.rowid AS seq,t.id,t.session_id,t.tool,t.created_at,COUNT(i.position) AS candidates,
 SUM(CASE WHEN e.state='SUCCEEDED' AND coalesce(json_extract(e.result,'$.status'),'completed')='completed' THEN 1 ELSE 0 END) AS completed,
 SUM(CASE WHEN e.state IN ('FAILED','CANCELED') OR i.error IS NOT NULL
           OR (e.state='SUCCEEDED' AND json_extract(e.result,'$.status')='unavailable') THEN 1 ELSE 0 END) AS failures,
 SUM(CASE WHEN i.reused=1 OR b.cache_hit=1 OR json_array_length(e.result,'$.reused_stages')>0 THEN 1 ELSE 0 END) AS cache_hits,
 SUM(CASE WHEN e.state='RUNNING' THEN 1 ELSE 0 END) AS running,
 MAX(e.finished_at) AS finished_at,
 CASE WHEN min(json_extract(i.route,'$.is_mock'))=1 THEN 'mock'
      WHEN max(json_extract(i.route,'$.is_mock'))=0 THEN 'real' ELSE 'mixed' END AS source
 FROM hub_tool_requests t JOIN hub_tool_items i ON t.id=i.request_id
 LEFT JOIN experiments e USING(experiment_id) LEFT JOIN hub_bindings b USING(experiment_id)
 GROUP BY t.id
), summary AS (
 SELECT *, CASE WHEN failures=candidates THEN 'failed' WHEN completed=candidates THEN 'completed'
 WHEN completed+failures=candidates THEN 'partial' WHEN running+completed+failures>0 THEN 'running'
 ELSE 'queued' END AS status
 FROM counts
)
"""


def listing(hub, query):
    values = {k: query[k] for k in ("session_id", "tool", "status", "source") if query.get(k)}
    where = " AND ".join(f"{key}=?" for key in values) or "1"
    from .tracking import restrict
    where, args = restrict(hub, where, tuple(values.values()))
    limit = min(100, max(1, int(query.get("limit", 50))))
    cursor = max(0, int(query.get("cursor") or 0))
    with hub.store.lock:
        count = hub.store.row(SUMMARY + f"SELECT COUNT(*) AS n FROM summary WHERE {where}", args)["n"]
        rows = hub.store.rows(SUMMARY + f"SELECT * FROM summary WHERE {where} AND seq>? ORDER BY seq LIMIT ?",
                              (*args, cursor, limit + 1))
    for row in rows:
        end = row.pop("finished_at")
        row["elapsed_s"] = max(0, (end if row["status"] in {"failed", "completed", "partial"} and end
                                   else time.time()) - row["created_at"])
    return {"items": rows[:limit], "total": count, "next_cursor": str(rows[limit-1]["seq"]) if len(rows) > limit else None}


def session_stats(hub, session_id):
    counts = hub.store.row(SUMMARY + "SELECT COUNT(*) AS requests, coalesce(SUM(cache_hits),0) AS cache_hits, "
                           "coalesce(SUM(failures),0) AS failures FROM summary WHERE session_id=?", (session_id,))
    rows = hub.store.rows(
        "SELECT DISTINCT e.result,b.job_id FROM hub_tool_items i JOIN hub_tool_requests t ON t.id=i.request_id "
        "JOIN experiments e USING(experiment_id) JOIN hub_bindings b USING(experiment_id) "
        "LEFT JOIN hub_jobs j ON j.id=b.job_id "
        "WHERE t.session_id=? AND (e.state='SUCCEEDED' OR j.executions>0)", (session_id,),
    )
    executions = set()
    for row in rows:
        result = json.loads(row["result"] or "{}")
        if result.get("physical_executions"):
            executions.update(item["id"] for item in result["physical_executions"])
        elif row["job_id"]:
            executions.add(row["job_id"])
    return {**counts, "executions": len(executions)}
