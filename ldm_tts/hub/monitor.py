"""Lightweight summary collection and explicitly requested local artifacts."""
import json
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

from experiment_service.service import canonical


def collect(hub):
    for session in hub.sessions(local_only=True):
        # Keep terminal evidence unless a resumed runner has published newer state.
        root = Path(session["run_dir"])
        previous = session['summary'].get('hub-status.json', {})
        if previous.get('state') in {'completed', 'stopped', 'failed'}:
            try:
                fresh = json.loads((root/'hub-status.json').read_text(encoding='utf-8'))
                if fresh.get('updated_at', 0) <= previous.get('updated_at', 0):
                    continue
            except (OSError, ValueError):
                continue
        summary = {"collected_at": time.time(), "available": root.is_dir()}
        for name in ("hub-status.json", "summary.json", "status.json", "budget.json"):
            path = root/name
            if path.is_file() and path.stat().st_size < 1_000_000:
                try:
                    summary[name] = json.loads(path.read_text(encoding="utf-8"))
                except (ValueError, OSError):
                    summary[name] = {"read_error": True}
        controller = root/"controller.sqlite3"
        if controller.is_file():
            try:
                with sqlite3.connect(controller.as_uri()+"?mode=ro", uri=True, timeout=.1) as db:
                    summary["ingested_ids"] = [r[0] for r in db.execute("SELECT experiment_id FROM observations")]
            except sqlite3.Error:
                summary["controller_unavailable"] = True
        heart = summary.get("hub-status.json", {})
        if not controller.is_file() and heart.get("method") == "sequence_bo":
            identifiers = heart.get("ingested_ids", [])
            if isinstance(identifiers, list) and all(isinstance(item, str) for item in identifiers):
                summary["ingested_ids"] = identifiers
        summary["stale"] = heart.get("state") not in {"completed", "stopped", "failed"} and time.time()-heart.get("updated_at", 0) > 20
        with hub.store.tx() as db:
            db.execute("UPDATE hub_sessions SET summary=? WHERE id=?", (canonical(summary), session["id"]))


def artifacts(hub, sid, *, path=None, offset=0, limit=200):
    if hub.session(sid).get('read_only'):
        if path is not None:
            raise ValueError('Linked history exposes database records only, not arbitrary source files')
        return {'items':[], 'read_only':True}
    root = Path(hub.session(sid)["run_dir"]).resolve()
    private = hub.local_oracle.directory
    if path is None:
        allowed = {".json", ".jsonl", ".txt", ".log", ".csv", ".md"}
        items = []
        for item in root.rglob("*"):
            resolved = item.resolve()
            if (item.is_file() and item.suffix in allowed and resolved.is_relative_to(root)
                    and not resolved.is_relative_to(private)):
                relative = item.relative_to(root).as_posix()
                if any(word in relative.lower() for word in ("credential", "secret", ".env", "token")):
                    continue
                items.append({"path": relative, "size": item.stat().st_size})
                if len(items) >= 1000:
                    break
        return {"items": items}
    resolved = (root/path).resolve()
    if not resolved.is_relative_to(root) or resolved.is_relative_to(private) or not resolved.is_file():
        raise ValueError("artifact must be a file inside the registered run directory")
    if resolved.suffix not in {".json", ".jsonl", ".txt", ".log", ".csv", ".md"} or \
            any(word in str(path).lower() for word in ("credential", "secret", ".env", "token")):
        raise ValueError("artifact is not a browsable text record")
    offset, limit = max(0, int(offset)), min(200, max(1, int(limit)))
    lines = []
    with resolved.open(encoding="utf-8", errors="replace") as stream:
        for index, line in enumerate(stream):
            if index >= offset+limit:
                break
            if index >= offset:
                lines.append(line[:16000])
    return {"path": path, "offset": offset, "next_offset": offset+len(lines), "text": "".join(lines)}


def comparisons(hub, *, summary=False, include_hidden=False):
    from tasks.minibinder.feedback.contracts import MOLAR
    groups = {}
    excluded = {s['id'] for s in hub.sessions() if s['config'].get('exclude_comparison') or (s.get('hidden') and not include_hidden)} if hasattr(hub,'sessions') else set()
    for row in hub.requests():
        if row['session_id'] in excluded:
            continue
        spec, provenance = row["spec"], row["provenance"]
        result = row.get("result") or {}
        receipt = result.get("receipt") or {}
        provenance = receipt.get("details", {}).get("hub", provenance)
        key = canonical([row["session_id"], spec["target_construct_id"], spec.get("assay", "compute.score"),
                         spec.get("conditions"), provenance["provider"], provenance["provider_version"],
                         provenance["config"], provenance["is_mock"], provenance.get("measurement_source"),
                         provenance.get("destination"), provenance.get("result_unit")])
        g = groups.setdefault(key, {"session_id": row["session_id"], "target": spec["target_construct_id"],
             "evaluation": spec.get("assay", "compute.score"), "conditions": spec.get("conditions"),
             "provider": provenance["provider"], "config": provenance["config"], "is_mock": provenance["is_mock"],
             "provider_version": provenance["provider_version"], "measurement_source": provenance.get("measurement_source"),
             "destination": provenance.get("destination"), "result_unit": provenance.get("result_unit"),
             "requests": 0, "valid": 0, "positive": 0, "failed": 0, "pending": 0,
             "shared": 0, "missing": 0, "exact_kd_molar": [], "bounded_kd": [], "rounds": {},
             "measurements": set(), "executions": set(), "cache_hits": 0, "binding_rounds": {}, "compute_scores": []})
        g["requests"] += 1
        g["shared"] += int(provenance.get("shared", False))
        g["cache_hits"] += int(provenance.get("cache_hit", False))
        if provenance.get("execution_id"):
            g["executions"].add(provenance["execution_id"])
        if row["state"] in {"QUEUED", "RUNNING"}:
            g["pending"] += 1
        elif row["state"] != "SUCCEEDED" or receipt.get("outcome", "valid") != "valid":
            g["failed"] += 1
        elif row["kind"] == hub.adapter.COMPUTE:
            g["missing"] += int(result.get("compute_score") is None)
            g["valid"] += int(result.get("compute_score") is not None)
            if result.get("compute_score") is not None:
                g["compute_scores"].append(result["compute_score"])
        else:
            mid = provenance.get("measurement_id", row["experiment_id"])
            if mid in g["measurements"]:
                continue
            g["measurements"].add(mid)
            g["valid"] += 1
            measurement = receipt["measurement"]
            g["positive"] += int(measurement.get("binding_detected", False))
            if "binding_detected" in measurement:
                rn = str(spec["round"])
                totals = g["binding_rounds"].setdefault(rn, {"valid": 0, "positive": 0})
                totals["valid"] += 1
                totals["positive"] += int(measurement["binding_detected"])
            if "kd" in measurement:
                kd = measurement["kd"]
                if kd["relation"] == "eq":
                    value = kd["value"]*MOLAR[kd["unit"]]
                    g["exact_kd_molar"].append(value)
                    rn = str(spec["round"])
                    g["rounds"][rn] = min(g["rounds"].get(rn, value), value)
                else:
                    g["bounded_kd"].append(kd)
    for g in groups.values():
        g["unique_measurements"] = len(g.pop("measurements"))
        g["physical_executions"] = len(g.pop("executions"))
        g["positive_rate"] = g["positive"]/g["valid"] if g["valid"] and g["evaluation"] == "supernatant_binding" else None
        g["failure_rate"] = g["failed"]/(g["requests"]-g["pending"]) if g["requests"] > g["pending"] else None
    if summary:
        import math
        for g in groups.values():
            values = g.pop('exact_kd_molar')
            g['exact_kd_count'] = len(values)
            g['bounded_kd_count'] = len(g.pop('bounded_kd'))
            bins = defaultdict(int)
            for value in values:
                bins[math.floor(math.log10(value)*2)/2] += 1
            g['kd_histogram'] = [{'log10_molar':k,'count':v} for k,v in sorted(bins.items())]
            g.pop('compute_scores',None)
            g.pop('config',None)
    return {"groups": list(groups.values())}
