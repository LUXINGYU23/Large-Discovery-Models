"""Public receipt-only, measurement-level data for the comparison dashboard."""
import hashlib
import time

from experiment_service.service import canonical
from tasks.minibinder.feedback.contracts import MOLAR


def semantic_config(config):
    """A relocated profile with the same fingerprint is the same protocol."""
    result = dict(config or {})
    if isinstance(result.get('fingerprint'),str) and result['fingerprint'].startswith('sha256:'):
        result.pop('profile',None)
    return result


def rounds(hub, session_ids):
    if not isinstance(session_ids, list) or any(not isinstance(s, str) for s in session_ids):
        raise ValueError("sessions must be a JSON array of session IDs")
    selected = set(session_ids)
    if not selected:
        return {"groups": [], "generated_at": time.time()}
    groups = {}
    for row in hub.requests():
        if row["session_id"] not in selected:
            continue
        spec = row["spec"]
        assay = spec.get("assay")
        if assay not in {"supernatant_binding", "purified_affinity"}:
            continue
        receipt = (row.get("result") or {}).get("receipt") or {}
        prov = receipt.get("details", {}).get("hub", row["provenance"])
        protocol = {k: prov.get(k) for k in (
            "provider", "provider_version", "config", "is_mock", "measurement_source",
            "destination", "result_unit")}
        protocol['config'] = semantic_config(protocol['config'])
        key = canonical([spec["target_construct_id"], spec.get("conditions"), assay, protocol])
        facet = hashlib.sha256(key.encode()).hexdigest()[:20]
        g = groups.setdefault((facet, row["session_id"]), {
            "facet_id": facet, "session_id": row["session_id"], "target": spec["target_construct_id"],
            "evaluation": assay, "conditions": spec.get("conditions"),
            "provider": prov.get("provider"), "provider_version": prov.get("provider_version"),
            "is_mock": prov.get("is_mock", False), "measurement_source": prov.get("measurement_source"),
            "rounds": {}, "measurements": [], "seen": set(),
        })
        rn = str(spec["round"])
        counts = g["rounds"].setdefault(rn, dict(requests=0, valid=0, positive=0, pending=0,
                                              failed=0, duplicates=0, exact=0, bounded=0))
        counts["requests"] += 1
        if row["state"] in {"QUEUED", "RUNNING"}:
            counts["pending"] += 1
            continue
        if row["state"] != "SUCCEEDED" or receipt.get("outcome") != "valid":
            counts["failed"] += 1
            continue
        mid = prov.get("measurement_id") or row["experiment_id"]
        if mid in g["seen"]:
            counts["duplicates"] += 1
            continue
        g["seen"].add(mid)
        counts["valid"] += 1
        item = {"measurement_id": mid, "experiment_id": row["experiment_id"],
                "candidate_id": spec.get("candidate_id"), "sample_id": receipt.get("sample_id"),
                "sequence": spec.get("sequence"), "round": spec["round"], "state": row["state"],
                "outcome": receipt["outcome"]}
        measurement = receipt["measurement"]
        if assay == "supernatant_binding":
            item["binding_detected"] = measurement["binding_detected"]
            counts["positive"] += int(item["binding_detected"])
        else:
            kd = measurement["kd"]
            item["kd"] = kd
            factor = MOLAR[kd["unit"]] / MOLAR["nM"]
            item["kd_nm"] = {"relation": kd["relation"], "unit": "nM", **{
                k: kd[k] * factor for k in ("value", "lower", "upper") if k in kd}}
            counts["exact" if kd["relation"] == "eq" else "bounded"] += 1
        g["measurements"].append(item)
    for g in groups.values():
        g.pop("seen")
    return {"groups": list(groups.values()), "generated_at": time.time()}
