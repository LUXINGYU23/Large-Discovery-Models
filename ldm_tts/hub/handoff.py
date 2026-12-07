"""Arbitrary-size external handoffs with transactional, many-to-one result fanout."""
import csv
import io
import json
import time
import math
from .workflow import delivery, destination
from collections import defaultdict

from experiment_service.service import canonical, digest, Problem, ID_PATTERN
from ldm_tts.engine.run_store import atomic_json_write
from tasks.minibinder.core.receipt_import import csv_receipt
from tasks.minibinder.feedback.cro import _translate_cro_row, validate_column_map


FIELDS = ("batch_id", "cro_sample_id", "plate_id", "well", "sequence", "target_construct_id",
          "assay", "evaluation", "conditions", "outcome", "binding_detected", "kd_value", "kd_unit", "kd_relation",
          "kd_lower", "kd_upper", "compute_score", "unit", "direction", "reason", "is_mock")


def csv_text(rows, fields=FIELDS):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def batch(hub, bid):
    row = hub.store.row("SELECT * FROM hub_batches WHERE id=?", (bid,))
    if row is None:
        raise Problem(404, "Batch not found")
    samples = hub.store.rows("SELECT id,receipt,is_mock FROM hub_samples WHERE batch_id=?", (bid,))
    return {"id": bid, "created_at": row["created_at"], "sent_at": row["sent_at"],
            "manifest": json.loads(row["manifest"]), "received": sum(r["receipt"] is not None for r in samples),
            "sample_count": len(samples), "mock_returns": sum(r["is_mock"] for r in samples)}


def export_batch(hub, body, *, preview=False):
    ids = body.get("experiment_ids")
    bid = body.get("batch_id")
    if not isinstance(bid, str) or not ID_PATTERN.fullmatch(bid):
        raise ValueError("batch_id must be a URL-safe identifier")
    if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids):
        raise ValueError("select distinct experiment_ids")
    dedup, plate = body.get("dedup", True), body.get("plate96", False)
    if type(dedup) is not bool or type(plate) is not bool:
        raise ValueError("dedup and plate96 must be boolean")
    selection = {"experiment_ids": sorted(ids), "dedup": dedup, "plate96": plate}
    with hub.admission_lock:
        existing = hub.store.row("SELECT selection FROM hub_batches WHERE id=?", (bid,))
        if existing:
            if json.loads(existing["selection"]) != selection:
                raise Problem(409, "Batch ID already has a different frozen selection")
            return batch(hub, bid)
        groups, warnings = {}, []
        destinations = set()
        history = hub.store.rows("SELECT body FROM hub_samples")
        historical_sequences = {json.loads(r["body"])["sequence"] for r in history}
        for eid in sorted(ids):
            request = hub.get(eid)
            binding = hub.binding(eid)
            if delivery(binding["route"]) != "manual":
                raise ValueError("only requests requiring manual handoff can be exported")
            destinations.add(destination(binding["route"]))
            if len(destinations) > 1:
                raise ValueError("one handoff list must have one destination; use grouped export")
            if request["state"] not in {"QUEUED", "RUNNING"}:
                raise ValueError(f"{eid}: request is already terminal")
            if hub.store.row("SELECT sample_id FROM hub_links WHERE experiment_id=?", (eid,)):
                raise Problem(409, f"{eid}: already assigned to a batch")
            spec = {**request["spec"], "evaluation": request["spec"].get("assay", "compute.score"),
                    "kind": request["kind"], "result_unit": binding["route"].get("result_unit", "score"), "feedback_source": binding["route"].get("feedback_source", "external")}
            if plate and request["kind"] == hub.adapter.COMPUTE:
                raise ValueError("96-well layout is not applicable to compute requests")
            identity = {k: spec.get(k) for k in ("sequence", "target_construct_id", "evaluation", "conditions", "repeat_id", "feedback_source", "result_unit")}
            # Missing declared conditions are deliberately not assumed compatible.
            key = digest(identity) if dedup and spec.get("conditions") else eid
            sample = groups.setdefault(key, {**spec, "sources": []})
            sample["sources"].append({"session_id": binding["session_id"], "experiment_id": eid,
                                      "candidate_id": spec["candidate_id"], "round": spec["round"],
                                      "design_sources": binding["route"].get("design_sources", [])})
            if spec["sequence"] in historical_sequences:
                warnings.append(f"{eid}: sequence appears in an earlier batch (not reused)")
        grouped = defaultdict(list)
        for sample in groups.values():
            group = digest([sample["target_construct_id"], sample["evaluation"], sample.get("conditions")])
            grouped[group].append(sample)
        samples = []
        for gi, (_, items) in enumerate(sorted(grouped.items()), 1):
            for index, sample in enumerate(items):
                sid = f"{bid}-S{len(samples)+1:05d}"
                samples.append({**sample, "cro_sample_id": sid, "batch_id": bid, "group": gi,
                                "plate_id": f"{bid}-G{gi}-P{index//96+1}" if plate else "",
                                "well": f"{'ABCDEFGH'[(index%96)//12]}{index%12+1:02d}" if plate else ""})
        manifest = {"schema": "ldm-hub-handoff-v1", "batch_id": bid, "dedup": dedup, "plate96": plate,
                    "destination": next(iter(destinations)), "request_count": len(ids), "samples": samples, "warnings": sorted(set(warnings))}
        result = {"id": bid, "manifest": manifest, "sample_count": len(samples), "received": 0, "sent_at": None}
        if preview:
            return result
        with hub.store.tx() as db:
            db.execute("INSERT INTO hub_batches(id,selection,manifest,created_at) VALUES(?,?,?,?)",
                       (bid, canonical(selection), canonical(manifest), time.time()))
            for sample in samples:
                db.execute("INSERT INTO hub_samples(id,batch_id,body) VALUES(?,?,?)",
                           (sample["cro_sample_id"], bid, canonical(sample)))
                for source in sample["sources"]:
                    db.execute("INSERT INTO hub_links VALUES(?,?)", (sample["cro_sample_id"], source["experiment_id"]))
            hub.audit("export", {"batch_id": bid, "requests": len(ids), "samples": len(samples)}, db)
        materialize(hub, bid)
        return batch(hub, bid)


def public_rows(manifest):
    return [{**s, "conditions": canonical(s.get("conditions", {})), "is_mock": ""}
            for s in manifest["samples"]]


def materialize(hub, bid):
    """The committed manifest is authoritative; downloads can repair interrupted file writes."""
    manifest = batch(hub, bid)["manifest"]
    directory = hub.data_dir / "batches" / bid
    directory.mkdir(parents=True, exist_ok=True)
    atomic_json_write(directory / "manifest.json", manifest)
    from tasks.minibinder.feedback.contracts import atomic_write_text
    atomic_write_text(directory / "samples.csv", csv_text(public_rows(manifest)))
    return directory


def mark_sent(hub, bid):
    batch(hub, bid)
    with hub.store.tx() as db:
        db.execute("UPDATE hub_batches SET sent_at=COALESCE(sent_at,?) WHERE id=?", (time.time(), bid))
        hub.audit("mark_sent", {"batch_id": bid}, db)
    return batch(hub, bid)


def export_grouped(hub, body, *, preview=False):
    """Validate all destinations before reserving lists; retries reuse frozen identities."""
    with hub.admission_lock:
        ids = body.get("experiment_ids", [])
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("select distinct experiment_ids")
        groups = defaultdict(list)
        for eid in ids:
            groups[destination(hub.binding(eid)["route"])].append(eid)
        selections = [{**body, "batch_id": body["batch_id"]+(f"-{i}" if len(groups)>1 else ""),
                       "experiment_ids": values} for i, (_, values) in enumerate(sorted(groups.items()), 1)]
        plans = [export_batch(hub, selection, preview=True) for selection in selections]
        if preview:
            return {"items": plans}
        # Admission is serialized; an interrupted export can safely resume with the same IDs.
        return {"items": [export_batch(hub, selection) for selection in selections]}


def import_results(hub, body, *, commit=False):
    with hub.admission_lock:
        return _import_results(hub, body, commit=commit)


def _import_results(hub, body, *, commit=False):
    bid, text = body["batch_id"], body["text"]
    if not isinstance(text, str):
        raise ValueError("text must be CSV text")
    manifest = batch(hub, bid)["manifest"]
    samples = {s["cro_sample_id"]: s for s in manifest["samples"]}
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")), strict=True)
    if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
        raise ValueError("CSV requires unique column names")
    cmap = body.get("column_map")
    if cmap is not None:
        validate_column_map(cmap)
    fixture = hub.store.row("SELECT text FROM hub_fixtures WHERE batch_id=?", (bid,))
    force_mock = fixture is not None  # Server-owned marker survives edits/removal of a CSV column.
    rows, prepared = [], {}
    for line, raw in enumerate(reader, 2):
        if not any(raw.values()):
            continue
        item = {"line": line}
        rows.append(item)
        try:
            if None in raw:
                raise ValueError("too many CSV fields")
            sid = raw.get((cmap or {}).get("columns", {}).get("cro_sample_id", "cro_sample_id"), "")
            sample = samples.get(sid)
            if sample is None:
                raise ValueError("unknown sample ID")
            if raw.get("batch_id") and raw["batch_id"] != bid:
                raise ValueError("batch mismatch")
            for key in ("sequence", "plate_id", "well", "target_construct_id", "assay"):
                if raw.get(key) and raw[key] != sample.get(key):
                    raise ValueError(f"{key} differs from the frozen manifest")
            if raw.get("conditions") and json.loads(raw["conditions"]) != sample.get("conditions", {}):
                raise ValueError("conditions differ from the frozen manifest")
            is_mock = sample.get("feedback_source") == "simulated" or force_mock or str(raw.get("is_mock", "")).lower() in {"true", "1"}
            request_id = sample["sources"][0]["experiment_id"]
            if sample.get("evaluation") == "compute.score":
                if cmap:
                    raise ValueError("assay column maps cannot parse compute results")
                outcome = raw.get("outcome", "completed")
                if outcome not in {"completed", "unavailable"}:
                    raise ValueError("compute outcome must be completed or unavailable")
                value = float(raw["compute_score"]) if outcome == "completed" else None
                if value is not None and not math.isfinite(value):
                    raise ValueError("compute_score must be finite")
                if raw.get("direction") != "maximize" or not raw.get("unit", "").strip():
                    raise ValueError("compute result requires maximize direction and a unit")
                if raw["unit"] != sample["result_unit"]:
                    raise ValueError("compute unit differs from the frozen route")
                observation = {"status": outcome, "compute_score": value, "unit": raw["unit"], "direction": "maximize"}
            elif cmap:
                if cmap["assay"] != sample["assay"]:
                    raise ValueError("column map assay differs from the frozen manifest")
                protocol = sample.get("conditions", {}).get("assay_protocol", sample.get("conditions", {}).get("protocol"))
                if protocol and cmap["assay_protocol"] != protocol:
                    raise ValueError("column map protocol differs from the frozen conditions")
                entry = {**sample, "experiment_id": request_id, "sample_id": request_id, "method": "hub", "campaign_id": "hub"}
                _, receipt = _translate_cro_row(raw, {"plate_id": sample["plate_id"]}, {sid: entry},
                                               {sample["well"]: entry}, cmap, body.get("report_ref", "CRO import"))
                observation = {k: v for k, v in receipt.items() if k not in {"experiment_id", "sample_id", "assay"}}
            else:
                parsed = csv_receipt({**raw, "experiment_id": request_id, "sample_id": request_id, "assay": sample["assay"]})
                observation = {k: v for k, v in parsed.items() if k not in {"experiment_id", "sample_id", "assay"}}
                if body.get("report_ref"):
                    observation["report_ref"] = body["report_ref"]
            normalized = canonical({"observation": observation, "is_mock": is_mock})
            if sid in prepared and prepared[sid][0] != normalized:
                raise ValueError("conflicting rows for the same sample")
            old = hub.store.row("SELECT receipt,is_mock FROM hub_samples WHERE id=?", (sid,))
            if old["receipt"] is not None and old["receipt"] != normalized:
                raise ValueError("conflicting terminal result")
            receipts = []
            for source in sample["sources"]:
                eid = source["experiment_id"]
                provenance = {**hub.provenance(eid), "is_mock": is_mock, "measurement_id": sid,
                              "batch_id": bid, "shared": len(sample["sources"]) > 1}
                if force_mock:
                    provenance["measurement_source"] = {"provider": "mock.lab", "provider_version": "1",
                                                        "config": {"seed": 42, "scenario": "positive"}}
                if sample.get("evaluation") == "compute.score":
                    receipts.append((eid, {**observation, "provenance": provenance}))
                else:
                    receipts.append((eid, hub.adapter.receipt(eid, sample, observation, provenance)))
            prepared[sid] = (normalized, is_mock, receipts)
            item.update(sample_id=sid, status="duplicate" if old["receipt"] else "validated", is_mock=is_mock)
        except (ValueError, TypeError, KeyError) as exc:
            item.update(status="rejected", error=str(exc))
    if not rows:
        raise ValueError("CSV has no result rows")
    valid = not any(r["status"] == "rejected" for r in rows)
    if commit and valid:
        with hub.admission_lock, hub.store.tx() as db:
            # Recheck under the write lock: preview is not a reservation.
            for sid, (normalized, is_mock, receipts) in prepared.items():
                old = db.execute("SELECT receipt FROM hub_samples WHERE id=?", (sid,)).fetchone()[0]
                if old is not None and old != normalized:
                    raise Problem(409, "Result changed since preview")
                db.execute("UPDATE hub_samples SET receipt=?,is_mock=?,received_at=COALESCE(received_at,?) WHERE id=?",
                           (normalized, int(is_mock), time.time(), sid))
                for eid, receipt in receipts:
                    db.execute("INSERT OR IGNORE INTO hub_receipts VALUES(?,?,?,?)",
                               (eid, canonical(receipt), "mock" if is_mock else "wet", time.time()))
            iid = digest([bid, text, cmap])
            db.execute("INSERT OR IGNORE INTO hub_imports VALUES(?,?,?,?,?,?)",
                       (iid, bid, text, canonical(cmap), time.time(), len(rows)))
            hub.audit("import", {"batch_id": bid, "import_id": iid, "rows": len(rows)}, db)
        directory = hub.data_dir / "imports"
        directory.mkdir(exist_ok=True)
        from tasks.minibinder.feedback.contracts import atomic_write_text
        atomic_write_text(directory / f"{iid.split(':')[-1]}.csv", text)
        for row in rows:
            if row["status"] == "validated":
                row["status"] = "accepted"
        hub._wake.set()
    return {"valid": valid, "committed": bool(commit and valid), "rows": rows}


def mock_csv(hub, bid):
    with hub.admission_lock:
        return _mock_csv(hub, bid)


def _mock_csv(hub, bid):
    if not hub.mock_enabled():
        raise Problem(409, "Enable mock before generating a fixture")
    existing = hub.store.row("SELECT text FROM hub_fixtures WHERE batch_id=?", (bid,))
    if existing:
        return existing["text"]
    if any(r["receipt"] for r in hub.store.rows("SELECT receipt FROM hub_samples WHERE batch_id=?", (bid,))):
        raise Problem(409, "Cannot turn a batch with real returns into a mock fixture")
    rows = []
    for sample in batch(hub, bid)["manifest"]["samples"]:
        value = hub.adapter.mock_result(sample, {"provider": "mock.lab", "config": {"seed": 42}})
        row = {**sample, "conditions": canonical(sample.get("conditions", {})), "is_mock": "true",
               "outcome": value["outcome"], "reason": value.get("reason", "")}
        measurement = value.get("measurement", {})
        if "binding_detected" in measurement:
            row["binding_detected"] = str(measurement["binding_detected"]).lower()
        if "kd" in measurement:
            row.update({f"kd_{k}": v for k, v in measurement["kd"].items()})
        rows.append(row)
    text = csv_text(rows)
    with hub.store.tx() as db:
        db.execute("INSERT INTO hub_fixtures VALUES(?,?)", (bid, text))
        hub.audit("mock_fixture", {"batch_id": bid}, db)
    return text
