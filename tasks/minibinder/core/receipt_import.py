"""Shared CSV/JSON parsing for operator receipt imports."""

from __future__ import annotations

import csv
import io
import json

from ldm_tts.async_runtime.wire import canonical

from .assays import ReceiptConflict
from .protocol import validate_receipt

CSV_FIELDS = (
    "experiment_id", "sample_id", "assay", "outcome", "binding_detected",
    "kd_value", "kd_unit", "kd_relation", "kd_lower", "kd_upper", "reason", "report_ref", "details_json",
)


def csv_receipt(row):
    if None in row:
        raise ValueError("row has more fields than the CSV header")
    body = {key: (row.get(key) or "").strip() for key in ("experiment_id", "sample_id", "assay", "outcome")}
    for key in ("reason", "report_ref"):
        if row.get(key):
            body[key] = row[key].strip()
    if row.get("details_json"):
        body["details"] = json.loads(row["details_json"])
    binding = (row.get("binding_detected") or "").strip().lower()
    kd_fields = {key: (row.get(f"kd_{key}") or "").strip()
                 for key in ("value", "unit", "relation", "lower", "upper")}
    kd_fields = {key: value for key, value in kd_fields.items() if value}
    if binding and kd_fields:
        raise ValueError("row contains both qualitative and quantitative results")
    if binding:
        if binding not in ("true", "false"):
            raise ValueError("binding_detected must be true or false")
        body["measurement"] = {"binding_detected": binding == "true"}
    if kd_fields:
        for key in kd_fields.keys() & {"lower", "upper", "value"}:
            kd_fields[key] = float(kd_fields[key])
        body["measurement"] = {"kd": kd_fields}
    return body


def parse_rows(text, file_format):
    text = text.removeprefix("\ufeff")
    if file_format == "csv":
        reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("CSV must have a unique header")
        for row in reader:
            yield reader.line_num, row, csv_receipt
    elif file_format == "json":
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError("JSON import must contain an array of receipts")
        for index, row in enumerate(data, 1):
            yield index, row, None
    else:
        raise ValueError("format must be csv or json")


def match_receipt(store, campaign_id, body):
    if not isinstance(body, dict):
        raise ValueError("receipt must be a JSON object")
    body = dict(body)
    identifiers = {key: body.get(key) for key in ("experiment_id", "sample_id", "assay")}
    for key, value in identifiers.items():
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{key} must be a string")
    if identifiers["experiment_id"]:
        row = store.get(identifiers["experiment_id"])
    elif identifiers["sample_id"]:
        row = store.for_sample(campaign_id, identifiers["sample_id"])
    else:
        raise ValueError("provide sample_id or experiment_id")
    if row is None or row["campaign_id"] != campaign_id:
        raise ValueError("ID not found in this session")
    for key in ("experiment_id", "sample_id", "assay"):
        if not body.get(key):
            body[key] = row[key]
    return validate_receipt(body, row)


def process_batch(store, campaign_id, text, file_format, *, commit=False):
    try:
        parsed = tuple(parse_rows(text, file_format))
    except csv.Error as exc:
        raise ValueError(f"invalid CSV: {exc}") from exc
    if not 1 <= len(parsed) <= 500:
        raise ValueError("import requires 1 to 500 rows")
    rows = []
    matches = {}
    for line, raw, converter in parsed:
        result = {"line": line}
        rows.append(result)
        try:
            body = match_receipt(store, campaign_id, converter(raw) if converter else raw)
            result.update(experiment_id=body["experiment_id"], sample_id=body["sample_id"],
                          assay=body["assay"], outcome=body["outcome"], receipt=body)
            matches.setdefault(body["experiment_id"], []).append(result)
        except (ValueError, TypeError) as exc:
            result.update(status="rejected", error=str(exc))
    for experiment_id, group in matches.items():
        try:
            if len({canonical(row["receipt"]) for row in group}) > 1:
                raise ReceiptConflict("rows in this file disagree for the same experiment")
            for row in group:
                status, _ = store.save(experiment_id, row["receipt"], check_only=not commit)
                row["status"] = status
        except (ReceiptConflict, ValueError) as exc:
            for row in group:
                row.update(status="rejected", error=str(exc))
    return rows
