"""Production-grade CRO 96-well plate reconciliation, atomic export, and multi-campaign import over WP01 HTTP."""

from __future__ import annotations

import csv
import errno
import io
import json
import os
import re
import shutil
import tempfile
from collections import Counter
from hashlib import sha256
from pathlib import Path

from .client import LabClient, LabClientError, resolve_lab_url
from .contracts import (
    AFFINITY,
    ASSAYS,
    FAST,
    OUTCOMES,
    SLOTS,
    TOKEN_VAR,
    CampaignTarget,
    atomic_write_json,
    atomic_write_text,
    canonical_json,
    canonical_sequence,
    nonblank,
    validate_method_name,
    validate_receipt,
    validate_round,
)

MANIFEST_SCHEMA = "cro_manifest_v1"
CRO_DETAILS_SCHEMA = "cro_v1"
WELLS_96 = tuple(f"{row}{col:02d}" for row in "ABCDEFGH" for col in range(1, 13))
PLATE_CSV_FIELDS = ("plate_id", "well", "cro_sample_id", "sequence", "target_construct_id", "round", "assay")
CRO_DETAIL_FIELDS = (
    "sample_batch", "assay_batch", "measured_at", "concentration", "concentration_unit",
    "expression", "purity", "controls", "call_criteria", "qc_status", "fit_status",
    "ka", "kd_off", "rmax", "chi2", "lod", "loq", "curve_ref",
)

VALID_RELATIONS = frozenset({"eq", "lt", "le", "gt", "ge", "interval"})
DEFAULT_OUTCOME_MAP = {o: o for o in OUTCOMES}
DEFAULT_BINDING_MAP = {
    "true": True, "false": False, "positive": True, "negative": False,
    "pos": True, "neg": False, "1": True, "0": False,
}
DEFAULT_RELATION_MAP = {
    "eq": "eq", "=": "eq", "lt": "lt", "<": "lt", "le": "le", "<=": "le",
    "gt": "gt", ">": "gt", "ge": "ge", ">=": "ge", "interval": "interval",
}
_INLINE_KD_RE = re.compile(r"^\s*(<=|>=|<|>|=)\s*(.+?)\s*$")
_RECONCILE_REPORT_NAME = "reconcile-report.json"


def load_manifest_prior(manifest_path: Path) -> tuple[set[str], dict[str, set[str]]]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    _validate_manifest(manifest)
    seqs: set[str] = set()
    ids_by_method: dict[str, set[str]] = {}
    for entry in manifest["entries"]:
        seqs.add(canonical_sequence(entry["sequence"]))
        method = nonblank(entry["method"], "entry.method")
        cid = nonblank(entry["candidate_id"], "entry.candidate_id")
        ids_by_method.setdefault(method, set()).add(cid)
    return seqs, ids_by_method


def _load_prior_reconcile_state(root_dir: Path, round_number: int) -> tuple[set[str], dict[str, set[str]]]:
    prior_seqs: set[str] = set()
    prior_ids: dict[str, set[str]] = {}
    for prev_round in range(1, round_number):
        prev_dir = root_dir / f"round-{prev_round}"
        report_path = prev_dir / _RECONCILE_REPORT_NAME
        if not report_path.is_file():
            raise ValueError(
                f"cannot publish round {round_number}: prior round-{prev_round} reconcile report is missing in {root_dir}"
            )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(report, dict) or report.get("round") != prev_round or not isinstance(report.get("selected"), dict):
            raise ValueError(f"invalid prior reconcile report: {report_path}")
        for method, rows in report["selected"].items():
            if not isinstance(rows, list):
                raise ValueError(f"invalid prior reconcile report: {report_path}")
            method_ids = prior_ids.setdefault(method, set())
            for row in rows:
                if not isinstance(row, dict) or "sequence" not in row or "candidate_id" not in row:
                    raise ValueError(f"invalid prior reconcile report: {report_path}")
                prior_seqs.add(canonical_sequence(row["sequence"]))
                method_ids.add(nonblank(row["candidate_id"], "candidate_id"))
    return prior_seqs, prior_ids


def _validate_published_panel(method: str, rows: list[dict], round_number: int, quota: int) -> None:
    if not isinstance(rows, list) or len(rows) != quota:
        raise ValueError(f"method {method} round-{round_number} panel requires exactly {quota} candidates")
    seen_ids: set[str] = set()
    seen_seqs: set[str] = set()
    for index, item in enumerate(rows, 1):
        if not isinstance(item, dict) or set(item.keys()) != {"candidate_id", "sequence", "round"}:
            raise ValueError(f"invalid round-{round_number} row {index} for method {method}")
        cid = nonblank(item["candidate_id"], "candidate_id")
        seq = canonical_sequence(item["sequence"])
        if item["sequence"] != seq or item["round"] != round_number:
            raise ValueError(f"invalid round-{round_number} row {index} for method {method}")
        if cid in seen_ids:
            raise ValueError(f"duplicate candidate_id {cid!r} in method {method} round-{round_number} panel")
        if seq in seen_seqs:
            raise ValueError(f"duplicate sequence in method {method} round-{round_number} panel")
        seen_ids.add(cid)
        seen_seqs.add(seq)


def _sha256_bytes(data: bytes) -> str:
    return sha256(data).hexdigest()


def _coerce_targets(campaigns) -> list[CampaignTarget]:
    default_token = os.environ.get(TOKEN_VAR)
    targets = []
    for item in campaigns:
        if isinstance(item, CampaignTarget):
            targets.append(item)
        else:
            method, campaign_id, location = item
            targets.append(CampaignTarget(
                method=nonblank(method, "method"),
                campaign_id=nonblank(campaign_id, "campaign_id"),
                lab_url=resolve_lab_url(location),
                token=default_token,
            ))
    return targets


def _normalize_well(value: str) -> str:
    raw = nonblank(value, "well").upper()
    if len(raw) == 2 and raw[0] in "ABCDEFGH" and raw[1].isdigit():
        raw = f"{raw[0]}0{raw[1]}"
    if raw not in WELLS_96:
        raise ValueError(f"unsupported 96-well coordinate: {value}")
    return raw


def _route_exp_key(entry: dict) -> tuple[str, str, str]:
    return (entry["method"], entry["campaign_id"], entry["experiment_id"])


def _validate_manifest(manifest: dict) -> tuple[dict[str, dict], dict[str, dict]]:
    if not isinstance(manifest, dict) or manifest.get("schema_version") != MANIFEST_SCHEMA:
        raise ValueError("unsupported manifest schema_version")
    nonblank(manifest.get("plate_id"), "manifest.plate_id")
    if manifest.get("assay") not in ASSAYS:
        raise ValueError("manifest has unsupported assay")
    entries = manifest.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("manifest must contain a nonempty entries array")
    by_sample: dict[str, dict] = {}
    by_well: dict[str, dict] = {}
    seen_route_exp: set[tuple[str, str, str]] = set()
    for entry in entries:
        cid = nonblank(entry.get("cro_sample_id"), "entry.cro_sample_id")
        well = _normalize_well(entry.get("well"))
        nonblank(entry.get("method"), "entry.method")
        nonblank(entry.get("campaign_id"), "entry.campaign_id")
        nonblank(entry.get("experiment_id"), "entry.experiment_id")
        rkey = _route_exp_key(entry)
        if cid in by_sample or well in by_well or rkey in seen_route_exp:
            raise ValueError("manifest contains duplicate cro_sample_id, well, or routed experiment_id")
        by_sample[cid] = entry
        by_well[well] = entry
        seen_route_exp.add(rkey)
    return by_sample, by_well


def reconcile_round_panels(
    *, round_number: int, method_panels: dict[str, list[dict]],
    prior_sequences: set[str] | tuple[str, ...] = (),
    prior_candidate_ids: dict[str, set[str]] | None = None,
    quota: int = SLOTS,
) -> dict:
    """Resolve cross-method and prior-round duplicate sequences BEFORE WP01 dispatch.

    Each method supplies an ordered shortlist (primary + backups). Slots are allocated
    deterministically in round-robin order across sorted methods; collisions are skipped
    and replaced from each method's own backup queue so every method dispatches `quota`
    distinct sequences with zero cross-method or cross-stage duplicates.
    """
    validate_round(round_number)
    if not method_panels:
        raise ValueError("method_panels must be nonempty")
    if type(quota) is not int or not 1 <= quota <= SLOTS:
        raise ValueError(f"quota must be between 1 and {SLOTS}")

    prior = {canonical_sequence(seq) for seq in prior_sequences}
    methods = sorted(validate_method_name(m) for m in method_panels)
    if len(set(methods)) != len(methods):
        raise ValueError("method names must be distinct")
    for method in methods:
        if not isinstance(method_panels[method], list):
            raise ValueError(f"shortlist for method {method} must be a JSON array")
    cursors = {m: 0 for m in methods}
    selected: dict[str, list[dict]] = {m: [] for m in methods}
    selected_ids: dict[str, set[str]] = {
        m: {nonblank(cid, "candidate_id") for cid in (prior_candidate_ids or {}).get(m, ())}
        for m in methods
    }
    skipped: dict[str, list[dict]] = {m: [] for m in methods}
    claimed: dict[str, str] = {}

    for _ in range(quota):
        for method in methods:
            queue = method_panels[method]
            chosen = None
            while cursors[method] < len(queue):
                row_idx = cursors[method] + 1
                row = queue[cursors[method]]
                cursors[method] += 1
                if not isinstance(row, dict) or not {"candidate_id", "sequence"} <= row.keys() or \
                        row.keys() - {"candidate_id", "sequence", "round"}:
                    raise ValueError(f"invalid shortlist row {row_idx} for method {method}")
                if "round" in row and row["round"] != round_number:
                    raise ValueError(f"shortlist row {row_idx} for method {method} has round {row['round']} != {round_number}")
                seq = canonical_sequence(row["sequence"])
                cid = nonblank(row["candidate_id"], "candidate_id")
                if seq in prior:
                    skipped[method].append({"candidate_id": cid, "sequence": seq, "reason": "prior_round_duplicate"})
                    continue
                if seq in claimed:
                    skipped[method].append({
                        "candidate_id": cid, "sequence": seq,
                        "reason": f"duplicate_with_{claimed[seq]}",
                    })
                    continue
                if cid in selected_ids[method]:
                    raise ValueError(f"duplicate candidate_id {cid!r} in shortlist for method {method}")
                claimed[seq] = method
                selected_ids[method].add(cid)
                chosen = {"candidate_id": cid, "sequence": seq, "round": round_number}
                break
            if chosen is None:
                raise ValueError(
                    f"method {method} exhausted backups after {len(selected[method])}/{quota} unique sequences"
                )
            selected[method].append(chosen)

    for method in methods:
        _validate_published_panel(method, selected[method], round_number, quota)
    return {"round": round_number, "quota": quota, "selected": selected, "skipped": skipped}


def publish_reconciled_panels(
    *, round_number: int, method_panels: dict[str, list[dict]], out_dir: Path,
    prior_sequences: set[str] | tuple[str, ...] = (),
    prior_candidate_ids: dict[str, set[str]] | None = None,
    expected_methods: int = 3, quota: int = SLOTS,
) -> dict:
    """Reconcile round shortlists and atomically publish `<out_dir>/round-<N>/{<method>.json,reconcile-report.json}`."""
    validate_round(round_number)
    validated_panels = {validate_method_name(m): rows for m, rows in method_panels.items()}
    if len(validated_panels) != len(method_panels):
        raise ValueError("method names must be distinct")
    if expected_methods is not None and len(validated_panels) != expected_methods:
        raise ValueError(f"reconcile requires exactly {expected_methods} distinct methods; got {len(validated_panels)}")
    root_dir = Path(out_dir).resolve()
    prior_report_seqs, prior_report_ids = _load_prior_reconcile_state(root_dir, round_number)
    combined_prior = {canonical_sequence(seq) for seq in prior_sequences} | prior_report_seqs
    combined_prior_ids: dict[str, set[str]] = {m: set(ids) for m, ids in prior_report_ids.items()}
    for method, ids in (prior_candidate_ids or {}).items():
        combined_prior_ids.setdefault(method, set()).update(ids)
    result = reconcile_round_panels(
        round_number=round_number, method_panels=validated_panels,
        prior_sequences=combined_prior, prior_candidate_ids=combined_prior_ids, quota=quota,
    )
    root_dir.mkdir(parents=True, exist_ok=True)
    round_dir = root_dir / f"round-{round_number}"
    stage_dir = Path(tempfile.mkdtemp(dir=root_dir, prefix=f".round-{round_number}.stage-"))
    try:
        report_file = (stage_dir / _RECONCILE_REPORT_NAME).resolve()
        expected_files: dict[str, str] = {}
        resolved_targets: set[Path] = {report_file}
        for method, rows in result["selected"].items():
            _validate_published_panel(method, rows, round_number, quota)
            rel = f"{method}.json"
            target_file = (stage_dir / rel).resolve()
            if target_file.parent != stage_dir.resolve() or target_file in resolved_targets:
                raise ValueError(f"colliding output path for method {method!r}")
            resolved_targets.add(target_file)
            atomic_write_json(target_file, rows)
            expected_files[rel] = canonical_json(rows)
        atomic_write_json(report_file, result)
        expected_files[_RECONCILE_REPORT_NAME] = canonical_json(result)
        try:
            os.rename(stage_dir, round_dir)
            stage_dir = None
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            for rel, expected_canonical in expected_files.items():
                existing_file = round_dir / rel
                if not existing_file.is_file():
                    raise ValueError(f"existing reconcile directory {round_dir} is incomplete: missing {rel}") from exc
                if canonical_json(json.loads(existing_file.read_text(encoding="utf-8"))) != expected_canonical:
                    raise ValueError(f"existing reconcile directory {round_dir} differs; refusing to overwrite") from exc
    finally:
        if stage_dir is not None and stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
    return {
        "round": round_number, "quota": quota, "out_dir": str(root_dir), "round_dir": str(round_dir),
        "methods": sorted(result["selected"]),
        "skipped_counts": {m: len(v) for m, v in result["skipped"].items()},
    }


def export_cro_plate(
    *, round_number: int, plate_id: str, campaigns,
    out_dir: Path, expected_campaigns: int = 3, per_campaign: int = SLOTS,
    prior_manifests: tuple[Path, ...] = (), require_wet: bool = True,
) -> dict:
    validate_round(round_number)
    plate_id = nonblank(plate_id, "plate_id")
    targets = _coerce_targets(campaigns)
    if not targets:
        raise ValueError("at least one --campaign is required")
    if expected_campaigns is not None and len(targets) != expected_campaigns:
        raise ValueError(f"CRO plate export requires exactly {expected_campaigns} campaigns; got {len(targets)}")
    if type(per_campaign) is not int or not 1 <= per_campaign <= SLOTS:
        raise ValueError(f"per_campaign must be between 1 and {SLOTS}")

    methods = [t.method for t in targets]
    if len(set(methods)) != len(methods):
        raise ValueError("campaign methods must be distinct")

    prior_sequences: dict[str, tuple[str, int, str]] = {}
    for manifest_path in prior_manifests:
        prior = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        _validate_manifest(prior)
        for item in prior["entries"]:
            seq = canonical_sequence(item["sequence"])
            prior_sequences.setdefault(seq, (item["method"], item["round"], item["candidate_id"]))

    current_rows = []
    constructs = set()
    assays = set()
    expected_backend = "wet" if require_wet else None
    for target in targets:
        client = LabClient(target.lab_url, token=target.token, expected_backend=expected_backend)
        info = client.info()
        if require_wet and info.get("backend") != "wet":
            raise ValueError(f"campaign {target.method} uses backend {info.get('backend')!r}; CRO export requires 'wet'")
        all_requests = client.list_requests(target.campaign_id, pending_only=False)
        for prior_row in all_requests:
            if prior_row["round"] < round_number:
                prior_sequences.setdefault(
                    prior_row["sequence"], (target.method, prior_row["round"], prior_row["candidate_id"])
                )
        pending = [r for r in all_requests if r["round"] == round_number and r["receipt"] is None]
        if len(pending) != per_campaign:
            raise ValueError(
                f"campaign {target.method} ({target.campaign_id}) round {round_number} has {len(pending)} pending samples; "
                f"expected {per_campaign}"
            )
        for row in pending:
            constructs.add(row["target_construct_id"])
            assays.add(row["assay"])
            current_rows.append((target.method, target.campaign_id, row))

    if len(constructs) != 1 or len(assays) != 1:
        raise ValueError("all campaigns in a CRO plate must share one target_construct_id and assay")
    if len(current_rows) > len(WELLS_96):
        raise ValueError(f"plate has {len(current_rows)} samples, exceeding 96 wells")

    seen_in_plate: dict[str, tuple[str, str]] = {}
    duplicates = []
    prior_conflicts = []
    for method, _, row in current_rows:
        seq = row["sequence"]
        if seq in seen_in_plate:
            prev_method, prev_cand = seen_in_plate[seq]
            duplicates.append(f"{prev_method}:{prev_cand} == {method}:{row['candidate_id']}")
        else:
            seen_in_plate[seq] = (method, row["candidate_id"])
        if seq in prior_sequences:
            prev_method, prev_round, prev_cand = prior_sequences[seq]
            prior_conflicts.append(
                f"{method}:{row['candidate_id']} repeats {prev_method}:{prev_cand} (round {prev_round})"
            )
    if duplicates:
        raise ValueError("duplicate sequences across plate campaigns: " + "; ".join(duplicates))
    if prior_conflicts:
        raise ValueError("sequences already tested in prior rounds: " + "; ".join(prior_conflicts))

    current_rows.sort(key=lambda item: (item[0], item[2]["experiment_id"]))
    target_construct_id = next(iter(constructs))
    assay = next(iter(assays))
    entries = []
    for index, (method, campaign_id, row) in enumerate(current_rows):
        well = WELLS_96[index]
        cro_sample_id = f"{plate_id}_{well}"
        entries.append({
            "well": well,
            "cro_sample_id": cro_sample_id,
            "method": method,
            "campaign_id": campaign_id,
            "candidate_id": row["candidate_id"],
            "experiment_id": row["experiment_id"],
            "sample_id": row["sample_id"],
            "sequence": row["sequence"],
            "target_construct_id": target_construct_id,
            "round": round_number,
            "assay": assay,
        })

    manifest = {
        "schema_version": MANIFEST_SCHEMA,
        "plate_id": plate_id,
        "round": round_number,
        "assay": assay,
        "target_construct_id": target_construct_id,
        "entries": entries,
    }
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, PLATE_CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    for entry in entries:
        writer.writerow({
            "plate_id": plate_id,
            "well": entry["well"],
            "cro_sample_id": entry["cro_sample_id"],
            "sequence": entry["sequence"],
            "target_construct_id": target_construct_id,
            "round": round_number,
            "assay": assay,
        })
    plate_csv_text = buffer.getvalue()

    # Publish the entire plate bundle atomically as one directory rename so concurrent exports cannot mix files.
    out_dir = Path(out_dir).resolve()
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(dir=out_dir.parent, prefix=f".{out_dir.name}.stage-"))
    try:
        atomic_write_json(stage_dir / "manifest.json", manifest)
        atomic_write_text(stage_dir / "plate.csv", plate_csv_text)
        try:
            os.rename(stage_dir, out_dir)
            stage_dir = None
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            existing_manifest_path = out_dir / "manifest.json"
            existing_csv_path = out_dir / "plate.csv"
            if not (existing_manifest_path.is_file() and existing_csv_path.is_file()):
                raise ValueError(f"target export directory {out_dir} exists with incomplete files") from exc
            existing_manifest = json.loads(existing_manifest_path.read_text(encoding="utf-8"))
            existing_csv_bytes = existing_csv_path.read_bytes()
            if canonical_json(existing_manifest) != canonical_json(manifest) or existing_csv_bytes != plate_csv_text.encode("utf-8"):
                raise ValueError(f"existing export at {out_dir} differs from current export; refusing to overwrite") from exc
    finally:
        if stage_dir is not None and stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)

    manifest_path = out_dir / "manifest.json"
    plate_csv_path = out_dir / "plate.csv"
    return {
        "plate_id": plate_id, "round": round_number, "assay": assay,
        "target_construct_id": target_construct_id, "count": len(entries),
        "plate_csv": str(plate_csv_path), "manifest_json": str(manifest_path),
        "manifest_sha256": _sha256_bytes(manifest_path.read_bytes()),
        "plate_csv_sha256": _sha256_bytes(plate_csv_path.read_bytes()),
    }


def _load_column_map(path: Path) -> dict:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_column_map(raw)


def validate_column_map(raw: dict) -> dict:
    """Validate in-memory maps as well as legacy files with the same contract."""
    if not isinstance(raw, dict) or not isinstance(raw.get("columns"), dict):
        raise ValueError("column map must be a JSON object with a columns mapping")
    if any(not isinstance(k, str) or not isinstance(v, str) or not v.strip()
           for k, v in raw["columns"].items()):
        raise ValueError("columns must map names to nonempty CSV headers")
    assay = nonblank(raw.get("assay"), "column_map.assay")
    if assay not in ASSAYS:
        raise ValueError(f"unsupported column_map.assay: {assay}")
    nonblank(raw.get("assay_protocol"), "assay_protocol")
    details_cols = raw.get("details_columns") or {}
    if not isinstance(details_cols, dict) or set(details_cols) - set(CRO_DETAIL_FIELDS):
        raise ValueError("details_columns contains unsupported CRO detail keys")
    if "outcome_map" in raw:
        omap = raw["outcome_map"]
        if not isinstance(omap, dict) or any(v not in OUTCOMES for v in omap.values()):
            raise ValueError("outcome_map values must be supported WP01 outcomes")
    if "binding_map" in raw:
        bmap = raw["binding_map"]
        if not isinstance(bmap, dict) or any(type(v) is not bool for v in bmap.values()):
            raise ValueError("binding_map values must be JSON booleans")
    if "relation_map" in raw:
        rmap = raw["relation_map"]
        if not isinstance(rmap, dict) or any(v not in VALID_RELATIONS for v in rmap.values()):
            raise ValueError("relation_map values must be supported kd relations")
    return raw


def _cell(row: dict, columns: dict, logical: str) -> str:
    header = columns.get(logical)
    if not header:
        return ""
    return (row.get(header) or "").strip()


def _normalize_map(mapping: dict | None, default: dict) -> dict:
    merged = {k.lower(): v for k, v in default.items()}
    for k, v in (mapping or {}).items():
        merged[str(k).strip().lower()] = v
    return merged


def _translate_cro_row(raw: dict, manifest: dict, by_sample: dict, by_well: dict, cmap: dict, report_ref: str):
    if None in raw:
        raise ValueError("CSV row has more fields than the header")
    cols = cmap["columns"]
    plate_val = _cell(raw, cols, "plate_id")
    cro_id = _cell(raw, cols, "cro_sample_id")
    well_raw = _cell(raw, cols, "well")
    well = _normalize_well(well_raw) if well_raw else ""

    if plate_val and plate_val != manifest["plate_id"]:
        raise ValueError(f"plate_id mismatch: {plate_val} != {manifest['plate_id']}")
    if not cro_id and not (plate_val and well):
        raise ValueError("row must provide cro_sample_id or both plate_id and well")
    entry_by_id = by_sample.get(cro_id) if cro_id else None
    entry_by_well = by_well.get(well) if well else None
    if cro_id and entry_by_id is None:
        raise ValueError(f"unknown cro_sample_id: {cro_id}")
    if well and entry_by_well is None:
        raise ValueError(f"unknown well: {well}")
    if entry_by_id is not None and entry_by_well is not None and _route_exp_key(entry_by_id) != _route_exp_key(entry_by_well):
        raise ValueError(f"cro_sample_id {cro_id} does not match well {well}")
    entry = entry_by_id or entry_by_well

    seq_val = _cell(raw, cols, "sequence")
    if seq_val and canonical_sequence(seq_val) != entry["sequence"]:
        raise ValueError("sequence does not match manifest entry")

    outcome_map = _normalize_map(cmap.get("outcome_map"), DEFAULT_OUTCOME_MAP)
    raw_outcome = _cell(raw, cols, "outcome").lower()
    if raw_outcome not in outcome_map:
        raise ValueError(f"unmapped outcome value: {raw_outcome!r}")
    outcome = outcome_map[raw_outcome]

    cro_details = {
        "schema_version": CRO_DETAILS_SCHEMA,
        "plate_id": manifest["plate_id"],
        "well": entry["well"],
        "cro_sample_id": entry["cro_sample_id"],
        "target_construct_id": entry["target_construct_id"],
        "assay_protocol": cmap["assay_protocol"],
    }
    for key, header in (cmap.get("details_columns") or {}).items():
        val = (raw.get(header) or "").strip()
        if val:
            cro_details[key] = val

    body = {
        "experiment_id": entry["experiment_id"],
        "sample_id": entry["sample_id"],
        "assay": entry["assay"],
        "outcome": outcome,
        "report_ref": report_ref,
        "details": {"cro": cro_details},
    }

    if outcome == "valid":
        if entry["assay"] == FAST:
            binding_map = _normalize_map(cmap.get("binding_map"), DEFAULT_BINDING_MAP)
            raw_binding = _cell(raw, cols, "binding_detected").lower()
            if raw_binding not in binding_map:
                raise ValueError(f"unmapped binding_detected value: {raw_binding!r}")
            body["measurement"] = {"binding_detected": binding_map[raw_binding]}
        elif entry["assay"] == AFFINITY:
            rel_map = _normalize_map(cmap.get("relation_map"), DEFAULT_RELATION_MAP)
            raw_rel = _cell(raw, cols, "kd_relation").lower()
            val_s = _cell(raw, cols, "kd_value")
            if not raw_rel and val_s:
                match = _INLINE_KD_RE.match(val_s)
                if match:
                    raw_rel, val_s = match.group(1), match.group(2)
            raw_rel = raw_rel or "eq"
            if raw_rel not in rel_map:
                raise ValueError(f"unmapped kd_relation value: {raw_rel!r}")
            relation = rel_map[raw_rel]
            unit = _cell(raw, cols, "kd_unit") or cmap.get("default_kd_unit", "")
            if not unit:
                raise ValueError("missing kd_unit")
            if relation == "interval":
                lower_s, upper_s = _cell(raw, cols, "kd_lower"), _cell(raw, cols, "kd_upper")
                if not lower_s or not upper_s:
                    raise ValueError("interval kd requires kd_lower and kd_upper")
                kd = {"lower": float(lower_s), "upper": float(upper_s), "unit": unit, "relation": "interval"}
            else:
                if not val_s:
                    raise ValueError("missing kd_value")
                kd = {"value": float(val_s), "unit": unit, "relation": relation}
            body["measurement"] = {"kd": kd}
    else:
        body["reason"] = _cell(raw, cols, "reason") or _cell(raw, cols, "outcome")

    receipt = validate_receipt(body, entry)
    return entry, receipt


def import_cro_results(
    *, manifest_path: Path, campaigns, column_map_path: Path,
    report_ref: str, csv_path: Path, check_only: bool = False,
    audit_out: Path | None = None, require_wet: bool = True,
) -> tuple[list[dict], bool]:
    report_ref = nonblank(report_ref, "report_ref")
    manifest_bytes = Path(manifest_path).read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    by_sample, by_well = _validate_manifest(manifest)
    cmap = _load_column_map(column_map_path)
    if cmap["assay"] != manifest["assay"]:
        raise ValueError(f"column map assay {cmap['assay']!r} does not match manifest assay {manifest['assay']!r}")

    expected_backend = "wet" if require_wet else None
    routes: dict[tuple[str, str], tuple[LabClient, dict[str, dict]]] = {}
    for target in _coerce_targets(campaigns):
        key = (target.method, target.campaign_id)
        if key in routes:
            raise ValueError(f"duplicate campaign route: {key}")
        client = LabClient(target.lab_url, token=target.token, expected_backend=expected_backend)
        info = client.info()
        if require_wet and info.get("backend") != "wet":
            raise ValueError(f"campaign {target.method} uses backend {info.get('backend')!r}; CRO import requires 'wet'")
        if info.get("backend") == "dry":
            raise ValueError(f"campaign {target.method} uses dry backend; refusing CRO import")
        registered = {
            row["experiment_id"]: row
            for row in client.list_requests(target.campaign_id, pending_only=False)
        }
        routes[key] = (client, registered)

    csv_bytes = Path(csv_path).read_bytes()
    csv_text = csv_bytes.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(csv_text, newline=""), strict=True)
    if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
        raise ValueError("CRO CSV must have a unique header")
    raw_rows = [
        (reader.line_num, row) for row in reader
        if any((v or "").strip() for k, v in row.items() if k is not None) or None in row
    ]
    if not raw_rows:
        raise ValueError("CRO CSV contains no data rows")

    results: list[dict] = []
    by_exp: dict[tuple[str, str, str], list[tuple[dict, dict, dict]]] = {}
    for line, raw in raw_rows:
        item = {"line": line}
        results.append(item)
        try:
            entry, receipt = _translate_cro_row(raw, manifest, by_sample, by_well, cmap, report_ref)
            route_key = (entry["method"], entry["campaign_id"])
            if route_key not in routes:
                raise ValueError(f"no --campaign route provided for {entry['method']} ({entry['campaign_id']})")
            _, registered_index = routes[route_key]
            registered = registered_index.get(entry["experiment_id"])
            if registered is None:
                raise ValueError(f"experiment_id {entry['experiment_id']} is not registered in target run")
            for field in ("campaign_id", "round", "candidate_id", "sequence", "target_construct_id", "assay", "sample_id"):
                if registered.get(field) != entry[field]:
                    raise ValueError(f"target run handoff mismatch on {field} for {entry['experiment_id']}")
            item.update(
                well=entry["well"], cro_sample_id=entry["cro_sample_id"],
                method=entry["method"], campaign_id=entry["campaign_id"],
                experiment_id=entry["experiment_id"], sample_id=entry["sample_id"],
                outcome=receipt["outcome"],
            )
            by_exp.setdefault(_route_exp_key(entry), []).append((item, entry, receipt))
        except (ValueError, TypeError) as exc:
            item.update(status="rejected", error=str(exc))

    for _, group in by_exp.items():
        if len({canonical_json(receipt) for _, _, receipt in group}) > 1:
            for item, _, _ in group:
                item.update(status="rejected", error="conflicting rows in CRO CSV for the same sample")

    # Phase 2: preflight validate every locally valid row before any write.
    validated_groups: list[tuple[LabClient, list[tuple[dict, dict, dict]]]] = []
    for _, group in by_exp.items():
        if any(item.get("status") == "rejected" for item, _, _ in group):
            continue
        _, entry0, receipt0 = group[0]
        client, _ = routes[(entry0["method"], entry0["campaign_id"])]
        try:
            reply = client.validate_receipt(receipt0)
            for item, _, _ in group:
                item["status"] = reply["status"]
                if reply.get("received_at") is not None:
                    item["received_at"] = reply["received_at"]
            validated_groups.append((client, group))
        except LabClientError as exc:
            for item, _, _ in group:
                err_row = {"status": "rejected", "error": str(exc)}
                if exc.status_code is not None:
                    err_row["http_status"] = exc.status_code
                item.update(err_row)

    has_error = any(item.get("status") in ("rejected", "unknown") for item in results)
    if not check_only and not has_error:
        for client, group in validated_groups:
            _, _, receipt0 = group[0]
            try:
                reply = client.submit_receipt(receipt0)
                for item, _, _ in group:
                    item["status"] = reply["status"]
                    if reply.get("received_at") is not None:
                        item["received_at"] = reply["received_at"]
            except LabClientError as exc:
                row_status = "unknown" if exc.transient else "rejected"
                for item, _, _ in group:
                    err_row = {"status": row_status, "error": str(exc)}
                    if exc.status_code is not None:
                        err_row["http_status"] = exc.status_code
                    item.update(err_row)
        has_error = any(item.get("status") in ("rejected", "unknown") for item in results)

    if audit_out is not None:
        audit_payload = {
            "mode": "check_only" if check_only else "commit",
            "plate_id": manifest["plate_id"],
            "round": manifest["round"],
            "assay": manifest["assay"],
            "report_ref": report_ref,
            "manifest_sha256": _sha256_bytes(manifest_bytes),
            "csv_sha256": _sha256_bytes(csv_bytes),
            "has_error": has_error,
            "counts": dict(Counter(item.get("status", "unknown") for item in results)),
            "rows": results,
        }
        atomic_write_json(audit_out, audit_payload)

    return results, has_error
