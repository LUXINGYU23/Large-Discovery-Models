"""Render a portable read-only snapshot of handoffs and controller observations."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from contextlib import closing
from html import escape
from pathlib import Path

from .assays import ReceiptStore, utc_now
from .lab_service import endpoints

STYLE = """
body { font: 15px/1.5 system-ui, sans-serif; margin: 2rem auto; padding: 0 1rem; max-width: 1200px; color:#152a40 }
h1,h2 { color:#173e5e }
table { width:100%; border-collapse:collapse; margin:0 0 1rem }
th,td { padding:.55rem; border-bottom:1px solid #dbe5ed; text-align:left; vertical-align:top }
th { background:#edf4fa }
td { overflow-wrap:anywhere }
code { font-size:.9rem }
td:nth-child(5) { word-break:break-word }
"""


def ingested_ids(path):
    if not path.exists():
        return frozenset()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        table = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='observations'").fetchone()
        return {row[0] for row in db.execute("SELECT experiment_id FROM observations")} if table else frozenset()


def status(row, ingested):
    if row["receipt"] is None:
        return "awaiting receipt"
    return "ingested" if row["experiment_id"] in ingested else "receipt saved"


def table(headers, rows):
    heads = "".join(f"<th>{escape(label)}</th>" for label in headers)
    cells = "".join(
        "<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>" for row in rows
    )
    return f"<table><thead><tr>{heads}</tr></thead><tbody>{cells}</tbody></table>"


def snapshot(store, controller_path, campaign_id):
    rows = store.list(campaign_id)
    ingested = ingested_ids(controller_path)
    return [{**row, "state": status(row, ingested)} for row in rows]


def round_counts(rows):
    statuses = ("awaiting receipt", "receipt saved", "ingested")
    counts = Counter((row["round"], row["state"]) for row in rows)
    outcomes = Counter((row["round"], row["receipt"]["outcome"] == "valid") for row in rows if row["receipt"])
    return [
        {"round": r, "issued": sum(counts[r, s] for s in statuses),
         "pending": counts[r, "awaiting receipt"], "saved": counts[r, "receipt saved"],
         "ingested": counts[r, "ingested"], "valid": outcomes[r, True], "failed": outcomes[r, False]}
        for r in sorted({row["round"] for row in rows})
    ]


def render(run_dir, campaign_id, output):
    run_dir = Path(run_dir).resolve()
    store = ReceiptStore(run_dir / "receipts.sqlite3", endpoints(run_dir)["backend"], read_only=True)
    rows = snapshot(store, run_dir / "controller.sqlite3", campaign_id)
    if not rows:
        raise ValueError(f"no assay handoffs for campaign {campaign_id}")
    totals = [
        tuple(summary[key] for key in ("round", "issued", "pending", "saved", "ingested", "failed"))
        for summary in round_counts(rows)
    ]
    details = []
    for row in rows:
        receipt = row["receipt"] or {}
        measurement = receipt.get("measurement")
        details.append((
            row["round"], row["sample_id"], row["candidate_id"], row["target_construct_id"], row["sequence"],
            row["assay"], row["source"], row["state"], receipt.get("outcome", ""),
            json.dumps(measurement, ensure_ascii=False) if measurement else receipt.get("reason", ""),
            receipt.get("report_ref", ""),
        ))
    overview = table(("Round", "Issued", "Awaiting receipt", "Receipt saved", "Ingested", "Non-valid"), totals)
    ledger = table(("Round", "Sample", "Candidate", "Construct", "Sequence", "Assay", "Source",
                    "State", "Outcome", "Result", "Report"), details)
    html = (f'<!doctype html><html lang="en"><meta charset="utf-8"><title>Minibinder assay snapshot</title>'
            f'<style>{STYLE}</style><h1>Minibinder assay snapshot</h1>'
            f'<p>Campaign <code>{escape(campaign_id)}</code> · Generated {utc_now()}</p>'
            f'<h2>Rounds</h2>{overview}<h2>Experiment history</h2>{ledger}</html>')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    return {"campaign_id": campaign_id, "rows": len(rows),
            "ingested": sum(row["state"] == "ingested" for row in rows), "output": str(output)}
