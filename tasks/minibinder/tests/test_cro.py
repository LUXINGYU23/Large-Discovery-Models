"""End-to-end tests for CRO 96-well plate export and multi-campaign CSV receipt import."""

from __future__ import annotations

import csv
import hashlib
import http.client
import json
import os
import random
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import ExitStack, closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.request import ProxyHandler, Request, build_opener

from tasks.minibinder.core.assays import ReceiptStore
from tasks.minibinder.core.lab_service import serve
from tasks.minibinder.core.protocol import AMINO_ACIDS
from tasks.minibinder.core.schedule import AFFINITY, FAST
from tasks.minibinder.feedback import (
    CRO_DETAILS_SCHEMA,
    CampaignTarget,
    LabClient,
    LabClientError,
    WELLS_96,
    export_cro_plate,
    import_cro_results,
    publish_reconciled_panels,
    reconcile_round_panels,
)

REPO = Path(__file__).resolve().parents[3]
RUNNER = (sys.executable, "scripts/run_ldm_tts.py", "config/minibinder/mock.yaml")
SUPERNATANT_MAP = REPO / "config/minibinder/cro_supernatant_map.json"
AFFINITY_MAP = REPO / "config/minibinder/cro_affinity_map.json"
TOKEN = "cro-wet-token"


def _make_sequences(seed, count):
    rng = random.Random(seed)
    alphabet = sorted(AMINO_ACIDS)
    seen = set()
    seqs = []
    while len(seqs) < count:
        seq = "".join(rng.choices(alphabet, k=40 + len(seqs) % 61))
        if seq not in seen:
            seen.add(seq)
            seqs.append(seq)
    return seqs


def _post_receipt(lab_url, receipt):
    req = Request(
        lab_url + "/v1/lab-results",
        data=json.dumps(receipt).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {TOKEN}"},
        method="POST",
    )
    opener = build_opener(ProxyHandler({}))
    with opener.open(req, timeout=10) as resp:
        return json.load(resp)


def _list_pending(lab_url, campaign_id, round_number):
    req = Request(
        f"{lab_url}/v1/lab-requests?campaign_id={campaign_id}&round={round_number}",
        headers={"Authorization": f"Bearer {TOKEN}"},
        method="GET",
    )
    opener = build_opener(ProxyHandler({}))
    with opener.open(req, timeout=10) as resp:
        return json.load(resp)["items"]


@unittest.skipUnless(os.name != "nt", "requires the Linux controller")
class CRO96WellTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"MINIBINDER_TOKEN": TOKEN})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name).resolve()

    def _start_wet_campaign(self, method, campaign_id, run_dir, panel):
        panel_path = self.root / f"{method}-panel.json"
        panel_path.write_text(json.dumps(panel), encoding="utf-8")
        log = (run_dir / "runner.log").open("a", encoding="utf-8")
        self.addCleanup(log.close)
        proc = subprocess.Popen(
            (
                *RUNNER,
                f"--set=args.out-dir={run_dir}",
                f"--set=args.campaign-id={campaign_id}",
                "--set=args.backend=wet",
                "--set=args.embedded=false",
                "--set=args.target-construct=TL1A-human-v1",
                "--set=args.per-round=32",
                f"--set=args.candidates={panel_path}",
                "--set=args.wait-seconds=null",
            ),
            cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
        )
        self.addCleanup(self._stop, proc)
        return proc

    @staticmethod
    def _stop(proc):
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)

    def _wait_round(self, lab_url, campaign_id, round_number, count=32):
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            items = _list_pending(lab_url, campaign_id, round_number)
            if len(items) == count:
                return items
            time.sleep(0.05)
        self.fail(f"{campaign_id} round {round_number} did not issue {count} pending requests")

    def _wait_ingested(self, run_dir, expected):
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            db_path = run_dir / "controller.sqlite3"
            if db_path.exists():
                with closing(sqlite3.connect(db_path)) as db:
                    has_table = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='observations'").fetchone()
                    if has_table and db.execute("SELECT COUNT(*) FROM observations").fetchone()[0] >= expected:
                        return
            time.sleep(0.05)
        self.fail(f"{run_dir} did not ingest {expected} observations")

    def test_cro_96_well_supernatant_and_affinity_end_to_end(self):
        all_seqs = _make_sequences(2026, 3 * 6 * 32)
        methods = [("ldm", "camp-ldm"), ("pure", "camp-pure"), ("method3", "camp-m3")]
        panels = {}
        run_dirs = {}
        idx = 0
        for method, _ in methods:
            rows = []
            for r in range(1, 7):
                for s in range(32):
                    rows.append({"candidate_id": f"{method}-r{r}-{s:02d}", "round": r, "sequence": all_seqs[idx]})
                    idx += 1
            panels[method] = rows
            run_dirs[method] = self.root / f"run-{method}"
            run_dirs[method].mkdir()

        campaign_specs = [(m, cid, run_dirs[m]) for m, cid in methods]
        with ExitStack() as stack:
            urls = {m: stack.enter_context(serve(run_dirs[m], "wet")) for m, _ in methods}
            procs = {m: self._start_wet_campaign(m, cid, run_dirs[m], panels[m]) for m, cid in methods}

            # Round 1: supernatant 96-well plate export (must be deterministic on repeat).
            for m, cid in methods:
                self._wait_round(urls[m]["lab_url"], cid, 1, 32)
            out_r1 = self.root / "handoff-r1"
            summary1 = export_cro_plate(round_number=1, plate_id="TL1A-P1", campaigns=campaign_specs, out_dir=out_r1)
            manifest1_text = (out_r1 / "manifest.json").read_text(encoding="utf-8")
            plate1_text = (out_r1 / "plate.csv").read_text(encoding="utf-8")
            export_cro_plate(round_number=1, plate_id="TL1A-P1", campaigns=campaign_specs, out_dir=out_r1)
            self.assertEqual((out_r1 / "manifest.json").read_text(encoding="utf-8"), manifest1_text)
            self.assertEqual((out_r1 / "plate.csv").read_text(encoding="utf-8"), plate1_text)
            self.assertEqual(summary1["count"], 96)

            manifest1 = json.loads(manifest1_text)
            self.assertEqual([e["well"] for e in manifest1["entries"]], list(WELLS_96))

            # Build shuffled supernatant CRO CSV covering positive, negative, expression_failed, qc_failed.
            rng = random.Random(11)
            shuffled1 = list(manifest1["entries"])
            rng.shuffle(shuffled1)
            csv_r1 = self.root / "cro-r1.csv"
            fields_r1 = ("plate_id", "well", "cro_sample_id", "sequence", "outcome", "binding_detected",
                         "reason", "sample_batch", "assay_batch", "measured_at", "controls", "expression", "curve_ref")
            with csv_r1.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fields_r1)
                writer.writeheader()
                for i, e in enumerate(shuffled1):
                    row = {
                        "plate_id": "TL1A-P1", "well": e["well"], "cro_sample_id": e["cro_sample_id"],
                        "sequence": e["sequence"], "sample_batch": "SB-01", "assay_batch": "AB-01",
                        "measured_at": "2026-12-10T10:00:00Z", "controls": "pos=OK;neg=OK",
                        "expression": "normal", "curve_ref": f"curves/P1/{e['well']}.csv",
                    }
                    if i == 0:
                        row.update(outcome="expression_failed", reason="No band on SDS-PAGE")
                    elif i == 1:
                        row.update(outcome="qc_failed", reason="Air bubble in flowcell")
                    else:
                        row.update(outcome="valid", binding_detected="positive" if i % 2 else "negative")
                    writer.writerow(row)

            # Preflight must validate all 96 rows and write zero receipts.
            pre_rows, pre_err = import_cro_results(
                manifest_path=out_r1 / "manifest.json", campaigns=campaign_specs,
                column_map_path=SUPERNATANT_MAP, report_ref="reports/TL1A-P1.pdf",
                csv_path=csv_r1, check_only=True,
            )
            self.assertFalse(pre_err, pre_rows[:5])
            self.assertEqual(len(pre_rows), 96)
            for m, cid in methods:
                self.assertEqual(len(_list_pending(urls[m]["lab_url"], cid, 1)), 32)

            # Live commit -> 32 per campaign = 96 ingested.
            live_rows, live_err = import_cro_results(
                manifest_path=out_r1 / "manifest.json", campaigns=campaign_specs,
                column_map_path=SUPERNATANT_MAP, report_ref="reports/TL1A-P1.pdf",
                csv_path=csv_r1, check_only=False,
            )
            self.assertFalse(live_err)
            self.assertTrue(all(r["status"] == "accepted" for r in live_rows))
            for m, cid in methods:
                self._wait_ingested(run_dirs[m], 32)
                store = ReceiptStore(run_dirs[m] / "receipts.sqlite3", "wet", read_only=True)
                r1_saved = store.list(cid, round_number=1)
                self.assertEqual(len(r1_saved), 32)
                self.assertTrue(all(x["source"] == "wet" for x in r1_saved))
                self.assertTrue(all(x["receipt"]["details"]["cro"]["schema_version"] == CRO_DETAILS_SCHEMA for x in r1_saved))
                self.assertTrue(all(x["receipt"]["report_ref"] == "reports/TL1A-P1.pdf" for x in r1_saved))

            # Settle rounds 2 & 3 with fixture receipts to reach round 4 (purified_affinity).
            for rnum in (2, 3):
                for m, cid in methods:
                    pending = self._wait_round(urls[m]["lab_url"], cid, rnum, 32)
                    for item in pending:
                        _post_receipt(urls[m]["lab_url"], {
                            "experiment_id": item["experiment_id"], "sample_id": item["sample_id"],
                            "assay": FAST, "outcome": "valid", "measurement": {"binding_detected": False},
                        })
                    self._wait_ingested(run_dirs[m], rnum * 32)

            # Round 4: purified affinity 96-well plate export via pure HTTP CampaignTarget URLs (no local run_dir access).
            for m, cid in methods:
                self._wait_round(urls[m]["lab_url"], cid, 4, 32)
            out_r4 = self.root / "handoff-r4"
            http_targets = [CampaignTarget(m, cid, urls[m]["lab_url"], TOKEN) for m, cid in methods]
            summary4 = export_cro_plate(
                round_number=4, plate_id="TL1A-P4", campaigns=http_targets, out_dir=out_r4,
                prior_manifests=(out_r1 / "manifest.json",),
            )
            self.assertEqual((summary4["count"], summary4["assay"]), (96, AFFINITY))
            self.assertEqual(len(summary4["manifest_sha256"]), 64)
            manifest4 = json.loads((out_r4 / "manifest.json").read_text(encoding="utf-8"))
            shuffled4 = list(manifest4["entries"])
            rng.shuffle(shuffled4)
            csv_r4 = self.root / "cro-r4.csv"
            fields_r4 = ("plate_id", "well", "cro_sample_id", "outcome", "kd_value", "kd_unit", "kd_relation",
                         "kd_lower", "kd_upper", "reason", "purity", "fit_status", "ka", "kd_off", "curve_ref")
            with csv_r4.open("w", newline="", encoding="utf-8-sig") as fh:
                writer = csv.DictWriter(fh, fields_r4, lineterminator="\r\n")
                writer.writeheader()
                for i, e in enumerate(shuffled4):
                    row = {
                        "plate_id": "TL1A-P4", "well": e["well"], "cro_sample_id": e["cro_sample_id"],
                        "purity": "95%", "fit_status": "1:1_langmuir", "ka": "1.2e5", "kd_off": "1.5e-3",
                        "curve_ref": f"curves/P4/{e['well']}.csv",
                    }
                    if i == 0:
                        row.update(outcome="not_quantifiable", reason="Poor 1:1 fit")
                    elif i == 1:
                        row.update(outcome="qc_failed", reason="Low immobilization")
                    elif i == 2:
                        # Inline comparator in kd_value with empty kd_relation (common Carterra export).
                        row.update(outcome="valid", kd_value="< 0.5", kd_unit="nM", kd_relation="")
                    elif i == 3:
                        row.update(outcome="valid", kd_value=">1000", kd_unit="nM", kd_relation="")
                    elif i == 4:
                        row.update(outcome="valid", kd_lower="10", kd_upper="25", kd_unit="nM", kd_relation="interval")
                    else:
                        row.update(outcome="valid", kd_value=f"{10 + i * 0.5:.1f}", kd_unit="nM", kd_relation="=")
                    writer.writerow(row)
                # Blank trailing line (common in Excel CSV exports) must be ignored cleanly.
                fh.write("\r\n")

            # Simulate BOTH a truncated 201 response (WP01 saved, response body dropped -> IncompleteRead)
            # AND a truncated 502 error response body (HTTPError + exc.read() IncompleteRead):
            # both must be recorded as 'unknown' with audit file persisted, then replay settles cleanly.
            ldm_real_url = urls["ldm"]["lab_url"]
            post_count = [0]

            class TruncatingProxy(BaseHTTPRequestHandler):
                def log_message(self, *_):
                    pass

                def _forward(self, method):
                    size = int(self.headers.get("Content-Length", "0"))
                    body = self.rfile.read(size) if size else None
                    hdrs = {k: v for k, v in self.headers.items() if k.lower() != "host"}
                    if method == "POST" and self.path == "/v1/lab-results":
                        post_count[0] += 1
                        if post_count[0] == 2:
                            # Truncated 502 error response body BEFORE forwarding (so WP01 has NOT saved row #2).
                            self.wfile.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Type: application/json\r\n"
                                             b"Content-Length: 500\r\n\r\n{\"err")
                            self.wfile.flush()
                            self.close_connection = True
                            return
                    req = Request(ldm_real_url + self.path, data=body, headers=hdrs, method=method)
                    with build_opener(ProxyHandler({})).open(req, timeout=10) as upstream:
                        resp_bytes = upstream.read()
                        status = upstream.status
                    if method == "POST" and self.path == "/v1/lab-results" and post_count[0] == 1:
                        # WP01 saved row #1, then response body truncates mid-stream -> IncompleteRead.
                        self.wfile.write(b"HTTP/1.1 201 Created\r\nContent-Type: application/json\r\n"
                                         b"Content-Length: 500\r\n\r\n{\"stat")
                        self.wfile.flush()
                        self.close_connection = True
                        return
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp_bytes)))
                    self.end_headers()
                    self.wfile.write(resp_bytes)

                def do_GET(self):
                    self._forward("GET")

                def do_POST(self):
                    self._forward("POST")

            proxy = ThreadingHTTPServer(("127.0.0.1", 0), TruncatingProxy)
            proxy_thread = threading.Thread(target=proxy.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            proxy_thread.start()
            self.addCleanup(lambda: (proxy.shutdown(), proxy.server_close(), proxy_thread.join(timeout=5)))
            proxy_targets = [
                CampaignTarget("ldm", "camp-ldm", f"http://127.0.0.1:{proxy.server_port}", TOKEN),
                *http_targets[1:],
            ]

            first_audit_path = self.root / "cro-r4-first-audit.json"
            first_rows, first_err = import_cro_results(
                manifest_path=out_r4 / "manifest.json", campaigns=proxy_targets,
                column_map_path=AFFINITY_MAP, report_ref="reports/TL1A-P4.pdf",
                csv_path=csv_r4, check_only=False, audit_out=first_audit_path,
            )
            self.assertTrue(first_err)
            self.assertEqual(sum(r["status"] == "unknown" for r in first_rows), 2)
            self.assertEqual(sum(r["status"] == "accepted" for r in first_rows), 94)
            self.assertTrue(first_audit_path.is_file())

            audit_path = self.root / "cro-r4-audit.json"
            replay_rows, replay_err = import_cro_results(
                manifest_path=out_r4 / "manifest.json", campaigns=http_targets,
                column_map_path=AFFINITY_MAP, report_ref="reports/TL1A-P4.pdf",
                csv_path=csv_r4, check_only=False, audit_out=audit_path,
            )
            self.assertFalse(replay_err)
            # Row #1 was saved before 201 truncation (duplicate), row #2 failed with 502 (now accepted), rest duplicate.
            self.assertEqual(sum(r["status"] == "duplicate" for r in replay_rows), 95)
            self.assertEqual(sum(r["status"] == "accepted" for r in replay_rows), 1)
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            self.assertEqual(audit["counts"], {"duplicate": 95, "accepted": 1})
            self.assertEqual(audit["manifest_sha256"], summary4["manifest_sha256"])
            # Exact raw-byte SHA-256 matches the original UTF-8-BOM + CRLF CSV on disk.
            self.assertEqual(audit["csv_sha256"], hashlib.sha256(csv_r4.read_bytes()).hexdigest())
            for m, cid in methods:
                self._wait_ingested(run_dirs[m], 4 * 32)
                self._stop(procs[m])

    def test_cro_rejects_duplicates_conflicts_and_bad_rows_before_write(self):
        seqs = _make_sequences(99, 12)
        run_a, run_b = self.root / "dup-a", self.root / "dup-b"
        run_a.mkdir()
        run_b.mkdir()
        from types import SimpleNamespace
        with serve(run_a, "wet"), serve(run_b, "wet"):
            store_a = ReceiptStore(run_a / "receipts.sqlite3", "wet")
            store_b = ReceiptStore(run_b / "receipts.sqlite3", "wet")
            # Cross-method duplicate in round 1.
            store_a.register(SimpleNamespace(
                experiment_id="a.d1.s0", campaign_id="camp-a",
                spec={"candidate_id": "a1", "sequence": seqs[0], "target_construct_id": "TL1A-v1", "round": 1, "assay": FAST},
            ))
            store_b.register(SimpleNamespace(
                experiment_id="b.d1.s0", campaign_id="camp-b",
                spec={"candidate_id": "b1", "sequence": seqs[0], "target_construct_id": "TL1A-v1", "round": 1, "assay": FAST},
            ))
            with self.assertRaisesRegex(ValueError, "duplicate sequences across plate campaigns"):
                export_cro_plate(round_number=1, plate_id="P-DUP",
                                 campaigns=[("m1", "camp-a", run_a), ("m2", "camp-b", run_b)],
                                 out_dir=self.root / "out-dup", expected_campaigns=2, per_campaign=1)
            # Public CLI export-cro must enforce 3 campaigns x 32 samples (reject 2 campaigns).
            cli_proc = subprocess.run(
                (sys.executable, "-m", "tasks.minibinder", "export-cro", "--round", "1", "--plate-id", "P-DUP",
                 "--campaign", "m1", "camp-a", str(run_a),
                 "--campaign", "m2", "camp-b", str(run_b),
                 "--out-dir", str(self.root / "out-cli-dup")),
                cwd=REPO, capture_output=True, text=True, timeout=15,
            )
            self.assertNotEqual(cli_proc.returncode, 0)
        run_ok = self.root / "ok-run"
        run_ok.mkdir()
        run_other = self.root / "other-run"
        run_other.mkdir()
        with serve(run_ok, "wet") as urls_ok, serve(run_other, "wet") as urls_other:
            store = ReceiptStore(run_ok / "receipts.sqlite3", "wet")
            store.register(SimpleNamespace(
                experiment_id="ok.d1.s0", campaign_id="camp-ok",
                spec={"candidate_id": "c1", "sequence": seqs[1], "target_construct_id": "TL1A-v1", "round": 1, "assay": FAST},
            ))
            store.register(SimpleNamespace(
                experiment_id="ok.d2.s0", campaign_id="camp-ok",
                spec={"candidate_id": "c2", "sequence": seqs[2], "target_construct_id": "TL1A-v1", "round": 1, "assay": FAST},
            ))
            # Another run reusing the same experiment_id/sample_id/assay with a different construct & sequence.
            store_other = ReceiptStore(run_other / "receipts.sqlite3", "wet")
            store_other.register(SimpleNamespace(
                experiment_id="ok.d1.s0", campaign_id="camp-ok",
                spec={"candidate_id": "c1-other", "sequence": seqs[9], "target_construct_id": "IL7R-v2", "round": 1, "assay": FAST},
            ))
            out_ok = self.root / "out-ok"
            export_cro_plate(round_number=1, plate_id="P-OK", campaigns=[("ldm", "camp-ok", run_ok)],
                             out_dir=out_ok, expected_campaigns=1, per_campaign=2)
            # Re-exporting a conflicting manifest to the same out_dir must refuse to clobber.
            with self.assertRaisesRegex(ValueError, "refusing to overwrite"):
                export_cro_plate(round_number=1, plate_id="P-OK-DIFFERENT", campaigns=[("ldm", "camp-ok", run_ok)],
                                 out_dir=out_ok, expected_campaigns=1, per_campaign=2)
            # Mock run must be rejected by require_wet=True.
            mock_run = self.root / "mock-run"
            mock_run.mkdir()
            with serve(mock_run, "mock"):
                mstore = ReceiptStore(mock_run / "receipts.sqlite3", "mock")
                mstore.register(SimpleNamespace(
                    experiment_id="m.d1.s0", campaign_id="camp-m",
                    spec={"candidate_id": "m1", "sequence": seqs[5], "target_construct_id": "TL1A-v1", "round": 1, "assay": FAST},
                ))
                with self.assertRaisesRegex(LabClientError, "backend mismatch"):
                    export_cro_plate(round_number=1, plate_id="P-MOCK", campaigns=[("ldm", "camp-m", mock_run)],
                                     out_dir=self.root / "out-mock", expected_campaigns=1, per_campaign=1)
                # import-cro must also reject mock service via server-side expected_backend check.
                with self.assertRaisesRegex(LabClientError, "backend mismatch"):
                    import_cro_results(
                        manifest_path=out_ok / "manifest.json", campaigns=[("ldm", "camp-ok", mock_run)],
                        column_map_path=SUPERNATANT_MAP, report_ref="reports/P-OK.pdf",
                        csv_path=out_ok / "plate.csv", check_only=True,
                    )
            # Repeat round-1 sequence in round 4 -> rejected by export_cro_plate.
            store.register(SimpleNamespace(
                experiment_id="ok.d4.s0", campaign_id="camp-ok",
                spec={"candidate_id": "c4", "sequence": seqs[1], "target_construct_id": "TL1A-v1", "round": 4, "assay": AFFINITY},
            ))
            with self.assertRaisesRegex(ValueError, "already tested in prior rounds"):
                export_cro_plate(round_number=4, plate_id="P-R4", campaigns=[("ldm", "camp-ok", run_ok)],
                                 out_dir=self.root / "out-r4", expected_campaigns=1, per_campaign=1)

            # Well-only CSV without plate_id or cro_sample_id must be rejected.
            well_only_csv = self.root / "well-only.csv"
            with well_only_csv.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, ("well", "outcome", "binding_detected"))
                writer.writeheader()
                writer.writerow({"well": "A01", "outcome": "valid", "binding_detected": "true"})
            wo_rows, wo_err = import_cro_results(
                manifest_path=out_ok / "manifest.json", campaigns=[("ldm", "camp-ok", run_ok)],
                column_map_path=SUPERNATANT_MAP, report_ref="reports/P-OK.pdf",
                csv_path=well_only_csv, check_only=False,
            )
            self.assertTrue(wo_err)
            self.assertEqual(wo_rows[0]["status"], "rejected")

            # Valid CSV pointed at wrong RUN_DIR (different construct/sequence) must be rejected before any write.
            good_csv = self.root / "good-one.csv"
            with good_csv.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, ("plate_id", "well", "cro_sample_id", "outcome", "binding_detected"))
                writer.writeheader()
                writer.writerow({"plate_id": "P-OK", "well": "A01", "cro_sample_id": "P-OK_A01", "outcome": "valid", "binding_detected": "true"})
            wrong_rows, wrong_err = import_cro_results(
                manifest_path=out_ok / "manifest.json", campaigns=[("ldm", "camp-ok", run_other)],
                column_map_path=SUPERNATANT_MAP, report_ref="reports/P-OK.pdf",
                csv_path=good_csv, check_only=False,
            )
            self.assertTrue(wrong_err)
            self.assertEqual(wrong_rows[0]["status"], "rejected")
            self.assertEqual(len(_list_pending(urls_other["lab_url"], "camp-ok", 1)), 1)

            # Bad CSV with unknown well, well/ID mismatch, and conflicting duplicate rows must write ZERO receipts.
            bad_csv = self.root / "bad.csv"
            with bad_csv.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, ("plate_id", "well", "cro_sample_id", "outcome", "binding_detected"))
                writer.writeheader()
                writer.writerow({"plate_id": "P-OK", "well": "A01", "cro_sample_id": "P-OK_A01", "outcome": "valid", "binding_detected": "true"})
                writer.writerow({"plate_id": "P-OK", "well": "A01", "cro_sample_id": "P-OK_A01", "outcome": "valid", "binding_detected": "false"})
                writer.writerow({"plate_id": "P-OK", "well": "A02", "cro_sample_id": "P-OK_A01", "outcome": "valid", "binding_detected": "true"})
                writer.writerow({"plate_id": "P-OK", "well": "H12", "cro_sample_id": "", "outcome": "valid", "binding_detected": "true"})
            rows, has_err = import_cro_results(
                manifest_path=out_ok / "manifest.json", campaigns=[("ldm", "camp-ok", run_ok)],
                column_map_path=SUPERNATANT_MAP, report_ref="reports/P-OK.pdf",
                csv_path=bad_csv, check_only=False,
            )
            self.assertTrue(has_err)
            self.assertTrue(all(r["status"] == "rejected" for r in rows))
            self.assertEqual(len(_list_pending(urls_ok["lab_url"], "camp-ok", 1)), 2)

            # Wrong assay column map (affinity map on supernatant plate) must be rejected before any row runs.
            qc_csv = self.root / "qc-one.csv"
            with qc_csv.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, ("plate_id", "well", "cro_sample_id", "outcome", "reason"))
                writer.writeheader()
                writer.writerow({"plate_id": "P-OK", "well": "A01", "cro_sample_id": "P-OK_A01",
                                 "outcome": "qc_failed", "reason": "bubble"})
            with self.assertRaisesRegex(ValueError, "does not match manifest assay"):
                import_cro_results(
                    manifest_path=out_ok / "manifest.json", campaigns=[("ldm", "camp-ok", run_ok)],
                    column_map_path=AFFINITY_MAP, report_ref="reports/P-OK.pdf",
                    csv_path=qc_csv, check_only=True,
                )

            # Non-boolean binding_map entry ("false" string) must be rejected on load.
            bad_map = self.root / "bad-map.json"
            bad_map.write_text(json.dumps({
                "assay": FAST, "assay_protocol": "p1", "columns": {"cro_sample_id": "cro_sample_id"},
                "binding_map": {"no": "false"},
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "JSON booleans"):
                import_cro_results(
                    manifest_path=out_ok / "manifest.json", campaigns=[("ldm", "camp-ok", run_ok)],
                    column_map_path=bad_map, report_ref="reports/P-OK.pdf",
                    csv_path=qc_csv, check_only=True,
                )

    def test_pre_dispatch_reconcile_concurrent_export_and_shared_campaign_id(self):
        seqs = _make_sequences(555, 220)
        # 1) End-to-end multi-round WP08 pre-dispatch flow:
        #    Round 1 duplicate shortlist -> reconcile-cro CLI (method != campaign_id: ldm/camp-ldm)
        #    -> 3 running wet runners issue 3x32 -> export-cro -> settle Round 1
        #    -> publish Round 2 into SAME root WITHOUT --prior-manifest -> SAME 3 running runners issue 3x32 Round 2!
        shared_dup = seqs[0]
        method_campaigns = [("ldm", "camp-ldm"), ("pure", "camp-pure"), ("method3", "camp-m3")]
        shortlists_r1 = {
            "ldm": [{"candidate_id": f"l1-{i}", "sequence": seqs[i]} for i in range(36)],
            "pure": [{"candidate_id": "p1-dup", "sequence": shared_dup}] + [
                {"candidate_id": f"p1-{i}", "sequence": seqs[36 + i]} for i in range(35)
            ],
            "method3": [{"candidate_id": "m1-dup", "sequence": shared_dup}] + [
                {"candidate_id": f"m1-{i}", "sequence": seqs[71 + i]} for i in range(35)
            ],
        }
        sl_paths_r1 = {}
        for m, rows in shortlists_r1.items():
            p = self.root / f"shortlist-r1-{m}.json"
            p.write_text(json.dumps(rows), encoding="utf-8")
            sl_paths_r1[m] = p

        # CLI must reject path-like colliding method names (./ldm), reserved report name (reconcile-report),
        # and malformed shortlists (duplicate candidate_id or extra row keys) WITHOUT creating round-1/.
        bad_dir = self.root / "bad-reconcile"
        for bad_method in ("./ldm", "reconcile-report"):
            bad_cli = subprocess.run(
                (sys.executable, "-m", "tasks.minibinder.feedback", "reconcile-cro", "--round", "1",
                 "--panel", "ldm", str(sl_paths_r1["ldm"]),
                 "--panel", bad_method, str(sl_paths_r1["pure"]),
                 "--panel", "method3", str(sl_paths_r1["method3"]),
                 "--out-dir", str(bad_dir)),
                cwd=REPO, capture_output=True, text=True, timeout=15,
            )
            self.assertNotEqual(bad_cli.returncode, 0)
            self.assertFalse((bad_dir / "round-1").exists())

        dup_cid_path = self.root / "shortlist-r1-dup-cid.json"
        dup_cid_rows = [{"candidate_id": "same-id", "sequence": seqs[0]},
                        {"candidate_id": "same-id", "sequence": seqs[1]}] + [
            {"candidate_id": f"l1-{i}", "sequence": seqs[i]} for i in range(2, 36)
        ]
        dup_cid_path.write_text(json.dumps(dup_cid_rows), encoding="utf-8")
        bad_cid_cli = subprocess.run(
            (sys.executable, "-m", "tasks.minibinder.feedback", "reconcile-cro", "--round", "1",
             "--panel", "ldm", str(dup_cid_path),
             "--panel", "pure", str(sl_paths_r1["pure"]),
             "--panel", "method3", str(sl_paths_r1["method3"]),
             "--out-dir", str(bad_dir)),
            cwd=REPO, capture_output=True, text=True, timeout=15,
        )
        self.assertNotEqual(bad_cid_cli.returncode, 0)
        self.assertFalse((bad_dir / "round-1").exists())

        extra_key_path = self.root / "shortlist-r1-extra-key.json"
        extra_key_rows = [{"candidate_id": "l1-0", "sequence": seqs[0], "unexpected": 1}] + [
            {"candidate_id": f"l1-{i}", "sequence": seqs[i]} for i in range(1, 36)
        ]
        extra_key_path.write_text(json.dumps(extra_key_rows), encoding="utf-8")
        bad_key_cli = subprocess.run(
            (sys.executable, "-m", "tasks.minibinder.feedback", "reconcile-cro", "--round", "1",
             "--panel", "ldm", str(extra_key_path),
             "--panel", "pure", str(sl_paths_r1["pure"]),
             "--panel", "method3", str(sl_paths_r1["method3"]),
             "--out-dir", str(bad_dir)),
            cwd=REPO, capture_output=True, text=True, timeout=15,
        )
        self.assertNotEqual(bad_key_cli.returncode, 0)
        self.assertFalse((bad_dir / "round-1").exists())

        # Out-of-order round-2 publication into an empty root (missing round-1) must fail cleanly without creating round-2/.
        ooo_cli = subprocess.run(
            (sys.executable, "-m", "tasks.minibinder.feedback", "reconcile-cro", "--round", "2",
             "--panel", "ldm", str(sl_paths_r1["ldm"]),
             "--panel", "pure", str(sl_paths_r1["pure"]),
             "--panel", "method3", str(sl_paths_r1["method3"]),
             "--out-dir", str(bad_dir)),
            cwd=REPO, capture_output=True, text=True, timeout=15,
        )
        self.assertNotEqual(ooo_cli.returncode, 0)
        self.assertFalse((bad_dir / "round-2").exists())

        # After fixing the shortlist, publishing into the SAME directory succeeds cleanly.
        rec_root = bad_dir
        ok_r1 = subprocess.run(
            (sys.executable, "-m", "tasks.minibinder.feedback", "reconcile-cro", "--round", "1",
             "--panel", "ldm", str(sl_paths_r1["ldm"]),
             "--panel", "pure", str(sl_paths_r1["pure"]),
             "--panel", "method3", str(sl_paths_r1["method3"]),
             "--out-dir", str(rec_root)),
            cwd=REPO, capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(ok_r1.returncode, 0, ok_r1.stderr + ok_r1.stdout)
        rec_r1_report = json.loads((rec_root / "round-1" / "reconcile-report.json").read_text(encoding="utf-8"))
        self.assertEqual(len(rec_r1_report["skipped"]["pure"]), 1)
        self.assertEqual(len(rec_r1_report["skipped"]["method3"]), 1)

        # Runner with directory --candidates must require explicit --panel-method.
        missing_method_dir = self.root / "missing-method"
        missing_method_dir.mkdir()
        no_method = subprocess.run(
            (*RUNNER, f"--set=args.out-dir={missing_method_dir}", "--set=args.campaign-id=camp-ldm",
             "--set=args.backend=wet", "--set=args.embedded=false",
             "--set=args.target-construct=TL1A-human-v1", "--set=args.per-round=32",
             f"--set=args.candidates={rec_root}", "--set=args.dry-run=true"),
            cwd=REPO, capture_output=True, text=True, timeout=15,
        )
        self.assertNotEqual(no_method.returncode, 0)

        with ExitStack() as stack:
            wet_urls = {}
            wet_procs = {}
            wet_dirs = {}
            wet_targets = []
            for method, cid in method_campaigns:
                rdir = self.root / cid
                rdir.mkdir()
                wet_dirs[method] = rdir
                wet_urls[method] = stack.enter_context(serve(rdir, "wet"))
                log = (rdir / "runner.log").open("a", encoding="utf-8")
                self.addCleanup(log.close)
                proc = subprocess.Popen(
                    (*RUNNER, f"--set=args.out-dir={rdir}", f"--set=args.campaign-id={cid}",
                     "--set=args.backend=wet", "--set=args.embedded=false",
                     "--set=args.target-construct=TL1A-human-v1", "--set=args.per-round=32",
                     f"--set=args.candidates={rec_root}", f"--set=args.panel-method={method}",
                     "--set=args.wait-seconds=null"),
                    cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                )
                self.addCleanup(self._stop, proc)
                wet_procs[method] = proc
                wet_targets.append(CampaignTarget(method, cid, wet_urls[method]["lab_url"], TOKEN))

            # Round 1: verify exact 32 pending per campaign, export 96-well plate, and settle Round 1.
            for method, cid in method_campaigns:
                pending = self._wait_round(wet_urls[method]["lab_url"], cid, 1, 32)
                expected_seqs = {row["sequence"] for row in rec_r1_report["selected"][method]}
                self.assertEqual({row["sequence"] for row in pending}, expected_seqs)
            plate_r1 = self.root / "wp08-plate-r1"
            exported_r1 = export_cro_plate(round_number=1, plate_id="WP08-P1", campaigns=wet_targets, out_dir=plate_r1)
            self.assertEqual(exported_r1["count"], 96)
            for method, cid in method_campaigns:
                for item in _list_pending(wet_urls[method]["lab_url"], cid, 1):
                    _post_receipt(wet_urls[method]["lab_url"], {
                        "experiment_id": item["experiment_id"], "sample_id": item["sample_id"],
                        "assay": FAST, "outcome": "valid", "measurement": {"binding_detected": False},
                    })
                self._wait_ingested(wet_dirs[method], 32)

            # Publish Round 2 into the SAME rec_root OMITTING --prior-manifest:
            # 1) Same method reusing a Round-1 candidate_id (l1-0) for a new sequence must be rejected BEFORE publishing;
            # 2) Different method (method3) independently using l1-0 is allowed;
            # 3) Prior round-1/reconcile-report.json automatically excludes seqs[0] (sent by ldm in Round 1)!
            shortlists_r2 = {
                "ldm": [{"candidate_id": f"l2-{i}", "sequence": seqs[110 + i]} for i in range(34)],
                "pure": [{"candidate_id": "p2-prior-dup", "sequence": seqs[0]}] + [
                    {"candidate_id": f"p2-{i}", "sequence": seqs[144 + i]} for i in range(34)
                ],
                "method3": [{"candidate_id": "l1-0", "sequence": seqs[178]}] + [
                    {"candidate_id": f"m2-{i}", "sequence": seqs[178 + i]} for i in range(1, 34)
                ],
            }
            sl_paths_r2 = {}
            for m, rows in shortlists_r2.items():
                p = self.root / f"shortlist-r2-{m}.json"
                p.write_text(json.dumps(rows), encoding="utf-8")
                sl_paths_r2[m] = p
            bad_r2_ldm = self.root / "shortlist-r2-ldm-reuse-cid.json"
            bad_r2_ldm.write_text(json.dumps(
                [{"candidate_id": "l1-0", "sequence": seqs[110]}] + shortlists_r2["ldm"][1:]
            ), encoding="utf-8")
            reuse_cid_cli = subprocess.run(
                (sys.executable, "-m", "tasks.minibinder.feedback", "reconcile-cro", "--round", "2",
                 "--panel", "ldm", str(bad_r2_ldm),
                 "--panel", "pure", str(sl_paths_r2["pure"]),
                 "--panel", "method3", str(sl_paths_r2["method3"]),
                 "--out-dir", str(rec_root)),
                cwd=REPO, capture_output=True, text=True, timeout=15,
            )
            self.assertNotEqual(reuse_cid_cli.returncode, 0)
            self.assertFalse((rec_root / "round-2").exists())

            ok_r2 = subprocess.run(
                (sys.executable, "-m", "tasks.minibinder.feedback", "reconcile-cro", "--round", "2",
                 "--panel", "ldm", str(sl_paths_r2["ldm"]),
                 "--panel", "pure", str(sl_paths_r2["pure"]),
                 "--panel", "method3", str(sl_paths_r2["method3"]),
                 "--out-dir", str(rec_root)),
                cwd=REPO, capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(ok_r2.returncode, 0, ok_r2.stderr + ok_r2.stdout)
            rec_r2_report = json.loads((rec_root / "round-2" / "reconcile-report.json").read_text(encoding="utf-8"))
            self.assertEqual(len(rec_r2_report["skipped"]["pure"]), 1)
            self.assertEqual(rec_r2_report["skipped"]["pure"][0]["reason"], "prior_round_duplicate")

            # Verify the EXACT SAME 3 running processes pick up Round 2, issue 32 reconciled samples each,
            # and export Round 2 cleanly with zero cross-round duplicates!
            for method, cid in method_campaigns:
                self.assertIsNone(wet_procs[method].poll())
                pending_r2 = self._wait_round(wet_urls[method]["lab_url"], cid, 2, 32)
                expected_r2 = {row["sequence"] for row in rec_r2_report["selected"][method]}
                self.assertEqual({row["sequence"] for row in pending_r2}, expected_r2)
            plate_r2 = self.root / "wp08-plate-r2"
            exported_r2 = export_cro_plate(
                round_number=2, plate_id="WP08-P2", campaigns=wet_targets,
                out_dir=plate_r2, prior_manifests=(plate_r1 / "manifest.json",),
            )
            self.assertEqual(exported_r2["count"], 96)
            for proc in wet_procs.values():
                self._stop(proc)

        # 2) Two separate wet services sharing the EXACT same campaign_id and experiment_id can export AND import cleanly.
        from types import SimpleNamespace
        r1, r2 = self.root / "same-id-1", self.root / "same-id-2"
        r1.mkdir()
        r2.mkdir()
        with serve(r1, "wet") as u1, serve(r2, "wet") as u2:
            ReceiptStore(r1 / "receipts.sqlite3", "wet").register(SimpleNamespace(
                experiment_id="shared.d1.s0", campaign_id="shared-camp",
                spec={"candidate_id": "c1", "sequence": seqs[10], "target_construct_id": "T1", "round": 1, "assay": FAST},
            ))
            ReceiptStore(r2 / "receipts.sqlite3", "wet").register(SimpleNamespace(
                experiment_id="shared.d1.s0", campaign_id="shared-camp",
                spec={"candidate_id": "c2", "sequence": seqs[11], "target_construct_id": "T1", "round": 1, "assay": FAST},
            ))
            pair_out = self.root / "shared-id-plate"
            targets = [CampaignTarget("m1", "shared-camp", u1["lab_url"], TOKEN),
                       CampaignTarget("m2", "shared-camp", u2["lab_url"], TOKEN)]
            export_cro_plate(round_number=1, plate_id="P-SHARED", campaigns=targets,
                             out_dir=pair_out, expected_campaigns=2, per_campaign=1)
            pair_csv = self.root / "shared-id.csv"
            with pair_csv.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, ("plate_id", "well", "cro_sample_id", "outcome", "binding_detected"))
                w.writeheader()
                w.writerow({"plate_id": "P-SHARED", "well": "A01", "cro_sample_id": "P-SHARED_A01",
                            "outcome": "valid", "binding_detected": "true"})
                w.writerow({"plate_id": "P-SHARED", "well": "A02", "cro_sample_id": "P-SHARED_A02",
                            "outcome": "valid", "binding_detected": "false"})
            rows, has_err = import_cro_results(
                manifest_path=pair_out / "manifest.json", campaigns=targets,
                column_map_path=SUPERNATANT_MAP, report_ref="reports/P-SHARED.pdf",
                csv_path=pair_csv, check_only=False,
            )
            self.assertFalse(has_err, rows)
            self.assertEqual([r["status"] for r in rows], ["accepted", "accepted"])

            # 3) Concurrent conflicting first-time exports to the same out_dir must produce one consistent bundle.
            race_dir = self.root / "race-plate"
            barrier = threading.Barrier(2)
            outcomes = []
            # Register fresh pending items for round 2 so both threads have pending rows to export.
            ReceiptStore(r1 / "receipts.sqlite3", "wet").register(SimpleNamespace(
                experiment_id="shared.d2.s0", campaign_id="shared-camp",
                spec={"candidate_id": "c1-r2", "sequence": seqs[12], "target_construct_id": "T1", "round": 2, "assay": FAST},
            ))
            ReceiptStore(r2 / "receipts.sqlite3", "wet").register(SimpleNamespace(
                experiment_id="shared.d2.s0", campaign_id="shared-camp",
                spec={"candidate_id": "c2-r2", "sequence": seqs[13], "target_construct_id": "T1", "round": 2, "assay": FAST},
            ))
            t1 = threading.Thread(target=lambda: (barrier.wait(), self._race_export(race_dir, "P-RACE-A", targets[0], outcomes)))
            t2 = threading.Thread(target=lambda: (barrier.wait(), self._race_export(race_dir, "P-RACE-B", targets[1], outcomes)))
            t1.start()
            t2.start()
            t1.join(timeout=10)
            t2.join(timeout=10)
            self.assertEqual(sum(kind == "ok" for kind, _ in outcomes), 1, outcomes)
            self.assertEqual(sum(kind == "err" for kind, _ in outcomes), 1, outcomes)
            man = json.loads((race_dir / "manifest.json").read_text(encoding="utf-8"))
            with (race_dir / "plate.csv").open(encoding="utf-8") as fh:
                csv_rows = list(csv.DictReader(fh))
            self.assertEqual(len(csv_rows), 1)
            self.assertEqual(csv_rows[0]["plate_id"], man["plate_id"])
            self.assertEqual(csv_rows[0]["sequence"], man["entries"][0]["sequence"])

    @staticmethod
    def _race_export(out_dir, plate_id, target, outcomes):
        try:
            export_cro_plate(round_number=2, plate_id=plate_id, campaigns=[target],
                             out_dir=out_dir, expected_campaigns=1, per_campaign=1)
            outcomes.append(("ok", plate_id))
        except ValueError as exc:
            outcomes.append(("err", str(exc)))


if __name__ == "__main__":
    unittest.main()
