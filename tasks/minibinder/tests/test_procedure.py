"""Linux acceptance through the standard runner and the actual curl workflow."""

from __future__ import annotations

import csv
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

if os.name != "nt":
    from tasks.minibinder.core.campaign import candidate_panel
    from tasks.minibinder.core.lab_service import serve
    from tasks.minibinder.core.protocol import make_candidate
    from tasks.minibinder.ldm_task.procedure import parse_args

REPO = Path(__file__).resolve().parents[3]
RUNNER = (sys.executable, "scripts/run_ldm_tts.py", "config/minibinder/mock.yaml")
TOKEN = "wp01-fixture-token"


@unittest.skipUnless(os.name != "nt" and shutil.which("curl"), "requires the Linux controller and curl")
class AssayAcceptance(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"MINIBINDER_TOKEN": TOKEN})
        self.env.start()
        self.addCleanup(self.env.stop)
        root = os.environ.get("MINIBINDER_ACCEPTANCE_DIR")
        if not root:
            scratch = tempfile.TemporaryDirectory()
            self.addCleanup(scratch.cleanup)
            root = scratch.name
        self.directory = Path(root).resolve() / self._testMethodName
        self.directory.mkdir(parents=True)

    def start_campaign(self, *args):
        with (self.directory / "runner.log").open("a") as log:
            process = subprocess.Popen((*RUNNER, f"--set=args.out-dir={self.directory}", *args),
                                       cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
        self.addCleanup(self.stop, process)
        return process

    @staticmethod
    def stop(process):
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10)

    def curl(self, url, receipt=None, *, expected=200, authorized=True):
        args = ["curl", "--silent", "--show-error", "--max-time", "5", "--write-out", "\n%{http_code}"]
        if authorized:
            args.extend(["-H", f"Authorization: Bearer {TOKEN}"])
        if receipt is not None:
            args.extend(["-H", "Content-Type: application/json", "--data-binary", json.dumps(receipt)])
        result = subprocess.run([*args, url], check=True, capture_output=True, text=True)
        body, code = result.stdout.rsplit("\n", 1)
        self.assertEqual(int(code), expected, body)
        return json.loads(body)

    def ready(self, list_url, process, quota=32):
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and process.poll() is None:
            rows = self.curl(list_url)["items"]
            if len(rows) == quota:
                return rows
            time.sleep(0.08)
        self.fail((self.directory / "runner.log").read_text())

    def cli(self, *args, returncode=0):
        proc = subprocess.run(
            (sys.executable, "-m", "tasks.minibinder", *args, "--run-dir", str(self.directory)),
            cwd=REPO, text=True, capture_output=True, timeout=20,
        )
        self.assertEqual(proc.returncode, returncode, proc.stderr + proc.stdout)
        return [json.loads(line) for line in proc.stdout.splitlines()]

    def receipt(self, row, index):
        result = {key: row[key] for key in ("experiment_id", "sample_id", "assay")}
        result.update(outcome="valid", report_ref="test-<report>.pdf")
        if index == 31:
            result.update(outcome="qc_failed", reason="fixture failed quality control")
        elif row["round"] <= 3:
            result["measurement"] = {"binding_detected": bool(index % 2)}
        elif index == 24:
            result["measurement"] = {"kd": {"lower": 10, "upper": 20, "unit": "nM", "relation": "interval"}}
        else:
            result["measurement"] = {"kd": {"value": 12.4, "unit": "nM", "relation": "gt" if index == 0 else "eq"}}
        return result

    def test_curl_import_and_recovery(self):
        campaign_args = ("--set=args.backend=mock", "--set=args.embedded=false")
        with serve(self.directory, "mock") as urls:
            process = self.start_campaign(*campaign_args)
            url = urls["lab_url"]
            first_round = self.ready(url + "/v1/lab-requests?campaign_id=minibinder-wp01&round=1", process)
            self.curl(url + "/v1/lab-requests?campaign_id=minibinder-wp01", expected=401, authorized=False)
            self.stop(process)
            receipt = self.receipt(first_round[-1], 0)
            self.curl(url + "/v1/lab-results", receipt, expected=201)
            self.assertEqual(self.cli("dashboard", "--campaign-id", "minibinder-wp01")[0]["ingested"], 0)
            self.assertIn("receipt saved", (self.directory / "dashboard.html").read_text())
            self.curl(url + "/v1/lab-results", {**receipt, "report_ref": "conflict"}, expected=409)
        with serve(self.directory, "mock") as restarted:
            self.assertEqual(restarted, urls)
            process = self.start_campaign(*campaign_args)
            post = url + "/v1/lab-results"
            self.assertEqual(self.curl(post, receipt)["status"], "duplicate")
            self.curl(post, {**receipt, "sample_id": "wrong"}, expected=422)
            base = url + "/v1/lab-requests?campaign_id=minibinder-wp01&round="
            for round_number in range(1, 7):
                rows = first_round if round_number == 1 else self.ready(base + str(round_number), process)
                if round_number < 6:
                    self.assertEqual(self.curl(base + str(round_number + 1))["items"], [])
                receipts = [self.receipt(row, idx) for idx, row in enumerate(reversed(rows))]
                for item in receipts[int(round_number == 1):16]:
                    self.curl(post, item, expected=201)
                path = self.directory / "batch.json"
                path.write_text(json.dumps([*receipts[16:24], {**receipt, "sample_id": "wrong"}]), encoding="utf-8")
                checked = self.cli("import-results", str(path), "--check-only", returncode=1)
                self.assertEqual([item["status"] for item in checked], ["validated"] * 8 + ["rejected"])
                accepted = self.cli("import-results", str(path), returncode=1)
                self.assertEqual([item["status"] for item in accepted], ["accepted"] * 8 + ["rejected"])
                path = self.directory / "batch.csv"
                with path.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, (
                        "experiment_id", "sample_id", "assay", "outcome",
                        "binding_detected", "kd_value", "kd_unit", "kd_relation", "kd_lower", "kd_upper",
                        "reason", "report_ref",
                    ))
                    writer.writeheader()
                    for item in [receipts[0], *receipts[24:]]:
                        row = dict(item)
                        measurement = row.pop("measurement", {})
                        if "binding_detected" in measurement:
                            row["binding_detected"] = str(measurement["binding_detected"]).lower()
                        if "kd" in measurement:
                            row.update({f"kd_{key}": value for key, value in measurement["kd"].items()})
                        writer.writerow(row)
                self.assertEqual([item["status"] for item in self.cli("import-results", str(path))],
                                 ["duplicate"] + ["accepted"] * 8)
            self.assertEqual(process.wait(timeout=15), 0, (self.directory / "runner.log").read_text())
        summary = json.loads((self.directory / "summary.json").read_text())
        self.assertEqual((summary["budget"]["consumed"], summary["observations"], summary["pending"]), (192, 192, 0))
        self.assertEqual(summary["valid_measurements"], 186)
        with sqlite3.connect(self.directory / "controller.sqlite3") as db:
            raw, = db.execute("SELECT COUNT(DISTINCT canonical_key) FROM observations").fetchone()
            self.assertEqual(raw, 192)
            payloads = [json.loads(row[0]) for row in db.execute("SELECT observation_json FROM observations")]
        evaluations = [row["evaluation"] for row in payloads]
        self.assertEqual(sum(row["metrics"].get("binding_detected") == 0 for row in evaluations), 48)
        self.assertEqual(sum("kd_molar" in row["metrics"] for row in evaluations), 87)
        self.assertEqual(sum(
            row["metadata"]["receipt"].get("measurement", {}).get("kd", {}).get("relation") == "interval"
            for row in evaluations
        ), 3)
        dashboard = self.cli("dashboard", "--campaign-id", "minibinder-wp01")[0]
        self.assertEqual((dashboard["rows"], dashboard["ingested"]), (192, 192))
        self.assertIn("test-&lt;report&gt;.pdf", (self.directory / "dashboard.html").read_text())

    def test_automatic_dry_oracle(self):
        process = self.start_campaign()
        self.assertEqual(process.wait(timeout=35), 0, (self.directory / "runner.log").read_text())
        summary = json.loads((self.directory / "summary.json").read_text())
        self.assertEqual((summary["source"], summary["observations"], summary["valid_measurements"]), ("dry", 192, 192))
        dashboard = self.cli("dashboard", "--campaign-id", "minibinder-wp01")[0]
        self.assertEqual((dashboard["rows"], dashboard["ingested"]), (192, 192))

    def test_modeled_rounds_consume_typed_http_feedback(self):
        from tasks.minibinder.core.schedule import AFFINITY, FAST

        schedule = self.directory / "schedule.json"
        rounds = [(FAST, 2), (FAST, 1), (FAST, 1), (AFFINITY, 3), (AFFINITY, 1), (AFFINITY, 1)]
        schedule.write_text(json.dumps([{"assay": assay, "quota": quota} for assay, quota in rounds]))
        with serve(self.directory, "mock") as urls:
            process = self.start_campaign("--set=args.backend=mock", "--set=args.embedded=false",
                                          f"--set=args.schedule={schedule}",
                                          "--set=args.model-config=config/minibinder/model_shared.json")
            lab = urls["lab_url"]
            request_url = lab + "/v1/lab-requests?campaign_id=minibinder-wp01&round="
            for number, (assay, quota) in enumerate(rounds, 1):
                rows = self.ready(request_url + str(number), process, quota)
                self.assertEqual({row["assay"] for row in rows}, {assay})
                if number < len(rounds):
                    self.assertEqual(self.curl(request_url + str(number + 1))["items"], [])
                for index, row in enumerate(reversed(rows)):
                    receipt = {key: row[key] for key in ("experiment_id", "sample_id", "assay")}
                    if (number, index) == (1, 0):
                        receipt.update(outcome="qc_failed", reason="fixture failed quality control")
                    else:
                        exact = {"value": 10, "unit": "nM", "relation": "eq"}
                        kd = [exact | {"relation": "lt"},
                              {"lower": 5, "upper": 20, "unit": "nM", "relation": "interval"}, exact][index]
                        measurement = {"binding_detected": False} if assay == FAST else {"kd": kd}
                        receipt.update(outcome="valid", measurement=measurement)
                    self.curl(lab + "/v1/lab-results", receipt, expected=201)
            self.assertEqual(process.wait(timeout=15), 0, (self.directory / "runner.log").read_text())
        summary = json.loads((self.directory / "summary.json").read_text())
        self.assertEqual([row["valid"] for row in summary["rounds"]], [1, 1, 1, 3, 1, 1])
        self.assertEqual([row["affinity_cold_start"] for row in summary["rounds"][3:]], [True, False, False])
        with sqlite3.connect(self.directory / "controller.sqlite3") as db:
            records = [json.loads(row[0])["record"] for row in db.execute("SELECT snapshot_json FROM decisions")]
            self.assertEqual(db.execute("SELECT COUNT(DISTINCT canonical_key) FROM observations").fetchone()[0], 9)
        next_round = next(record for record in records if record["round"] == 5)
        self.assertEqual(next_round["training_counts"][FAST], 3)
        self.assertEqual(next_round["training_counts"][AFFINITY], 3)
        self.assertEqual(next_round["training_counts"]["censored_affinity"], 2)
        self.assertEqual(next_round["training_counts"]["excluded_receipts"], 1)

    def test_candidate_admission(self):
        first = make_candidate("first", " a" + "c" * 39 + " ", "construct-1", 1)
        second = make_candidate("second", first.payload["sequence"], "construct-1", 4)
        self.assertEqual(first.canonical_key, second.canonical_key)
        with self.assertRaises(ValueError):
            make_candidate("bad", "X" * 40, "construct-1", 1)
        with self.assertRaises(ValueError):
            make_candidate("short", "A" * 39, "construct-1", 1)
        path = self.directory / "panel.json"
        path.write_text(json.dumps([{"round": i, "sequence": "A" * 40} for i in range(1, 7)]))
        with self.assertRaisesRegex(ValueError, "duplicate canonical_key"):
            candidate_panel(parse_args(["--candidates", str(path), "--per-round", "1"]))
