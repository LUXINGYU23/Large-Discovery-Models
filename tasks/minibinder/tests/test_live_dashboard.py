"""HTTPS dashboard and shared receipt-path tests."""

from __future__ import annotations

import base64
import json
import os
import shutil
import socket
import ssl
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import HTTPSHandler, ProxyHandler, Request, build_opener

if os.name != "nt":
    from experiment_service import AttemptContext
    from ldm_tts.async_runtime.wire import digest
    from tasks.minibinder.core.assays import ReceiptStore
    from tasks.minibinder.core.live_dashboard import FIRST_PORT, LAST_PORT, serve_dashboard
    from tasks.minibinder.core.protocol import KIND, VERSION, make_candidate


@unittest.skipUnless(os.name != "nt" and shutil.which("openssl"), "requires Linux and openssl")
class LiveDashboardTests(unittest.TestCase):
    def test_https_and_receipts(self):
        with tempfile.TemporaryDirectory() as scratch:
            directory = Path(scratch)
            cert, key = directory / "test.crt", directory / "test.key"
            subprocess.run(("openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
                            "-subj", "/CN=127.0.0.1", "-addext", "subjectAltName=IP:127.0.0.1",
                            "-keyout", str(key), "-out", str(cert)), check=True, capture_output=True)
            port = None
            for choice in range(LAST_PORT, FIRST_PORT, -1):
                with socket.socket() as probe:
                    try:
                        probe.bind(("127.0.0.1", choice))
                        port = choice
                        break
                    except OSError:
                        continue
            self.assertIsNotNone(port, "no free dashboard test port")
            password = "fixture-dashboard-password"
            args = SimpleNamespace(dashboard_port=port, dashboard_public_host="127.0.0.1",
                                   dashboard_bind="127.0.0.1", dashboard_tls_cert=cert,
                                   dashboard_tls_key=key, backend="mock", campaign_id="demo")
            store = ReceiptStore(directory / "receipts.sqlite3", "mock")
            cases = [("demo.1", "demo", 1), ("demo.2", "demo", 4), ("elsewhere.1", "elsewhere", 1)]
            for identifier, campaign, round_number in cases:
                spec = make_candidate(identifier, "A" * 40, "fixture", round_number).payload
                store.register(AttemptContext(identifier, 1, campaign, KIND, VERSION, spec, digest(spec), {}))
            url = f"https://127.0.0.1:{port}"
            opener = build_opener(ProxyHandler({}), HTTPSHandler(context=ssl.create_default_context(cafile=cert)))

            def call(path, status, body=None, *, authenticated=True, origin=url):
                token = base64.b64encode(f"operator:{password}".encode()).decode()
                headers = {"Authorization": f"Basic {token}"} if authenticated else {}
                if body is not None:
                    headers.update({"Content-Type": "application/json", "Origin": origin})
                data = json.dumps(body).encode() if body is not None else None
                query = Request(url + path, data=data, headers=headers)
                try:
                    response = opener.open(query, timeout=5)
                except HTTPError as failure:
                    response = failure
                with response:
                    self.assertEqual(response.status, status)
                    return json.load(response) if response.headers.get_content_type() == "application/json" else response.read()

            with patch.dict(os.environ, {"MINIBINDER_DASHBOARD_PASSWORD": password}):
                with serve_dashboard(args, directory):
                    call("/", 401, authenticated=False)
                    self.assertIn(b"Minibinder", call("/", 200))
                    self.assertEqual(len(call("/api/snapshot", 200)["items"]), 2)
                    self.assertEqual(call("/api/template?round=4&format=json", 200)[0]["sample_id"], "demo.2")
                    self.assertIn(b"demo.2", call("/api/template?round=4&format=csv", 200))
                    negative = {"sample_id": "demo.1", "outcome": "valid",
                                "measurement": {"binding_detected": False}}
                    call("/api/receipt", 403, negative, origin="https://example.org")
                    call("/api/receipt", 422, {**negative, "experiment_id": "demo.2"})
                    call("/api/receipt", 422, {**negative, "sample_id": "elsewhere.1"})
                    call("/api/receipt", 201, negative)
                    self.assertEqual(call("/api/receipt", 200, negative)["status"], "duplicate")
                    call("/api/receipt", 409, {**negative, "report_ref": "conflicting"})
                    batch = {"format": "csv", "text": "sample_id,outcome,kd_value,kd_unit,kd_relation\n"
                             "demo.2,valid,12,nM,gt\nunknown,qc_failed,,,\n"}
                    mismatch = {**batch, "text": batch["text"] + "demo.2,valid,25,nM,gt\n"}
                    self.assertTrue(all(row["status"] == "rejected" for row in
                                        call("/api/import/preview", 200, mismatch)["rows"]))
                    self.assertEqual([r["status"] for r in call("/api/import/preview", 200, batch)["rows"]],
                                     ["validated", "rejected"])
                    self.assertIsNone(store.get("demo.2")["receipt"])
                    self.assertEqual([r["status"] for r in call("/api/import/commit", 200, batch)["rows"]],
                                     ["accepted", "rejected"])
                with serve_dashboard(args, directory):
                    self.assertEqual(call("/api/snapshot", 200)["rounds"][0]["saved"], 1)
                    self.assertEqual(store.get("demo.2")["receipt"]["measurement"]["kd"]["relation"], "gt")
            spec = make_candidate("demo.3", "C" * 40, "fixture", 1).payload
            store.register(AttemptContext("demo.3", 1, "demo", KIND, VERSION, spec, digest(spec), {}))
            with patch.dict(os.environ, {"MINIBINDER_DASHBOARD_PASSWORD": ""}), serve_dashboard(args, directory):
                self.assertIn(b"Minibinder", call("/", 200, authenticated=False))
                self.assertEqual(len(call("/api/snapshot", 200, authenticated=False)["items"]), 3)
                accepted = call("/api/receipt", 201, {**negative, "sample_id": "demo.3"}, authenticated=False)
                self.assertEqual(accepted["status"], "accepted")
