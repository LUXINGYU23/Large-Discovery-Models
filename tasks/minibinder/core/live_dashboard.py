"""Authenticated HTTPS dashboard for one Minibinder campaign."""

from __future__ import annotations

import base64
import csv
import hmac
import io
import ipaddress
import json
import logging
import os
import re
import ssl
import subprocess
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from ldm_tts.async_runtime.wire import canonical
from ldm_tts.engine.run_store import atomic_json_write

from .assays import ReceiptConflict, ReceiptStore, utc_now
from .dashboard import round_counts, snapshot
from .lab_service import MAX_BODY, start_http
from .protocol import assay_for_round
from .receipt_import import CSV_FIELDS, match_receipt, process_batch

LOG = logging.getLogger(__name__)
FIRST_PORT = 52306
LAST_PORT = 52356
PUBLIC_OFFSET = 400
PASSWORD_VAR = "MINIBINDER_DASHBOARD_PASSWORD"
WEB = Path(__file__).resolve().parents[1] / "resources" / "dashboard"
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/dashboard.js": ("dashboard.js", "text/javascript; charset=utf-8"),
    "/dashboard.css": ("dashboard.css", "text/css; charset=utf-8"),
}


class DashboardHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.dispatch("GET")

    def do_POST(self):
        self.dispatch("POST")

    def log_message(self, format, *args):
        LOG.debug(format, *args)

    def reply(self, status, data, content_type="application/json; charset=utf-8", headers=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def json(self, status, value, headers=None):
        self.reply(status, canonical(value).encode("utf-8"), headers=headers)

    def dispatch(self, method):
        if self.server.authorization and not hmac.compare_digest(
            self.headers.get("Authorization", "").encode(), self.server.authorization
        ):
            self.json(401, {"error": "dashboard sign-in required"}, {"WWW-Authenticate": 'Basic realm="Minibinder"'})
            return
        location = urlsplit(self.path)
        try:
            if method == "GET" and location.path in ASSETS:
                asset, content_type = ASSETS[location.path]
                self.reply(200, (WEB / asset).read_bytes(), content_type)
            elif method == "GET" and location.path == "/api/snapshot":
                self.send_snapshot()
            elif method == "GET" and location.path == "/api/template":
                self.send_template(parse_qs(location.query))
            elif method == "POST" and location.path in ("/api/receipt", "/api/import/preview", "/api/import/commit"):
                self.write_result(location.path)
            else:
                self.json(404, {"error": "route not found"})
        except ReceiptConflict as exc:
            self.json(409, {"error": str(exc)})
        except (ValueError, TypeError, UnicodeError) as exc:
            self.json(422, {"error": str(exc)})

    def send_snapshot(self):
        rows = snapshot(self.server.store, self.server.controller_path, self.server.campaign_id)
        summary_path = self.server.controller_path.with_name("summary.json")
        completed = summary_path.is_file() and not any(row["state"] != "ingested" for row in rows)
        current = min((row["round"] for row in rows if row["state"] != "ingested"),
                      default=max((row["round"] for row in rows), default=1))
        self.json(200, {"campaign_id": self.server.campaign_id, "updated_at": utc_now(),
                        "mode": self.server.store.backend, "current_round": current, "completed": completed,
                        "rounds": round_counts(rows), "items": rows})

    def send_template(self, query):
        if "round" not in query or len(query["round"]) != 1:
            raise ValueError("choose one round")
        round_number = int(query["round"][0])
        assay_for_round(round_number)
        rows = self.server.store.list(self.server.campaign_id, round_number=round_number, pending_only=True)
        template = [{key: row[key] for key in ("experiment_id", "sample_id", "assay")} | {"outcome": ""}
                    for row in rows]
        file_format = query.get("format", ["csv"])[0]
        headers = {"Content-Disposition": f'attachment; filename="minibinder-round-{round_number}.csv"'}
        if file_format == "json":
            headers["Content-Disposition"] = f'attachment; filename="minibinder-round-{round_number}.json"'
            self.json(200, template, headers)
        elif file_format == "csv":
            stream = io.StringIO(newline="")
            writer = csv.DictWriter(stream, CSV_FIELDS)
            writer.writeheader()
            writer.writerows(template)
            self.reply(200, stream.getvalue().encode("utf-8-sig"), "text/csv; charset=utf-8", headers)
        else:
            raise ValueError("format must be csv or json")

    def write_result(self, path):
        if self.headers.get("Origin") not in self.server.origins or \
                self.headers.get_content_type() != "application/json":
            self.json(403, {"error": "submit through the signed-in dashboard"})
            return
        if self.server.store.backend == "dry":
            self.json(409, {"error": "the dry oracle completes these requests automatically"})
            return
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 < size <= MAX_BODY:
            self.json(413 if size > MAX_BODY else 400, {"error": "invalid body size"})
            return
        body = json.loads(self.rfile.read(size))
        if path == "/api/receipt":
            receipt = match_receipt(self.server.store, self.server.campaign_id, body)
            status, received_at = self.server.store.save(receipt["experiment_id"], receipt)
            self.json(201 if status == "accepted" else 200, {
                "experiment_id": receipt["experiment_id"], "status": status, "received_at": received_at,
            })
        else:
            if not isinstance(body, dict) or not isinstance(body.get("text"), str):
                raise ValueError("import requires format and text")
            rows = process_batch(self.server.store, self.server.campaign_id, body["text"], body.get("format"),
                                 commit=path.endswith("/commit"))
            self.json(200, {"rows": rows})


class DashboardServer(ThreadingHTTPServer):
    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(10)
        try:
            return self.tls.wrap_socket(connection, server_side=True, do_handshake_on_connect=False), address
        except OSError:
            connection.close()
            raise


def certificate_for(host, cert, key):
    try:
        ipaddress.ip_address(host)
        flag = "-checkip"
    except ValueError:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]{0,252}", host):
            raise ValueError("dashboard public host must be a DNS name or IP address") from None
        flag = "-checkhost"
    check = subprocess.run(("openssl", "x509", "-in", str(cert), "-noout", flag, host),
                           capture_output=True, text=True, timeout=5)
    if check.returncode or "does match certificate" not in check.stdout:
        raise ValueError(f"dashboard certificate does not match {host}")
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.minimum_version = ssl.TLSVersion.TLSv1_2
    tls.load_cert_chain(cert, key)
    return tls


def https_origin(host, port):
    return f"https://{f'[{host}]' if ':' in host else host}:{port}"


@contextmanager
def serve_dashboard(args, directory):
    if not FIRST_PORT <= args.dashboard_port <= LAST_PORT:
        raise ValueError(f"dashboard port must be in {FIRST_PORT}–{LAST_PORT}")
    password = os.environ.get(PASSWORD_VAR, "")
    host = args.dashboard_public_host
    if not host or not args.dashboard_tls_cert or not args.dashboard_tls_key:
        raise ValueError("the dashboard requires a public host, TLS certificate and TLS key")
    tls = certificate_for(host, args.dashboard_tls_cert, args.dashboard_tls_key)
    local = https_origin(args.dashboard_bind, args.dashboard_port)
    public = https_origin(host, args.dashboard_port + PUBLIC_OFFSET)
    with ExitStack() as stack:
        try:
            server = DashboardServer((args.dashboard_bind, args.dashboard_port), DashboardHandler)
        except OSError as exc:
            raise RuntimeError(f"could not bind dashboard port {args.dashboard_port}; choose a free port: {exc}") from exc
        server.tls = tls
        server.authorization = b"Basic " + base64.b64encode(f"operator:{password}".encode()) if password else None
        server.origins = {local, public}
        server.store = ReceiptStore(directory / "receipts.sqlite3", args.backend)
        server.campaign_id = args.campaign_id
        server.controller_path = directory / "controller.sqlite3"
        start_http(stack, server)
        info = {"session_id": args.campaign_id, "dashboard_local_url": local + "/", "dashboard_public_url": public + "/"}
        atomic_json_write(directory / "dashboard.json", info)
        print(json.dumps(info), flush=True)
        yield
