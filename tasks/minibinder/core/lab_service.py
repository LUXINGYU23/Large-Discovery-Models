"""Loopback HTTP intake for manually returned assay results."""

from __future__ import annotations

import hmac
import json
import logging
import os
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import parse_qs, urlsplit

from experiment_service import ExperimentService
from experiment_service.server import make_server
from ldm_tts.async_runtime import RunLock
from ldm_tts.async_runtime.wire import CAMPAIGN_PATTERN, canonical
from ldm_tts.engine.run_store import atomic_json_write

from .assays import AssayExecutor, ReceiptConflict, ReceiptStore
from .protocol import KIND, VERSION, nonblank
from .schedule import SLOTS, validate_round

LOG = logging.getLogger(__name__)
TOKEN_VAR = "MINIBINDER_TOKEN"
MAX_BODY = 1 << 20


class LabHandler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(15)
        super().setup()

    def do_GET(self):
        self.dispatch("GET")

    def do_POST(self):
        self.dispatch("POST")

    def log_message(self, format, *args):
        LOG.debug(format, *args)

    def reply(self, status, value):
        data = canonical(value).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def dispatch(self, method):
        token = self.server.token
        if token and not hmac.compare_digest(self.headers.get("Authorization", "").encode(), f"Bearer {token}".encode()):
            self.reply(401, {"error": "invalid bearer token"})
            return
        expected_backend = (self.headers.get("X-Minibinder-Expected-Backend") or "").strip()
        if expected_backend and expected_backend != self.server.receipts.backend:
            self.reply(409, {
                "error": f"backend mismatch: expected {expected_backend!r}, service is {self.server.receipts.backend!r}",
            })
            return
        parts = urlsplit(self.path)
        try:
            if method == "GET" and parts.path == "/v1/info":
                self.reply(200, {"backend": self.server.receipts.backend, "kind": KIND, "version": VERSION})
            elif method == "GET" and parts.path == "/v1/lab-requests":
                query = parse_qs(parts.query)
                campaign = query.get("campaign_id", [""])[0]
                if not CAMPAIGN_PATTERN.fullmatch(campaign):
                    raise ValueError("campaign_id is required")
                round_number = int(query["round"][0]) if "round" in query else None
                if round_number is not None:
                    validate_round(round_number)
                pending_param = query.get("pending_only", ["true"])[0].lower()
                if pending_param not in ("true", "false"):
                    raise ValueError("pending_only must be true or false")
                items = self.server.receipts.list(
                    campaign, round_number=round_number, pending_only=pending_param == "true",
                )
                self.reply(200, {"items": items})
            elif method == "POST" and parts.path in ("/v1/lab-results", "/v1/lab-results:validate"):
                self.accept(check_only=parts.path.endswith(":validate"))
            else:
                self.reply(404, {"error": "route not found"})
        except KeyError:
            self.reply(404, {"error": "unknown experiment_id"})
        except ReceiptConflict as exc:
            self.reply(409, {"error": str(exc)})
        except (ValueError, UnicodeDecodeError) as exc:
            self.reply(422, {"error": str(exc)})

    def accept(self, *, check_only):
        if self.server.receipts.backend == "dry":
            self.reply(409, {"error": "dry requests are completed by their oracle"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= MAX_BODY:
            self.reply(413 if length > MAX_BODY else 400, {"error": "invalid receipt body size"})
            return
        body = json.loads(self.rfile.read(length))
        if not isinstance(body, dict):
            raise ValueError("receipt must be a JSON object")
        experiment_id = nonblank(body.get("experiment_id"), "experiment_id")
        result, received_at = self.server.receipts.save(experiment_id, body, check_only=check_only)
        self.reply(201 if result == "accepted" else 200, {
            "experiment_id": experiment_id, "status": result, "received_at": received_at,
        })


def start_http(stack, server):
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    stack.callback(server.server_close)
    thread.start()
    stack.callback(thread.join, 5)
    stack.callback(server.shutdown)


def endpoints(run_dir):
    return json.loads((run_dir / "endpoints.json").read_text(encoding="utf-8"))


@contextmanager
def serve(run_dir, backend, *, es_port=None, lab_port=None):
    run_dir = Path(run_dir).resolve()
    token = os.environ.get(TOKEN_VAR)
    if backend == "wet" and not token:
        raise ValueError(f"{TOKEN_VAR} is required for wet runs")
    run_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        stack.enter_context(RunLock(run_dir / "services.lock"))
        previous = endpoints(run_dir) if (run_dir / "endpoints.json").exists() else {}
        receipts = ReceiptStore(run_dir / "receipts.sqlite3", backend)
        service = ExperimentService(run_dir / "experiment-service.sqlite3", [AssayExecutor(receipts)],
                                    pools={"default": SLOTS})
        stack.callback(service.close)
        if es_port is None:
            es_port = urlsplit(previous.get("es_url", "")).port or 0
        if lab_port is None:
            lab_port = urlsplit(previous.get("lab_url", "")).port or 0
        es = make_server(service, "127.0.0.1", es_port, token=token)
        start_http(stack, es)
        lab = ThreadingHTTPServer(("127.0.0.1", lab_port), LabHandler)
        lab.token, lab.receipts = token, receipts
        start_http(stack, lab)
        service.start_background(0.05)
        urls = {"es_url": es.url, "lab_url": f"http://127.0.0.1:{lab.server_port}", "backend": backend}
        atomic_json_write(run_dir / "endpoints.json", urls)
        yield urls
