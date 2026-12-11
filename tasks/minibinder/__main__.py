"""Run the assay service, import receipts, export dashboards, or invoke feedback/CRO commands."""

from __future__ import annotations

import argparse
import json
import os
import signal
from pathlib import Path
from threading import Event
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from tasks.minibinder.core.dashboard import render
from tasks.minibinder.core.lab_service import TOKEN_VAR, endpoints, serve
from tasks.minibinder.core.protocol import BACKENDS
from tasks.minibinder.core.receipt_import import parse_rows
from tasks.minibinder.feedback.__main__ import add_subcommands as add_feedback_subcommands
from tasks.minibinder.feedback.__main__ import dispatch as dispatch_feedback


def import_receipts(run_dir, path, check_only=False):
    endpoint = "/v1/lab-results:validate" if check_only else "/v1/lab-results"
    url = endpoints(run_dir)["lab_url"] + endpoint
    token = os.environ.get(TOKEN_VAR)
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    opener = build_opener(ProxyHandler({}))
    rejected = 0
    rows = parse_rows(path.read_text(encoding="utf-8-sig"), path.suffix.lower().lstrip("."))
    for line, raw, converter in rows:
        try:
            body = converter(raw) if converter else raw
            data = json.dumps(body, allow_nan=False).encode()
            with opener.open(Request(url, data=data, headers=headers, method="POST"), timeout=10) as reply:
                result = json.load(reply)
        except HTTPError as exc:
            with exc:
                result = {"status": "rejected", "http_status": exc.code, "error": json.load(exc).get("error")}
            rejected += 1
        except (ValueError, TypeError, URLError) as exc:
            result = {"status": "rejected", "error": str(exc)}
            rejected += 1
        print(json.dumps({"line": line, **result}, ensure_ascii=False))
    return int(rejected > 0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    server = sub.add_parser("serve")
    importer = sub.add_parser("import-results")
    dashboard = sub.add_parser("dashboard")
    for command in (server, importer, dashboard):
        command.add_argument("--run-dir", required=True, type=Path)
    server.add_argument("--backend", required=True, choices=BACKENDS)
    server.add_argument("--es-port", type=int)
    server.add_argument("--lab-port", type=int)
    importer.add_argument("file", type=Path)
    importer.add_argument("--check-only", action="store_true")
    dashboard.add_argument("--campaign-id", required=True)
    dashboard.add_argument("--output", type=Path)
    add_feedback_subcommands(sub)

    args = parser.parse_args(argv)
    feedback_rc = dispatch_feedback(args)
    if feedback_rc is not None:
        return feedback_rc
    if args.command == "import-results":
        return import_receipts(args.run_dir, args.file, args.check_only)
    if args.command == "dashboard":
        print(json.dumps(render(args.run_dir, args.campaign_id, args.output or args.run_dir / "dashboard.html")))
        return 0

    stopped = Event()
    signal.signal(signal.SIGTERM, lambda _signal, _frame: stopped.set())
    with serve(args.run_dir, args.backend, es_port=args.es_port, lab_port=args.lab_port) as urls:
        print(json.dumps(urls), flush=True)
        try:
            stopped.wait()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
