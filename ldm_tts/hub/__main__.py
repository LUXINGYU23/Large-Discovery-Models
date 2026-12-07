"""CLI for LDM Hub. All operator actions use the same API as the dashboard."""
import argparse
import json
import os
from pathlib import Path
import signal
import threading

from .client import HubClient


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.environ.get("LDM_HUB_URL", "http://127.0.0.1:52400"))
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve")
    serve.add_argument("--data-dir", type=Path, required=True)
    serve.add_argument("--port", type=int, default=52400)
    serve.add_argument("--compute-workers", type=int, default=4)
    serve.add_argument("--tls-cert")
    serve.add_argument("--tls-key")
    serve.add_argument("--preset", choices=("mock", "hybrid", "live"))
    serve.add_argument("--enable-mock", action="store_true")
    sessions = sub.add_parser("sessions").add_subparsers(dest="action", required=True)
    sessions.add_parser("list")
    for name in ("show", "stop"):
        sessions.add_parser(name).add_argument("id")
    register = sessions.add_parser("register")
    register.add_argument("id")
    register.add_argument("--run-dir", required=True)
    register.add_argument("--method", default="external")
    create = sessions.add_parser("create")
    create.add_argument("id")
    create.add_argument("--preset", choices=("mock-ldm", "mock-pure", "candidate-panel"), required=True)
    create.add_argument("--rounds", type=int, default=2)
    create.add_argument("--quota", type=int, default=4)
    create.add_argument("--pool-size", type=int, default=12)
    create.add_argument("--target", default="hub-demo-target")
    create.add_argument("--seed", type=int, default=42)
    create.add_argument("--candidates")
    create.add_argument("--schedule")
    tasks = sub.add_parser("tasks")
    tasks.add_argument("action", choices=("list", "show", "check"), default="list", nargs="?")
    tasks.add_argument("file", nargs="?", type=Path, help="task requirements JSON for check")
    requests = sub.add_parser("requests")
    requests.add_argument("action", choices=("list", "show"))
    requests.add_argument("id", nargs="?")
    requests.add_argument("--session-id")
    routes = sub.add_parser("routes")
    routes.add_argument("action", choices=("show", "validate", "apply"))
    routes.add_argument("file", nargs="?", type=Path)
    mock = sub.add_parser("mock")
    mock.add_argument("action", choices=("on", "off", "status"))
    export = sub.add_parser("export")
    export.add_argument("--batch-id", required=True)
    export.add_argument("--experiment-id", action="append", required=True)
    export.add_argument("--dedup", action=argparse.BooleanOptionalAction, default=True)
    export.add_argument("--plate96", action="store_true")
    export.add_argument("--preview", action="store_true")
    export.add_argument("--out-dir", type=Path)
    batches = sub.add_parser("batches")
    batches.add_argument("action", choices=("list", "show", "mark-sent", "mock-csv"))
    batches.add_argument("id", nargs="?")
    batches.add_argument("--output", type=Path)
    imp = sub.add_parser("import")
    imp.add_argument("file", type=Path)
    imp.add_argument("--batch-id", required=True)
    modes = imp.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check-only", action="store_true")
    modes.add_argument("--commit", action="store_true")
    imp.add_argument("--column-map", type=Path)
    imp.add_argument("--report-ref", default="CRO import")
    sub.add_parser("compare")
    demo = sub.add_parser("demo")
    demo.add_argument("--data-dir", type=Path, required=True)
    demo.add_argument("--path", choices=("automatic", "handoff", "both"), default="both")
    args = parser.parse_args(argv)
    client = HubClient(args.url)
    c, a = args.command, getattr(args, "action", None)
    if c == "serve":
        from .server import running
        from .service import preset
        repo = Path(__file__).resolve().parents[2]
        if args.data_dir.resolve().is_relative_to(repo):
            parser.error("Hub data directory must be outside the source repository")
        stopped = threading.Event()
        signal.signal(signal.SIGTERM, lambda *_: stopped.set())
        with running(args.data_dir, port=args.port, token=os.environ.get("LDM_HUB_TOKEN"),
                     compute_workers=args.compute_workers, cert=args.tls_cert, key=args.tls_key) as (hub, server):
            if args.preset:
                hub.apply_routes(preset(args.preset))
            if args.enable_mock:
                hub.set_mock(True)
            print(json.dumps({"url": server.url, "data_dir": str(args.data_dir.resolve()), **hub.health()}), flush=True)
            try:
                stopped.wait()
            except KeyboardInterrupt:
                pass
        return 0
    if c == "demo":
        from .demo import run
        result = run(args.data_dir, args.path)
    elif c == "sessions":
        if a == "list":
            result = client.request("GET", "/api/v1/sessions")
        elif a == "show":
            result = client.request("GET", f"/api/v1/sessions/{args.id}")
        elif a == "stop":
            result = client.request("POST", f"/api/v1/sessions/{args.id}/stop", {})
        else:
            body = {k:v for k,v in vars(args).items() if k not in {"command", "action", "url"} and v is not None}
            result = client.request("POST", f"/api/v1/sessions/{a}", body)
    elif c == "tasks":
        if a == "check":
            if not args.file:
                parser.error("tasks check requires a requirements JSON file")
            result = client.request("POST", "/api/v1/tasks/check", json.loads(args.file.read_text(encoding="utf-8")))
        else:
            result = client.request("GET", "/api/v1/tasks")
    elif c == "requests":
        result = client.request("GET", f"/v1/experiments/{args.id}" if a == "show" else
                                "/api/v1/requests"+(f"?session_id={args.session_id}" if args.session_id else ""))
    elif c == "routes":
        result = client.request("GET", "/api/v1/routes") if a == "show" else client.request(
            "POST", f"/api/v1/routes/{a}", json.loads(args.file.read_text(encoding="utf-8")))
    elif c == "mock":
        result = client.request("GET", "/api/v1/mock") if a == "status" else client.request("POST", "/api/v1/mock", {"enabled": a == "on"})
    elif c == "export":
        result = client.request("POST", "/api/v1/export"+("/preview" if args.preview else ""),
                                {"batch_id": args.batch_id, "experiment_ids": args.experiment_id,
                                 "dedup": args.dedup, "plate96": args.plate96})
        if args.out_dir and not args.preview:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            for name in ("samples.csv", "manifest.json"):
                value = client.request("GET", f"/api/v1/batches/{args.batch_id}/{name}")
                (args.out_dir/name).write_text(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    elif c == "batches":
        path = "/api/v1/batches"+(f"/{args.id}" if a != "list" else "")+(f"/{a}" if a in {"mark-sent", "mock-csv"} else "")
        result = client.request("POST" if a in {"mark-sent", "mock-csv"} else "GET", path, {} if a in {"mark-sent", "mock-csv"} else None)
        if args.output:
            args.output.write_text(result if isinstance(result, str) else json.dumps(result), encoding="utf-8")
            result = {"output": str(args.output)}
    elif c == "import":
        result = client.request("POST", "/api/v1/imports/"+("commit" if args.commit else "preview"),
            {"batch_id": args.batch_id, "text": args.file.read_text(encoding="utf-8-sig"), "report_ref": args.report_ref,
             "column_map": json.loads(args.column_map.read_text()) if args.column_map else None})
    else:
        result = client.request("GET", "/api/v1/comparisons")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if isinstance(result, dict) and (result.get("valid") is False or result.get("ready") is False) else 0


if __name__ == "__main__":
    raise SystemExit(main())
