"""CLI for LDM Hub. All operator actions use the same API as the dashboard."""
import argparse
import json
import os
from pathlib import Path
import signal
import threading

from .client import HubClient
from .settings import access_token
from .resource_config import default_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.environ.get("LDM_HUB_URL", "http://127.0.0.1:52400"))
    parser.add_argument("--token-file", type=Path, help="credential file on the LDM device (or LDM_HUB_TOKEN_FILE)")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve")
    serve.add_argument("--data-dir", type=Path, required=True)
    serve.add_argument("--credential", help="access credential for this service; overrides credential file and environment")
    serve.add_argument("--port", type=int, default=52400)
    serve.add_argument("--host", default="127.0.0.1", help="listen address; use 0.0.0.0 for forwarded network access")
    serve.add_argument("--public-origin", default=os.environ.get("LDM_HUB_PUBLIC_ORIGIN"),
                       help="browser origin when it differs from the device address")
    serve.add_argument("--require-local-auth", action="store_true",
                       help="also authenticate loopback requests (use behind a loopback reverse proxy)")
    serve.add_argument("--track-session", action="append", default=None, metavar="ID",
                       help="Monitor only these session IDs; repeat for multiple sessions. Omitted: all sessions.")
    serve.add_argument("--resource-config", type=Path, help="Optional resource overrides; default discovers available devices automatically")
    serve.add_argument("--compute-workers", type=int, default=None,
                       help="Optional total compute cap; default uses resource admission")
    serve.add_argument("--oracle-workers", type=int, default=1, help="Concurrent private scoring processes")
    serve.add_argument("--tls-cert")
    serve.add_argument("--tls-key")
    serve.add_argument("--config", type=Path, help="versioned routing and evaluation configuration")
    sessions = sub.add_parser("sessions").add_subparsers(dest="action", required=True)
    node = sub.add_parser('session', help='Checkpoint and fork an installed session').add_subparsers(dest='action', required=True)
    for action in ('checkpoints', 'fork'):
        command = node.add_parser(action)
        command.add_argument('--session', required=True)
        if action == 'fork':
            command.add_argument('--checkpoint', required=True)
            command.add_argument('--new-session', required=True)
            command.add_argument('--assay-backend', choices=('wet', 'prodigy', 'mock'), default='wet')
    sources = sub.add_parser('sources',help='Link compatible historical Hub databases read-only').add_subparsers(dest='action',required=True)
    sources.add_parser('list')
    for name in ('show','unlink'):
        sources.add_parser(name).add_argument('id')
    link = sources.add_parser('link')
    link.add_argument('id')
    link.add_argument('--db',required=True,help='absolute database path on the Hub server')
    link.add_argument('--session',action='append',default=[],help='repeat to select sessions; omitted means all')
    link.add_argument('--state',choices=('completed','stopped','failed'),help='explicit historical state when source lacks terminal evidence')
    sessions.add_parser("list")
    display = sessions.add_parser("display", help="Set a Hub alias or hide from default monitoring")
    display.add_argument("id")
    display.add_argument("--alias")
    display.add_argument("--note")
    display.add_argument("--hidden", action=argparse.BooleanOptionalAction, default=None)
    for name in ("show", "stop", 'resume'):
        sessions.add_parser(name).add_argument("id")
    register = sessions.add_parser("register")
    register.add_argument("id")
    register.add_argument("--run-dir", required=True)
    register.add_argument("--method", default="external")
    create = sessions.add_parser("create")
    create.add_argument("id")
    create.add_argument("--preset", choices=("mock-pure", "candidate-panel", 'llm-pure'), required=True)
    create.add_argument('--profile',help='administrator-installed runtime profile name')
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
    for name in ("state", "delivery", "destination", "evaluation"):
        requests.add_argument("--"+name)
    sub.add_parser("todos")
    routes = sub.add_parser("routes")
    routes.add_argument("action", choices=("show", "validate", "apply"))
    routes.add_argument("file", nargs="?", type=Path)

    export = sub.add_parser("export")
    export.add_argument("--batch-id", required=True)
    export.add_argument("--experiment-id", action="append", required=True)
    export.add_argument("--dedup", action=argparse.BooleanOptionalAction, default=True)
    export.add_argument("--plate96", action="store_true")
    export.add_argument("--preview", action="store_true")
    export.add_argument("--out-dir", type=Path)
    export.add_argument("--group-by-destination", action="store_true")
    batches = sub.add_parser("batches")
    batches.add_argument("action", choices=("list", "show", "mark-sent", "download"))
    batches.add_argument("id", nargs="?")
    batches.add_argument("--output", type=Path)
    batches.add_argument("--out-dir", type=Path)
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
    explicit_credential = getattr(args, "credential", None)
    token = explicit_credential if explicit_credential is not None else access_token(args.token_file)
    client = HubClient(args.url, token)
    c, a = args.command, getattr(args, "action", None)
    if c == "serve":
        from .server import running
        if not token:
            parser.error("supply --credential or configure LDM_HUB_TOKEN_FILE / LDM_HUB_TOKEN before starting Hub")
        repo = Path(__file__).resolve().parents[2]
        if args.data_dir.resolve().is_relative_to(repo):
            parser.error("Hub data directory must be outside the source repository")
        stopped = threading.Event()
        signal.signal(signal.SIGTERM, lambda *_: stopped.set())
        with running(args.data_dir, host=args.host, port=args.port, token=token, public_origin=args.public_origin,
                     compute_workers=args.compute_workers, cert=args.tls_cert, key=args.tls_key,
                     require_local_auth=args.require_local_auth, oracle_workers=args.oracle_workers, resource_config=args.resource_config or default_config(),
                     tracked_sessions=args.track_session) as (hub, server):
            if args.config:
                hub.apply_routes(json.loads(args.config.read_text(encoding="utf-8")))
            print(json.dumps({"url": server.url, "public_origin": server.public_origin,
                              "data_dir": str(args.data_dir.resolve()), **hub.health()}), flush=True)
            try:
                stopped.wait()
            except KeyboardInterrupt:
                pass
        return 0
    if c == "demo":
        from .demo import run
        result = run(args.data_dir, args.path)
    elif c == 'sources':
        if a=='list':
            result=client.request('GET','/api/v1/sources')
        elif a=='link':
            result=client.request('PUT',f'/api/v1/sources/{args.id}',{'db':args.db,'sessions':args.session,'state':args.state})
        elif a=='unlink':
            result=client.request('POST',f'/api/v1/sources/{args.id}/unlink',{})
        else:
            result=client.request('GET',f'/api/v1/sources/{args.id}')
    elif c == 'session':
        if a == 'checkpoints':
            result = client.request('GET', f'/api/v1/sessions/{args.session}/checkpoints')
        else:
            result = client.request('POST', f'/api/v1/sessions/{args.session}/fork',
                dict(checkpoint=args.checkpoint, new_session=args.new_session, assay_backend=args.assay_backend))
    elif c == "sessions":
        if a == "display":
            result = client.request("PUT", f"/api/v1/sessions/{args.id}/display",
                {k:getattr(args,k) for k in ("alias", "note", "hidden") if getattr(args,k) is not None})
        elif a == "list":
            result = client.request("GET", "/api/v1/sessions")
        elif a == "show":
            result = client.request("GET", f"/api/v1/sessions/{args.id}")
        elif a in {'stop','resume'}:
            result = client.request("POST", f"/api/v1/sessions/{args.id}/{a}", {})
        else:
            body = {k:v for k,v in vars(args).items() if k not in {"command", "action", "url", "token_file"} and v is not None}
            result = client.request("POST", f"/api/v1/sessions/{a}", body)
    elif c == "tasks":
        if a == "check":
            if not args.file:
                parser.error("tasks check requires a requirements JSON file")
            result = client.request("POST", "/api/v1/tasks/check", json.loads(args.file.read_text(encoding="utf-8")))
        else:
            result = client.request("GET", "/api/v1/tasks")
    elif c == "todos":
        result = client.request("GET", "/api/v1/admin/todos")
    elif c == "requests":
        from urllib.parse import urlencode
        query = urlencode({k:getattr(args,k) for k in ("session_id", "state", "delivery", "destination", "evaluation") if getattr(args,k)})
        result = client.request("GET", f"/api/v1/requests/{args.id}" if a == "show" else "/api/v1/requests?"+query)
    elif c == "routes":
        result = client.request("GET", "/api/v1/routes") if a == "show" else client.request(
            "POST", f"/api/v1/routes/{a}", json.loads(args.file.read_text(encoding="utf-8")))
    elif c == "export":
        endpoint = ("/api/v1/handoffs/"+("preview" if args.preview else "export")) if args.group_by_destination else "/api/v1/export"+("/preview" if args.preview else "")
        result = client.request("POST", endpoint,
                                {"batch_id": args.batch_id, "experiment_ids": args.experiment_id,
                                 "dedup": args.dedup, "plate96": args.plate96})
        if args.out_dir and not args.preview:
            for item in result.get("items", [result]):
                download_batch(client, item["id"], args.out_dir/item["id"] if args.group_by_destination else args.out_dir)
    elif c == "batches":
        if a == "download":
            if not args.out_dir:
                parser.error("batches download requires --out-dir")
            download_batch(client, args.id, args.out_dir)
            result = {"id": args.id, "out_dir": str(args.out_dir)}
        else:
            path = "/api/v1/batches"+(f"/{args.id}" if a != "list" else "")+("/mark-sent" if a == "mark-sent" else "")
            result = client.request("POST" if a == "mark-sent" else "GET", path, {} if a == "mark-sent" else None)
        if args.output:
            args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    elif c == "import":
        result = client.request("POST", "/api/v1/imports/"+("commit" if args.commit else "preview"),
            {"batch_id": args.batch_id, "text": args.file.read_text(encoding="utf-8-sig"), "report_ref": args.report_ref,
             "column_map": json.loads(args.column_map.read_text()) if args.column_map else None})
    else:
        result = client.request("GET", "/api/v1/comparisons")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if isinstance(result, dict) and (result.get("valid") is False or result.get("ready") is False) else 0


def download_batch(client, bid, directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("samples.csv", "manifest.json"):
        value = client.request("GET", f"/api/v1/batches/{bid}/{name}")
        (directory/name).write_text(value if isinstance(value,str) else json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
