"""One HTTP origin for the existing ES API, Hub management API, and dashboard."""
import csv
import gzip
import hashlib
import json
import logging
import os
import signal
import ssl
import threading
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from experiment_service.server import _Handler, ExperimentHTTPServer
from experiment_service.service import Problem
from . import comparison, handoff, launcher, monitor, presentation, tools, sources
from .service import HubService
from .settings import public_origin as normalize_origin

WEB = Path(__file__).with_name("web")


class HubHTTPServer(ExperimentHTTPServer):
    @property
    def url(self):
        host, port = self.server_address[:2]
        if host == "0.0.0.0":
            host = "127.0.0.1"
        return f"{getattr(self, 'scheme', 'http')}://{host}:{port}"


class Handler(_Handler):
    def _authorized(self):
        # Only the socket peer is trusted; forwarded headers never grant local access.
        if (self.client_address[0] == "127.0.0.1" and not self.server.require_local_auth
                and not self.headers.get("Authorization")):
            return True
        return super()._authorized()

    def _handle(self, method):
        path = urlsplit(self.path)
        try:
            if method == "GET" and path.path in {"/", "/app.js", "/style.css"}:
                name = {"/": "index.html", "/app.js": "app.js", "/style.css": "style.css"}[path.path]
                return self.send_data((WEB/name).read_bytes(), {"/": "text/html", "/app.js": "text/javascript",
                                                             "/style.css": "text/css"}[path.path]+"; charset=utf-8")
            if not self._authorized():
                raise Problem(401, "Hub token required")
            origin = self.headers.get("Origin")
            if origin and origin not in {self.server.url, self.server.public_origin}:
                raise Problem(403, "Cross-origin writes are not allowed")
            if path.path.startswith("/v1/"):
                return super()._handle(method)
            if not path.path.startswith("/api/v1/"):
                raise Problem(404, "Route not found")
            body = self._body() if method in {"POST", "PUT"} else None
            parts = [unquote(s) for s in path.path[len("/api/v1/"):].split("/")]
            query = {k: v[0] for k, v in parse_qs(path.query).items()}
            result = self.manage(method, parts, query, body or {})
            if isinstance(result, tuple):
                return self.send_data(result[0].encode(), result[1], result[2] if len(result)>2 else None)
            self._send_json(200, result)
        except Problem as exc:
            self._send_json(exc.status, exc.to_json())
        except (ValueError, TypeError, KeyError, OSError, csv.Error) as exc:
            self._send_json(422, {"error": str(exc)})
        except Exception:
            logging.exception("Hub request failed")
            self._send_json(500, {"error": "Internal error; inspect server log"})

    def _send_json(self, status, payload, headers=None, content_type="application/json"):
        self.send_data(json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode(),
                       content_type, status=status, headers=headers)

    def send_data(self, data, content_type, filename=None, *, status=200, headers=None):
        etag = '"'+hashlib.sha256(data).hexdigest()+'"'
        cacheable = self.command == 'GET' and status == 200 and not filename
        if cacheable and self.headers.get('If-None-Match') == etag:
            self.send_response(304)
            self.send_header('ETag',etag)
            self.send_header('Cache-Control','private, no-cache')
            self.send_header('Vary','Authorization, Accept-Encoding')
            self.end_headers()
            return
        compressed = len(data)>1024 and 'gzip' in self.headers.get('Accept-Encoding','')
        if compressed:
            data = gzip.compress(data,compresslevel=5,mtime=0)
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "private, no-cache" if cacheable else "no-store")
        self.send_header('Vary','Authorization, Accept-Encoding')
        if cacheable:
            self.send_header('ETag',etag)
        if compressed:
            self.send_header('Content-Encoding','gzip')
        for key,value in (headers or {}).items():
            self.send_header(key,value)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; frame-ancestors 'none'")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(data)

    def manage(self, method, p, q, body):
        hub = self.server.service
        get, post = method == "GET", method == "POST"
        if p == ['sources'] and get:
            return {'items':[sources.show(hub,r['id']) for r in sources.records(hub)]}
        if len(p)==2 and p[0]=='sources':
            if get:
                return sources.show(hub,p[1])
            if method=='PUT':
                return sources.link(hub,p[1],body)
        if len(p)==3 and p[0]=='sources' and p[2]=='unlink' and post:
            return sources.unlink(hub,p[1])
        if p == ["resources"] and get:
            return hub.resources.snapshot() if hub.resources else {"enabled": False}
        if len(p) == 3 and p[:2] == ['resources', 'clients']:
            from . import resource_clients
            if hub.resources is None:
                raise ValueError('resource scheduling is not enabled')
            with hub.admission_lock:
                if method == 'PUT':
                    return resource_clients.request(hub.resources, p[2], body)
                if method == 'DELETE' or (post and body.get('action') == 'release'):
                    return resource_clients.release(hub.resources, p[2])
                if get:
                    return resource_clients.get(hub.resources, p[2])
        if p == ["health"] and get:
            return hub.health()
        if p == ['overview'] and get:
            return presentation.overview(hub)
        if p == ['handoffs','preview-summary'] and post:
            return presentation.handoff(hub,body)
        if p == ['handoffs','export-summary'] and post:
            return presentation.handoff(hub,body,commit=True)
        if p == ["tasks"] and get:
            return {"items": [task.describe() for task in hub.tasks.values()], "routes": hub.routes()}
        if p == ["tasks", "check"] and post:
            return hub.check_capabilities(body)
        if p == ["tools"] and get:
            return tools.declarations(hub)
        if p == ['design-tools'] and get:
            from tasks.minibinder.protein_tools.hub import capabilities
            return capabilities(hub, q.get('session_id'))
        if len(p) == 2 and p[0] == 'design-artifacts' and get:
            from tasks.minibinder.protein_tools.hub import artifact
            return artifact(hub, q.get('session_id'), p[1])
        if p == ["tool-requests"] and get:
            return tools.listing(hub, q)
        if len(p) == 2 and p[0] == "tool-requests":
            if get:
                return tools.detail(hub, p[1])
            if method == "PUT":
                return tools.submit(hub, p[1], body)
        if p == ["sessions"] and get:
            from .profiles import list_profiles
            return {"items": presentation.sessions(hub, include_hidden=q.get('include_hidden')=='1') if q.get('view')=='summary' else hub.sessions(), "presets": launcher.PRESETS,'profiles':list_profiles(hub)}
        if p == ["sessions", "register"] and post:
            config = body.get("config", {})
            if not isinstance(config, dict):
                raise ValueError("config must be an object")
            # Ownership is set only by the installed launcher, never by a registering runner.
            body = {**body, "config": {k: v for k, v in config.items()
                                       if k not in {"managed", "preset", "pid", "started_at", "launch_state"}}}
            return hub.register_session(body)
        if p == ["sessions", "create"] and post:
            with hub.admission_lock:
                return launcher.create(hub, body, self.server.url, self.server.token)
        if p[0] == "sessions" and len(p) >= 2:
            if p[2:] == ["display"] and method in {"PUT", "POST"}:
                from .session_display import update
                return update(hub, p[1], body)
            if p[2:] == ['checkpoints'] and get:
                from .session_branch import checkpoints
                return checkpoints(hub, p[1])
            if p[2:] == ['fork'] and post:
                from .session_branch import fork
                with hub.admission_lock:
                    return fork(hub, p[1], body)
            if len(p) == 2 and get:
                return {**hub.session(p[1]), "tool_accounting": tools.session_stats(hub, p[1])}
            if p[2:] == ["stop"] and post:
                return launcher.stop(hub, p[1])
            if p[2:] == ['resume'] and post:
                with hub.admission_lock:
                    return launcher.resume(hub,p[1],self.server.token)
            if p[2:] == ["artifacts"] and get:
                return monitor.artifacts(hub, p[1], **{k:v for k,v in q.items() if k in {"path","offset","limit"}})
        if p == ["requests"] and get:
            if q.get('view') == 'summary':
                return presentation.requests(hub,q)
            rows = hub.requests(session_id=q.get("session_id"))
            for key in ("state", "delivery", "destination", "evaluation"):
                if q.get(key):
                    rows = [r for r in rows if r["workflow"][key] == q[key]]
            return {"items": rows}
        if len(p) == 2 and p[0] == "requests" and get:
            return hub.request_detail(p[1])
        if p == ["admin", "todos"] and get:
            if q.get('view') == 'summary':
                return presentation.todos(hub,q)
            return hub.admin_todos()
        if p in (["handoffs", "preview"], ["handoffs", "export"]) and post:
            return handoff.export_grouped(hub, body, preview=p[-1] == "preview")
        if p == ["routes"] and get:
            return hub.routes()
        if p == ["routes", "validate"] and post:
            return hub.validate_routes(body)
        if p == ["routes", "apply"] and post:
            return hub.apply_routes(body)
        if p == ["mock"]:
            raise Problem(410, "Use versioned route configuration; standalone mock controls were removed")
        if p == ["export", "preview"] and post:
            return handoff.export_batch(hub, body, preview=True)
        if p == ["export"] and post:
            return handoff.export_batch(hub, body)
        if p == ["batches"] and get:
            if q.get('view') == 'summary':
                return presentation.batches(hub,q)
            from .tracking import batch_scope
            scope, args = batch_scope(hub)
            return {"items": [handoff.batch(hub, r["id"]) for r in hub.store.rows(f"SELECT b.id FROM hub_batches b WHERE {scope} ORDER BY created_at DESC", args)]}
        if p[0] == "batches" and len(p) >= 2:
            if len(p) == 2 and get:
                return handoff.batch(hub, p[1])
            if p[2:] == ["mark-sent"] and post:
                result = handoff.mark_sent(hub, p[1])
                return {k:v for k,v in result.items() if k!='manifest'} if q.get('view')=='summary' else result
            if len(p) == 3 and p[2] in {"samples.csv", "manifest.json"} and get:
                directory = handoff.materialize(hub, p[1])
                return ((directory/p[2]).read_text(encoding="utf-8"), "text/csv" if p[2].endswith("csv") else "application/json", p[2])
        if p in (["imports", "preview"], ["imports", "commit"]) and post:
            return handoff.import_results(hub, body, commit=p[-1] == "commit")
        if p == ["comparisons"] and get:
            if q.get('view') == 'rounds':
                return comparison.rounds(hub, json.loads(q.get('sessions', '[]')))
            return monitor.comparisons(hub, summary=q.get('view')=='summary', include_hidden=q.get('include_hidden')=='1')
        raise Problem(404, "Management operation not found")


@contextmanager
def running(data_dir, *, host="127.0.0.1", port=0, token=None, compute_workers=4, cert=None, key=None,
            public_origin=None, require_local_auth=False, external_workers=None, oracle_workers=1, resource_config=None, tracked_sessions=None):
    public_origin = normalize_origin(public_origin)
    if (host not in {"127.0.0.1", "localhost"} or public_origin) and not token:
        raise ValueError("A credential is required for network or public dashboard access")
    hub = HubService(data_dir, compute_workers=compute_workers, external_workers=external_workers,
                     oracle_workers=oracle_workers, resource_config=resource_config, tracked_sessions=tracked_sessions)
    hub.children = {}
    try:
        server = HubHTTPServer(hub, host, port, token)
    except Exception:
        hub.close()
        raise
    server.RequestHandlerClass = Handler
    server.public_origin = public_origin
    server.require_local_auth = require_local_auth
    if cert:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert, key)
        server.socket = ctx.wrap_socket(server.socket, server_side=True)
    # Child sessions use the device address; public browser forwarding is separate.
    server.scheme = "https" if cert else "http"
    stop = threading.Event()
    def collect():
        while not stop.is_set():
            try:
                monitor.collect(hub)
                for sid, child in list(hub.children.items()):
                    if child.poll() is not None:
                        del hub.children[sid]
            except Exception:
                logging.exception("Summary collection failed")
            stop.wait(5)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    collector = threading.Thread(target=collect, daemon=True)
    hub.start_background(.05)
    thread.start()
    collector.start()
    try:
        yield hub, server
    finally:
        stop.set()
        collector.join(6)
        server.shutdown()
        server.server_close()
        thread.join(5)
        hub.close()
