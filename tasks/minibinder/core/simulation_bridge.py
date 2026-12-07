"""Unix-socket bridge for Pi's minibinder tool extension."""

from __future__ import annotations

import json
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from socketserver import ThreadingMixIn, UnixStreamServer
from tempfile import TemporaryDirectory
from threading import Thread


@contextmanager
def simulation_socket(tools):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if self.path != "/" or not 0 < size <= 1 << 20:
                    raise ValueError("invalid simulation request")
                call = json.loads(self.rfile.read(size))
                if not isinstance(call, dict) or set(call) != {"name", "arguments"}:
                    raise ValueError("expected a tool name and arguments")
                result = tools.dispatch(call["name"], call["arguments"])
                status = 200
            except (KeyError, TypeError, ValueError) as exc:
                result, status = {"error": str(exc)}, 422
            except Exception:
                result, status = {"error": "simulation_internal_error"}, 500
            body = json.dumps(result, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class Server(ThreadingMixIn, UnixStreamServer):
        daemon_threads = True

    with TemporaryDirectory(prefix="mb-sim-") as directory:
        socket_path = Path(directory) / "simulation.sock"
        with Server(str(socket_path), Handler) as server:
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
            thread.start()
            try:
                yield socket_path
            finally:
                server.shutdown()
                thread.join()
