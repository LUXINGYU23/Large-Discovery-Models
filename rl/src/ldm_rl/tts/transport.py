"""Sidecar transport abstractions for Docker containers and bare Node processes."""
from __future__ import annotations

import os
import selectors
import shutil
import socket
import socketserver
import subprocess
import tempfile
import threading
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Protocol
from urllib.parse import urlsplit

from ldm_tts.harness.container import pi_sidecar_command

from ldm_rl._util import code_commit
from ldm_rl.profile import PROFILE_DIR

_ENTRY = (
    "const net=require('node:net'),{pathToFileURL}=require('node:url'),{resolve}=require('node:path');\n"
    "const s=net.createServer({allowHalfOpen:true},c=>{const u=net.createConnection({path:'/run/ldm-inference.sock',allowHalfOpen:true});"
    "c.on('error',()=>u.destroy());u.on('error',()=>c.destroy());c.pipe(u).pipe(c);});\n"
    "s.listen(Number(process.env.LDM_RELAY_PORT),'127.0.0.1',async()=>{s.unref();await import(pathToFileURL(resolve('dist/main.js')).href);});\n")
_abspath = lambda path: Path(os.path.abspath(os.fspath(path)))
_git_commit = lambda directory: code_commit(directory if directory.exists() else Path(__file__).resolve().parent)
_profile_dir = lambda src: Path(src() if callable(src) else src).resolve() if src is not None else PROFILE_DIR


class _Connection(socketserver.BaseRequestHandler):
    def handle(self):
        try:
            with socket.create_connection(self.server.target, timeout=30) as up, selectors.DefaultSelector() as sel:
                sel.register(self.request, selectors.EVENT_READ, up)
                sel.register(up, selectors.EVENT_READ, self.request)
                while sel.get_map():
                    for key, _ in sel.select(timeout=600):
                        if data := key.fileobj.recv(65536):
                            key.data.sendall(data)
                        else:
                            sel.unregister(key.fileobj)
                            key.data.shutdown(socket.SHUT_WR)
        except OSError:
            return

class _Relay(socketserver.ThreadingUnixStreamServer):
    daemon_threads, request_queue_size = True, 32

class SidecarTransport(Protocol):
    kind: str
    def command(self, artifact_root: Path, *, inputs: Path, agents_file: Path | None) -> list[str]: ...
    def artifact_root(self, host_root: Path) -> Path: ...
    def resources(self) -> Path: ...
    def agents_path(self, agents_file: Path | None, default_name: str) -> Path: ...
    def base_url(self, route_base_url: str) -> str: ...
    def identity(self) -> dict: ...
    def close(self) -> None: ...

class DockerTransport:
    kind = "docker"
    def __init__(self, image: str, run_dir: Path, *, sidecar_resources: dict, tool_backend: str = "gondolin",
                 guest_cache: Path | None = None, profile_dir: Path | Callable[[], Path] | None = None, image_id: str | None = None) -> None:
        self.image, self.run_dir, self.sidecar_resources, self.tool_backend = image, Path(run_dir).resolve(), dict(sidecar_resources), tool_backend
        self.guest_cache = Path(guest_cache).resolve() if guest_cache is not None else None
        self._profile_dir_source, self._image_id, self.stack = profile_dir, image_id, ExitStack()
        self.socket_path = self.entry_path = self.port = None
        self._started = False
    artifact_root = lambda self, host_root: Path("/artifacts")
    resources = lambda self: Path("/resources")
    agents_path = lambda self, agents_file, default_name: Path("/main-agents.md") if agents_file else Path("/resources") / default_name
    base_url = lambda self, url: (u := urlsplit(url))._replace(netloc=f"127.0.0.1:{u.port or (443 if u.scheme == 'https' else 80)}").geturl()
    def start(self, route_base_url: str) -> None:
        if self._started:
            return
        url = urlsplit(route_base_url)
        self.port = url.port or (443 if url.scheme == "https" else 80)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        tmp = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix="tts-relay-")))
        self.socket_path, self.entry_path = tmp / "relay.sock", tmp / "pi-entry.cjs"
        self.entry_path.write_text(_ENTRY, encoding="utf-8")
        relay = self.stack.enter_context(_Relay(str(self.socket_path), _Connection))
        relay.target = (url.hostname, self.port)
        self.socket_path.chmod(0o600)
        (thread := threading.Thread(target=relay.serve_forever, daemon=True)).start()
        self.stack.callback(thread.join)
        self.stack.callback(relay.shutdown)
        self._started = True
    def command(self, artifact_root: Path, *, inputs: Path, agents_file: Path | None) -> list[str]:
        if not self._started or self.socket_path is None or self.entry_path is None or self.port is None:
            raise RuntimeError("DockerTransport must be started before building a sidecar command")
        root, inputs, cache = Path(artifact_root).resolve(), Path(inputs).resolve(), self.run_dir / "pi-runtime"
        root.mkdir(parents=True, exist_ok=True)
        cache.mkdir(parents=True, exist_ok=True)
        mounts: list[tuple[Path, str, bool]] = [(_profile_dir(self._profile_dir_source), "/resources", True), (inputs, "/inputs", True),
                                                (self.socket_path, "/run/ldm-inference.sock", True), (self.entry_path, "/pi-entry.cjs", True)]
        if gondolin := self.tool_backend == "gondolin":
            if self.guest_cache is None:
                raise ValueError("guest_cache is required for gondolin DockerTransport")
            mounts.extend(((self.guest_cache / "images", "/runtime-home/.cache/gondolin/images", True),
                           (self.guest_cache / "task-builds", "/runtime-home/.cache/gondolin/task-builds", True)))
        if agents_file:
            mounts.append((Path(agents_file), "/main-agents.md", True))
        cmd = pi_sidecar_command(root, self.image, cache_root=cache, mounts=mounts, environment={"LDM_RELAY_PORT": str(self.port)}, kvm=gondolin)
        cmd[2:2] = ["--pull=never", "--network=none", "--sysctl", "net.ipv4.ip_unprivileged_port_start=0", "--entrypoint=node",
                    "--label", f"ldm.science.run={self.run_dir}", f"--cpus={self.sidecar_resources['cpus']}", f"--memory={self.sidecar_resources['memory_mb']}m"]
        return [*cmd, "/pi-entry.cjs"]
    def identity(self) -> dict:
        if self._image_id is None:
            self._image_id = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}", self.image], text=True).strip()
        return {"transport": "docker", "image": self._image_id}
    def cleanup(self) -> None:
        if ids := subprocess.run(["docker", "ps", "-aq", "--filter", f"label=ldm.science.run={self.run_dir}"], capture_output=True, text=True, check=True).stdout.split():
            subprocess.run(["docker", "rm", "-f", *ids], check=True, stdout=subprocess.DEVNULL)
    def close(self, *, cleanup: bool = True) -> None:
        try:
            if cleanup:
                self.cleanup()
        finally:
            self.stack.close()
            self._started, self.socket_path, self.entry_path = False, None, None

class ProcessTransport:
    kind = "process"
    def __init__(self, run_dir: Path, *, harness_dir: Path | str | None = None, node: str = "node",
                 local_url: str | None = None, profile_dir: Path | Callable[[], Path] | None = None, code_commit: str | None = None) -> None:
        self.run_dir = _abspath(run_dir)
        self.harness_dir = _abspath(harness_dir) if harness_dir is not None else Path(__file__).resolve().parents[4] / "harnesses" / "pi"
        self.node, self.local_url, self._profile_dir_source, self._code_commit = str(node), local_url, profile_dir, code_commit
        self._resources_dir = self.run_dir / "pi-runtime" / "resources"
    start = lambda self, route_base_url=None: self.resources()
    artifact_root = lambda self, host_root: _abspath(host_root)
    agents_path = lambda self, agents_file, default_name: _abspath(agents_file) if agents_file is not None else self.resources() / default_name
    close = lambda self: None
    def resources(self) -> Path:
        if not self._resources_dir.exists():
            self._resources_dir.parent.mkdir(parents=True, exist_ok=True)
            if (staging := self._resources_dir.with_name(f"resources.staging.{os.getpid()}")).exists():
                shutil.rmtree(staging)
            shutil.copytree(_profile_dir(self._profile_dir_source), staging)
            try:
                staging.rename(self._resources_dir)
            except OSError:
                if self._resources_dir.exists():
                    shutil.rmtree(staging, ignore_errors=True)
                else:
                    raise
        return self._resources_dir
    def command(self, artifact_root: Path, *, inputs: Path, agents_file: Path | None) -> list[str]:
        _abspath(artifact_root).mkdir(parents=True, exist_ok=True)
        self.resources()
        return [self.node, str(_abspath(self.harness_dir / "dist" / "main.js"))]
    def base_url(self, route_base_url: str) -> str:
        return urlsplit(route_base_url)._replace(scheme=(l := urlsplit(self.local_url)).scheme, netloc=l.netloc).geturl() if self.local_url else route_base_url
    def identity(self) -> dict:
        proc = subprocess.run([self.node, "--version"], capture_output=True, text=True, check=False)
        return {"transport": "process", "node": proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else "unknown",
                "harness_dir": str(self.harness_dir), "code_commit": self._code_commit if self._code_commit is not None else _git_commit(self.harness_dir)}

__all__ = ["DockerTransport", "ProcessTransport", "SidecarTransport"]
