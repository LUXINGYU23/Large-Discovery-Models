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

from ldm_rl.profile import PROFILE_DIR

_ENTRY = """\
const net = require('node:net');
const {pathToFileURL} = require('node:url');
const {resolve} = require('node:path');
const server = net.createServer({allowHalfOpen: true}, client => {
  const upstream = net.createConnection({path: '/run/ldm-inference.sock', allowHalfOpen: true});
  client.on('error', () => upstream.destroy());
  upstream.on('error', () => client.destroy());
  client.pipe(upstream).pipe(client);
});
server.listen(Number(process.env.LDM_RELAY_PORT), '127.0.0.1', async () => {
  server.unref();
  await import(pathToFileURL(resolve('dist/main.js')).href);
});
"""


def _abspath(path: Path | str) -> Path:
    return Path(os.path.abspath(os.fspath(path)))


def _default_harness_dir() -> Path:
    return Path(__file__).resolve().parents[4] / "harnesses" / "pi"


def _git_commit(directory: Path) -> str:
    if commit := os.environ.get("LDM_RL_COMMIT") or os.environ.get("LDMRL_CODE_COMMIT"):
        return commit
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=directory if directory.exists() else Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return "unknown"
    return result.stdout.strip() if result.returncode == 0 else "unknown"


class _Connection(socketserver.BaseRequestHandler):
    def handle(self):
        try:
            with (
                socket.create_connection(self.server.target, timeout=30) as upstream,
                selectors.DefaultSelector() as streams,
            ):
                streams.register(self.request, selectors.EVENT_READ, upstream)
                streams.register(upstream, selectors.EVENT_READ, self.request)
                while streams.get_map():
                    for key, _ in streams.select(timeout=600):
                        data = key.fileobj.recv(65536)
                        if data:
                            key.data.sendall(data)
                        else:
                            streams.unregister(key.fileobj)
                            key.data.shutdown(socket.SHUT_WR)
        except OSError:
            return


class _Relay(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    request_queue_size = 32


class SidecarTransport(Protocol):
    kind: str  # "docker" | "process"

    def command(self, artifact_root: Path, *, inputs: Path, agents_file: Path | None) -> list[str]: ...
    def artifact_root(self, host_root: Path) -> Path: ...
    def resources(self) -> Path: ...
    def agents_path(self, agents_file: Path | None, default_name: str) -> Path: ...
    def base_url(self, route_base_url: str) -> str: ...
    def identity(self) -> dict: ...
    def close(self) -> None: ...


class DockerTransport:
    """Run the Pi sidecar inside a network-isolated Docker container with a Unix socket relay."""

    kind = "docker"

    def __init__(
        self,
        image: str,
        run_dir: Path,
        *,
        sidecar_resources: dict,
        tool_backend: str = "gondolin",
        guest_cache: Path | None = None,
        profile_dir: Path | Callable[[], Path] | None = None,
        image_id: str | None = None,
    ) -> None:
        self.image = image
        self.run_dir = Path(run_dir).resolve()
        self.sidecar_resources = dict(sidecar_resources)
        self.tool_backend = tool_backend
        self.guest_cache = Path(guest_cache).resolve() if guest_cache is not None else None
        self._profile_dir_source = profile_dir
        self._image_id = image_id
        self.stack = ExitStack()
        self.socket_path: Path | None = None
        self.entry_path: Path | None = None
        self.port: int | None = None
        self._started = False

    def _profile_dir(self) -> Path:
        if callable(self._profile_dir_source):
            return Path(self._profile_dir_source()).resolve()
        if self._profile_dir_source is not None:
            return Path(self._profile_dir_source).resolve()
        return PROFILE_DIR

    def start(self, route_base_url: str) -> None:
        if self._started:
            return
        url = urlsplit(route_base_url)
        self.port = url.port or (443 if url.scheme == "https" else 80)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        temporary = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix="tts-relay-")))
        self.socket_path = temporary / "relay.sock"
        self.entry_path = temporary / "pi-entry.cjs"
        self.entry_path.write_text(_ENTRY, encoding="utf-8")
        relay = self.stack.enter_context(_Relay(str(self.socket_path), _Connection))
        relay.target = (url.hostname, self.port)
        self.socket_path.chmod(0o600)
        thread = threading.Thread(target=relay.serve_forever, daemon=True)
        thread.start()
        self.stack.callback(thread.join)
        self.stack.callback(relay.shutdown)
        self._started = True

    def command(self, artifact_root: Path, *, inputs: Path, agents_file: Path | None) -> list[str]:
        if not self._started or self.socket_path is None or self.entry_path is None or self.port is None:
            raise RuntimeError("DockerTransport must be started before building a sidecar command")
        root, inputs = Path(artifact_root).resolve(), Path(inputs).resolve()
        root.mkdir(parents=True, exist_ok=True)
        cache = self.run_dir / "pi-runtime"
        cache.mkdir(parents=True, exist_ok=True)
        mounts: list[tuple[Path, str, bool]] = [
            (self._profile_dir(), "/resources", True),
            (inputs, "/inputs", True),
            (self.socket_path, "/run/ldm-inference.sock", True),
            (self.entry_path, "/pi-entry.cjs", True),
        ]
        gondolin = self.tool_backend == "gondolin"
        if gondolin:
            if self.guest_cache is None:
                raise ValueError("guest_cache is required for gondolin DockerTransport")
            mounts.extend((
                (self.guest_cache / "images", "/runtime-home/.cache/gondolin/images", True),
                (self.guest_cache / "task-builds", "/runtime-home/.cache/gondolin/task-builds", True),
            ))
        if agents_file:
            mounts.append((Path(agents_file), "/main-agents.md", True))
        command = pi_sidecar_command(
            root,
            self.image,
            cache_root=cache,
            mounts=mounts,
            environment={"LDM_RELAY_PORT": str(self.port)},
            kvm=gondolin,
        )
        command[2:2] = [
            "--pull=never",
            "--network=none",
            "--sysctl",
            "net.ipv4.ip_unprivileged_port_start=0",
            "--entrypoint=node",
            "--label",
            f"ldm.science.run={self.run_dir}",
            f"--cpus={self.sidecar_resources['cpus']}",
            f"--memory={self.sidecar_resources['memory_mb']}m",
        ]
        command.append("/pi-entry.cjs")
        return command

    def artifact_root(self, host_root: Path) -> Path:
        return Path("/artifacts")

    def resources(self) -> Path:
        return Path("/resources")

    def agents_path(self, agents_file: Path | None, default_name: str) -> Path:
        return Path("/main-agents.md") if agents_file else Path("/resources") / default_name

    def base_url(self, route_base_url: str) -> str:
        url = urlsplit(route_base_url)
        port = url.port or (443 if url.scheme == "https" else 80)
        return url._replace(netloc=f"127.0.0.1:{port}").geturl()

    def identity(self) -> dict:
        if self._image_id is None:
            self._image_id = subprocess.check_output(
                ["docker", "image", "inspect", "--format", "{{.Id}}", self.image],
                text=True,
            ).strip()
        return {"transport": "docker", "image": self._image_id}

    def cleanup(self) -> None:
        ids = subprocess.run(
            ["docker", "ps", "-aq", "--filter", f"label=ldm.science.run={self.run_dir}"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
        if ids:
            subprocess.run(["docker", "rm", "-f", *ids], check=True, stdout=subprocess.DEVNULL)

    def close(self, *, cleanup: bool = True) -> None:
        try:
            if cleanup:
                self.cleanup()
        finally:
            self.stack.close()
            self._started = False
            self.socket_path = None
            self.entry_path = None


class ProcessTransport:
    """Run the Pi sidecar directly as a local Node process without Docker or a socket relay."""

    kind = "process"

    def __init__(
        self,
        run_dir: Path,
        *,
        harness_dir: Path | str | None = None,
        node: str = "node",
        local_url: str | None = None,
        profile_dir: Path | Callable[[], Path] | None = None,
        code_commit: str | None = None,
    ) -> None:
        self.run_dir = _abspath(run_dir)
        self.harness_dir = _abspath(harness_dir) if harness_dir is not None else _default_harness_dir()
        self.node = str(node)
        self.local_url = local_url
        self._profile_dir_source = profile_dir
        self._code_commit = code_commit
        self._resources_dir = self.run_dir / "pi-runtime" / "resources"

    def _profile_dir(self) -> Path:
        if callable(self._profile_dir_source):
            return Path(self._profile_dir_source()).resolve()
        if self._profile_dir_source is not None:
            return Path(self._profile_dir_source).resolve()
        return PROFILE_DIR

    def start(self, route_base_url: str | None = None) -> None:
        self.resources()

    def resources(self) -> Path:
        if not self._resources_dir.exists():
            self._resources_dir.parent.mkdir(parents=True, exist_ok=True)
            staging = self._resources_dir.with_name(f"resources.staging.{os.getpid()}")
            if staging.exists():
                shutil.rmtree(staging)
            shutil.copytree(self._profile_dir(), staging)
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

    def artifact_root(self, host_root: Path) -> Path:
        return _abspath(host_root)

    def agents_path(self, agents_file: Path | None, default_name: str) -> Path:
        if agents_file is not None:
            return _abspath(agents_file)
        return self.resources() / default_name

    def base_url(self, route_base_url: str) -> str:
        if not self.local_url:
            return route_base_url
        route = urlsplit(route_base_url)
        local = urlsplit(self.local_url)
        return route._replace(scheme=local.scheme, netloc=local.netloc).geturl()

    def identity(self) -> dict:
        proc = subprocess.run(
            [self.node, "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
        node_version = proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else "unknown"
        commit = self._code_commit if self._code_commit is not None else _git_commit(self.harness_dir)
        return {
            "transport": "process",
            "node": node_version,
            "harness_dir": str(self.harness_dir),
            "code_commit": commit,
        }

    def close(self) -> None:
        return None


__all__ = ["DockerTransport", "ProcessTransport", "SidecarTransport"]
