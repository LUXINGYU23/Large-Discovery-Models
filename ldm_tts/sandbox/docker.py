"""Docker implementation of the sandbox protocol."""

from __future__ import annotations

import contextlib
import os
import re
import subprocess
import threading
import time
import uuid
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

from .base import (
    ExecResult,
    SandboxCreateError,
    SandboxError,
    SandboxGone,
    SandboxSpec,
    SandboxTransferError,
    begin_create,
    end_create,
    install_cleanup,
    register,
    register_if_active,
    unregister,
)

_MEMORY_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([a-zA-Z]*)\s*$")


def _docker_memory(memory: str) -> str:
    """Convert Kubernetes/Delta memory units (e.g. '8Gi', '512Mi') to Docker CLI format."""
    match = _MEMORY_RE.match(str(memory))
    if not match:
        raise ValueError(f"invalid memory specification: {memory!r}")
    amount_str, unit = match.group(1), match.group(2).lower()
    if unit in {"", "b"}:
        return f"{amount_str}b" if unit == "b" else amount_str
    if unit in {"k", "ki", "kb"}:
        return f"{amount_str}k"
    if unit in {"m", "mi", "mb"}:
        return f"{amount_str}m"
    if unit in {"g", "gi", "gb"}:
        return f"{amount_str}g"
    if unit in {"t", "ti", "tb"}:
        gigs = float(amount_str) * 1024
        return f"{int(gigs) if gigs.is_integer() else gigs}g"
    raise ValueError(f"unsupported memory unit in {memory!r}")


class DockerSandbox:
    def __init__(
        self,
        docker_bin: str = "docker",
        docker_host: str = "",
        caps: Sequence[str] = (),
    ) -> None:
        self.docker_bin = str(docker_bin)
        self.docker_host = str(docker_host or "")
        self.caps = tuple(caps)
        install_cleanup()

    def _env(self) -> dict[str, str] | None:
        if not self.docker_host:
            return None
        env = os.environ.copy()
        env["DOCKER_HOST"] = self.docker_host
        return env

    def _run(self, *args: object, timeout: float | None = None) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            [self.docker_bin, *(str(arg) for arg in args)],
            capture_output=True,
            timeout=timeout,
            env=self._env(),
            check=False,
        )

    @staticmethod
    def _check(result: subprocess.CompletedProcess[bytes], *, transfer: bool = False) -> bytes:
        if result.returncode:
            message = result.stderr.decode(errors="replace")
            if b"No such container" in result.stderr or b"is not running" in result.stderr:
                raise SandboxGone(message)
            if transfer:
                raise SandboxTransferError(message)
            raise SandboxError(message)
        return result.stdout

    def create(self, spec: SandboxSpec) -> str:
        if not begin_create():
            raise SandboxCreateError("process is shutting down", retryable=False)
        name = f"ldmsb-{uuid.uuid4().hex[:12]}"
        args: list[object] = ["run", "-d", "--name", name]
        if spec.cpu:
            args += ["--cpus", str(spec.cpu)]
        if spec.memory:
            try:
                mem_arg = _docker_memory(spec.memory)
            except ValueError as exc:
                end_create()
                raise SandboxCreateError(str(exc)) from exc
            args += ["--memory", mem_arg]
        if "SYS_ADMIN" in self.caps:
            args += ["--security-opt", "seccomp=unconfined", "--security-opt", "apparmor=unconfined"]
        for cap in self.caps:
            args += ["--cap-add", cap]
        register(self, name)
        try:
            try:
                result = self._run(*args, spec.image, "sleep", "infinity", timeout=spec.ready_timeout_sec)
            except BaseException as exc:
                with contextlib.suppress(Exception):
                    self.kill(name)
                unregister(self, name)
                if isinstance(exc, subprocess.TimeoutExpired):
                    raise SandboxCreateError(
                        f"docker sandbox create timed out after {spec.ready_timeout_sec}s",
                        retryable=True,
                    ) from exc
                raise
            if result.returncode:
                # `docker run -d` can leave a container in `created` state when startup fails.
                with contextlib.suppress(Exception):
                    self.kill(name)
                unregister(self, name)
                raise SandboxCreateError(result.stderr.decode(errors="replace"))
            sid = result.stdout.decode().strip()
            unregister(self, name)
            if not register_if_active(self, sid):
                with contextlib.suppress(Exception):
                    self.kill(sid)
                raise SandboxCreateError("process is shutting down", retryable=False)
            return sid
        finally:
            end_create()

    def working_dir(self, sandbox_id: str) -> str:
        return "/workspace"

    def exec(
        self,
        sandbox_id: str,
        command: str,
        *,
        timeout_sec: float,
        cancel: threading.Event | None = None,
    ) -> ExecResult:
        start = time.monotonic()
        if cancel is not None and cancel.is_set():
            return ExecResult(None, b"", b"", False, time.monotonic() - start)
        control = f"/ldm/exec/docker-{uuid.uuid4().hex}"
        self._check(self._run("exec", sandbox_id, "mkdir", "-p", control))
        script = (
            'printf \'%s\\n\' "$$" > "$1/pid"; '
            'if [ -e "$1/cancelled" ]; then rm -rf -- "$1"; exit 125; fi; '
            'bash -c "$2"'
        )
        cleanup_script = (
            'if [ -d "$1" ]; then touch "$1/cancelled" 2>/dev/null || exit 0; '
            'if [ -s "$1/pid" ]; then read -r pid < "$1/pid" || true; '
            '[ -z "$pid" ] || kill -KILL -- "-$pid" 2>/dev/null || true; '
            'rm -rf -- "$1"; fi; fi'
        )
        argv = [
            self.docker_bin,
            "exec",
            sandbox_id,
            "setsid",
            "--wait",
            "bash",
            "-c",
            script,
            "ldm-exec",
            control,
            command,
        ]
        with subprocess.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=self._env(),
        ) as proc:
            while True:
                try:
                    out, err = proc.communicate(timeout=0.1)
                    self._check(self._run("exec", sandbox_id, "rm", "-rf", control))
                    return ExecResult(proc.returncode, out, err, False, time.monotonic() - start)
                except subprocess.TimeoutExpired:
                    cancelled = cancel is not None and cancel.is_set()
                    expired = time.monotonic() - start >= timeout_sec
                    if cancelled or expired:
                        try:
                            cleanup_res = self._run(
                                "exec",
                                sandbox_id,
                                "bash",
                                "-c",
                                cleanup_script,
                                "ldm-clean",
                                control,
                                timeout=30,
                            )
                            self._check(cleanup_res)
                        finally:
                            proc.kill()
                            out, err = proc.communicate()
                        return ExecResult(
                            None,
                            out,
                            err,
                            expired and not cancelled,
                            time.monotonic() - start,
                        )

    def write(self, sandbox_id: str, path: str, source: Path) -> None:
        parent = str(PurePosixPath(path).parent)
        self._check(self._run("exec", sandbox_id, "mkdir", "-p", parent), transfer=True)
        self._check(self._run("cp", str(source), f"{sandbox_id}:{path}"), transfer=True)

    def read(self, sandbox_id: str, path: str, target: Path) -> None:
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        result = self._run("cp", f"{sandbox_id}:{path}", str(target))
        if result.returncode:
            self._check(result, transfer=True)

    def upload(self, sandbox_id: str, source_dir: Path, target_dir: str) -> None:
        from .transfer import put_tree

        put_tree(self, sandbox_id, source_dir, target_dir)

    def pull(self, sandbox_id: str, source: str, target: Path) -> None:
        from .transfer import get_tree

        get_tree(self, sandbox_id, source, target)

    def expose(self, sandbox_id: str, port: int) -> str:
        address = (
            self._check(
                self._run(
                    "inspect",
                    "--format",
                    "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}",
                    sandbox_id,
                )
            )
            .decode()
            .strip()
        )
        if not address:
            raise SandboxError(f"container {sandbox_id} has no IP address")
        return f"http://{address}:{int(port)}"

    def kill(self, sandbox_id: str) -> None:
        result = self._run("rm", "-f", sandbox_id)
        if result.returncode and b"No such container" not in result.stderr:
            self._check(result)
        unregister(self, sandbox_id)


__all__ = ["DockerSandbox"]
