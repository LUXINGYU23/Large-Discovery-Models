"""Docker implementation of the sandbox protocol."""

from __future__ import annotations

import os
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
    install_cleanup,
    register,
    unregister,
)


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
        name = f"ldmsb-{uuid.uuid4().hex[:12]}"
        args: list[object] = ["run", "-d", "--name", name]
        if "SYS_ADMIN" in self.caps:
            args += ["--security-opt", "seccomp=unconfined", "--security-opt", "apparmor=unconfined"]
        for cap in self.caps:
            args += ["--cap-add", cap]
        register(self, name)
        try:
            result = self._run(*args, spec.image, "sleep", "infinity", timeout=spec.ready_timeout_sec)
        except BaseException:
            try:
                self.kill(name)
            except Exception:  # noqa: BLE001
                unregister(self, name)
            raise
        unregister(self, name)
        if result.returncode:
            raise SandboxCreateError(result.stderr.decode(errors="replace"))
        sid = result.stdout.decode().strip()
        register(self, sid)
        return sid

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
