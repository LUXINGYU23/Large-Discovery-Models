"""Lightweight local fake sandbox provider for unit and mock E2E tests."""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .base import ExecResult, SandboxGone, SandboxSpec, SandboxTransferError


class FakeSandboxProvider:
    def __init__(
        self,
        *,
        platform_uid: str | None = None,
        create_error: Exception | None = None,
        exec_error: Exception | None = None,
        read_error: Exception | None = None,
        write_error: Exception | None = None,
        kill_error: Exception | None = None,
        on_create: Callable[[SandboxSpec], str | None] | None = None,
        on_exec: Callable[[str, str, float, threading.Event | None], ExecResult | None] | None = None,
    ) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="ldm-fake-sb-")
        self.root = Path(self._temp.name)
        self.platform_uid = platform_uid
        self.sandboxes: dict[str, Path] = {}
        self.created_specs: list[SandboxSpec] = []
        self.killed: list[str] = []
        self.create_error = create_error
        self.exec_error = exec_error
        self.read_error = read_error
        self.write_error = write_error
        self.kill_error = kill_error
        self.on_create = on_create
        self.on_exec = on_exec
        self._bin_dir = self.root / "_bin"
        self._install_shims()

    def _install_shims(self) -> None:
        self._bin_dir.mkdir(parents=True, exist_ok=True)
        for tool in ("chown", "useradd"):
            script = self._bin_dir / tool
            script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            script.chmod(0o755)
        mount_script = self._bin_dir / "mount"
        mount_script.write_text(
            "#!/bin/sh\n"
            'if [ "$1" = "--bind" ] && [ "$#" -ge 3 ] && [ "$2" != "$3" ]; then\n'
            '  rm -rf "$3" && ln -s "$2" "$3"\n'
            "  exit $?\n"
            "fi\n"
            "exit 0\n",
            encoding="utf-8",
        )
        mount_script.chmod(0o755)
        su_script = self._bin_dir / "su"
        su_script.write_text(
            "#!/bin/sh\n"
            'while [ "$#" -gt 0 ]; do\n'
            '  case "$1" in\n'
            '    -c) shift; exec /bin/bash -c "$1" ;;\n'
            "    *) shift ;;\n"
            "  esac\n"
            "done\n",
            encoding="utf-8",
        )
        su_script.chmod(0o755)
        setpriv_script = self._bin_dir / "setpriv"
        setpriv_script.write_text(
            "#!/bin/sh\n"
            'while [ "$#" -gt 0 ]; do\n'
            '  case "$1" in\n'
            '    --) shift; exec "$@" ;;\n'
            '    -*) shift ;;\n'
            '    *) exec "$@" ;;\n'
            "  esac\n"
            "done\n",
            encoding="utf-8",
        )
        setpriv_script.chmod(0o755)
        id_script = self._bin_dir / "id"
        id_script.write_text(
            "#!/bin/sh\n"
            'if /usr/bin/id "$@" 2>/dev/null; then exit 0; fi\n'
            'if [ "$1" = "-u" ] || [ "$1" = "-g" ]; then echo 1000; exit 0; fi\n'
            "exit 1\n",
            encoding="utf-8",
        )
        id_script.chmod(0o755)

    def _maybe_fail(self, err: Exception | Callable[..., Any] | None) -> None:
        if err is None:
            return
        if isinstance(err, Exception):
            raise err
        result = err()
        if isinstance(result, Exception):
            raise result

    def create(self, spec: SandboxSpec) -> str:
        self.created_specs.append(spec)
        self._maybe_fail(self.create_error)
        if self.on_create is not None:
            override = self.on_create(spec)
            if override is not None:
                return override
        sid = uuid.uuid4().hex
        path = self.root / sid
        path.mkdir()
        (path / "workspace").mkdir()
        (path / "ldm").mkdir()
        (path / "tmp").mkdir()
        if self.platform_uid is not None:
            (path / "workspace" / "delta_logs").mkdir(parents=True, exist_ok=True)
            (path / "workspace" / self.platform_uid / sid).mkdir(parents=True, exist_ok=True)
        self.sandboxes[sid] = path
        return sid

    def _path(self, sid: str, path: str) -> Path:
        if sid not in self.sandboxes:
            raise SandboxGone(sid)
        return self.sandboxes[sid] / str(path).lstrip("/")

    def working_dir(self, sandbox_id: str) -> str:
        self._path(sandbox_id, "/")
        if self.platform_uid is not None:
            return f"/workspace/{self.platform_uid}/{sandbox_id}"
        return "/workspace"

    def exec(
        self,
        sandbox_id: str,
        command: str,
        *,
        timeout_sec: float,
        cancel: threading.Event | None = None,
    ) -> ExecResult:
        self._maybe_fail(self.exec_error)
        if self.on_exec is not None:
            override = self.on_exec(sandbox_id, command, timeout_sec, cancel)
            if override is not None:
                return override
        root = self._path(sandbox_id, "/")
        remapped = re.sub(
            r"(?<![\w])/(workspace|ldm|tmp)(?=/|[\s'\";]|$)",
            lambda m: str(root / m.group(1)),
            command,
        )
        start = time.monotonic()
        if cancel is not None and cancel.is_set():
            return ExecResult(None, b"", b"", False, 0.0)
        env = {**os.environ, "PATH": f"{self._bin_dir}:{os.environ.get('PATH', '')}"}
        with subprocess.Popen(
            remapped,
            shell=True,
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            start_new_session=True,
        ) as proc:
            while True:
                try:
                    out, err = proc.communicate(timeout=0.05)
                    return ExecResult(proc.returncode, out, err, False, time.monotonic() - start)
                except subprocess.TimeoutExpired:
                    cancelled = cancel is not None and cancel.is_set()
                    expired = time.monotonic() - start >= timeout_sec
                    if cancelled or expired:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        out, err = proc.communicate()
                        return ExecResult(
                            None,
                            out,
                            err,
                            expired and not cancelled,
                            time.monotonic() - start,
                        )

    def write(self, sandbox_id: str, path: str, source: Path) -> None:
        self._maybe_fail(self.write_error)
        target = self._path(sandbox_id, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)

    def read(self, sandbox_id: str, path: str, target: Path) -> None:
        self._maybe_fail(self.read_error)
        src = self._path(sandbox_id, path)
        if not src.is_file():
            raise SandboxTransferError(f"remote path not found: {path}")
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)

    def upload(self, sandbox_id: str, source_dir: Path, target_dir: str) -> None:
        from .transfer import put_tree

        put_tree(self, sandbox_id, source_dir, target_dir)

    def pull(self, sandbox_id: str, source: str, target: Path) -> None:
        from .transfer import get_tree

        get_tree(self, sandbox_id, source, target)

    def expose(self, sandbox_id: str, port: int) -> str:
        self._path(sandbox_id, "/")
        return f"http://127.0.0.1:{int(port)}"

    def kill(self, sandbox_id: str) -> None:
        self._maybe_fail(self.kill_error)
        path = self.sandboxes.pop(sandbox_id, None)
        if path is not None and path.exists():
            subprocess.run(["chmod", "-R", "u+rwX", str(path)], check=False)
            shutil.rmtree(path)
            self.killed.append(sandbox_id)

    def close(self) -> None:
        for sid in list(self.sandboxes):
            self.kill(sid)
        self._temp.cleanup()


__all__ = ["FakeSandboxProvider"]
