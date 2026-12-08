"""A lightweight local fake for provider consumers."""

import re
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from .base import ExecResult, SandboxGone


class FakeSandboxProvider:
    def __init__(self):
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        self.sandboxes = {}
        self.killed = []

    def create(self, spec):
        sid = uuid.uuid4().hex
        path = self.root / sid
        path.mkdir()
        (path / "workspace").mkdir()
        self.sandboxes[sid] = path
        return sid

    def _path(self, sid, path):
        if sid not in self.sandboxes:
            raise SandboxGone(sid)
        return self.sandboxes[sid] / str(path).lstrip("/")

    def working_dir(self, sandbox_id):
        return "/workspace"

    def exec(self, sandbox_id, command, *, timeout_sec, cancel=None):
        root = self._path(sandbox_id, "/")
        command = re.sub(r"(?<![\w])/(workspace|ldm|tmp)(?=/|[\s\'\";]|$)",
                         lambda m: str(root / m.group(1)), command)
        start = time.monotonic()
        if cancel is not None and cancel.is_set():
            return ExecResult(None, b"", b"", False, 0)
        try:
            proc = subprocess.run(command, shell=True, cwd=root, capture_output=True, timeout=timeout_sec)
            return ExecResult(proc.returncode, proc.stdout, proc.stderr, False, time.monotonic() - start)
        except subprocess.TimeoutExpired as exc:
            return ExecResult(None, exc.stdout or b"", exc.stderr or b"", True, time.monotonic() - start)

    def write(self, sandbox_id, path, source):
        target = self._path(sandbox_id, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)

    def read(self, sandbox_id, path, target):
        shutil.copyfile(self._path(sandbox_id, path), target)

    def upload(self, sandbox_id, source_dir, target_dir):
        shutil.copytree(source_dir, self._path(sandbox_id, target_dir), dirs_exist_ok=True, symlinks=True)

    def pull(self, sandbox_id, source, target):
        shutil.copytree(self._path(sandbox_id, source), target, dirs_exist_ok=True, symlinks=True)

    def expose(self, sandbox_id, port):
        self._path(sandbox_id, "/")
        return f"http://127.0.0.1:{port}"

    def kill(self, sandbox_id):
        path = self.sandboxes.pop(sandbox_id, None)
        if path:
            shutil.rmtree(path)
            self.killed.append(sandbox_id)
