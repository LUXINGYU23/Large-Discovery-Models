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
        self.root, self.sandboxes, self.killed = Path(self._temp.name), {}, []
    def create(self, spec):
        (p := self.root / (sid := uuid.uuid4().hex) / "workspace").mkdir(parents=True)
        return self.sandboxes.setdefault(sid, p.parent) and sid
    def _path(self, sid, path):
        if sid not in self.sandboxes:
            raise SandboxGone(sid)
        return self.sandboxes[sid] / str(path).lstrip("/")
    def exec(self, sandbox_id, command, *, timeout_sec, cancel=None):
        root, t0 = self._path(sandbox_id, "/"), time.monotonic()
        if cancel is not None and cancel.is_set():
            return ExecResult(None, b"", b"", False, 0)
        try:
            proc = subprocess.run(re.sub(r"(?<![\w])/(workspace|ldm|tmp)(?=/|[\s\'\";]|$)", lambda m: str(root / m.group(1)), command), shell=True, cwd=root, capture_output=True, timeout=timeout_sec)
            return ExecResult(proc.returncode, proc.stdout, proc.stderr, False, time.monotonic() - t0)
        except subprocess.TimeoutExpired as exc:
            return ExecResult(None, exc.stdout or b"", exc.stderr or b"", True, time.monotonic() - t0)
    write = lambda self, sandbox_id, path, source: ((dst := self._path(sandbox_id, path)).parent.mkdir(parents=True, exist_ok=True), shutil.copyfile(source, dst)) and None
    kill = lambda self, sandbox_id: (p := self.sandboxes.pop(sandbox_id, None)) and (shutil.rmtree(p), self.killed.append(sandbox_id)) and None
    working_dir = lambda self, sandbox_id: "/workspace"
    read = lambda self, sandbox_id, path, target: shutil.copyfile(self._path(sandbox_id, path), target)
    upload = lambda self, sandbox_id, source_dir, target_dir: shutil.copytree(source_dir, self._path(sandbox_id, target_dir), dirs_exist_ok=True, symlinks=True)
    pull = lambda self, sandbox_id, source, target: shutil.copytree(self._path(sandbox_id, source), target, dirs_exist_ok=True, symlinks=True)
    expose = lambda self, sandbox_id, port: (self._path(sandbox_id, "/"), f"http://127.0.0.1:{port}")[1]
