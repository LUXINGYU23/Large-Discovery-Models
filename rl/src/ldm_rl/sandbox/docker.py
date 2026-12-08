"""Docker implementation of the sandbox protocol."""

import subprocess
import time
import uuid
from pathlib import Path

from .base import ExecResult, SandboxCreateError, SandboxError, install_cleanup, register, unregister


class DockerSandbox:
    def __init__(self, *, docker_bin="docker", caps=()):
        self.docker_bin = docker_bin
        self.caps = caps
        install_cleanup()

    def _run(self, *args, timeout=None):
        return subprocess.run([self.docker_bin, *map(str, args)], capture_output=True, timeout=timeout, check=False)

    def _check(self, result):
        if result.returncode:
            raise SandboxError(result.stderr.decode(errors="replace"))
        return result.stdout

    def create(self, spec):
        name = f"ldmsb-{uuid.uuid4().hex[:12]}"
        args = ["run", "-d", "--name", name]
        if "SYS_ADMIN" in self.caps:
            args += ["--security-opt", "seccomp=unconfined", "--security-opt", "apparmor=unconfined"]
        for cap in self.caps:
            args += ["--cap-add", cap]
        result = self._run(*args, spec.image, "sleep", "infinity", timeout=spec.ready_timeout_sec)
        if result.returncode:
            raise SandboxCreateError(result.stderr.decode(errors="replace"))
        sid = result.stdout.decode().strip()
        register(self, sid)
        return sid

    def working_dir(self, sandbox_id):
        return "/workspace"

    def exec(self, sandbox_id, command, *, timeout_sec, cancel=None):
        start = time.monotonic()
        if cancel is not None and cancel.is_set():
            return ExecResult(None, b"", b"", False, time.monotonic() - start)
        control = f"/ldm/exec/docker-{uuid.uuid4().hex}"
        self._check(self._run("exec", sandbox_id, "mkdir", "-p", control))
        script = ("printf '%s\\n' \"$$\" > \"$1/pid\"; "
                  "if [ -e \"$1/cancelled\" ]; then rm -rf -- \"$1\"; exit 125; fi; "
                  "bash -c \"$2\"")
        cleanup = ("if [ -d \"$1\" ]; then touch \"$1/cancelled\" 2>/dev/null || exit 0; "
                   "if [ -s \"$1/pid\" ]; then read -r pid < \"$1/pid\" || true; "
                   "[ -z \"$pid\" ] || kill -KILL -- \"-$pid\" 2>/dev/null || true; "
                   "rm -rf -- \"$1\"; fi; fi")
        argv = [self.docker_bin, "exec", sandbox_id, "setsid", "--wait", "bash", "-c", script,
                "ldm-exec", control, command]
        with subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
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
                            result = self._run("exec", sandbox_id, "bash", "-c", cleanup, "ldm-clean", control,
                                               timeout=30)
                            self._check(result)
                        finally:
                            proc.kill()
                            out, err = proc.communicate()
                        return ExecResult(None, out, err, expired and not cancelled, time.monotonic() - start)

    def write(self, sandbox_id, path, source):
        parent = str(Path(path).parent)
        self._check(self._run("exec", sandbox_id, "mkdir", "-p", parent))
        self._check(self._run("cp", source, f"{sandbox_id}:{path}"))

    def read(self, sandbox_id, path, target):
        result = self._run("cp", f"{sandbox_id}:{path}", target)
        if result.returncode:
            raise FileNotFoundError(path)

    def upload(self, sandbox_id, source_dir, target_dir):
        from .transfer import put_tree
        put_tree(self, sandbox_id, source_dir, target_dir)

    def pull(self, sandbox_id, source, target):
        from .transfer import get_tree
        get_tree(self, sandbox_id, source, target)

    def expose(self, sandbox_id, port):
        address = self._check(self._run("inspect", "--format", "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}",
                                        sandbox_id)).decode().strip()
        return f"http://{address}:{int(port)}"

    def kill(self, sandbox_id):
        result = self._run("rm", "-f", sandbox_id)
        if result.returncode and b"No such container" not in result.stderr:
            self._check(result)
        unregister(self, sandbox_id)
