"""Docker implementation of the sandbox protocol."""

import subprocess
import time
import uuid
from pathlib import Path

from .base import ExecResult, SandboxCreateError, SandboxError, install_cleanup, register, unregister
from .transfer import get_tree, put_tree

_SCRIPT = 'printf \'%s\\n\' "$$" > "$1/pid"; if [ -e "$1/cancelled" ]; then rm -rf -- "$1"; exit 125; fi; bash -c "$2"'
_CLEANUP = 'if [ -d "$1" ]; then touch "$1/cancelled" 2>/dev/null || exit 0; if [ -s "$1/pid" ]; then read -r pid < "$1/pid" || true; [ -z "$pid" ] || kill -KILL -- "-$pid" 2>/dev/null || true; rm -rf -- "$1"; fi; fi'
def _validate_env(env) -> dict[str, str]:
    if env is None:
        return {}
    if not isinstance(env, dict):
        raise ValueError("DockerSandbox env must be a mapping of str -> str")
    out: dict[str, str] = {}
    for k, v in env.items():
        if not isinstance(k, str) or not k or "=" in k or "\x00" in k:
            raise ValueError(f"invalid environment variable name: {k!r}")
        if not isinstance(v, str) or "\x00" in v:
            raise ValueError(f"invalid environment variable value for {k!r}")
        out[k] = v
    return out


def _validate_network(network) -> str:
    if not isinstance(network, str) or not network:
        raise ValueError(f"DockerSandbox network must be a non-empty string, got {network!r}")
    if not network.isascii() or network.startswith("-") or any(ch.isspace() or ch == "\x00" for ch in network):
        raise ValueError(f"invalid DockerSandbox network name: {network!r}")
    return network


class DockerSandbox:
    def __init__(self, *, docker_bin="docker", caps=(), env=None, network="none", secret_env_keys=()):
        self.docker_bin, self.caps = docker_bin, caps
        self.env = _validate_env(env)
        self.network = _validate_network(network)
        self.secret_env_keys = frozenset(str(k) for k in secret_env_keys)
        install_cleanup()
    _run = lambda self, *a, timeout=None: subprocess.run([self.docker_bin, *map(str, a)], capture_output=True, timeout=timeout, check=False)
    working_dir = lambda self, sandbox_id: "/workspace"
    upload = lambda self, sandbox_id, source_dir, target_dir: put_tree(self, sandbox_id, source_dir, target_dir)
    pull = lambda self, sandbox_id, source, target: get_tree(self, sandbox_id, source, target)
    def expose(self, sandbox_id, port):
        if self.network == "none":
            raise SandboxError("cannot expose port when DockerSandbox network='none'")
        ip = self._check(self._run("inspect", "--format", "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}", sandbox_id)).decode().strip()
        if not ip:
            raise SandboxError(f"sandbox {sandbox_id} has no IP address on network {self.network!r}")
        return f"http://{ip}:{int(port)}"
    write = lambda self, sandbox_id, path, source: (self._check(self._run("exec", sandbox_id, "mkdir", "-p", str(Path(path).parent))), self._check(self._run("cp", source, f"{sandbox_id}:{path}"))) and None
    read = lambda self, sandbox_id, path, target: (self._check(self._run("cp", f"{sandbox_id}:{path}", target), FileNotFoundError), None)[1]
    def _check(self, res, cls=SandboxError):
        if res.returncode:
            raise cls(res.stderr.decode(errors="replace"))
        return res.stdout
    def create(self, spec):
        sec = ["--security-opt", "seccomp=unconfined", "--security-opt", "apparmor=unconfined"] if "SYS_ADMIN" in self.caps else []
        env_args = [x for k, v in self.env.items() for x in ("-e", f"{k}={v}")]
        out = self._check(self._run("run", "-d", "--name", f"ldmsb-{uuid.uuid4().hex[:12]}", "--network", self.network, *sec, *(x for c in self.caps for x in ("--cap-add", c)), *env_args, spec.image, "sleep", "infinity", timeout=spec.ready_timeout_sec), SandboxCreateError)
        return register(self, sid := out.decode().strip()) or sid
    def exec(self, sandbox_id, command, *, timeout_sec, cancel=None):
        t0 = time.monotonic()
        if cancel is not None and cancel.is_set():
            return ExecResult(None, b"", b"", False, time.monotonic() - t0)
        self._check(self._run("exec", sandbox_id, "mkdir", "-p", ctrl := f"/ldm/exec/docker-{uuid.uuid4().hex}"))
        with subprocess.Popen([self.docker_bin, "exec", sandbox_id, "setsid", "--wait", "bash", "-c", _SCRIPT, "ldm-exec", ctrl, command], stdout=subprocess.PIPE, stderr=subprocess.PIPE) as p:
            while True:
                try:
                    out, err = p.communicate(timeout=0.1)
                    return self._check(self._run("exec", sandbox_id, "rm", "-rf", ctrl)) and None or ExecResult(p.returncode, out, err, False, time.monotonic() - t0)
                except subprocess.TimeoutExpired:
                    if not ((cancelled := cancel is not None and cancel.is_set()) or time.monotonic() - t0 >= timeout_sec):
                        continue
                    try:
                        self._check(self._run("exec", sandbox_id, "bash", "-c", _CLEANUP, "ldm-clean", ctrl, timeout=30))
                    finally:
                        p.kill()
                        out, err = p.communicate()
                    return ExecResult(None, out, err, not cancelled, time.monotonic() - t0)
    kill = lambda self, sandbox_id: (self._check(res) if (res := self._run("rm", "-f", sandbox_id)).returncode and b"No such container" not in res.stderr else None, unregister(self, sandbox_id))[1]
