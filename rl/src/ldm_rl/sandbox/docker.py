"""Docker implementation of the sandbox protocol."""

import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
import uuid
from collections.abc import Iterable
from pathlib import Path

from .base import ExecResult, SandboxCreateError, SandboxError, install_cleanup, register, unregister
from .transfer import get_tree, put_tree

GUEST_ENV_FILE = "/ldm/guest_env.json"
_ENV_KEY_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")
_SCRIPT = 'printf \'%s\\n\' "$$" > "$1/pid"; if [ -e "$1/cancelled" ]; then rm -rf -- "$1"; exit 125; fi; bash -c "$2"'
_CLEANUP = 'if [ -d "$1" ]; then touch "$1/cancelled" 2>/dev/null || exit 0; if [ -s "$1/pid" ]; then read -r pid < "$1/pid" || true; [ -z "$pid" ] || kill -KILL -- "-$pid" 2>/dev/null || true; rm -rf -- "$1"; fi; fi'


def validate_env_mapping(env, *, label: str = "env") -> dict[str, str]:
    """Validate an environment mapping using strict POSIX shell identifier keys."""
    if env is None:
        return {}
    if not isinstance(env, dict):
        raise ValueError(f"{label} must be a mapping of str -> str")
    out: dict[str, str] = {}
    for k, v in env.items():
        if not isinstance(k, str) or not _ENV_KEY_RE.fullmatch(k):
            raise ValueError(f"invalid environment variable name: {k!r}")
        if not isinstance(v, str) or "\x00" in v:
            raise ValueError(f"invalid environment variable value for {k!r}")
        out[k] = v
    return out


def redact_secrets(text: str, secrets: Iterable[str]) -> str:
    """Replace any non-empty secret value in text with [REDACTED]."""
    out = text
    for secret in sorted({s for s in secrets if isinstance(s, str) and s}, key=len, reverse=True):
        out = out.replace(secret, "[REDACTED]")
    return out


def redact_bytes(data: bytes, secrets: Iterable[str]) -> bytes:
    """Replace any non-empty secret byte value in data with b'[REDACTED]'."""
    out = data
    for secret in sorted({s.encode("utf-8") for s in secrets if isinstance(s, str) and s}, key=len, reverse=True):
        if secret in out:
            out = out.replace(secret, b"[REDACTED]")
    return out


def redact_tree_files(root: Path, secrets: Iterable[str], *, max_file_bytes: int = 16 * 1024 * 1024) -> None:
    """Scrub secret byte sequences from regular files under root (skipping symlinks and huge blobs)."""
    targets = sorted({s.encode("utf-8") for s in secrets if isinstance(s, str) and s}, key=len, reverse=True)
    if not targets or not root.exists():
        return
    for item in root.rglob("*"):
        if item.is_symlink() or not item.is_file():
            continue
        try:
            st = item.stat()
            if st.st_size == 0 or st.st_size > max_file_bytes:
                continue
            raw = item.read_bytes()
            clean = raw
            for secret in targets:
                if secret in clean:
                    clean = clean.replace(secret, b"[REDACTED]")
            if clean != raw:
                item.write_bytes(clean)
        except OSError:
            continue


def _validate_network(network) -> str:
    if not isinstance(network, str) or not network:
        raise ValueError(f"DockerSandbox network must be a non-empty string, got {network!r}")
    if not network.isascii() or network.startswith("-") or any(ch.isspace() or ch == "\x00" for ch in network):
        raise ValueError(f"invalid DockerSandbox network name: {network!r}")
    return network


class DockerSandbox:
    def __init__(self, *, docker_bin="docker", caps=(), env=None, network="none", secret_env_keys=(), allowed_tool_profiles=None):
        self.docker_bin, self.caps = docker_bin, caps
        self.env = validate_env_mapping(env, label="DockerSandbox env")
        self.network = _validate_network(network)
        self.secret_env_keys = frozenset(str(k) for k in secret_env_keys)
        self.allowed_tool_profiles = (
            None
            if allowed_tool_profiles is None
            else frozenset(str(x).strip() for x in allowed_tool_profiles if str(x).strip())
        )
        self._secret_values = tuple(
            sorted({v for k, v in self.env.items() if k in self.secret_env_keys and v}, key=len, reverse=True)
        )
        install_cleanup()

    def guest_env_overrides(self) -> dict[str, str]:
        return dict(self.env)

    def guest_secret_env_keys(self) -> frozenset[str]:
        return self.secret_env_keys

    def guest_secret_values(self) -> tuple[str, ...]:
        return self._secret_values

    def guest_env_file(self) -> str | None:
        return GUEST_ENV_FILE if self.env else None

    def guest_env_fingerprint(self) -> str:
        payload = json.dumps(
            {"network": self.network, "env": sorted(self.env.items())},
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _run(self, *a, timeout=None):
        try:
            return subprocess.run([self.docker_bin, *map(str, a)], capture_output=True, timeout=timeout, check=False)
        except subprocess.TimeoutExpired:
            subcmd = str(a[0]) if a else "command"
            raise SandboxError(f"docker {subcmd} timed out after {timeout}s") from None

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
            msg = redact_secrets(res.stderr.decode(errors="replace"), self._secret_values)
            raise cls(msg)
        return res.stdout

    def _write_guest_env_file(self, sandbox_id: str) -> None:
        self._check(self._run("exec", sandbox_id, "sh", "-lc", "mkdir -p /ldm && chmod 0700 /ldm", timeout=30))
        with tempfile.TemporaryDirectory() as tmpdir:
            env_path = Path(tmpdir) / "guest_env.json"
            fd = os.open(env_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.write(fd, json.dumps(self.env, ensure_ascii=False).encode("utf-8"))
            finally:
                os.close(fd)
            self._check(self._run("cp", env_path, f"{sandbox_id}:{GUEST_ENV_FILE}", timeout=30))
        self._check(self._run("exec", sandbox_id, "sh", "-lc", f"chown 0:0 {GUEST_ENV_FILE} && chmod 0600 {GUEST_ENV_FILE}", timeout=30))

    def create(self, spec, *, _on_pending=None, _on_reconciled=None):
        sec = ["--security-opt", "seccomp=unconfined", "--security-opt", "apparmor=unconfined"] if "SYS_ADMIN" in self.caps else []
        cname = f"ldmsb-{uuid.uuid4().hex[:12]}"
        # Track the deterministic container name in both process-local state and optional
        # durable ledger callbacks before invoking docker run.
        register(self, cname)
        if callable(_on_pending):
            _on_pending(cname)
        try:
            res = self._run(
                "run", "-d", "--name", cname,
                "--network", self.network, *sec,
                *(x for c in self.caps for x in ("--cap-add", c)),
                spec.image, "sleep", "infinity",
                timeout=spec.ready_timeout_sec,
            )
            out = self._check(res, SandboxCreateError)
        except SandboxError as exc:
            try:
                self.kill(cname)
                if callable(_on_reconciled):
                    _on_reconciled(cname, None)
            except Exception:
                pass
            if isinstance(exc, SandboxCreateError):
                raise
            raise SandboxCreateError(redact_secrets(str(exc), self._secret_values), retryable=True) from None
        sid = out.decode().strip()
        register(self, sid)
        unregister(self, cname)
        if callable(_on_reconciled):
            _on_reconciled(cname, sid)
        if self.env:
            try:
                self._write_guest_env_file(sid)
            except BaseException as exc:
                try:
                    self.kill(sid)
                    if callable(_on_reconciled):
                        _on_reconciled(sid, None)
                except Exception:
                    pass
                if isinstance(exc, SandboxCreateError):
                    raise
                raise SandboxCreateError(
                    redact_secrets(f"failed to provision guest env file: {exc}", self._secret_values),
                    retryable=True,
                ) from None
        return sid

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

    def kill(self, sandbox_id):
        res = self._run("rm", "-f", sandbox_id, timeout=30)
        if res.returncode and b"No such container" not in res.stderr:
            self._check(res)
        unregister(self, sandbox_id)
