"""Delta CLI sandbox provider."""

import base64
import json
import os
import shlex
import subprocess
import threading
import time
import uuid
from pathlib import Path

from .base import (
    ExecResult,
    SandboxCreateError,
    SandboxError,
    SandboxGone,
    SandboxTransferError,
    SandboxUnknownState,
    register,
    unregister,
)


class DeltaCliSandbox:
    def __init__(self, cli_bin="delta-cli", *, bypass_proxy=False, no_proxy=None):
        self.cli_bin = str(cli_bin)
        self.env = os.environ.copy()
        if bypass_proxy:
            for key in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
                self.env.pop(key, None)
        if no_proxy:
            value = ",".join(filter(None, [self.env.get("no_proxy", ""), *no_proxy]))
            self.env["no_proxy"] = self.env["NO_PROXY"] = value
        self._counter = 0
        self._lock = threading.Lock()
        from .base import install_cleanup
        install_cleanup()

    def _call(self, args, *, timeout=120, cancel=None):
        argv = [self.cli_bin, "sandbox", *map(str, args)]
        try:
            if cancel is None:
                result = subprocess.run(argv, capture_output=True, timeout=timeout, env=self.env, check=False)
            else:
                if cancel.is_set():
                    return None, {}
                with subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=self.env) as proc:
                    start = time.monotonic()
                    while True:
                        try:
                            out, err = proc.communicate(timeout=0.1)
                            result = subprocess.CompletedProcess(argv, proc.returncode, out, err)
                            break
                        except subprocess.TimeoutExpired:
                            if cancel.is_set():
                                proc.terminate()
                                proc.communicate()
                                return None, {}
                            if time.monotonic() - start > timeout:
                                proc.kill()
                                proc.communicate()
                                raise SandboxUnknownState("local CLI wait timed out")
        except subprocess.TimeoutExpired as exc:
            raise SandboxUnknownState("local CLI wait timed out") from exc
        except OSError as exc:
            raise SandboxError(f"cannot start sandbox CLI: {exc}") from exc
        try:
            data = json.loads(result.stdout)
        except (ValueError, UnicodeDecodeError) as exc:
            raise SandboxError(f"sandbox CLI returned invalid JSON (exit {result.returncode})") from exc
        return result.returncode, data

    @staticmethod
    def _is_network_error(rc, result):
        error = result.get("error") or {}
        return rc == 6 or error.get("type") == "network"

    @staticmethod
    def _is_pre_connect_network_error(rc, result):
        if not DeltaCliSandbox._is_network_error(rc, result):
            return False
        message = str((result.get("error") or {}).get("message") or "").lower()
        return any(token in message for token in ("dial tcp", "lookup ", "no such host"))

    def _call_retry(self, args, *, timeout=120, attempts=3, retry_on=None, cancel=None):
        predicate = retry_on or self._is_network_error
        for attempt in range(attempts):
            rc, result = self._call(args, timeout=timeout, cancel=cancel)
            if rc is None or attempt == attempts - 1 or not predicate(rc, result):
                return rc, result
            delay = 0.5 * (attempt + 1)
            if cancel is not None:
                if cancel.wait(delay):
                    return None, {}
            else:
                time.sleep(delay)
        raise AssertionError("unreachable")

    @staticmethod
    def _check(rc, result):
        if result.get("ok") and rc == 0:
            return result.get("data") or {}
        error = result.get("error") or {}
        if rc == 13 or error.get("type") == "unknown_execution_state":
            raise SandboxUnknownState(str(error))
        if rc == 5 or error.get("type") in {"not_found", "sandbox_not_found"}:
            raise SandboxGone(str(error))
        raise SandboxError(str(error) or f"sandbox CLI exited {rc}")

    def create(self, spec):
        key = spec.key or uuid.uuid4().hex
        args = ["create", "--image-name", spec.image, "--cpu", spec.cpu, "--memory", spec.memory,
                "--gpu", spec.gpu, "--max-life", spec.max_life_min, "--ready-timeout", spec.ready_timeout_sec,
                f"--shared-workspace={str(spec.shared_workspace).lower()}", "--idempotency-key", key]
        if spec.gpu_mem is not None:
            args += ["--gpu-mem", spec.gpu_mem]
        if spec.gpu_type is not None:
            args += ["--gpu-type", spec.gpu_type]
        for attempt in range(3):
            rc, result = self._call(args, timeout=spec.ready_timeout_sec + 60)
            if rc == 0 and result.get("ok"):
                sid = result["data"]["sandbox_id"]
                register(self, sid)
                return sid
            error = result.get("error") or {}
            serialized = json.dumps(error).upper()
            retryable = (bool((error.get("details") or {}).get("retryable"))
                         or "NOT CACHED" in serialized
                         or self._is_network_error(rc, result))
            if "TIER_" in serialized or "SUBACCOUNT_" in serialized:
                retryable = False
            if not retryable or attempt == 2:
                raise SandboxCreateError(str(error), retryable=retryable)
            time.sleep(0.5 * (attempt + 1))

    def working_dir(self, sandbox_id):
        rc, result = self._call_retry(["working-directory", sandbox_id])
        return self._check(rc, result)["path"]

    def exec(self, sandbox_id, command, *, timeout_sec, cancel=None):
        start = time.monotonic()
        with self._lock:
            self._counter += 1
            path = f"/ldm/exec/{uuid.uuid4().hex}-{self._counter}"
        q = shlex.quote(path)
        shell = (
            f"mkdir -p {q}; ( {command}\n) >{q}/out 2>{q}/err; rc=$?; "
            f"os=$(stat -c %s {q}/out); es=$(stat -c %s {q}/err); ob=''; eb=''; "
            f"if command -v base64 >/dev/null 2>&1; then "
            f"[ \"$os\" -gt 0 ] && [ \"$os\" -le 4096 ] && ob=$(base64 {q}/out | tr -d '\\n'); "
            f"[ \"$es\" -gt 0 ] && [ \"$es\" -le 4096 ] && eb=$(base64 {q}/err | tr -d '\\n'); "
            f"fi; "
            f"printf '{{\"rc\":%d,\"out\":%d,\"err\":%d,\"out_b64\":\"%s\",\"err_b64\":\"%s\"}}\\n' "
            f"\"$rc\" \"$os\" \"$es\" \"$ob\" \"$eb\""
        )
        args = ["run" if timeout_sec <= 60 else "run-bg", sandbox_id, "--command", shell,
                "--timeout", max(1, int(timeout_sec)), "--format", "json"]
        if timeout_sec > 60:
            args += ["--wait", "--cancel-on-timeout"]
        rc, result = self._call_retry(
            args,
            timeout=timeout_sec + 60,
            retry_on=self._is_pre_connect_network_error,
            cancel=cancel,
        )
        if rc is None:
            return ExecResult(None, b"", b"", False, time.monotonic() - start)
        error = result.get("error") or {}
        data = result.get("data") or {}
        if rc == 13 or error.get("type") == "unknown_execution_state":
            raise SandboxUnknownState(str(error))
        if self._is_network_error(rc, result) and not self._is_pre_connect_network_error(rc, result):
            raise SandboxUnknownState(str(error))
        timed_out = rc == 11 or error.get("type") == "timeout" or (rc == 8 and data.get("exit_code") == -1)
        if not timed_out:
            self._check(rc, result)
        summary = data.get("result_summary") or {}
        if isinstance(summary, str):
            summary = json.loads(summary)
        if not timed_out and "rc" not in summary:
            raise SandboxUnknownState("missing command result summary")
        import tempfile
        outputs = []
        with tempfile.TemporaryDirectory() as temp:
            for name in ("out", "err"):
                inline = summary.get(f"{name}_b64")
                if not timed_out and isinstance(inline, str) and inline:
                    outputs.append(base64.b64decode(inline))
                elif timed_out or summary.get(name, 0):
                    target = Path(temp) / name
                    try:
                        self.read(sandbox_id, f"{path}/{name}", target)
                        outputs.append(target.read_bytes())
                    except FileNotFoundError:
                        if not timed_out:
                            raise
                        outputs.append(b"")
                else:
                    outputs.append(b"")
        return ExecResult(None if timed_out else summary["rc"], *outputs, timed_out, time.monotonic() - start)

    def write(self, sandbox_id, path, source):
        rc, result = self._call_retry(["write", sandbox_id, "--path", path, "--source", source])
        self._check(rc, result)

    @staticmethod
    def _sandbox_missing(error):
        details = error.get("details") or {}
        return (error.get("type") == "sandbox_not_found"
                or error.get("code") == "sandbox_not_found"
                or details.get("error_code") == "sandbox_not_found")

    def read(self, sandbox_id, path, target):
        target = Path(target)
        for attempt in range(3):
            rc, result = self._call(["read", sandbox_id, "--path", path, "--output", target])
            if (rc == 12 or self._is_network_error(rc, result)) and attempt < 2:
                time.sleep(0.5 * (attempt + 1))
                continue
            if rc == 12:
                raise SandboxTransferError(str(result.get("error")))
            data = self._check(rc, result)
            if data.get("size") == 0 and not data.get("digest_verified"):
                stat_rc, stat_result = self._call_retry(["stat", sandbox_id, "--path", path])
                stat_error = stat_result.get("error") or {}
                if stat_rc == 13 or stat_error.get("type") == "unknown_execution_state":
                    raise SandboxUnknownState(str(stat_error))
                if self._sandbox_missing(stat_error):
                    raise SandboxGone(str(stat_error))
                if stat_rc == 5 and stat_error.get("type") == "not_found":
                    target.unlink(missing_ok=True)
                    raise FileNotFoundError(path)
                self._check(stat_rc, stat_result)
            return

    def upload(self, sandbox_id, source_dir, target_dir):
        from .transfer import put_tree
        put_tree(self, sandbox_id, source_dir, target_dir)

    def pull(self, sandbox_id, source, target):
        from .transfer import get_tree
        get_tree(self, sandbox_id, source, target)

    def expose(self, sandbox_id, port):
        rc, result = self._call_retry(["expose", sandbox_id, "--port", port])
        return self._check(rc, result)["public_url"]

    def kill(self, sandbox_id):
        for attempt in range(4):
            try:
                rc, result = self._call(["kill", sandbox_id])
                data = result.get("data") or {}
                if (data.get("error_code") == "sandbox_already_gone" or data.get("reason") == "already_gone"
                        or data.get("already_gone") is True or rc == 5):
                    break
                self._check(rc, result)
                break
            except SandboxError:
                if attempt == 3:
                    raise
                time.sleep(0.5 * (attempt + 1))
        unregister(self, sandbox_id)
