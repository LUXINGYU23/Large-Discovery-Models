"""Delta CLI sandbox provider."""

from __future__ import annotations

import contextlib
import json
import os
import shlex
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from .base import (
    ExecResult,
    SandboxCreateError,
    SandboxError,
    SandboxGone,
    SandboxSpec,
    SandboxTransferError,
    SandboxUnknownState,
    install_cleanup,
    register,
    unregister,
)

_PROXY_ENV_KEYS = (
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
)


class DeltaCliSandbox:
    def __init__(
        self,
        cli_bin: str | Path = "delta-cli",
        *,
        bypass_proxy: bool = False,
        no_proxy: str | Iterable[str] | None = None,
    ) -> None:
        self.cli_bin = os.path.expanduser(str(cli_bin))
        self.env = os.environ.copy()
        if bypass_proxy:
            for key in _PROXY_ENV_KEYS:
                self.env.pop(key, None)
        if no_proxy:
            entries = [no_proxy] if isinstance(no_proxy, str) else list(no_proxy)
            existing = self.env.get("no_proxy") or self.env.get("NO_PROXY") or ""
            value = ",".join(part for part in (existing, *entries) if part)
            self.env["no_proxy"] = self.env["NO_PROXY"] = value
        self._counter = 0
        self._lock = threading.Lock()
        install_cleanup()

    def _call(
        self,
        args: Sequence[object],
        *,
        timeout: float = 120,
        cancel: threading.Event | None = None,
    ) -> tuple[int | None, dict[str, Any]]:
        argv = [self.cli_bin, "sandbox", *(str(arg) for arg in args)]
        try:
            if cancel is None:
                result = subprocess.run(
                    argv,
                    capture_output=True,
                    timeout=timeout,
                    env=self.env,
                    check=False,
                )
            else:
                if cancel.is_set():
                    return None, {}
                with subprocess.Popen(
                    argv,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=self.env,
                ) as proc:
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
        if not isinstance(data, dict):
            raise SandboxError(f"sandbox CLI returned non-object JSON (exit {result.returncode})")
        return result.returncode, data

    @staticmethod
    def _check(rc: int | None, result: dict[str, Any]) -> dict[str, Any]:
        if result.get("ok") and rc == 0:
            data = result.get("data")
            return data if isinstance(data, dict) else {}
        error = result.get("error") or {}
        if rc == 13 or error.get("type") == "unknown_execution_state":
            raise SandboxUnknownState(str(error))
        if rc == 5 or error.get("type") in {"not_found", "sandbox_not_found"}:
            raise SandboxGone(str(error))
        raise SandboxError(str(error) or f"sandbox CLI exited {rc}")

    @staticmethod
    def _sandbox_missing(result: dict[str, Any]) -> bool:
        error = result.get("error") or {}
        details = error.get("details") or {}
        data = result.get("data") or {}
        return (
            error.get("type") == "sandbox_not_found"
            or error.get("code") == "sandbox_not_found"
            or details.get("error_code") == "sandbox_not_found"
            or data.get("error_code") == "sandbox_not_found"
        )

    def create(self, spec: SandboxSpec) -> str:
        key = spec.key or uuid.uuid4().hex
        args: list[object] = [
            "create",
            "--image-name",
            spec.image,
            "--cpu",
            spec.cpu,
            "--memory",
            spec.memory,
            "--gpu",
            spec.gpu,
            "--max-life",
            spec.max_life_min,
            "--ready-timeout",
            spec.ready_timeout_sec,
            f"--shared-workspace={str(spec.shared_workspace).lower()}",
            "--idempotency-key",
            key,
        ]
        if spec.gpu_mem is not None:
            args += ["--gpu-mem", spec.gpu_mem]
        if spec.gpu_type is not None:
            args += ["--gpu-type", spec.gpu_type]

        is_main = threading.current_thread() is threading.main_thread()
        pending_signal: int | None = None
        previous: dict[int, Any] = {}
        if is_main:

            def _defer(signum: int, _frame: Any) -> None:
                nonlocal pending_signal
                if pending_signal is None:
                    pending_signal = signum

            for sig in (signal.SIGINT, signal.SIGTERM):
                prev = signal.getsignal(sig)
                if prev != signal.SIG_IGN:
                    previous[sig] = prev
                    signal.signal(sig, _defer)

        try:
            for attempt in range(3):
                rc: int | None = None
                result: dict[str, Any] = {}
                try:
                    rc, result = self._call(args, timeout=spec.ready_timeout_sec + 60)
                except SandboxError:
                    if pending_signal is None:
                        raise
                    try:
                        rc, result = self._call(args, timeout=spec.ready_timeout_sec + 60)
                    except SandboxError:
                        break
                data = result.get("data") if isinstance(result, dict) else None
                sid = data.get("sandbox_id") if isinstance(data, dict) else None
                if pending_signal is not None:
                    if sid:
                        with contextlib.suppress(Exception):
                            self.kill(str(sid))
                    break
                if rc == 0 and result.get("ok") and sid:
                    sid_str = str(sid)
                    register(self, sid_str)
                    return sid_str
                error = result.get("error") or {}
                serialized = json.dumps(error).upper()
                retryable = bool((error.get("details") or {}).get("retryable")) or "NOT CACHED" in serialized
                if "TIER_" in serialized or "SUBACCOUNT_" in serialized:
                    retryable = False
                if not retryable or attempt == 2:
                    raise SandboxCreateError(str(error), retryable=retryable)
        finally:
            if is_main:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)

        assert pending_signal is not None
        signal.raise_signal(pending_signal)
        raise SandboxCreateError(f"interrupted by signal {pending_signal}")

    def working_dir(self, sandbox_id: str) -> str:
        rc, result = self._call(["working-directory", sandbox_id])
        return str(self._check(rc, result)["path"])

    def exec(
        self,
        sandbox_id: str,
        command: str,
        *,
        timeout_sec: float,
        cancel: threading.Event | None = None,
    ) -> ExecResult:
        start = time.monotonic()
        with self._lock:
            self._counter += 1
            path = f"/ldm/exec/{uuid.uuid4().hex}-{self._counter}"
        q = shlex.quote(path)
        shell = (
            f"mkdir -p {q}; ( {command}\n) >{q}/out 2>{q}/err; rc=$?; "
            f'printf \'{{"rc":%d,"out":%d,"err":%d}}\\n\' "$rc" '
            f'"$(stat -c %s {q}/out)" "$(stat -c %s {q}/err)"'
        )
        args: list[object] = [
            "run" if timeout_sec <= 60 else "run-bg",
            sandbox_id,
            "--command",
            shell,
            "--timeout",
            max(1, int(timeout_sec)),
            "--format",
            "json",
        ]
        if timeout_sec > 60:
            args += ["--wait", "--cancel-on-timeout"]
        rc, result = self._call(args, timeout=timeout_sec + 60, cancel=cancel)
        if rc is None:
            return ExecResult(None, b"", b"", False, time.monotonic() - start)
        error = result.get("error") or {}
        data = result.get("data") or {}
        if rc == 13 or error.get("type") == "unknown_execution_state":
            raise SandboxUnknownState(str(error))
        timed_out = rc == 11 or error.get("type") == "timeout" or (rc == 8 and data.get("exit_code") == -1)
        if not timed_out:
            self._check(rc, result)
        summary = data.get("result_summary") or {}
        if isinstance(summary, str):
            summary = json.loads(summary)
        if not timed_out and "rc" not in summary:
            raise SandboxUnknownState("missing command result summary")
        outputs: list[bytes] = []
        with tempfile.TemporaryDirectory() as temp:
            for name in ("out", "err"):
                if timed_out or summary.get(name, 0):
                    target = Path(temp) / name
                    try:
                        self.read(sandbox_id, f"{path}/{name}", target)
                        outputs.append(target.read_bytes())
                    except (FileNotFoundError, SandboxTransferError):
                        if not timed_out:
                            raise
                        outputs.append(b"")
                else:
                    outputs.append(b"")
        return ExecResult(
            None if timed_out else int(summary["rc"]),
            outputs[0],
            outputs[1],
            timed_out,
            time.monotonic() - start,
        )

    def write(self, sandbox_id: str, path: str, source: Path) -> None:
        source = Path(source)
        for attempt in range(3):
            rc, result = self._call(["write", sandbox_id, "--path", path, "--source", source])
            if rc == 12 and attempt < 2:
                continue
            if rc == 12:
                raise SandboxTransferError(str(result.get("error")))
            self._check(rc, result)
            return

    def read(self, sandbox_id: str, path: str, target: Path) -> None:
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            rc, result = self._call(["read", sandbox_id, "--path", path, "--output", target])
            if rc == 12 and attempt < 2:
                continue
            if rc == 12:
                raise SandboxTransferError(str(result.get("error")))
            data = self._check(rc, result)
            if data.get("size") == 0 and not data.get("digest_verified"):
                stat_rc, stat_result = self._call(["stat", sandbox_id, "--path", path])
                stat_error = stat_result.get("error") or {}
                if stat_rc == 13 or stat_error.get("type") == "unknown_execution_state":
                    raise SandboxUnknownState(str(stat_error))
                if self._sandbox_missing(stat_result):
                    raise SandboxGone(str(stat_error))
                if stat_rc == 5 and stat_error.get("type") == "not_found":
                    target.unlink(missing_ok=True)
                    raise SandboxTransferError(f"remote path not found: {path}")
                self._check(stat_rc, stat_result)
            return

    def upload(self, sandbox_id: str, source_dir: Path, target_dir: str) -> None:
        from .transfer import put_tree

        put_tree(self, sandbox_id, source_dir, target_dir)

    def pull(self, sandbox_id: str, source: str, target: Path) -> None:
        from .transfer import get_tree

        get_tree(self, sandbox_id, source, target)

    def expose(self, sandbox_id: str, port: int) -> str:
        rc, result = self._call(["expose", sandbox_id, "--port", port])
        return str(self._check(rc, result)["public_url"])

    def kill(self, sandbox_id: str) -> None:
        for attempt in range(4):
            try:
                rc, result = self._call(["kill", sandbox_id])
                data = result.get("data") or {}
                if (
                    data.get("error_code") in {"sandbox_already_gone", "already_gone"}
                    or data.get("reason") == "already_gone"
                    or data.get("already_gone") is True
                    or rc == 5
                ):
                    break
                self._check(rc, result)
                break
            except SandboxError:
                if attempt == 3:
                    raise
        unregister(self, sandbox_id)


__all__ = ["DeltaCliSandbox"]
