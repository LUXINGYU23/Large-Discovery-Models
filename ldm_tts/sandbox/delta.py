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
    begin_create,
    end_create,
    install_cleanup,
    is_shutting_down,
    register_if_active,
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


def _extract_trailing_summary(text: str) -> dict[str, Any]:
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if not stripped or not stripped.startswith("{"):
            continue
        try:
            parsed = json.loads(stripped)
        except ValueError:
            continue
        if isinstance(parsed, dict) and "rc" in parsed:
            return parsed
    return {}


def _extract_summary_from_text(text: str) -> dict[str, Any]:
    summary = _extract_trailing_summary(text)
    if "rc" in summary:
        return summary
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            raw_summary = parsed.get("result_summary")
            if isinstance(raw_summary, str):
                try:
                    raw_summary = json.loads(raw_summary)
                except ValueError:
                    raw_summary = None
            if isinstance(raw_summary, dict) and "rc" in raw_summary:
                return raw_summary
            for key in ("stdout", "output", "stdout_tail"):
                val = parsed.get(key)
                if isinstance(val, str) and val:
                    extracted = _extract_trailing_summary(val)
                    if "rc" in extracted:
                        return extracted
    return {}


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
                                raise SandboxUnknownState("local CLI wait timed out") from None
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
        if not begin_create():
            raise SandboxCreateError("process is shutting down", retryable=False)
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
        created_sid: str | None = None
        aborted_shutdown = False
        try:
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
                        if pending_signal is None and not is_shutting_down():
                            raise
                        try:
                            rc, result = self._call(args, timeout=spec.ready_timeout_sec + 60)
                        except SandboxError:
                            aborted_shutdown = pending_signal is None
                            break
                    data = result.get("data") if isinstance(result, dict) else None
                    sid = data.get("sandbox_id") if isinstance(data, dict) else None
                    if pending_signal is not None or is_shutting_down():
                        if sid:
                            with contextlib.suppress(Exception):
                                self.kill(str(sid))
                        aborted_shutdown = pending_signal is None
                        break
                    if rc == 0 and result.get("ok") and sid:
                        sid_str = str(sid)
                        if register_if_active(self, sid_str, install=False):
                            created_sid = sid_str
                        else:
                            with contextlib.suppress(Exception):
                                self.kill(sid_str)
                            aborted_shutdown = True
                        break
                    error = result.get("error") or {}
                    serialized = json.dumps(error).upper()
                    retryable = bool((error.get("details") or {}).get("retryable")) or "NOT CACHED" in serialized
                    if "TIER_" in serialized or "SUBACCOUNT_" in serialized:
                        retryable = False
                    if not retryable or attempt == 2:
                        raise SandboxCreateError(str(error), retryable=retryable)
            finally:
                # Restore original signal handlers BEFORE install_cleanup so _defer is never saved.
                if is_main:
                    for sig, handler in previous.items():
                        signal.signal(sig, handler)

            if created_sid is not None and pending_signal is None and not is_shutting_down():
                install_cleanup()
                return created_sid
            if created_sid is not None and pending_signal is None:
                with contextlib.suppress(Exception):
                    self.kill(created_sid)
                aborted_shutdown = True
        finally:
            end_create()

        if pending_signal is not None:
            signal.raise_signal(pending_signal)
            raise SandboxCreateError(f"interrupted by signal {pending_signal}")
        if aborted_shutdown:
            raise SandboxCreateError("process is shutting down", retryable=False)
        raise SandboxCreateError("sandbox create did not return a sandbox_id")

    def working_dir(self, sandbox_id: str) -> str:
        rc, result = self._call(["working-directory", sandbox_id])
        return str(self._check(rc, result)["path"])

    def _cancel_execution(self, sandbox_id: str, execution_id: str) -> None:
        rc, result = self._call(["cancel", sandbox_id, "--execution-id", execution_id], timeout=30)
        if rc == 0 and result.get("ok"):
            return
        if self._sandbox_missing(result):
            raise SandboxGone(str(result.get("error") or result))
        error = result.get("error") or {}
        if rc == 13 or error.get("type") == "unknown_execution_state":
            raise SandboxUnknownState(str(error))

    def _stream_execution(
        self,
        sandbox_id: str,
        execution_id: str,
        *,
        deadline: float,
        cancel: threading.Event,
    ) -> tuple[bool, dict[str, Any] | None, str, int]:
        """Follow SSE logs until complete, cancel, or stream end.

        Returns (cancelled, complete_frame, streamed_stdout, stream_rc).
        """
        argv = [
            self.cli_bin,
            "sandbox",
            "logs",
            sandbox_id,
            "--execution-id",
            execution_id,
            "--stream",
        ]
        try:
            proc = subprocess.Popen(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=self.env,
            )
        except OSError as exc:
            raise SandboxError(f"cannot start sandbox CLI: {exc}") from exc

        complete: dict[str, Any] | None = None
        stdout_chunks: list[str] = []
        done = threading.Event()

        def _reader() -> None:
            nonlocal complete
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if not raw:
                        continue
                    try:
                        event = json.loads(raw)
                    except ValueError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    kind = event.get("type")
                    if kind == "stdout" and isinstance(event.get("text"), str):
                        stdout_chunks.append(event["text"])
                    elif kind == "complete":
                        complete = event
            finally:
                done.set()

        reader = threading.Thread(target=_reader, daemon=True)
        reader.start()
        try:
            while not done.is_set():
                if cancel.is_set():
                    proc.terminate()
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=5)
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
                    reader.join(timeout=5)
                    self._cancel_execution(sandbox_id, execution_id)
                    return True, None, "".join(stdout_chunks), proc.returncode or 0
                if time.monotonic() >= deadline:
                    proc.kill()
                    proc.wait()
                    reader.join(timeout=5)
                    with contextlib.suppress(SandboxError):
                        self._cancel_execution(sandbox_id, execution_id)
                    raise SandboxUnknownState("local CLI wait timed out")
                done.wait(timeout=0.05)
            stream_rc = proc.wait()
            reader.join(timeout=5)
            return False, complete, "".join(stdout_chunks), stream_rc
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()

    def _poll_execution(
        self,
        sandbox_id: str,
        execution_id: str,
        *,
        deadline: float,
        cancel: threading.Event,
    ) -> tuple[bool, dict[str, Any]]:
        """Reconcile a background execution via snapshot polling after stream drop."""
        while True:
            if cancel.is_set():
                self._cancel_execution(sandbox_id, execution_id)
                return True, {}
            if time.monotonic() >= deadline:
                with contextlib.suppress(SandboxError):
                    self._cancel_execution(sandbox_id, execution_id)
                raise SandboxUnknownState("local CLI wait timed out")
            rc, result = self._call(["logs", sandbox_id, "--execution-id", execution_id], timeout=30)
            data = self._check(rc, result)
            if data.get("finished") is True or data.get("running") is False:
                return False, data
            if cancel.wait(timeout=0.5):
                self._cancel_execution(sandbox_id, execution_id)
                return True, {}

    def _read_fallback_summary(
        self,
        sandbox_id: str,
        path: str,
        log_file: Any = None,
    ) -> dict[str, Any]:
        candidates = [f"{path}/summary"]
        if isinstance(log_file, str) and log_file.strip():
            candidates.append(log_file.strip())
        with tempfile.TemporaryDirectory() as temp:
            for index, remote_path in enumerate(candidates):
                target = Path(temp) / f"summary-{index}"
                try:
                    self.read(sandbox_id, remote_path, target)
                except (FileNotFoundError, SandboxTransferError):
                    continue
                summary = _extract_summary_from_text(
                    target.read_text(encoding="utf-8", errors="replace")
                )
                if "rc" in summary:
                    return summary
        return {}

    def _read_exec_outputs(
        self,
        sandbox_id: str,
        path: str,
        summary: dict[str, Any],
        *,
        timed_out: bool,
    ) -> tuple[bytes, bytes]:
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
        return outputs[0], outputs[1]

    def _exec_cancellable(
        self,
        sandbox_id: str,
        shell: str,
        path: str,
        *,
        timeout_sec: float,
        cancel: threading.Event,
        start: float,
    ) -> ExecResult:
        if cancel.is_set():
            return ExecResult(None, b"", b"", False, time.monotonic() - start)
        submit_args: list[object] = [
            "run-bg",
            sandbox_id,
            "--command",
            shell,
            "--timeout",
            max(1, int(timeout_sec)),
        ]
        rc, result = self._call(submit_args, timeout=min(120.0, timeout_sec + 60))
        submit_data = self._check(rc, result)
        execution_id = submit_data.get("execution_id")
        if not isinstance(execution_id, str) or not execution_id:
            raise SandboxUnknownState("run-bg did not return execution_id")

        if cancel.is_set():
            self._cancel_execution(sandbox_id, execution_id)
            return ExecResult(None, b"", b"", False, time.monotonic() - start)

        deadline = start + timeout_sec + 60.0
        cancelled, complete, streamed_stdout, _stream_rc = self._stream_execution(
            sandbox_id,
            execution_id,
            deadline=deadline,
            cancel=cancel,
        )
        if cancelled:
            return ExecResult(None, b"", b"", False, time.monotonic() - start)

        if complete is None:
            cancelled, complete = self._poll_execution(
                sandbox_id,
                execution_id,
                deadline=deadline,
                cancel=cancel,
            )
            if cancelled:
                return ExecResult(None, b"", b"", False, time.monotonic() - start)

        exit_code = complete.get("exit_code")
        error_text = str(complete.get("error") or "").lower()
        status_text = str(complete.get("status") or "").lower()
        timed_out = (
            exit_code == -1
            or status_text == "timeout"
            or "timeout" in error_text
            or "timed out" in error_text
        )
        if not timed_out and exit_code not in (0, None):
            raise SandboxError(str(complete.get("error") or f"remote wrapper exited {exit_code}"))

        summary = complete.get("result_summary") or {}
        if isinstance(summary, str):
            summary = json.loads(summary)
        if not isinstance(summary, dict) or "rc" not in summary:
            candidate_out = streamed_stdout
            if isinstance(complete.get("stdout"), str) and complete["stdout"]:
                candidate_out = complete["stdout"]
            elif isinstance(complete.get("stdout_tail"), str) and complete["stdout_tail"]:
                candidate_out = complete["stdout_tail"]
            summary = _extract_trailing_summary(candidate_out)

        if not timed_out and "rc" not in summary:
            summary = self._read_fallback_summary(sandbox_id, path, complete.get("log_file"))
        if not timed_out and "rc" not in summary:
            raise SandboxUnknownState("missing command result summary")

        stdout_bytes, stderr_bytes = self._read_exec_outputs(
            sandbox_id,
            path,
            summary,
            timed_out=timed_out,
        )
        return ExecResult(
            None if timed_out else int(summary["rc"]),
            stdout_bytes,
            stderr_bytes,
            timed_out,
            time.monotonic() - start,
        )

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
            f'"$(stat -c %s {q}/out)" "$(stat -c %s {q}/err)" >{q}/summary; '
            f"cat {q}/summary"
        )
        if cancel is not None:
            return self._exec_cancellable(
                sandbox_id,
                shell,
                path,
                timeout_sec=timeout_sec,
                cancel=cancel,
                start=start,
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
        rc, result = self._call(args, timeout=timeout_sec + 60)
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
        if not isinstance(summary, dict) or "rc" not in summary:
            candidate_out = ""
            if isinstance(data.get("stdout"), str) and data["stdout"]:
                candidate_out = data["stdout"]
            elif isinstance(data.get("stdout_tail"), str) and data["stdout_tail"]:
                candidate_out = data["stdout_tail"]
            if candidate_out:
                summary = _extract_trailing_summary(candidate_out)
        if not timed_out and "rc" not in summary:
            summary = self._read_fallback_summary(sandbox_id, path, data.get("log_file"))
        if not timed_out and "rc" not in summary:
            raise SandboxUnknownState("missing command result summary")
        stdout_bytes, stderr_bytes = self._read_exec_outputs(
            sandbox_id,
            path,
            summary,
            timed_out=timed_out,
        )
        return ExecResult(
            None if timed_out else int(summary["rc"]),
            stdout_bytes,
            stderr_bytes,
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
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            for attempt in range(3):
                rc, result = self._call(["read", sandbox_id, "--path", path, "--output", tmp_path])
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
                        raise SandboxTransferError(f"remote path not found: {path}")
                    self._check(stat_rc, stat_result)
                os.replace(tmp_path, target)
                return
        finally:
            tmp_path.unlink(missing_ok=True)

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
