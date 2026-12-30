"""Delta CLI sandbox provider."""

import base64
import json
import os
import random
import shlex
import subprocess
import tempfile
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
    install_cleanup,
    register,
    unregister,
)
from .transfer import get_tree, put_tree

_PROXY = ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
_NET = lambda rc, res: rc == 6 or (res.get("error") or {}).get("type") == "network"
_PRE_NET = lambda rc, res: _NET(rc, res) and any(t in str((res.get("error") or {}).get("message") or "").lower() for t in ("dial tcp", "lookup ", "no such host"))
_TRANSIENT_TOKENS = ("429", "502", "503", "504", "TOO MANY", "RATE LIMIT", "TEMPORARILY UNAVAILABLE", "CONNECTION RESET", "BROKEN PIPE", "TIMEOUT", "EOF")
_CREATE_RETRY_TOKENS = ("PLEASE RETRY", "FAILED TO CREATE THE SANDBOX")
_NON_RETRYABLE_TOKENS = ("TIER_", "SUBACCOUNT_")
_TRANSIENT = lambda rc, res: (_NET(rc, res) or (rc not in (0, 5) and any(t in (txt := json.dumps(res.get("error") or {}).upper()) for t in _TRANSIENT_TOKENS) and not any(t in txt for t in _NON_RETRYABLE_TOKENS)))
_BACKOFF = lambda attempt: min(5.0, 0.5 * (2 ** attempt)) * random.uniform(0.75, 1.25)
_CREATE_BACKOFF = lambda attempt: min(20.0, 1.5 * (2 ** attempt)) * random.uniform(0.75, 1.25)
_EXEC_SH = 'mkdir -p {q}; ( {cmd}\n) >{q}/out 2>{q}/err; rc=$?; os=$(stat -c %s {q}/out); es=$(stat -c %s {q}/err); ob=""; eb=""; if command -v base64 >/dev/null 2>&1; then [ "$os" -gt 0 ] && [ "$os" -le 4096 ] && ob=$(base64 {q}/out | tr -d "\\n"); [ "$es" -gt 0 ] && [ "$es" -le 4096 ] && eb=$(base64 {q}/err | tr -d "\\n"); fi; printf \'{{"rc":%d,"out":%d,"err":%d,"out_b64":"%s","err_b64":"%s"}}\\n\' "$rc" "$os" "$es" "$ob" "$eb"'
class DeltaCliSandbox:
    def __init__(self, cli_bin="delta-cli", *, bypass_proxy=False, no_proxy=None):
        self.cli_bin, self.env, self._counter, self._lock = str(cli_bin), os.environ.copy(), 0, threading.Lock()
        for k in (_PROXY if bypass_proxy else ()):
            self.env.pop(k, None)
        if no_proxy:
            self.env["no_proxy"] = self.env["NO_PROXY"] = ",".join(filter(None, [self.env.get("no_proxy", ""), *no_proxy]))
        install_cleanup()
    def _call(self, args, *, timeout=120, cancel=None):
        if cancel is not None and cancel.is_set():
            return None, {}
        try:
            with subprocess.Popen([self.cli_bin, "sandbox", *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=self.env) as p:
                t0 = time.monotonic()
                while True:
                    try:
                        out, _ = p.communicate(timeout=timeout if cancel is None else 0.1)
                        return p.returncode, json.loads(out)
                    except subprocess.TimeoutExpired:
                        if not (cancelled := cancel is not None and cancel.is_set()) and cancel is not None and time.monotonic() - t0 <= timeout:
                            continue
                        (p.terminate if cancelled else p.kill)()
                        p.communicate()
                        if cancelled:
                            return None, {}
                        raise SandboxUnknownState("local CLI wait timed out")
        except OSError as exc:
            raise SandboxError(f"cannot start sandbox CLI: {exc}") from exc
        except (ValueError, UnicodeDecodeError) as exc:
            raise SandboxError(f"sandbox CLI returned invalid JSON (exit {p.returncode})") from exc
    def _call_retry(self, args, *, timeout=120, attempts=4, retry_on=_TRANSIENT, retry_timeout=False, cancel=None):
        for i in range(attempts):
            try:
                rc, res = self._call(args, timeout=timeout, cancel=cancel)
            except SandboxUnknownState as exc:
                if not retry_timeout or "local CLI wait timed out" not in str(exc) or i == attempts - 1:
                    raise
                delay = _BACKOFF(i)
                if cancel.wait(delay) if cancel is not None else (time.sleep(delay) and False):
                    return None, {}
                continue
            if rc is None or i == attempts - 1 or not retry_on(rc, res):
                return rc, res
            delay = _BACKOFF(i)
            if cancel.wait(delay) if cancel is not None else (time.sleep(delay) and False):
                return None, {}
    @staticmethod
    def _check(rc, res):
        if res.get("ok") and rc == 0:
            return res.get("data") or {}
        err = res.get("error") or {}
        if rc == 13 or err.get("type") == "unknown_execution_state":
            raise SandboxUnknownState(str(err))
        if rc == 5 or err.get("type") in {"not_found", "sandbox_not_found"}:
            raise SandboxGone(str(err))
        raise SandboxError(str(err) or f"sandbox CLI exited {rc}")
    def create(self, spec):
        base_args = ["create", "--image-name", spec.image, "--cpu", spec.cpu, "--memory", spec.memory, "--gpu", spec.gpu, "--max-life", spec.max_life_min, "--ready-timeout", spec.ready_timeout_sec, f"--shared-workspace={str(spec.shared_workspace).lower()}", *(["--gpu-mem", spec.gpu_mem] if spec.gpu_mem is not None else []), *(["--gpu-type", spec.gpu_type] if spec.gpu_type is not None else [])]
        idem_key = spec.key or uuid.uuid4().hex
        for i in range(6):
            args = [*base_args, "--idempotency-key", idem_key]
            try:
                rc, res = self._call(args, timeout=spec.ready_timeout_sec + 60)
            except SandboxUnknownState as exc:
                if "local CLI wait timed out" not in str(exc) or i == 5:
                    raise SandboxCreateError(str(exc), retryable=True) from exc
                time.sleep(_CREATE_BACKOFF(i))
                continue
            if rc == 0 and res.get("ok"):
                if sid := (res.get("data") or {}).get("sandbox_id"):
                    return register(self, sid) or sid
                status = (res.get("data") or {}).get("status")
                res = {"ok": False, "error": {"type": "api", "message": f"empty sandbox_id (status={status})", "details": {"retryable": True}}}
                rc = 1
            err, txt = (e := res.get("error") or {}), json.dumps(e).upper()
            retryable = (
                bool((err.get("details") or {}).get("retryable"))
                or "NOT CACHED" in txt
                or any(t in txt for t in _CREATE_RETRY_TOKENS)
                or _TRANSIENT(rc, res)
            ) and not any(t in txt for t in _NON_RETRYABLE_TOKENS)
            if not retryable or i == 5:
                raise SandboxCreateError(str(err), retryable=retryable)
            empty_terminal = "EMPTY SANDBOX_ID" in txt and not any(
                f"STATUS={s}" in txt for s in ("CREATING", "PENDING", "QUEUED", "INITIALIZING")
            )
            if spec.key is None or "OPERATION_STATUS" in txt or "FAILED" in txt or empty_terminal or ("EMPTY SANDBOX_ID" in txt and i >= 2):
                idem_key = uuid.uuid4().hex
            time.sleep(_CREATE_BACKOFF(i))
    def _stream(self, sid, path, summary, timed_out, tmp, name):
        if not timed_out and isinstance(b := summary.get(f"{name}_b64"), str) and b:
            return base64.b64decode(b)
        if not (timed_out or summary.get(name, 0)):
            return b""
        try:
            dst = Path(tmp) / name
            self.read(sid, f"{path}/{name}", dst)
            return dst.read_bytes()
        except FileNotFoundError:
            if timed_out:
                return b""
            raise
    def exec(self, sandbox_id, command, *, timeout_sec, cancel=None):
        t0 = time.monotonic()
        with self._lock:
            self._counter += 1
            path = f"/ldm/exec/{uuid.uuid4().hex}-{self._counter}"
        args = ["run" if timeout_sec <= 60 else "run-bg", sandbox_id, "--command", _EXEC_SH.format(q=shlex.quote(path), cmd=command), "--timeout", max(1, int(timeout_sec)), "--format", "json", *(["--wait", "--cancel-on-timeout"] if timeout_sec > 60 else [])]
        rc, res = self._call_retry(args, timeout=timeout_sec + 60, retry_on=_PRE_NET, cancel=cancel)
        if rc is None:
            return ExecResult(None, b"", b"", False, time.monotonic() - t0)
        err, data = res.get("error") or {}, res.get("data") or {}
        if rc == 13 or err.get("type") == "unknown_execution_state" or (_NET(rc, res) and not _PRE_NET(rc, res)):
            raise SandboxUnknownState(str(err))
        if not (timed_out := rc == 11 or err.get("type") == "timeout" or (rc == 8 and data.get("exit_code") == -1)):
            self._check(rc, res)
        summary = json.loads(s) if isinstance(s := data.get("result_summary") or {}, str) else s
        if not timed_out and "rc" not in summary:
            raise SandboxUnknownState("missing command result summary")
        with tempfile.TemporaryDirectory() as tmp:
            return ExecResult(None if timed_out else summary["rc"], self._stream(sandbox_id, path, summary, timed_out, tmp, "out"), self._stream(sandbox_id, path, summary, timed_out, tmp, "err"), timed_out, time.monotonic() - t0)
    def read(self, sandbox_id, path, target):
        rc, res = self._call_retry(["read", sandbox_id, "--path", path, "--output", target := Path(target)], retry_on=lambda r, d: r == 12 or _TRANSIENT(r, d), retry_timeout=True)
        if rc == 12:
            raise SandboxTransferError(str(res.get("error")))
        if (data := self._check(rc, res)).get("size") == 0 and not data.get("digest_verified"):
            src, sres = self._call_retry(["stat", sandbox_id, "--path", path], retry_timeout=True)
            if "sandbox_not_found" in ((serr := sres.get("error") or {}).get("type"), serr.get("code"), (serr.get("details") or {}).get("error_code")):
                raise SandboxGone(str(serr))
            if src == 5 and serr.get("type") == "not_found":
                target.unlink(missing_ok=True)
                raise FileNotFoundError(path)
            self._check(src, sres)
    def kill(self, sandbox_id):
        if not sandbox_id:
            return
        for i in range(4):
            try:
                rc, res = self._call(["kill", sandbox_id])
                if rc != 5 and (d := res.get("data") or {}).get("already_gone") is not True and d.get("reason") != "already_gone" and d.get("error_code") != "sandbox_already_gone":
                    self._check(rc, res)
                break
            except SandboxError:
                if i == 3:
                    raise
                time.sleep(_BACKOFF(i))
        unregister(self, sandbox_id)
    working_dir = lambda self, sandbox_id: self._check(*self._call_retry(["working-directory", sandbox_id], retry_timeout=True))["path"]
    write = lambda self, sandbox_id, path, source: self._check(*self._call_retry(["write", sandbox_id, "--path", path, "--source", source], retry_timeout=True))
    upload = lambda self, sandbox_id, source_dir, target_dir: put_tree(self, sandbox_id, source_dir, target_dir)
    pull = lambda self, sandbox_id, source, target: get_tree(self, sandbox_id, source, target)
    def expose(self, sandbox_id, port):
        def _retry_expose(rc, res):
            err = res.get("error") or {}
            msg = str(err.get("message") or "").lower()
            etype = str(err.get("type") or "").lower()
            if rc == 5 or "not_found" in etype or "not_found" in msg:
                return False
            if _TRANSIENT(rc, res):
                return True
            return any(tok in msg for tok in ("frp", "tunnel", "download failed", "connection refused", "bad gateway"))

        return self._check(*self._call_retry(["expose", sandbox_id, "--port", port], retry_on=_retry_expose, retry_timeout=True))["public_url"]
