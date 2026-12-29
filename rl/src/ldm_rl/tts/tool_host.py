"""Remote sandbox tool host implementing HarnessClient's ToolHandler protocol."""
from __future__ import annotations

import base64
import json
import logging
import os
import shlex
import shutil
import tarfile
import tempfile
import threading
import time
import uuid
from collections import namedtuple
from collections.abc import Callable
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from ldm_tts.harness.protocol import HarnessToolError, HarnessToolRequest

from ldm_rl.sandbox.base import SandboxError, SandboxProvider, SandboxSpec
from ldm_rl.sandbox.docker import redact_bytes, redact_secrets, redact_tree_files, validate_env_mapping
from ldm_rl.sandbox.layout import SANDBOX_MISMATCH_EXIT, TaskLayout
from ldm_rl.sandbox.transfer import get_tree, platform_exclude_dirs

logger = logging.getLogger(__name__)
_ProfileSandbox = namedtuple("_ProfileSandbox", "sandbox_id image layout working_dir host_workspace read_only opened_at")
_now = lambda: datetime.now(UTC).isoformat()
_FS_SCRIPT = """import base64, errno, json, os, stat, sys
op, p, out = sys.argv[1], sys.argv[2], {'ok': True}
try:
    if op == 'read':
        lim, st = int(sys.argv[3]), os.stat(p)
        if stat.S_ISDIR(st.st_mode): raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), p)
        if st.st_size > lim: raise OSError(errno.EFBIG, 'file too large', p)
        with open(p, 'rb') as f: data = f.read(lim + 1)
        if len(data) > lim: raise OSError(errno.EFBIG, 'file too large', p)
        out['dataBase64'] = base64.b64encode(data).decode('ascii')
    elif op == 'write':
        with open(p, 'wb') as f: f.write(sys.stdin.buffer.read())
    elif op == 'mkdir': os.makedirs(p, exist_ok=True)
    elif op == 'access':
        os.stat(p)
        if not os.access(p, os.R_OK): raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), p)
    else:
        st, rp, ws, logical = os.stat(p), os.path.realpath(p), os.path.realpath(sys.argv[3]), '/' + 'workspace'
        if ws != logical and (rp == ws or rp.startswith(ws + '/')): rp = logical + rp[len(ws):]
        out.update(type='file' if stat.S_ISREG(st.st_mode) else 'dir' if stat.S_ISDIR(st.st_mode) else 'other', size=st.st_size, realpath=rp)
    sys.stdout.write(json.dumps(out))
except OSError as e:
    code = errno.errorcode.get(e.errno, 'EIO')
    sc = ('read' if code in ('EISDIR', 'EFBIG') else 'open') if op == 'read' else ('open' if op == 'write' else op)
    sys.stdout.write(json.dumps({'ok': False, 'errno_code': code, 'syscall': sc, 'path': p, 'message': e.strerror or str(e)}))
"""

def _rm_path(path: Path) -> None:
    if os.path.lexists(path):
        (shutil.rmtree if path.is_dir() and not path.is_symlink() else Path.unlink)(path)

def _req(cond: Any, code: str, syscall: str, path: str, msg: str) -> None:
    if not cond:
        raise HarnessToolError(code, syscall, path, msg)

def _nonempty_str(val: Any, syscall: str, label: str) -> str:
    _req(isinstance(val, str) and val, "EINVAL", syscall, str(val or ""), f"{label} must be a non-empty string")
    return val

class RemoteToolHost:
    """Manage all per-session sandboxes for one HarnessClient lifecycle; implements ToolHandler."""
    def __init__(self, provider: SandboxProvider, spec_for: Callable[[str], SandboxSpec], layout: dict[str, Any], *,
                 artifact_root: Path, mounts: dict[str, Path], owner: str = "", guest_env: dict[str, str] | None = None,
                 max_rpc_bytes: int = 32 * 1024 * 1024, default_exec_timeout_sec: float = 1800.0,
                 standby_pool: Any = None, standby_provider_name: str | None = None,
                 expected_opens: int | None = None,
                 provider_factory: Callable[[], SandboxProvider] | None = None) -> None:
        self.provider, self.spec_for, self.layout = provider, spec_for, dict(layout)
        self._provider_factory = provider_factory or (lambda: self.provider)
        self.artifact_root, self.owner = Path(artifact_root).resolve(), owner
        self.mounts = {str(g): Path(h).resolve() for g, h in mounts.items()}
        self.guest_env = dict(guest_env) if guest_env is not None else None
        self.max_rpc_bytes, self.default_exec_timeout_sec = int(max_rpc_bytes), float(default_exec_timeout_sec)
        self.standby_pool = standby_pool
        self.standby_provider_name = standby_provider_name or getattr(provider, "name", None) or "default"
        self._remaining_opens = None if expected_opens is None else max(0, int(expected_opens))
        self._lock, self._log_lock, self._closed = threading.Lock(), threading.Lock(), False
        self._profile_locks, self._sessions, self._created_sids, self._sid_providers = {}, {}, set(), {}
    def __call__(self, request: HarnessToolRequest) -> dict[str, Any]:
        started = time.monotonic()
        with self._lock:
            sess = self._sessions.get(request.profile_id)
        meta: dict[str, Any] = {"exit_code": None, "bytes_in": 0, "bytes_out": 0, "sandbox_id": sess.sandbox_id if sess else None}
        error_record: dict[str, Any] | str | None = None
        try:
            handler = {"open": self._op_open, "exec": self._op_exec, "write_file": self._op_write_file, "sync": self._op_sync,
                       "read_file": lambda r, m: self._fs_op(r, m, "read", "open", (str(self.max_rpc_bytes),)),
                       "mkdir": lambda r, m: self._fs_op(r, m, "mkdir", "mkdir"), "access": lambda r, m: self._fs_op(r, m, "access", "access"),
                       "stat": lambda r, m: self._fs_op(r, m, "stat", "stat", ("/workspace",))}.get(request.op)
            _req(handler is not None, "EINVAL", request.op, "", f"unsupported tool op: {request.op}")
            return handler(request, meta)
        except HarnessToolError as exc:
            red_rec = self._redact_error_record(exc.to_dict(), meta.get("sandbox_id"))
            error_record = red_rec
            red_path = self._redact_for_sid(exc.path, meta.get("sandbox_id"))
            red_msg = self._redact_for_sid(exc.message, meta.get("sandbox_id"))
            if red_path != exc.path or red_msg != exc.message:
                raise HarnessToolError(exc.code, exc.syscall, red_path, red_msg) from None
            raise
        except Exception as exc:
            raw_msg = str(exc) or type(exc).__name__
            redacted = self._redact_for_sid(raw_msg, meta.get("sandbox_id"))
            error_record = redacted
            if redacted != raw_msg:
                raise RuntimeError(redacted) from None
            raise
        finally:
            if request.turn_id:
                self._append_rpc_log(request, started, meta, error_record)

    def _redact_for_sid(self, text: str, sid: str | None) -> str:
        prov = self._provider_for(sid) if sid else self.provider
        secrets_fn = getattr(prov, "guest_secret_values", None)
        secrets = secrets_fn() if callable(secrets_fn) else ()
        return redact_secrets(text, secrets) if secrets else text

    def _redact_error_record(self, rec: dict[str, Any], sid: str | None) -> dict[str, Any]:
        return {k: self._redact_for_sid(v, sid) if isinstance(v, str) else v for k, v in rec.items()}
    def _provider_for(self, sid: str) -> SandboxProvider:
        with self._lock:
            return self._sid_providers.get(sid, self.provider)
    def _try_kill(self, sid: str) -> bool:
        try:
            self._provider_for(sid).kill(sid)
            return True
        except Exception as exc:
            logger.warning("failed to kill sandbox %s: %s", sid, exc)
            return False
    def close(self) -> None:
        with self._lock:
            self._closed = True
            sids = set(self._created_sids) | {s.sandbox_id for s in self._sessions.values()}
        if killed := {sid for sid in sids if self._try_kill(sid)}:
            with self._lock:
                self._created_sids.difference_update(killed)
                for sid in killed:
                    self._sid_providers.pop(sid, None)
                for pid in [p for p, s in self._sessions.items() if s.sandbox_id in killed]:
                    self._sessions.pop(pid, None)
    def _require_session(self, profile_id: str, op: str, path: str = "") -> _ProfileSandbox:
        with self._lock:
            _req(not self._closed, "EIO", op, path, "tool host is closed")
            session = self._sessions.get(profile_id)
        _req(session is not None, "EIO", op, path, f"sandbox not opened for profile {profile_id}")
        return session
    def _invalidate_hijacked(self, profile_id: str, session: _ProfileSandbox, op: str, path: str, detail: str) -> None:
        logger.error("sandbox identity mismatch on %s for profile %s (%s %s): %s", session.sandbox_id, profile_id, op, path, detail)
        with self._lock:
            if (cur := self._sessions.get(profile_id)) is not None and cur.sandbox_id == session.sandbox_id:
                self._sessions.pop(profile_id, None)
        raise HarnessToolError("EIO", op, path, detail or f"sandbox identity mismatch for {session.sandbox_id}")
    def _has_prior_turn_record(self, profile_id: str, turn_id: str | None) -> bool:
        if not turn_id or not ((tr := self.artifact_root / "sessions" / profile_id / "turns" / turn_id) / "input.json").exists():
            return False
        if (rpc_log := tr / "tool_rpc.jsonl").is_file():
            for line in rpc_log.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    return True
                if row.get("op") == "open" and row.get("sandbox_id"):
                    return True
        return any((tr / p).exists() for p in ("provider_index.jsonl", "provider", "attempts"))
    def _op_open(self, request: HarnessToolRequest, meta: dict[str, Any]) -> dict[str, Any]:
        raw_ws = _nonempty_str(request.args.get("workspace"), "open", "workspace")
        host_ws = (self.artifact_root / raw_ws).resolve()
        try:
            host_ws.relative_to(self.artifact_root)
        except ValueError as exc:
            raise HarnessToolError("EACCES", "open", raw_ws, "workspace escapes artifact root") from exc
        read_only = tuple(str(x) for x in (request.args.get("readOnly") or []) if isinstance(x, str))
        with self._lock:
            lock = self._profile_locks.setdefault(request.profile_id, threading.Lock())
        with lock:
            with self._lock:
                _req(not self._closed, "EIO", "open", "/workspace", "tool host is closed")
                existing = self._sessions.get(request.profile_id)
            if existing is not None:
                meta["sandbox_id"] = existing.sandbox_id
                return {"sandbox_id": existing.sandbox_id, "image": existing.image, "layout": existing.layout, "opened_at": existing.opened_at, "reseeded": False}
            reseeded, spec, sid, prov = self._has_prior_turn_record(request.profile_id, request.turn_id), self.spec_for(request.profile_id), None, self.provider
            def _setup_opened(p_obj, s_id):
                inputs = self.mounts.get("/workspace/inputs")
                with (nullcontext(inputs) if inputs is not None else tempfile.TemporaryDirectory()) as inp:
                    applied_out = TaskLayout.apply(p_obj, s_id, layout=self.layout, workspace_seed=host_ws if host_ws.is_dir() else None,
                                                   inputs=Path(inp), extra={g: p for g, p in self.mounts.items() if g != "/workspace/inputs"})
                mk = p_obj.exec(s_id, "mkdir -p /ldm/tmp", timeout_sec=60)
                if mk.timed_out or mk.exit_code != 0:
                    raise SandboxError(mk.stderr.decode(errors="replace") or "failed to create /ldm/tmp")
                return applied_out, p_obj.working_dir(s_id)

            try:
                from_standby = self.standby_pool is not None
                if from_standby:
                    with self._lock:
                        if self._remaining_opens is not None:
                            self._remaining_opens = max(0, self._remaining_opens - 1)
                            rem_after = self._remaining_opens
                        else:
                            rem_after = 0
                    sid, prov = self.standby_pool.claim(
                        self.standby_provider_name,
                        self._provider_factory,
                        spec,
                        remaining_after=rem_after,
                    )
                else:
                    sid = prov.create(spec)
                with self._lock:
                    self._created_sids.add(sid)
                    self._sid_providers[sid] = prov
                    _req(not self._closed, "EIO", "open", "/workspace", "tool host closed during open")
                meta["sandbox_id"] = sid
                try:
                    applied, wd = _setup_opened(prov, sid)
                except (SandboxError, OSError) as setup_exc:
                    if not from_standby:
                        raise
                    logger.warning("standby tool sandbox %s failed setup (%s); retrying with fresh sandbox", sid, setup_exc)
                    if self._try_kill(sid):
                        with self._lock:
                            self._created_sids.discard(sid)
                            self._sid_providers.pop(sid, None)
                    sid = None
                    prov = self._provider_factory()
                    sid = prov.create(self.spec_for(request.profile_id))
                    with self._lock:
                        self._created_sids.add(sid)
                        self._sid_providers[sid] = prov
                        _req(not self._closed, "EIO", "open", "/workspace", "tool host closed during open")
                    meta["sandbox_id"] = sid
                    applied, wd = _setup_opened(prov, sid)
                session = _ProfileSandbox(sid, spec.image, applied, wd, host_ws, read_only, _now())
                with self._lock:
                    _req(not self._closed, "EIO", "open", "/workspace", "tool host closed during open")
                    self._sessions[request.profile_id] = session
            except Exception as exc:
                if sid is not None and self._try_kill(sid):
                    with self._lock:
                        self._created_sids.discard(sid)
                        self._sid_providers.pop(sid, None)
                if isinstance(exc, HarnessToolError):
                    raise
                raise HarnessToolError("EIO", "open", "/workspace", self._redact_for_sid(str(exc), sid)) from exc
            return {"sandbox_id": sid, "image": spec.image, "layout": applied, "opened_at": session.opened_at, "reseeded": reseeded}
    def _op_exec(self, request: HarnessToolRequest, meta: dict[str, Any]) -> dict[str, Any]:
        args = request.args
        command, cwd, shell = args.get("command"), args.get("cwd") or "/workspace", args.get("shell") or ["/bin/bash", "-c"]
        _req(isinstance(command, str), "EINVAL", "exec", "", "command must be a string")
        _req(isinstance(cwd, str), "EINVAL", "exec", "", "cwd must be a string")
        _req(isinstance(shell, list) and shell and all(isinstance(x, str) for x in shell), "EINVAL", "exec", cwd, "shell must be a non-empty string list")
        timeout = self.default_exec_timeout_sec if args.get("timeoutSec") is None else float(args["timeoutSec"])
        _req(timeout > 0, "EINVAL", "exec", cwd, "timeoutSec must be positive")
        session = self._require_session(request.profile_id, "exec", cwd)
        meta["sandbox_id"], meta["bytes_in"] = session.sandbox_id, len(command.encode("utf-8"))
        provider = self._provider_for(session.sandbox_id)
        raw_arg_env = args.get("env")
        if raw_arg_env is not None:
            try:
                raw_arg_env = validate_env_mapping(raw_arg_env, label="exec env")
            except ValueError as exc:
                raise HarnessToolError("EINVAL", "exec", cwd, str(exc)) from exc
        base_env = raw_arg_env or self.guest_env
        env_file_fn = getattr(provider, "guest_env_file", None)
        env_file = env_file_fn() if callable(env_file_fn) else None
        if env_file:
            cmd = TaskLayout.guard_command(
                session.sandbox_id,
                TaskLayout.agent_command(session.layout, f"unset SHLVL && ( {shlex.join([*shell, command])} ) 2>&1", cwd=cwd, env=base_env, env_file=env_file),
            )
        else:
            overrides_fn = getattr(provider, "guest_env_overrides", None)
            prov_env = overrides_fn() if callable(overrides_fn) else None
            if base_env is not None and isinstance(prov_env, dict) and prov_env:
                eff_env = {**base_env, **prov_env}
            else:
                eff_env = base_env
            cmd = TaskLayout.guard_command(
                session.sandbox_id,
                TaskLayout.agent_command(session.layout, f"unset SHLVL && ( {shlex.join([*shell, command])} ) 2>&1", cwd=cwd, env=eff_env),
            )
        try:
            res = provider.exec(session.sandbox_id, cmd, timeout_sec=timeout, cancel=request.cancelled)
        except (SandboxError, OSError) as exc:
            raise HarnessToolError("EIO", "exec", cwd, self._redact_for_sid(str(exc), session.sandbox_id)) from exc
        if not res.timed_out and res.exit_code == SANDBOX_MISMATCH_EXIT:
            self._invalidate_hijacked(request.profile_id, session, "exec", cwd, res.stderr.decode(errors="replace").strip())
        out = res.stdout + res.stderr
        secrets_fn = getattr(provider, "guest_secret_values", None)
        secrets = secrets_fn() if callable(secrets_fn) else ()
        truncated = len(out) > self.max_rpc_bytes
        if truncated:
            max_sec = max((len(s.encode("utf-8")) for s in secrets if isinstance(s, str) and s), default=0)
            out = out[-(self.max_rpc_bytes + max_sec):]
        if secrets:
            out = redact_bytes(out, secrets)
        if len(out) > self.max_rpc_bytes:
            out = out[-self.max_rpc_bytes:]
        meta["exit_code"], meta["bytes_out"] = res.exit_code, len(out)
        return {"exitCode": res.exit_code, "timedOut": res.timed_out, "outputBase64": base64.b64encode(out).decode("ascii"), "truncatedHead": truncated}
    def _run_agent_python(self, profile_id: str, session: _ProfileSandbox, argv: list[str], *, op: str, path: str,
                          cancel: threading.Event | None = None, stdin_stage_path: str | None = None) -> dict[str, Any]:
        cmd = TaskLayout.guard_command(session.sandbox_id, TaskLayout.agent_command(session.layout, shlex.join(["python3", "-c", _FS_SCRIPT, *argv]), cwd="/workspace", env=None))
        if stdin_stage_path is not None:
            cmd = f"( {cmd} ) < {(q := shlex.quote(stdin_stage_path))}; rc=$?; rm -f {q}; exit $rc"
        try:
            res = self._provider_for(session.sandbox_id).exec(session.sandbox_id, cmd, timeout_sec=60, cancel=cancel)
        except (SandboxError, OSError) as exc:
            raise HarnessToolError("EIO", op, path, str(exc)) from exc
        if not res.timed_out and res.exit_code == SANDBOX_MISMATCH_EXIT:
            self._invalidate_hijacked(profile_id, session, op, path, res.stderr.decode(errors="replace").strip())
        _req(not res.timed_out and res.exit_code == 0, "EIO", op, path, res.stderr.decode(errors="replace").strip() or f"{op} failed (exit={res.exit_code})")
        try:
            payload = json.loads(res.stdout.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise HarnessToolError("EIO", op, path, f"invalid helper output: {exc}") from exc
        _req(isinstance(payload, dict), "EIO", op, path, "helper did not return a JSON object")
        _req(payload.get("ok"), str(payload.get("errno_code") or "EIO"), str(payload.get("syscall") or op), path, str(payload.get("message") or op))
        return payload
    def _fs_op(self, request: HarnessToolRequest, meta: dict[str, Any], op: str, syscall: str, extra: tuple[str, ...] = ()) -> dict[str, Any]:
        path = _nonempty_str(request.args.get("path"), syscall, "path")
        session = self._require_session(request.profile_id, syscall, path)
        meta["sandbox_id"] = session.sandbox_id
        payload = self._run_agent_python(request.profile_id, session, [op, path, *extra], op=request.op, path=path, cancel=request.cancelled)
        if op == "read":
            raw = base64.b64decode(payload["dataBase64"])
            prov = self._provider_for(session.sandbox_id)
            secrets_fn = getattr(prov, "guest_secret_values", None)
            secrets = secrets_fn() if callable(secrets_fn) else ()
            if secrets:
                raw = redact_bytes(raw, secrets)
            meta["bytes_out"] = len(raw)
            return {"dataBase64": base64.b64encode(raw).decode("ascii")}
        return {k: payload[k] for k in ("type", "size", "realpath")} if op == "stat" else {}
    def _op_write_file(self, request: HarnessToolRequest, meta: dict[str, Any]) -> dict[str, Any]:
        path, data_b64 = _nonempty_str(request.args.get("path"), "open", "path"), request.args.get("dataBase64")
        _req(isinstance(data_b64, str), "EINVAL", "write", path, "dataBase64 must be a string")
        try:
            raw = base64.b64decode(data_b64, validate=True)
        except (ValueError, TypeError) as exc:
            raise HarnessToolError("EINVAL", "write", path, f"invalid base64 payload: {exc}") from exc
        _req(len(raw) <= self.max_rpc_bytes, "EFBIG", "write", path, "file too large")
        session = self._require_session(request.profile_id, "write", path)
        meta["bytes_in"], meta["sandbox_id"], stage_path = len(raw), session.sandbox_id, f"/ldm/tmp/{uuid.uuid4().hex}"
        try:
            with tempfile.TemporaryDirectory() as tmp:
                (p := Path(tmp) / "payload.bin").write_bytes(raw)
                self._provider_for(session.sandbox_id).write(session.sandbox_id, stage_path, p)
        except (SandboxError, OSError) as exc:
            raise HarnessToolError("EIO", "write", path, str(exc)) from exc
        self._run_agent_python(request.profile_id, session, ["write", path], op="write_file", path=path, cancel=request.cancelled, stdin_stage_path=stage_path)
        return {}
    def _op_sync(self, request: HarnessToolRequest, meta: dict[str, Any]) -> dict[str, Any]:
        session = self._require_session(request.profile_id, "sync", "/workspace")
        meta["sandbox_id"], host_ws = session.sandbox_id, session.host_workspace
        try:
            chk = self._provider_for(session.sandbox_id).exec(session.sandbox_id, TaskLayout.guard_command(session.sandbox_id, "true"), timeout_sec=30, cancel=request.cancelled)
        except (SandboxError, OSError) as exc:
            raise HarnessToolError("EIO", "sync", "/workspace", str(exc)) from exc
        if not chk.timed_out and chk.exit_code == SANDBOX_MISMATCH_EXIT:
            self._invalidate_hijacked(request.profile_id, session, "sync", "/workspace", chk.stderr.decode(errors="replace").strip())
        _req(not chk.timed_out and chk.exit_code == 0, "EIO", "sync", "/workspace", chk.stderr.decode(errors="replace").strip() or f"sync identity check failed (exit={chk.exit_code})")
        rels = ["/".join(p.parts[2:]) for gp in (*self.mounts, *session.read_only) for p in (PurePosixPath(gp),) if p.is_absolute() and len(p.parts) >= 3 and p.parts[1] == "workspace"]
        excludes = list(dict.fromkeys(["./inputs", "./.ldm-resources", *(f"./{r}" for r in rels), *platform_exclude_dirs(session.working_dir)]))
        host_ws.parent.mkdir(parents=True, exist_ok=True)
        try:
            with tempfile.TemporaryDirectory(dir=host_ws.parent, prefix=".sync-") as tmp:
                staged, backup = Path(tmp) / "workspace", Path(tmp) / "previous"
                stats = get_tree(self._provider_for(session.sandbox_id), session.sandbox_id, "/workspace", staged, exclude=tuple(excludes))
                _rm_path(staged / ".ldm-resources")
                if (hr := host_ws / ".ldm-resources").is_dir():
                    shutil.copytree(hr, staged / ".ldm-resources", symlinks=True)
                for rel in dict.fromkeys(["inputs", *(r for r in rels if r != ".ldm-resources")]):
                    _rm_path(staged / rel)
                    (staged / rel).mkdir(parents=True, exist_ok=True)
                prov = self._provider_for(session.sandbox_id)
                secrets_fn = getattr(prov, "guest_secret_values", None)
                secrets = secrets_fn() if callable(secrets_fn) else ()
                if secrets:
                    redact_tree_files(staged, secrets)
                if os.path.lexists(host_ws):
                    host_ws.rename(backup)
                try:
                    staged.rename(host_ws)
                except Exception:
                    if backup.exists():
                        backup.rename(host_ws)
                    raise
        except (SandboxError, OSError, tarfile.TarError) as exc:
            raise HarnessToolError("EIO", "sync", "/workspace", str(exc)) from exc
        meta["bytes_out"] = int(stats.get("bytes", 0))
        return {"files": int(stats.get("files", 0)), "bytes": int(stats.get("bytes", 0)), "skipped": list(stats.get("skipped", []))}
    def _append_rpc_log(self, request: HarnessToolRequest, started: float, meta: dict[str, Any], error: dict[str, Any] | str | None) -> None:
        assert request.turn_id is not None
        tr = self.artifact_root / "sessions" / request.profile_id / "turns" / request.turn_id
        sid = meta.get("sandbox_id")
        if request.op == "exec":
            raw_cmd = request.args.get("command")
            tgt = {"command": self._redact_for_sid(raw_cmd, sid) if isinstance(raw_cmd, str) else raw_cmd}
        else:
            raw_path = request.args.get("workspace") if request.op == "open" else "/workspace" if request.op == "sync" else request.args.get("path")
            tgt = {"path": self._redact_for_sid(raw_path, sid) if isinstance(raw_path, str) else raw_path}
        if isinstance(error, str):
            error = self._redact_for_sid(error, sid)
        elif isinstance(error, dict):
            error = self._redact_error_record(error, sid)
        line = json.dumps({"t": _now(), "op": request.op, **tgt, **meta, "duration_sec": round(time.monotonic() - started, 6), "error": error}, ensure_ascii=False) + "\n"
        with self._log_lock:
            try:
                tr.mkdir(parents=True, exist_ok=True)
                with (tr / "tool_rpc.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(line)
            except OSError:
                pass
__all__ = ["RemoteToolHost"]
