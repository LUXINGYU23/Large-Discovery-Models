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
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from ldm_tts.harness.protocol import HarnessToolError, HarnessToolRequest

from ldm_rl.sandbox.base import SandboxError, SandboxProvider, SandboxSpec
from ldm_rl.sandbox.layout import TaskLayout
from ldm_rl.sandbox.transfer import get_tree, platform_exclude_dirs

logger = logging.getLogger(__name__)

_READ_SCRIPT = (
    "import base64, errno, json, os, stat, sys\n"
    "p, limit = sys.argv[1], int(sys.argv[2])\n"
    "try:\n"
    "    st = os.stat(p)\n"
    "    if stat.S_ISDIR(st.st_mode):\n"
    "        raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), p)\n"
    "    if st.st_size > limit:\n"
    "        raise OSError(errno.EFBIG, 'file too large', p)\n"
    "    with open(p, 'rb') as f:\n"
    "        data = f.read(limit + 1)\n"
    "    if len(data) > limit:\n"
    "        raise OSError(errno.EFBIG, 'file too large', p)\n"
    "    sys.stdout.write(json.dumps({'ok': True, 'dataBase64': base64.b64encode(data).decode('ascii')}))\n"
    "except OSError as e:\n"
    "    code = errno.errorcode.get(e.errno, 'EIO')\n"
    "    syscall = 'read' if code in ('EISDIR', 'EFBIG') else 'open'\n"
    "    sys.stdout.write(json.dumps({'ok': False, 'errno_code': code, 'syscall': syscall, "
    "'path': p, 'message': e.strerror or str(e)}))\n"
)

_WRITE_SCRIPT = (
    "import errno, json, sys\n"
    "p = sys.argv[1]\n"
    "try:\n"
    "    data = sys.stdin.buffer.read()\n"
    "    with open(p, 'wb') as f:\n"
    "        f.write(data)\n"
    "    sys.stdout.write(json.dumps({'ok': True}))\n"
    "except OSError as e:\n"
    "    code = errno.errorcode.get(e.errno, 'EIO')\n"
    "    sys.stdout.write(json.dumps({'ok': False, 'errno_code': code, 'syscall': 'open', "
    "'path': p, 'message': e.strerror or str(e)}))\n"
)

_MKDIR_SCRIPT = (
    "import errno, json, os, sys\n"
    "p = sys.argv[1]\n"
    "try:\n"
    "    os.makedirs(p, exist_ok=True)\n"
    "    sys.stdout.write(json.dumps({'ok': True}))\n"
    "except OSError as e:\n"
    "    code = errno.errorcode.get(e.errno, 'EIO')\n"
    "    sys.stdout.write(json.dumps({'ok': False, 'errno_code': code, 'syscall': 'mkdir', "
    "'path': p, 'message': e.strerror or str(e)}))\n"
)

_ACCESS_SCRIPT = (
    "import errno, json, os, sys\n"
    "p = sys.argv[1]\n"
    "try:\n"
    "    os.stat(p)\n"
    "    if not os.access(p, os.R_OK):\n"
    "        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), p)\n"
    "    sys.stdout.write(json.dumps({'ok': True}))\n"
    "except OSError as e:\n"
    "    code = errno.errorcode.get(e.errno, 'EIO')\n"
    "    sys.stdout.write(json.dumps({'ok': False, 'errno_code': code, 'syscall': 'access', "
    "'path': p, 'message': e.strerror or str(e)}))\n"
)

_STAT_SCRIPT = (
    "import errno, json, os, stat, sys\n"
    "p, ws = sys.argv[1], os.path.realpath(sys.argv[2])\n"
    "try:\n"
    "    st = os.stat(p)\n"
    "    rp = os.path.realpath(p)\n"
    "    logical = '/' + 'workspace'\n"
    "    if ws != logical and (rp == ws or rp.startswith(ws + '/')):\n"
    "        rp = logical + rp[len(ws):]\n"
    "    kind = 'file' if stat.S_ISREG(st.st_mode) else 'dir' if stat.S_ISDIR(st.st_mode) else 'other'\n"
    "    sys.stdout.write(json.dumps({'ok': True, 'type': kind, 'size': st.st_size, 'realpath': rp}))\n"
    "except OSError as e:\n"
    "    code = errno.errorcode.get(e.errno, 'EIO')\n"
    "    sys.stdout.write(json.dumps({'ok': False, 'errno_code': code, 'syscall': 'stat', "
    "'path': p, 'message': e.strerror or str(e)}))\n"
)


@dataclass(frozen=True)
class _ProfileSandbox:
    sandbox_id: str
    image: str
    layout: dict[str, Any]
    working_dir: str
    host_workspace: Path
    read_only: tuple[str, ...]
    opened_at: str


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _workspace_relative_dir(guest_path: str) -> str | None:
    p = PurePosixPath(guest_path)
    if p.is_absolute() and len(p.parts) >= 3 and p.parts[1] == "workspace":
        return "/".join(p.parts[2:])
    return None


class RemoteToolHost:
    """Manage all per-session sandboxes for one HarnessClient lifecycle; implements ToolHandler."""

    def __init__(
        self,
        provider: SandboxProvider,
        spec_for: Callable[[str], SandboxSpec],
        layout: dict[str, Any],
        *,
        artifact_root: Path,
        mounts: dict[str, Path],
        owner: str = "",
        guest_env: dict[str, str] | None = None,
        max_rpc_bytes: int = 32 * 1024 * 1024,
        default_exec_timeout_sec: float = 1800.0,
    ) -> None:
        self.provider = provider
        self.spec_for = spec_for
        self.layout = dict(layout)
        self.artifact_root = Path(artifact_root).resolve()
        self.mounts = {str(guest): Path(host).resolve() for guest, host in mounts.items()}
        self.owner = owner
        self.guest_env = dict(guest_env) if guest_env is not None else None
        self.max_rpc_bytes = int(max_rpc_bytes)
        self.default_exec_timeout_sec = float(default_exec_timeout_sec)

        self._lock = threading.Lock()
        self._log_lock = threading.Lock()
        self._closed = False
        self._profile_locks: dict[str, threading.Lock] = {}
        self._sessions: dict[str, _ProfileSandbox] = {}
        self._created_sids: set[str] = set()

    def __call__(self, request: HarnessToolRequest) -> dict[str, Any]:
        started = time.monotonic()
        meta: dict[str, Any] = {
            "exit_code": None,
            "bytes_in": 0,
            "bytes_out": 0,
            "sandbox_id": self._sandbox_id_for(request.profile_id),
        }
        error_record: dict[str, Any] | str | None = None
        try:
            handler = {
                "open": self._op_open,
                "exec": self._op_exec,
                "read_file": self._op_read_file,
                "write_file": self._op_write_file,
                "mkdir": self._op_mkdir,
                "access": self._op_access,
                "stat": self._op_stat,
                "sync": self._op_sync,
            }.get(request.op)
            if handler is None:
                raise HarnessToolError("EINVAL", request.op, "", f"unsupported tool op: {request.op}")
            return handler(request, meta)
        except HarnessToolError as exc:
            error_record = exc.to_dict()
            raise
        except Exception as exc:
            error_record = str(exc) or type(exc).__name__
            raise
        finally:
            if request.turn_id:
                self._append_rpc_log(request, started, meta, error_record)

    def _try_kill(self, sid: str) -> bool:
        try:
            self.provider.kill(sid)
        except Exception as exc:
            logger.warning("failed to kill sandbox %s: %s", sid, exc)
            return False
        return True

    def close(self) -> None:
        """Kill all sandboxes created by this host (thread-safe, idempotent)."""
        with self._lock:
            self._closed = True
            sids = set(self._created_sids)
            sids.update(session.sandbox_id for session in self._sessions.values())
        killed: set[str] = set()
        for sid in sids:
            if self._try_kill(sid):
                killed.add(sid)
        if killed:
            with self._lock:
                self._created_sids.difference_update(killed)
                for profile_id in [pid for pid, sess in self._sessions.items() if sess.sandbox_id in killed]:
                    self._sessions.pop(profile_id, None)

    def _sandbox_id_for(self, profile_id: str) -> str | None:
        with self._lock:
            session = self._sessions.get(profile_id)
            return session.sandbox_id if session is not None else None

    def _profile_lock(self, profile_id: str) -> threading.Lock:
        with self._lock:
            lock = self._profile_locks.get(profile_id)
            if lock is None:
                lock = threading.Lock()
                self._profile_locks[profile_id] = lock
            return lock

    def _require_session(self, profile_id: str, op: str, path: str = "") -> _ProfileSandbox:
        with self._lock:
            if self._closed:
                raise HarnessToolError("EIO", op, path, "tool host is closed")
            session = self._sessions.get(profile_id)
        if session is None:
            raise HarnessToolError("EIO", op, path, f"sandbox not opened for profile {profile_id}")
        return session

    def _has_prior_turn_record(self, profile_id: str, turn_id: str | None) -> bool:
        if not turn_id:
            return False
        turn_root = self.artifact_root / "sessions" / profile_id / "turns" / turn_id
        if not (turn_root / "input.json").exists():
            return False
        rpc_log = turn_root / "tool_rpc.jsonl"
        if rpc_log.is_file():
            for line in rpc_log.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    return True
                if row.get("op") == "open" and row.get("sandbox_id"):
                    return True
        return (
            (turn_root / "provider_index.jsonl").exists()
            or (turn_root / "provider").exists()
            or (turn_root / "attempts").exists()
        )

    def _op_open(self, request: HarnessToolRequest, meta: dict[str, Any]) -> dict[str, Any]:
        args = request.args
        raw_workspace = args.get("workspace")
        if not isinstance(raw_workspace, str) or not raw_workspace:
            raise HarnessToolError("EINVAL", "open", str(raw_workspace or ""), "workspace must be a non-empty string")
        host_ws = (self.artifact_root / raw_workspace).resolve()
        try:
            host_ws.relative_to(self.artifact_root)
        except ValueError as exc:
            raise HarnessToolError("EACCES", "open", raw_workspace, "workspace escapes artifact root") from exc

        read_only_raw = args.get("readOnly") or []
        read_only = tuple(str(item) for item in read_only_raw if isinstance(item, str))

        with self._profile_lock(request.profile_id):
            with self._lock:
                if self._closed:
                    raise HarnessToolError("EIO", "open", "/workspace", "tool host is closed")
                existing = self._sessions.get(request.profile_id)
            if existing is not None:
                meta["sandbox_id"] = existing.sandbox_id
                return {
                    "sandbox_id": existing.sandbox_id,
                    "image": existing.image,
                    "layout": existing.layout,
                    "opened_at": existing.opened_at,
                    "reseeded": False,
                }

            reseeded = self._has_prior_turn_record(request.profile_id, request.turn_id)
            spec = self.spec_for(request.profile_id)
            try:
                sid = self.provider.create(spec)
            except (SandboxError, OSError) as exc:
                raise HarnessToolError("EIO", "open", "/workspace", str(exc)) from exc

            with self._lock:
                self._created_sids.add(sid)
                closed_during_create = self._closed
            if closed_during_create:
                if self._try_kill(sid):
                    with self._lock:
                        self._created_sids.discard(sid)
                raise HarnessToolError("EIO", "open", "/workspace", "tool host closed during open")

            meta["sandbox_id"] = sid
            try:
                extra = {guest: path for guest, path in self.mounts.items() if guest != "/workspace/inputs"}
                inputs = self.mounts.get("/workspace/inputs")
                seed = host_ws if host_ws.is_dir() else None
                if inputs is not None:
                    applied = TaskLayout.apply(
                        self.provider,
                        sid,
                        layout=self.layout,
                        workspace_seed=seed,
                        inputs=inputs,
                        extra=extra,
                    )
                else:
                    with tempfile.TemporaryDirectory() as empty_inputs:
                        applied = TaskLayout.apply(
                            self.provider,
                            sid,
                            layout=self.layout,
                            workspace_seed=seed,
                            inputs=Path(empty_inputs),
                            extra=extra,
                        )
                mk_tmp = self.provider.exec(sid, "mkdir -p /ldm/tmp", timeout_sec=60)
                if mk_tmp.timed_out or mk_tmp.exit_code != 0:
                    raise SandboxError(mk_tmp.stderr.decode(errors="replace") or "failed to create /ldm/tmp")
                working_dir = self.provider.working_dir(sid)
            except Exception as exc:
                if self._try_kill(sid):
                    with self._lock:
                        self._created_sids.discard(sid)
                if isinstance(exc, HarnessToolError):
                    raise
                raise HarnessToolError("EIO", "open", "/workspace", str(exc)) from exc

            opened_at = _now()
            session = _ProfileSandbox(
                sandbox_id=sid,
                image=spec.image,
                layout=applied,
                working_dir=working_dir,
                host_workspace=host_ws,
                read_only=read_only,
                opened_at=opened_at,
            )
            with self._lock:
                if self._closed:
                    should_kill = True
                else:
                    self._sessions[request.profile_id] = session
                    should_kill = False
            if should_kill:
                if self._try_kill(sid):
                    with self._lock:
                        self._created_sids.discard(sid)
                raise HarnessToolError("EIO", "open", "/workspace", "tool host closed during open")

            return {
                "sandbox_id": sid,
                "image": spec.image,
                "layout": applied,
                "opened_at": opened_at,
                "reseeded": reseeded,
            }

    def _op_exec(self, request: HarnessToolRequest, meta: dict[str, Any]) -> dict[str, Any]:
        args = request.args
        command = args.get("command")
        if not isinstance(command, str):
            raise HarnessToolError("EINVAL", "exec", "", "command must be a string")
        cwd = args.get("cwd") or "/workspace"
        if not isinstance(cwd, str):
            raise HarnessToolError("EINVAL", "exec", "", "cwd must be a string")
        shell_raw = args.get("shell") or ["/bin/bash", "-c"]
        if not isinstance(shell_raw, list) or not shell_raw or not all(isinstance(x, str) for x in shell_raw):
            raise HarnessToolError("EINVAL", "exec", cwd, "shell must be a non-empty string list")
        timeout_raw = args.get("timeoutSec")
        if timeout_raw is None:
            timeout_sec = self.default_exec_timeout_sec
        else:
            timeout_sec = float(timeout_raw)
            if timeout_sec <= 0:
                raise HarnessToolError("EINVAL", "exec", cwd, "timeoutSec must be positive")
        env = args.get("env") or self.guest_env

        session = self._require_session(request.profile_id, "exec", cwd)
        meta["sandbox_id"] = session.sandbox_id
        meta["bytes_in"] = len(command.encode("utf-8"))

        shell_cmd = shlex.join([*shell_raw, command])
        full_cmd = TaskLayout.agent_command(session.layout, f"unset SHLVL && ( {shell_cmd} ) 2>&1", cwd=cwd, env=env)
        try:
            result = self.provider.exec(
                session.sandbox_id,
                full_cmd,
                timeout_sec=timeout_sec,
                cancel=request.cancelled,
            )
        except (SandboxError, OSError) as exc:
            raise HarnessToolError("EIO", "exec", cwd, str(exc)) from exc

        output = result.stdout + result.stderr
        truncated_head = len(output) > self.max_rpc_bytes
        if truncated_head:
            output = output[-self.max_rpc_bytes:]
        meta["exit_code"] = result.exit_code
        meta["bytes_out"] = len(output)
        return {
            "exitCode": result.exit_code,
            "timedOut": result.timed_out,
            "outputBase64": base64.b64encode(output).decode("ascii"),
            "truncatedHead": truncated_head,
        }

    def _run_agent_python(
        self,
        session: _ProfileSandbox,
        script: str,
        argv: list[str],
        *,
        op: str,
        path: str,
        cancel: threading.Event | None = None,
        stdin_stage_path: str | None = None,
    ) -> dict[str, Any]:
        py_cmd = shlex.join(["python3", "-c", script, *argv])
        agent_cmd = TaskLayout.agent_command(session.layout, py_cmd, cwd="/workspace", env=None)
        if stdin_stage_path is not None:
            q_stage = shlex.quote(stdin_stage_path)
            full_cmd = f"( {agent_cmd} ) < {q_stage}; rc=$?; rm -f {q_stage}; exit $rc"
        else:
            full_cmd = agent_cmd
        try:
            result = self.provider.exec(session.sandbox_id, full_cmd, timeout_sec=300, cancel=cancel)
        except (SandboxError, OSError) as exc:
            raise HarnessToolError("EIO", op, path, str(exc)) from exc
        if result.timed_out or result.exit_code != 0:
            detail = result.stderr.decode(errors="replace").strip() or f"{op} command failed (exit={result.exit_code})"
            raise HarnessToolError("EIO", op, path, detail)
        try:
            payload = json.loads(result.stdout.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise HarnessToolError("EIO", op, path, f"invalid helper output: {exc}") from exc
        if not isinstance(payload, dict):
            raise HarnessToolError("EIO", op, path, "helper did not return a JSON object")
        if not payload.get("ok"):
            raise HarnessToolError(
                str(payload.get("errno_code") or "EIO"),
                str(payload.get("syscall") or op),
                path,
                str(payload.get("message") or op),
            )
        return payload

    def _op_read_file(self, request: HarnessToolRequest, meta: dict[str, Any]) -> dict[str, Any]:
        path = request.args.get("path")
        if not isinstance(path, str) or not path:
            raise HarnessToolError("EINVAL", "open", str(path or ""), "path must be a non-empty string")
        session = self._require_session(request.profile_id, "open", path)
        meta["sandbox_id"] = session.sandbox_id
        payload = self._run_agent_python(
            session,
            _READ_SCRIPT,
            [path, str(self.max_rpc_bytes)],
            op="read_file",
            path=path,
            cancel=request.cancelled,
        )
        data_b64 = payload["dataBase64"]
        meta["bytes_out"] = len(base64.b64decode(data_b64))
        return {"dataBase64": data_b64}

    def _op_write_file(self, request: HarnessToolRequest, meta: dict[str, Any]) -> dict[str, Any]:
        path = request.args.get("path")
        data_b64 = request.args.get("dataBase64")
        if not isinstance(path, str) or not path:
            raise HarnessToolError("EINVAL", "open", str(path or ""), "path must be a non-empty string")
        if not isinstance(data_b64, str):
            raise HarnessToolError("EINVAL", "write", path, "dataBase64 must be a string")
        try:
            raw = base64.b64decode(data_b64, validate=True)
        except (ValueError, TypeError) as exc:
            raise HarnessToolError("EINVAL", "write", path, f"invalid base64 payload: {exc}") from exc
        if len(raw) > self.max_rpc_bytes:
            raise HarnessToolError("EFBIG", "write", path, "file too large")
        meta["bytes_in"] = len(raw)

        session = self._require_session(request.profile_id, "write", path)
        meta["sandbox_id"] = session.sandbox_id
        stage_path = f"/ldm/tmp/{uuid.uuid4().hex}"
        try:
            with tempfile.TemporaryDirectory() as tmp:
                local_tmp = Path(tmp) / "payload.bin"
                local_tmp.write_bytes(raw)
                self.provider.write(session.sandbox_id, stage_path, local_tmp)
        except (SandboxError, OSError) as exc:
            raise HarnessToolError("EIO", "write", path, str(exc)) from exc

        self._run_agent_python(
            session,
            _WRITE_SCRIPT,
            [path],
            op="write_file",
            path=path,
            cancel=request.cancelled,
            stdin_stage_path=stage_path,
        )
        return {}

    def _op_mkdir(self, request: HarnessToolRequest, meta: dict[str, Any]) -> dict[str, Any]:
        path = request.args.get("path")
        if not isinstance(path, str) or not path:
            raise HarnessToolError("EINVAL", "mkdir", str(path or ""), "path must be a non-empty string")
        session = self._require_session(request.profile_id, "mkdir", path)
        meta["sandbox_id"] = session.sandbox_id
        self._run_agent_python(session, _MKDIR_SCRIPT, [path], op="mkdir", path=path, cancel=request.cancelled)
        return {}

    def _op_access(self, request: HarnessToolRequest, meta: dict[str, Any]) -> dict[str, Any]:
        path = request.args.get("path")
        if not isinstance(path, str) or not path:
            raise HarnessToolError("EINVAL", "access", str(path or ""), "path must be a non-empty string")
        session = self._require_session(request.profile_id, "access", path)
        meta["sandbox_id"] = session.sandbox_id
        self._run_agent_python(session, _ACCESS_SCRIPT, [path], op="access", path=path, cancel=request.cancelled)
        return {}

    def _op_stat(self, request: HarnessToolRequest, meta: dict[str, Any]) -> dict[str, Any]:
        path = request.args.get("path")
        if not isinstance(path, str) or not path:
            raise HarnessToolError("EINVAL", "stat", str(path or ""), "path must be a non-empty string")
        session = self._require_session(request.profile_id, "stat", path)
        meta["sandbox_id"] = session.sandbox_id
        payload = self._run_agent_python(
            session,
            _STAT_SCRIPT,
            [path, "/workspace"],
            op="stat",
            path=path,
            cancel=request.cancelled,
        )
        return {
            "type": payload["type"],
            "size": payload["size"],
            "realpath": payload["realpath"],
        }

    def _op_sync(self, request: HarnessToolRequest, meta: dict[str, Any]) -> dict[str, Any]:
        session = self._require_session(request.profile_id, "sync", "/workspace")
        meta["sandbox_id"] = session.sandbox_id

        excludes: list[str] = ["./inputs", "./.ldm-resources"]
        placeholder_rels: list[str] = ["inputs"]
        for guest_path in (*self.mounts.keys(), *session.read_only):
            rel = _workspace_relative_dir(guest_path)
            if rel is not None:
                entry = f"./{rel}"
                if entry not in excludes:
                    excludes.append(entry)
                if rel != ".ldm-resources" and rel not in placeholder_rels:
                    placeholder_rels.append(rel)
        for item in platform_exclude_dirs(session.working_dir):
            if item not in excludes:
                excludes.append(item)

        host_ws = session.host_workspace
        host_ws.parent.mkdir(parents=True, exist_ok=True)
        try:
            with tempfile.TemporaryDirectory(dir=host_ws.parent, prefix=".sync-") as tmp:
                staged = Path(tmp) / "workspace"
                stats = get_tree(
                    self.provider,
                    session.sandbox_id,
                    "/workspace",
                    staged,
                    exclude=tuple(excludes),
                )
                staged_resources = staged / ".ldm-resources"
                if os.path.lexists(staged_resources):
                    if staged_resources.is_dir() and not staged_resources.is_symlink():
                        shutil.rmtree(staged_resources)
                    else:
                        staged_resources.unlink()
                host_resources = host_ws / ".ldm-resources"
                if host_resources.is_dir():
                    shutil.copytree(host_resources, staged_resources, symlinks=True)

                for rel in placeholder_rels:
                    placeholder = staged / rel
                    if os.path.lexists(placeholder):
                        if placeholder.is_dir() and not placeholder.is_symlink():
                            shutil.rmtree(placeholder)
                        else:
                            placeholder.unlink()
                    placeholder.mkdir(parents=True, exist_ok=True)

                backup = Path(tmp) / "previous"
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
        return {
            "files": int(stats.get("files", 0)),
            "bytes": int(stats.get("bytes", 0)),
            "skipped": list(stats.get("skipped", [])),
        }

    def _append_rpc_log(
        self,
        request: HarnessToolRequest,
        started: float,
        meta: dict[str, Any],
        error: dict[str, Any] | str | None,
    ) -> None:
        assert request.turn_id is not None
        turn_root = self.artifact_root / "sessions" / request.profile_id / "turns" / request.turn_id
        record: dict[str, Any] = {
            "t": _now(),
            "op": request.op,
        }
        if request.op == "exec":
            record["command"] = request.args.get("command")
        elif request.op == "open":
            record["path"] = request.args.get("workspace")
        elif request.op == "sync":
            record["path"] = "/workspace"
        else:
            record["path"] = request.args.get("path")
        record.update(
            exit_code=meta["exit_code"],
            bytes_in=meta["bytes_in"],
            bytes_out=meta["bytes_out"],
            duration_sec=round(time.monotonic() - started, 6),
            sandbox_id=meta["sandbox_id"],
            error=error,
        )
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._log_lock:
            try:
                turn_root.mkdir(parents=True, exist_ok=True)
                with (turn_root / "tool_rpc.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(line)
            except OSError:
                pass


__all__ = ["RemoteToolHost"]
