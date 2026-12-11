"""Remote sandbox tool host implementing HarnessClient's ToolHandler protocol."""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import posixpath
import shlex
import shutil
import tarfile
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from ldm_tts.engine.run_store import atomic_json_write
from ldm_tts.harness.protocol import HarnessToolError, HarnessToolRequest

from ldm_rl.sandbox.base import SandboxError, SandboxGone, SandboxProvider, SandboxSpec, unregister
from ldm_rl.sandbox.layout import TaskLayout
from ldm_rl.sandbox.ledger import LedgerProvider
from ldm_rl.sandbox.ledger import append as ledger_append
from ldm_rl.sandbox.transfer import get_tree, platform_exclude_dirs

logger = logging.getLogger(__name__)

_HOST_AUTHORITATIVE_DIRS: tuple[Literal[".ldm-resources", ".web-evidence"], ...] = (
    ".ldm-resources",
    ".web-evidence",
)
_DEFAULT_READ_ONLY_DIRS: tuple[str, ...] = tuple(
    f"/workspace/{name}" for name in _HOST_AUTHORITATIVE_DIRS
)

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
    turn_id: str | None
    image: str
    layout: dict[str, Any]
    working_dir: str
    host_workspace: Path
    read_only: tuple[str, ...]
    opened_at: str
    turn_seq: int = 0


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _normalize_guest_path(guest_path: str) -> str:
    normalized = posixpath.normpath(guest_path)
    if normalized.startswith("//"):
        return "/" + normalized.lstrip("/")
    return normalized


def _workspace_relative_dir(guest_path: str) -> str | None:
    if not isinstance(guest_path, str) or not guest_path.startswith("/"):
        return None
    normalized = _normalize_guest_path(guest_path)
    p = PurePosixPath(normalized)
    if len(p.parts) >= 3 and p.parts[1] == "workspace":
        return "/".join(p.parts[2:])
    return None


def _is_host_authoritative(rel: str) -> bool:
    return any(rel == name or rel.startswith(f"{name}/") for name in _HOST_AUTHORITATIVE_DIRS)


def _is_under_any(path: str, bases: Sequence[str]) -> bool:
    cand = PurePosixPath(_normalize_guest_path(path))
    for base in bases:
        base_p = PurePosixPath(_normalize_guest_path(base))
        if cand == base_p or base_p in cand.parents:
            return True
    return False


def _remove_path(target: Path) -> None:
    if os.path.lexists(target):
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target)
        else:
            target.unlink()


def _validate_resource_relative_path(raw: Any) -> str:
    if not isinstance(raw, str) or not raw or not raw.strip():
        raise HarnessToolError(
            "EINVAL",
            "put_resource",
            str(raw or ""),
            "relativePath must be a non-empty POSIX relative path",
        )
    if "\x00" in raw or "\\" in raw or raw.startswith("/") or raw.endswith("/"):
        raise HarnessToolError("EINVAL", "put_resource", raw, f"invalid relativePath: {raw!r}")
    raw_segments = raw.split("/")
    if any(seg == ".." for seg in raw_segments):
        raise HarnessToolError("EINVAL", "put_resource", raw, f"relativePath must not contain '..': {raw!r}")
    parts = [seg for seg in raw_segments if seg and seg != "."]
    if not parts:
        raise HarnessToolError("EINVAL", "put_resource", raw, f"relativePath resolves to empty path: {raw!r}")
    return "/".join(parts)


class RemoteToolHost:
    """Manage all per-session sandboxes for one HarnessClient lifecycle; implements ToolHandler."""

    def __init__(
        self,
        provider: SandboxProvider,
        spec_for: Callable[[str], SandboxSpec],
        layout: Mapping[str, Any],
        *,
        artifact_root: Path,
        mounts: Mapping[str, Path] | Sequence[tuple[str, Path]] = (),
        owner: str = "",
        guest_env: Mapping[str, str] | None = None,
        max_rpc_bytes: int = 32 * 1024 * 1024,
        default_exec_timeout_sec: float = 1800.0,
    ) -> None:
        self.provider = provider
        self.spec_for = spec_for
        self.layout = dict(layout)
        self.artifact_root = Path(artifact_root).resolve()
        mounts_items = mounts.items() if isinstance(mounts, Mapping) else mounts
        self.mounts = {str(guest): Path(host).resolve() for guest, host in mounts_items}
        self.owner = str(owner)
        self.guest_env = dict(guest_env) if guest_env is not None else None
        self.max_rpc_bytes = int(max_rpc_bytes)
        self.default_exec_timeout_sec = float(default_exec_timeout_sec)

        self._lock = threading.Lock()
        self._log_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._closed = False
        self._profile_locks: dict[str, threading.Lock] = {}
        self._sessions: dict[str, _ProfileSandbox] = {}
        self._created_sids: set[str] = set()
        self._sid_turns: dict[str, tuple[str, str]] = {}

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
                "put_resource": self._op_put_resource,
                "sync": self._op_sync,
                "release": self._op_release,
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

    def _unregister_preserved(self, sid: str) -> None:
        """Detach a pending-sync sandbox from process-exit cleanup across provider wrappers."""
        current: Any = self.provider
        seen: set[int] = set()
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            unregister(current, sid)
            current = getattr(current, "provider", None)

    def _kill_sandbox(self, sid: str) -> None:
        needs_ledger_append = (
            isinstance(self.provider, LedgerProvider)
            and sid not in self.provider.keys
        )
        try:
            self.provider.kill(sid)
        except SandboxGone:
            pass
        if needs_ledger_append:
            assert isinstance(self.provider, LedgerProvider)
            ledger_append(
                self.provider.ledger,
                "kill",
                sid,
                self.provider.name,
                owner=self.provider.owner,
            )

    def _try_kill(self, sid: str) -> bool:
        try:
            self._kill_sandbox(sid)
        except Exception as exc:  # noqa: BLE001
            logger.warning("failed to kill sandbox %s: %s", sid, exc)
            return False
        return True

    def _turn_root(self, profile_id: str, turn_id: str | None) -> Path | None:
        if not turn_id or not profile_id:
            return None
        turn_root = (self.artifact_root / "sessions" / profile_id / "turns" / turn_id).resolve()
        try:
            turn_root.relative_to(self.artifact_root)
        except ValueError:
            return None
        return turn_root

    def _load_backend_state(self, profile_id: str, turn_id: str | None) -> dict[str, Any] | None:
        turn_root = self._turn_root(profile_id, turn_id)
        if turn_root is None:
            return None
        backend_file = turn_root / "tool_backend.json"
        if not backend_file.is_file():
            return None
        try:
            payload = json.loads(backend_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return payload if isinstance(payload, dict) else None

    def _persist_backend_state(
        self,
        profile_id: str,
        turn_id: str | None,
        updates: Mapping[str, Any],
        *,
        remove_keys: Sequence[str] = (),
    ) -> None:
        turn_root = self._turn_root(profile_id, turn_id)
        if turn_root is None:
            return
        backend_file = turn_root / "tool_backend.json"
        with self._state_lock:
            existing: dict[str, Any] = {}
            if backend_file.is_file():
                try:
                    loaded = json.loads(backend_file.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        existing = loaded
                except (OSError, ValueError):
                    existing = {}
            for key in remove_keys:
                existing.pop(key, None)
            existing.update(updates)
            try:
                turn_root.mkdir(parents=True, exist_ok=True)
                atomic_json_write(backend_file, existing)
            except OSError as exc:
                logger.warning("failed to persist tool_backend.json for %s/%s: %s", profile_id, turn_id, exc)

    def _iter_turn_backend_states(self, profile_id: str) -> list[tuple[str, dict[str, Any]]]:
        turns_dir = (self.artifact_root / "sessions" / profile_id / "turns").resolve()
        try:
            turns_dir.relative_to(self.artifact_root)
        except ValueError:
            return []
        if not turns_dir.is_dir():
            return []
        records: list[tuple[str, dict[str, Any]]] = []
        for child in sorted(turns_dir.iterdir()):
            backend_file = child / "tool_backend.json"
            if not backend_file.is_file():
                continue
            try:
                loaded = json.loads(backend_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(loaded, dict):
                records.append((child.name, loaded))
        return records

    def _next_turn_seq(self, profile_id: str, turn_id: str | None) -> int:
        if not turn_id:
            return 0
        with self._state_lock:
            records = self._iter_turn_backend_states(profile_id)
            max_seq = 0
            current_seq = 0
            for tid, payload in records:
                seq = payload.get("turn_seq")
                val = int(seq) if isinstance(seq, int) and not isinstance(seq, bool) else 0
                if val > max_seq:
                    max_seq = val
                if tid == turn_id:
                    current_seq = val
            if current_seq > 0 and current_seq == max_seq:
                return current_seq
            return max_seq + 1

    def _validate_sync_turn_freshness(
        self,
        profile_id: str,
        effective_turn_id: str | None,
        sid: str,
    ) -> None:
        with self._state_lock:
            records = self._iter_turn_backend_states(profile_id)
        if not records:
            return
        by_turn = dict(records)
        if effective_turn_id is not None:
            this_record = by_turn.get(effective_turn_id)
            if this_record is not None:
                persisted_sid = this_record.get("sandboxId") or this_record.get("sandbox_id")
                if isinstance(persisted_sid, str) and persisted_sid and persisted_sid != sid:
                    raise HarnessToolError(
                        "ESTALE",
                        "sync",
                        "/workspace",
                        f"turn {effective_turn_id!r} belongs to sandbox {persisted_sid!r}, not {sid!r}",
                    )
                raw_seq = this_record.get("turn_seq")
                this_seq = int(raw_seq) if isinstance(raw_seq, int) and not isinstance(raw_seq, bool) else 0
                this_opened = str(this_record.get("opened_at") or this_record.get("openedAt") or "")
            else:
                this_seq = 0
                this_opened = ""
            for other_turn_id, other in records:
                if other_turn_id == effective_turn_id:
                    continue
                other_raw = other.get("turn_seq")
                other_seq = int(other_raw) if isinstance(other_raw, int) and not isinstance(other_raw, bool) else 0
                other_opened = str(other.get("opened_at") or other.get("openedAt") or "")
                if other_seq > this_seq or (
                    other_seq == this_seq == 0 and other_opened and other_opened > this_opened
                ):
                    raise HarnessToolError(
                        "ESTALE",
                        "sync",
                        "/workspace",
                        f"profile {profile_id!r} already advanced to turn {other_turn_id!r}; "
                        f"refusing stale sync for {effective_turn_id!r}",
                    )
        else:
            owner_turn_id: str | None = None
            owner_seq = 0
            owner_opened = ""
            for tid, payload in records:
                persisted_sid = payload.get("sandboxId") or payload.get("sandbox_id")
                if persisted_sid == sid:
                    owner_turn_id = tid
                    raw_seq = payload.get("turn_seq")
                    owner_seq = int(raw_seq) if isinstance(raw_seq, int) and not isinstance(raw_seq, bool) else 0
                    owner_opened = str(payload.get("opened_at") or payload.get("openedAt") or "")
                    break
            for other_turn_id, other in records:
                if other_turn_id == owner_turn_id:
                    continue
                other_raw = other.get("turn_seq")
                other_seq = int(other_raw) if isinstance(other_raw, int) and not isinstance(other_raw, bool) else 0
                other_opened = str(other.get("opened_at") or other.get("openedAt") or "")
                if other_seq > owner_seq or (
                    other_seq == owner_seq == 0 and other_opened and other_opened > owner_opened
                ):
                    raise HarnessToolError(
                        "ESTALE",
                        "sync",
                        "/workspace",
                        f"profile {profile_id!r} already advanced to turn {other_turn_id!r}; "
                        f"refusing stale sync for sandbox {sid!r}",
                    )

    def _is_pending_sync(self, sid: str) -> bool:
        with self._lock:
            turn_info = self._sid_turns.get(sid)
        if turn_info is None:
            return False
        profile_id, turn_id = turn_info
        payload = self._load_backend_state(profile_id, turn_id)
        if payload is None:
            return False
        persisted_sid = payload.get("sandboxId") or payload.get("sandbox_id")
        return persisted_sid == sid and payload.get("synced") is False

    def close(self) -> None:
        """Wait for in-flight RPCs and kill tracked sandboxes except pending-sync ones (idempotent)."""
        with self._lock:
            self._closed = True
            profile_locks = [lock for _, lock in sorted(self._profile_locks.items())]
        for lock in profile_locks:
            with lock:
                pass
        with self._lock:
            sids = set(self._created_sids)
            sids.update(session.sandbox_id for session in self._sessions.values())
        to_kill: list[str] = []
        preserved: set[str] = set()
        for sid in sorted(sids):
            if self._is_pending_sync(sid):
                self._unregister_preserved(sid)
                preserved.add(sid)
            else:
                to_kill.append(sid)
        killed: set[str] = set()
        for sid in to_kill:
            if self._try_kill(sid):
                killed.add(sid)
        done = killed | preserved
        if done:
            with self._lock:
                self._created_sids.difference_update(done)
                for sid in done:
                    self._sid_turns.pop(sid, None)
                for profile_id in [
                    pid for pid, sess in self._sessions.items() if sess.sandbox_id in done
                ]:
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

    def _normalized_layout(self) -> dict[str, Any]:
        normalized = dict(self.layout)
        raw_user = normalized.get("user", "ldmagent")
        normalized["user"] = raw_user.strip() if isinstance(raw_user, str) and raw_user.strip() else "ldmagent"
        normalized["readonly"] = normalized.get("readonly", "permissions")
        normalized["egress"] = normalized.get("egress", "open")
        normalized["hide_platform_dirs"] = normalized.get("hide_platform_dirs", False)
        return normalized

    def _compute_read_only_dirs(self, read_only: Sequence[str]) -> tuple[str, ...]:
        ro_dirs: list[str] = list(_DEFAULT_READ_ONLY_DIRS)
        mounted_targets = list(self.mounts.keys())
        for guest_path in read_only:
            rel = _workspace_relative_dir(guest_path)
            if rel is None:
                continue
            normalized = f"/workspace/{rel}"
            if _is_under_any(normalized, mounted_targets) or _is_under_any(normalized, ro_dirs):
                continue
            ro_dirs.append(normalized)
        return tuple(ro_dirs)

    def _resolve_host_workspace(self, raw_workspace: Any, op: str) -> Path:
        if not isinstance(raw_workspace, str) or not raw_workspace:
            raise HarnessToolError("EINVAL", op, str(raw_workspace or ""), "workspace must be a non-empty string")
        host_ws = (self.artifact_root / raw_workspace).resolve()
        try:
            host_ws.relative_to(self.artifact_root)
        except ValueError as exc:
            raise HarnessToolError("EACCES", op, raw_workspace, "workspace escapes artifact root") from exc
        return host_ws

    def _derive_host_workspace(self, profile_id: str, op: str) -> Path:
        if not profile_id or "/" in profile_id or "\\" in profile_id or profile_id in {".", ".."}:
            raise HarnessToolError("EINVAL", op, profile_id, "invalid profile_id")
        return self._resolve_host_workspace(f"sessions/{profile_id}/workspace", op)

    @staticmethod
    def _open_response(session: _ProfileSandbox, *, reseeded: bool) -> dict[str, Any]:
        return {
            "sandboxId": session.sandbox_id,
            "sandbox_id": session.sandbox_id,
            "workingDir": session.working_dir,
            "image": session.image,
            "layout": session.layout,
            "readOnly": list(session.read_only),
            "read_only": list(session.read_only),
            "openedAt": session.opened_at,
            "opened_at": session.opened_at,
            "turn_id": session.turn_id,
            "turn_seq": session.turn_seq,
            "reseeded": reseeded,
        }

    def _load_persisted_read_only(
        self,
        profile_id: str,
        turn_id: str | None,
        sandbox_id: str,
    ) -> tuple[str, ...]:
        turn_root = self._turn_root(profile_id, turn_id)
        if turn_root is None:
            return ()
        payload = self._load_backend_state(profile_id, turn_id)
        if payload is not None:
            persisted_sid = payload.get("sandboxId") or payload.get("sandbox_id")
            if persisted_sid is None or persisted_sid == sandbox_id:
                raw_ro = payload.get("readOnly")
                if not isinstance(raw_ro, list):
                    raw_ro = payload.get("read_only")
                if isinstance(raw_ro, list):
                    return tuple(str(item) for item in raw_ro if isinstance(item, str))
        rpc_log = turn_root / "tool_rpc.jsonl"
        if rpc_log.is_file():
            try:
                lines = rpc_log.read_text(encoding="utf-8").splitlines()
            except OSError:
                lines = []
            for line in reversed(lines):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if (
                    isinstance(row, dict)
                    and row.get("op") == "open"
                    and row.get("sandbox_id") == sandbox_id
                    and isinstance(row.get("read_only"), list)
                ):
                    return tuple(str(item) for item in row["read_only"] if isinstance(item, str))
        return ()

    def _has_prior_turn_record(self, profile_id: str, turn_id: str | None) -> bool:
        turn_root = self._turn_root(profile_id, turn_id)
        if turn_root is None or not (turn_root / "input.json").exists():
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

    def _probe_sandbox_alive(self, sandbox_id: str) -> str | None:
        try:
            working_dir = self.provider.working_dir(sandbox_id)
            probe = self.provider.exec(
                sandbox_id,
                "test -d /workspace && mkdir -p /ldm/tmp",
                timeout_sec=30,
            )
        except SandboxGone:
            return None
        except (SandboxError, OSError) as exc:
            raise HarnessToolError("EIO", "open", "/workspace", str(exc)) from exc
        if probe.timed_out or probe.exit_code != 0:
            detail = probe.stderr.decode(errors="replace").strip() or (
                f"resume probe failed (exit={probe.exit_code})"
            )
            raise HarnessToolError("EIO", "open", "/workspace", detail)
        return working_dir

    def _try_resume_sandbox(
        self,
        *,
        profile_id: str,
        turn_id: str | None,
        sandbox_id: str,
        host_ws: Path,
        read_only: tuple[str, ...],
    ) -> _ProfileSandbox | None:
        working_dir = self._probe_sandbox_alive(sandbox_id)
        if working_dir is None:
            return None
        spec = self.spec_for(profile_id)
        return _ProfileSandbox(
            sandbox_id=sandbox_id,
            turn_id=turn_id,
            image=spec.image,
            layout=self._normalized_layout(),
            working_dir=working_dir,
            host_workspace=host_ws,
            read_only=read_only,
            opened_at=_now(),
            turn_seq=self._next_turn_seq(profile_id, turn_id),
        )

    def _persist_open_state(self, profile_id: str, session: _ProfileSandbox, *, reseeded: bool) -> None:
        if not session.turn_id:
            return
        self._persist_backend_state(
            profile_id,
            session.turn_id,
            {
                **self._open_response(session, reseeded=reseeded),
                "synced": False,
            },
            remove_keys=("error", "sync", "released"),
        )

    def _op_open(self, request: HarnessToolRequest, meta: dict[str, Any]) -> dict[str, Any]:
        args = request.args
        host_ws = self._resolve_host_workspace(args.get("workspace"), "open")
        read_only_raw = args.get("readOnly")
        if read_only_raw is None:
            read_only: tuple[str, ...] = ()
        elif isinstance(read_only_raw, list):
            read_only = tuple(str(item) for item in read_only_raw if isinstance(item, str))
        else:
            raise HarnessToolError("EINVAL", "open", "/workspace", "readOnly must be a list")

        raw_resume_sid = args.get("resumeSandboxId")
        if raw_resume_sid is not None:
            if not isinstance(raw_resume_sid, str) or not raw_resume_sid.strip():
                raise HarnessToolError(
                    "EINVAL",
                    "open",
                    "/workspace",
                    "resumeSandboxId must be a non-empty string",
                )
            resume_sid: str | None = raw_resume_sid.strip()
        else:
            resume_sid = None

        with self._profile_lock(request.profile_id):
            with self._lock:
                if self._closed:
                    raise HarnessToolError("EIO", "open", "/workspace", "tool host is closed")
                existing = self._sessions.get(request.profile_id)

            reseeded_from_gone = False
            if existing is not None:
                if existing.turn_id == request.turn_id:
                    alive_wd = self._probe_sandbox_alive(existing.sandbox_id)
                    if alive_wd is not None:
                        with self._lock:
                            if self._closed:
                                raise HarnessToolError("EIO", "open", "/workspace", "tool host closed during open")
                        meta["sandbox_id"] = existing.sandbox_id
                        return self._open_response(existing, reseeded=False)
                    with self._lock:
                        self._sessions.pop(request.profile_id, None)
                        self._created_sids.discard(existing.sandbox_id)
                        self._sid_turns.pop(existing.sandbox_id, None)
                        closed_after_probe = self._closed
                    if closed_after_probe:
                        raise HarnessToolError("EIO", "open", "/workspace", "tool host closed during open")
                    reseeded_from_gone = True
                    if resume_sid == existing.sandbox_id:
                        resume_sid = None
                else:
                    try:
                        self._kill_sandbox(existing.sandbox_id)
                    except Exception as exc:
                        logger.warning(
                            "failed to kill previous turn sandbox %s: %s",
                            existing.sandbox_id,
                            exc,
                        )
                        with self._lock:
                            self._created_sids.add(existing.sandbox_id)
                        meta["sandbox_id"] = existing.sandbox_id
                        raise HarnessToolError("EIO", "open", "/workspace", str(exc)) from exc
                    with self._lock:
                        self._sessions.pop(request.profile_id, None)
                        self._created_sids.discard(existing.sandbox_id)
                        self._sid_turns.pop(existing.sandbox_id, None)

            if resume_sid is not None:
                resumed = self._try_resume_sandbox(
                    profile_id=request.profile_id,
                    turn_id=request.turn_id,
                    sandbox_id=resume_sid,
                    host_ws=host_ws,
                    read_only=read_only,
                )
                if resumed is not None:
                    with self._lock:
                        self._created_sids.add(resume_sid)
                        if request.turn_id:
                            self._sid_turns[resume_sid] = (request.profile_id, request.turn_id)
                        if self._closed:
                            should_kill = True
                        else:
                            self._sessions[request.profile_id] = resumed
                            should_kill = False
                    if should_kill:
                        if self._is_pending_sync(resume_sid):
                            self._unregister_preserved(resume_sid)
                        elif self._try_kill(resume_sid):
                            with self._lock:
                                self._created_sids.discard(resume_sid)
                                self._sid_turns.pop(resume_sid, None)
                        raise HarnessToolError("EIO", "open", "/workspace", "tool host closed during open")
                    self._persist_open_state(request.profile_id, resumed, reseeded=False)
                    meta["sandbox_id"] = resumed.sandbox_id
                    return self._open_response(resumed, reseeded=False)

            reseeded = (
                reseeded_from_gone
                or resume_sid is not None
                or self._has_prior_turn_record(request.profile_id, request.turn_id)
            )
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
                ro_dirs = self._compute_read_only_dirs(read_only)
                applied = TaskLayout.apply(
                    self.provider,
                    sid,
                    layout=self.layout,
                    workspace_seed=seed,
                    inputs=inputs,
                    extra=extra,
                    read_only_dirs=ro_dirs,
                )
                working_dir = self.provider.working_dir(sid)
            except Exception as exc:
                if self._try_kill(sid):
                    with self._lock:
                        self._created_sids.discard(sid)
                if isinstance(exc, HarnessToolError):
                    raise
                raise HarnessToolError("EIO", "open", "/workspace", str(exc)) from exc

            opened_at = _now()
            turn_seq = self._next_turn_seq(request.profile_id, request.turn_id)
            session = _ProfileSandbox(
                sandbox_id=sid,
                turn_id=request.turn_id,
                image=spec.image,
                layout=applied,
                working_dir=working_dir,
                host_workspace=host_ws,
                read_only=read_only,
                opened_at=opened_at,
                turn_seq=turn_seq,
            )
            with self._lock:
                if self._closed:
                    should_kill = True
                else:
                    self._sessions[request.profile_id] = session
                    if request.turn_id:
                        self._sid_turns[sid] = (request.profile_id, request.turn_id)
                    should_kill = False
            if should_kill:
                if self._try_kill(sid):
                    with self._lock:
                        self._created_sids.discard(sid)
                raise HarnessToolError("EIO", "open", "/workspace", "tool host closed during open")

            self._persist_open_state(request.profile_id, session, reseeded=reseeded)
            return self._open_response(session, reseeded=reseeded)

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
            if isinstance(timeout_raw, bool) or not isinstance(timeout_raw, (int, float)):
                raise HarnessToolError("EINVAL", "exec", cwd, "timeoutSec must be a positive number")
            timeout_sec = float(timeout_raw)
            if not math.isfinite(timeout_sec) or timeout_sec <= 0:
                raise HarnessToolError("EINVAL", "exec", cwd, "timeoutSec must be positive")
        env_raw = args.get("env")
        if env_raw is None:
            env = self.guest_env
        elif isinstance(env_raw, Mapping) and all(
            isinstance(k, str) and isinstance(v, str) for k, v in env_raw.items()
        ):
            env = dict(env_raw)
        else:
            raise HarnessToolError("EINVAL", "exec", cwd, "env must be a string mapping")

        session = self._require_session(request.profile_id, "exec", cwd)
        meta["sandbox_id"] = session.sandbox_id
        meta["bytes_in"] = len(command.encode("utf-8"))

        shell_cmd = shlex.join([*shell_raw, command])
        full_cmd = TaskLayout.agent_command(
            session.layout,
            f"unset SHLVL && ( {shell_cmd} ) 2>&1",
            cwd=cwd,
            env=env,
        )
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
            output = output[-self.max_rpc_bytes :]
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
        if cancel is not None and cancel.is_set():
            raise HarnessToolError("ECANCELED", op, path, f"{op} cancelled")
        py_cmd = shlex.join(["python3", "-c", script, *argv])
        agent_cmd = TaskLayout.agent_command(session.layout, py_cmd, cwd="/workspace", env=None)
        if stdin_stage_path is not None:
            q_stage = shlex.quote(stdin_stage_path)
            full_cmd = f"( {agent_cmd} ) < {q_stage}; rc=$?; rm -f {q_stage}; exit $rc"
        else:
            full_cmd = agent_cmd
        try:
            result = self.provider.exec(session.sandbox_id, full_cmd, timeout_sec=60)
        except (SandboxError, OSError) as exc:
            raise HarnessToolError("EIO", op, path, str(exc)) from exc
        if result.timed_out or result.exit_code != 0:
            detail = (
                result.stderr.decode(errors="replace").strip()
                or f"{op} command failed (exit={result.exit_code})"
            )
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
        if request.cancelled.is_set():
            raise HarnessToolError("ECANCELED", "write_file", path, "write_file cancelled")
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
        self._run_agent_python(
            session,
            _MKDIR_SCRIPT,
            [path],
            op="mkdir",
            path=path,
            cancel=request.cancelled,
        )
        return {}

    def _op_access(self, request: HarnessToolRequest, meta: dict[str, Any]) -> dict[str, Any]:
        path = request.args.get("path")
        if not isinstance(path, str) or not path:
            raise HarnessToolError("EINVAL", "access", str(path or ""), "path must be a non-empty string")
        session = self._require_session(request.profile_id, "access", path)
        meta["sandbox_id"] = session.sandbox_id
        self._run_agent_python(
            session,
            _ACCESS_SCRIPT,
            [path],
            op="access",
            path=path,
            cancel=request.cancelled,
        )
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

    def _op_put_resource(self, request: HarnessToolRequest, meta: dict[str, Any]) -> dict[str, Any]:
        root = request.args.get("root")
        if not isinstance(root, str) or root not in _HOST_AUTHORITATIVE_DIRS:
            raise HarnessToolError(
                "EINVAL",
                "put_resource",
                str(root or ""),
                f"root must be one of {list(_HOST_AUTHORITATIVE_DIRS)}",
            )
        clean_rel = _validate_resource_relative_path(request.args.get("relativePath"))
        guest_target = f"/workspace/{root}/{clean_rel}"
        data_b64 = request.args.get("dataBase64")
        if not isinstance(data_b64, str):
            raise HarnessToolError("EINVAL", "put_resource", guest_target, "dataBase64 must be a string")
        try:
            raw = base64.b64decode(data_b64, validate=True)
        except (ValueError, TypeError) as exc:
            raise HarnessToolError("EINVAL", "put_resource", guest_target, f"invalid base64 payload: {exc}") from exc
        if len(raw) > self.max_rpc_bytes:
            raise HarnessToolError("EFBIG", "put_resource", guest_target, "file too large")
        meta["bytes_in"] = len(raw)

        session = self._require_session(request.profile_id, "put_resource", guest_target)
        meta["sandbox_id"] = session.sandbox_id
        if request.cancelled.is_set():
            raise HarnessToolError("ECANCELED", "put_resource", guest_target, "put_resource cancelled")
        with tempfile.TemporaryDirectory() as tmp:
            local_tmp = Path(tmp) / "resource.bin"
            local_tmp.write_bytes(raw)
            try:
                guest_path = TaskLayout.put_resource(
                    self.provider,
                    session.sandbox_id,
                    session.layout,
                    root=root,
                    relative_path=clean_rel,
                    source=local_tmp,
                )
            except ValueError as exc:
                raise HarnessToolError("EINVAL", "put_resource", guest_target, str(exc)) from exc
            except (SandboxError, OSError) as exc:
                raise HarnessToolError("EIO", "put_resource", guest_target, str(exc)) from exc
        return {"path": guest_path}

    def _op_sync(self, request: HarnessToolRequest, meta: dict[str, Any]) -> dict[str, Any]:
        raw_turn_id = request.args.get("turnId")
        if raw_turn_id is not None:
            if not isinstance(raw_turn_id, str) or not raw_turn_id.strip():
                raise HarnessToolError("EINVAL", "sync", "/workspace", "turnId must be a non-empty string")
            effective_turn_id: str | None = raw_turn_id.strip()
        else:
            effective_turn_id = request.turn_id

        raw_sid = request.args.get("resumeSandboxId")
        if raw_sid is None:
            raw_sid = request.args.get("sandboxId")
        if raw_sid is not None:
            if not isinstance(raw_sid, str) or not raw_sid.strip():
                raise HarnessToolError("EINVAL", "sync", "/workspace", "sandboxId must be a non-empty string")
            resume_sid: str | None = raw_sid.strip()
        else:
            resume_sid = None

        with self._profile_lock(request.profile_id):
            with self._lock:
                if self._closed:
                    raise HarnessToolError("EIO", "sync", "/workspace", "tool host is closed")
                session = self._sessions.get(request.profile_id)

            attached_from_resume = False
            if session is not None:
                if effective_turn_id is not None and session.turn_id != effective_turn_id:
                    meta["sandbox_id"] = None
                    raise HarnessToolError(
                        "ESTALE",
                        "sync",
                        "/workspace",
                        f"active sandbox belongs to turn {session.turn_id!r}, not {effective_turn_id!r}",
                    )
                if resume_sid is not None and resume_sid != session.sandbox_id:
                    meta["sandbox_id"] = None
                    raise HarnessToolError(
                        "ESTALE",
                        "sync",
                        "/workspace",
                        f"active sandbox is {session.sandbox_id!r}, not {resume_sid!r}",
                    )
                sid = session.sandbox_id
                self._validate_sync_turn_freshness(request.profile_id, effective_turn_id, sid)
                working_dir = session.working_dir
                host_ws = session.host_workspace
                read_only = session.read_only
            elif resume_sid is not None:
                sid = resume_sid
                self._validate_sync_turn_freshness(request.profile_id, effective_turn_id, sid)
                if "workspace" in request.args and request.args.get("workspace") is not None:
                    host_ws = self._resolve_host_workspace(request.args.get("workspace"), "sync")
                else:
                    host_ws = self._derive_host_workspace(request.profile_id, "sync")
                read_only_raw = request.args.get("readOnly")
                if isinstance(read_only_raw, list):
                    read_only = tuple(str(item) for item in read_only_raw if isinstance(item, str))
                else:
                    read_only = self._load_persisted_read_only(request.profile_id, effective_turn_id, sid)
                try:
                    working_dir = self.provider.working_dir(sid)
                except SandboxGone as exc:
                    raise HarnessToolError("ENOENT", "sync", "/workspace", str(exc)) from exc
                except (SandboxError, OSError) as exc:
                    raise HarnessToolError("EIO", "sync", "/workspace", str(exc)) from exc
                with self._lock:
                    self._created_sids.add(sid)
                    if effective_turn_id:
                        self._sid_turns[sid] = (request.profile_id, effective_turn_id)
                attached_from_resume = True
            else:
                raise HarnessToolError(
                    "EIO",
                    "sync",
                    "/workspace",
                    f"sandbox not opened for profile {request.profile_id}",
                )

            meta["sandbox_id"] = sid
            excludes: list[str] = ["./inputs", *(f"./{name}" for name in _HOST_AUTHORITATIVE_DIRS)]
            file_mount_rels: set[str] = set()
            for guest_path, host_path in self.mounts.items():
                rel = _workspace_relative_dir(guest_path)
                if rel is not None and not host_path.is_dir():
                    file_mount_rels.add(rel)
            placeholder_rels: list[str] = []
            for guest_path in (*self.mounts.keys(), *read_only):
                rel = _workspace_relative_dir(guest_path)
                if rel is not None:
                    entry = f"./{rel}"
                    if entry not in excludes:
                        excludes.append(entry)
                    if (
                        not _is_host_authoritative(rel)
                        and rel not in file_mount_rels
                        and rel not in placeholder_rels
                    ):
                        placeholder_rels.append(rel)
            if (
                "inputs" not in placeholder_rels
                and "inputs" not in file_mount_rels
                and (host_ws / "inputs").is_dir()
                and not (host_ws / "inputs").is_symlink()
            ):
                placeholder_rels.append("inputs")
            for item in platform_exclude_dirs(working_dir):
                if item not in excludes:
                    excludes.append(item)

            host_ws.parent.mkdir(parents=True, exist_ok=True)
            try:
                with tempfile.TemporaryDirectory(dir=host_ws.parent, prefix=".sync-") as tmp:
                    staged = Path(tmp) / "workspace"
                    stats = get_tree(
                        self.provider,
                        sid,
                        "/workspace",
                        staged,
                        exclude=tuple(excludes),
                    )
                    for auth_dir in _HOST_AUTHORITATIVE_DIRS:
                        staged_auth = staged / auth_dir
                        _remove_path(staged_auth)
                        host_auth = host_ws / auth_dir
                        if host_auth.is_dir() and not host_auth.is_symlink():
                            shutil.copytree(host_auth, staged_auth, symlinks=True)

                    for rel in placeholder_rels:
                        placeholder = staged / rel
                        _remove_path(placeholder)
                        placeholder.mkdir(parents=True, exist_ok=True)

                    backup = Path(tmp) / "previous"
                    if os.path.lexists(host_ws):
                        host_ws.rename(backup)
                    try:
                        staged.rename(host_ws)
                    except Exception:
                        if os.path.lexists(backup):
                            backup.rename(host_ws)
                        raise
            except SandboxGone as exc:
                if attached_from_resume:
                    with self._lock:
                        self._created_sids.discard(sid)
                        self._sid_turns.pop(sid, None)
                if effective_turn_id:
                    self._persist_backend_state(
                        request.profile_id,
                        effective_turn_id,
                        {"sandbox_id": sid, "sandboxId": sid, "synced": False, "error": str(exc)},
                        remove_keys=("sync",),
                    )
                raise HarnessToolError("ENOENT", "sync", "/workspace", str(exc)) from exc
            except (SandboxError, OSError, tarfile.TarError) as exc:
                if effective_turn_id:
                    self._persist_backend_state(
                        request.profile_id,
                        effective_turn_id,
                        {
                            "sandbox_id": sid,
                            "sandboxId": sid,
                            "read_only": list(read_only),
                            "readOnly": list(read_only),
                            "synced": False,
                            "error": str(exc),
                        },
                        remove_keys=("sync",),
                    )
                raise HarnessToolError("EIO", "sync", "/workspace", str(exc)) from exc

            if attached_from_resume:
                spec = self.spec_for(request.profile_id)
                resumed = _ProfileSandbox(
                    sandbox_id=sid,
                    turn_id=effective_turn_id,
                    image=spec.image,
                    layout=self._normalized_layout(),
                    working_dir=working_dir,
                    host_workspace=host_ws,
                    read_only=read_only,
                    opened_at=_now(),
                )
                with self._lock:
                    if request.profile_id not in self._sessions:
                        self._sessions[request.profile_id] = resumed
                    self._created_sids.add(sid)
                    if effective_turn_id:
                        self._sid_turns[sid] = (request.profile_id, effective_turn_id)

            sync_result = {
                "files": int(stats.get("files", 0)),
                "bytes": int(stats.get("bytes", 0)),
                "skipped": list(stats.get("skipped", [])),
            }
            if effective_turn_id:
                self._persist_backend_state(
                    request.profile_id,
                    effective_turn_id,
                    {
                        "sandbox_id": sid,
                        "sandboxId": sid,
                        "read_only": list(read_only),
                        "readOnly": list(read_only),
                        "synced": True,
                        "sync": sync_result,
                    },
                    remove_keys=("error",),
                )

        meta["bytes_out"] = int(stats.get("bytes", 0))
        return sync_result

    def _op_release(self, request: HarnessToolRequest, meta: dict[str, Any]) -> dict[str, Any]:
        raw_turn_id = request.args.get("turnId")
        if raw_turn_id is not None:
            if not isinstance(raw_turn_id, str) or not raw_turn_id.strip():
                raise HarnessToolError("EINVAL", "release", "/workspace", "turnId must be a non-empty string")
            target_turn_id: str | None = raw_turn_id.strip()
        else:
            target_turn_id = None
        effective_turn_id = target_turn_id or request.turn_id

        raw_sid = request.args.get("resumeSandboxId")
        if raw_sid is None:
            raw_sid = request.args.get("sandboxId")
        if raw_sid is not None:
            if not isinstance(raw_sid, str) or not raw_sid.strip():
                raise HarnessToolError("EINVAL", "release", "/workspace", "sandboxId must be a non-empty string")
            explicit_sid: str | None = raw_sid.strip()
        else:
            explicit_sid = None

        with self._profile_lock(request.profile_id):
            with self._lock:
                session = self._sessions.get(request.profile_id)
                target_sid: str | None = None
                if session is not None:
                    if explicit_sid is not None and explicit_sid != session.sandbox_id:
                        target_sid = explicit_sid
                        self._created_sids.add(target_sid)
                    elif target_turn_id is not None and session.turn_id != target_turn_id:
                        meta["sandbox_id"] = None
                        return {"released": False}
                    else:
                        self._sessions.pop(request.profile_id, None)
                        target_sid = session.sandbox_id
                        self._created_sids.add(target_sid)
                elif explicit_sid is not None:
                    target_sid = explicit_sid
                    self._created_sids.add(target_sid)

            if target_sid is None and effective_turn_id is not None:
                persisted = self._load_backend_state(request.profile_id, effective_turn_id)
                if persisted is not None and persisted.get("released") is not True:
                    persisted_sid = persisted.get("sandboxId") or persisted.get("sandbox_id")
                    if isinstance(persisted_sid, str) and persisted_sid.strip():
                        target_sid = persisted_sid.strip()
                        with self._lock:
                            self._created_sids.add(target_sid)

            if target_sid is None:
                return {"released": False}

            meta["sandbox_id"] = target_sid
            try:
                self._kill_sandbox(target_sid)
            except Exception as exc:
                logger.warning("failed to kill sandbox %s during release: %s", target_sid, exc)
                raise HarnessToolError("EIO", "release", "/workspace", str(exc)) from exc
            with self._lock:
                self._created_sids.discard(target_sid)
                self._sid_turns.pop(target_sid, None)
            if effective_turn_id is not None:
                persisted = self._load_backend_state(request.profile_id, effective_turn_id)
                if persisted is not None:
                    persisted_sid = persisted.get("sandboxId") or persisted.get("sandbox_id")
                    if persisted_sid is None or persisted_sid == target_sid:
                        self._persist_backend_state(
                            request.profile_id,
                            effective_turn_id,
                            {"released": True},
                        )
            return {"released": True}

    def _append_rpc_log(
        self,
        request: HarnessToolRequest,
        started: float,
        meta: dict[str, Any],
        error: dict[str, Any] | str | None,
    ) -> None:
        assert request.turn_id is not None
        turn_root = self._turn_root(request.profile_id, request.turn_id)
        if turn_root is None:
            return
        record: dict[str, Any] = {
            "t": _now(),
            "op": request.op,
        }
        if request.op == "exec":
            record["command"] = request.args.get("command")
        elif request.op == "open":
            record["path"] = request.args.get("workspace")
            raw_ro = request.args.get("readOnly")
            if isinstance(raw_ro, list):
                record["read_only"] = [str(item) for item in raw_ro if isinstance(item, str)]
        elif request.op in {"sync", "release"}:
            record["path"] = "/workspace"
        elif request.op == "put_resource":
            root_val = request.args.get("root")
            rel_val = request.args.get("relativePath")
            record["path"] = f"/workspace/{root_val}/{rel_val}" if root_val and rel_val else None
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
