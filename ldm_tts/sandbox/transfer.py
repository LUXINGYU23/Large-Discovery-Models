"""Portable directory transfer using tar.gz and single-file operations."""

from __future__ import annotations

import os
import shlex
import tarfile
import tempfile
import uuid
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from .base import (
    SandboxError,
    SandboxGone,
    SandboxProvider,
    SandboxTransferError,
    SandboxUnknownState,
)

_HAS_DATA_FILTER = hasattr(tarfile, "data_filter") and hasattr(tarfile, "FilterError")


def _exec(p: SandboxProvider, sid: str, command: str, *, timeout_sec: float = 60) -> None:
    result = p.exec(sid, command, timeout_sec=timeout_sec)
    if result.timed_out or result.exit_code != 0:
        detail = result.stderr.decode(errors="replace").strip()
        if result.timed_out:
            detail = detail or "transfer command timed out"
        raise SandboxTransferError(detail or f"transfer command failed (exit={result.exit_code})")


def _fallback_data_filter(member: tarfile.TarInfo, dest_path: Path) -> tarfile.TarInfo | None:
    """Fallback archive member safety filter for Python releases without PEP 706."""
    dest_root = dest_path.resolve()
    name = member.name
    if not name or name.startswith("/") or "\x00" in name:
        return None
    parts = PurePosixPath(name).parts
    if any(part == ".." for part in parts):
        return None
    target = (dest_root / Path(*parts)).resolve() if parts else dest_root
    try:
        target.relative_to(dest_root)
    except ValueError:
        return None
    if member.isdev() or member.isfifo():
        return None
    if member.issym():
        link = member.linkname
        if not link or link.startswith("/"):
            return None
        resolved_link = (target.parent / link).resolve()
        try:
            resolved_link.relative_to(dest_root)
        except ValueError:
            return None
    elif member.islnk():
        link = member.linkname
        if not link or link.startswith("/"):
            return None
        resolved_link = (dest_root / link).resolve()
        try:
            resolved_link.relative_to(dest_root)
        except ValueError:
            return None
    return member


def put_tree(
    p: SandboxProvider,
    sid: str,
    local_dir: Path,
    remote_dir: str,
    *,
    owner: str | None = None,
    mode: str | None = None,
    ensure_transfer_dir: bool = True,
) -> None:
    local_path = Path(local_dir)
    if not local_path.is_dir():
        raise SandboxTransferError(f"local directory does not exist: {local_path}")
    remote_tar = f"/ldm/transfer/{uuid.uuid4().hex}.tar.gz"
    with tempfile.TemporaryDirectory() as temp:
        archive = Path(temp) / "tree.tar.gz"
        try:
            with tarfile.open(archive, "w:gz") as tar:
                tar.add(local_path, arcname=".", recursive=True)
        except (OSError, tarfile.TarError) as exc:
            raise SandboxTransferError(f"failed to pack {local_path}: {exc}") from exc
        if ensure_transfer_dir:
            _exec(p, sid, "mkdir -p /ldm/transfer")
        try:
            p.write(sid, remote_tar, archive)
        except (SandboxGone, SandboxUnknownState, SandboxTransferError):
            raise
        except (SandboxError, OSError) as exc:
            raise SandboxTransferError(str(exc)) from exc
        dest = shlex.quote(str(remote_dir))
        q_tar = shlex.quote(remote_tar)
        cmd = f"mkdir -p {dest} && tar -xzf {q_tar} -C {dest}"
        if owner:
            cmd += f" && chown -R {shlex.quote(owner)} {dest}"
        if mode:
            cmd += f" && chmod -R {shlex.quote(mode)} {dest}"
        cmd += f"; rc=$?; rm -f {q_tar}; exit $rc"
        _exec(p, sid, cmd)


def get_tree(
    p: SandboxProvider,
    sid: str,
    remote_dir: str,
    local_dir: Path,
    *,
    exclude: Sequence[str] = (),
    cleanup: bool = True,
) -> dict[str, Any]:
    remote_tar = f"/ldm/transfer/{uuid.uuid4().hex}.tar.gz"
    exclusions = " ".join(f"--exclude={shlex.quote(x)}" for x in exclude)
    _exec(
        p,
        sid,
        f"mkdir -p /ldm/transfer && tar -czf {shlex.quote(remote_tar)} {exclusions} "
        f"-C {shlex.quote(str(remote_dir))} .",
    )
    target_dir = Path(local_dir)
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target_dir.parent) as temp:
        archive = Path(temp) / "tree.tar.gz"
        stage = Path(temp) / "stage"
        stage.mkdir()
        read_ok = False
        try:
            p.read(sid, remote_tar, archive)
            read_ok = True
        except (SandboxGone, SandboxUnknownState, SandboxTransferError):
            raise
        except SandboxError as exc:
            raise SandboxTransferError(str(exc)) from exc
        finally:
            if cleanup:
                try:
                    _exec(p, sid, f"rm -f {shlex.quote(remote_tar)}")
                except Exception:
                    if read_ok:
                        raise
        files = 0
        size = 0
        skipped: list[str] = []
        try:
            with tarfile.open(archive, "r:gz", errorlevel=2) as tar:
                for member in tar:
                    if _HAS_DATA_FILTER:
                        try:
                            filtered = tarfile.data_filter(member, str(stage))
                        except tarfile.FilterError:
                            skipped.append(member.name)
                            continue
                        if filtered is None:
                            skipped.append(member.name)
                            continue
                        tar.extract(filtered, stage, filter="fully_trusted")
                    else:
                        filtered = _fallback_data_filter(member, stage)
                        if filtered is None:
                            skipped.append(member.name)
                            continue
                        tar.extract(filtered, stage)
                    if member.isfile():
                        files += 1
                        size += member.size
        except tarfile.ExtractError as exc:
            if isinstance(exc.__cause__, OSError):
                raise exc.__cause__ from exc
            raise SandboxTransferError(f"failed to extract {remote_dir}: {exc}") from exc
        except tarfile.TarError as exc:
            raise SandboxTransferError(f"invalid archive from {remote_dir}: {exc}") from exc
        backup = Path(temp) / "previous"
        if os.path.lexists(target_dir):
            target_dir.rename(backup)
        try:
            stage.rename(target_dir)
        except Exception:
            if os.path.lexists(backup):
                backup.rename(target_dir)
            raise
    return {"files": files, "bytes": size, "skipped": skipped}


def platform_exclude_dirs(working_dir: str) -> tuple[str, ...]:
    parts = PurePosixPath(working_dir).parts
    if len(parts) >= 4 and parts[1] == "workspace" and parts[2] != "delta_logs":
        return ("./delta_logs", f"./{parts[2]}")
    return ("./delta_logs",)


__all__ = ["get_tree", "platform_exclude_dirs", "put_tree"]
