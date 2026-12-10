"""Portable directory transfer using tar and single-file operations."""

import os
import shlex
import tarfile
import tempfile
import uuid
from pathlib import Path, PurePosixPath

from .base import SandboxTransferError


def _exec(p, sid, command, *, timeout_sec=60):
    result = p.exec(sid, command, timeout_sec=timeout_sec)
    if result.exit_code != 0:
        raise SandboxTransferError(result.stderr.decode(errors="replace"))


def put_tree(p, sid, local_dir, remote_dir, *, owner=None, mode=None, ensure_transfer_dir=True):
    remote_tar = f"/ldm/transfer/{uuid.uuid4().hex}.tar"
    with tempfile.TemporaryDirectory() as temp:
        archive = Path(temp) / "tree.tar"
        with tarfile.open(archive, "w") as tar:
            tar.add(local_dir, arcname=".", recursive=True)
        if ensure_transfer_dir:
            _exec(p, sid, "mkdir -p /ldm/transfer")
        p.write(sid, remote_tar, archive)
        dest = shlex.quote(str(remote_dir))
        cmd = f"mkdir -p {dest} && tar -xf {shlex.quote(remote_tar)} -C {dest}"
        if owner:
            cmd += f" && chown -R {shlex.quote(owner)} {dest}"
        if mode:
            cmd += f" && chmod -R {shlex.quote(mode)} {dest}"
        cmd += f"; rc=$?; rm -f {shlex.quote(remote_tar)}; exit $rc"
        _exec(p, sid, cmd)


def get_tree(p, sid, remote_dir, local_dir, *, exclude=(), cleanup=True):
    remote_tar = f"/ldm/transfer/{uuid.uuid4().hex}.tar"
    exclusions = " ".join(f"--exclude={shlex.quote(x)}" for x in exclude)
    _exec(p, sid, f"mkdir -p /ldm/transfer && tar -cf {shlex.quote(remote_tar)} {exclusions} "
                  f"-C {shlex.quote(str(remote_dir))} .")
    local_dir = Path(local_dir)
    local_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=local_dir.parent) as temp:
        archive = Path(temp) / "tree.tar"
        stage = Path(temp) / "stage"
        stage.mkdir()
        try:
            p.read(sid, remote_tar, archive)
        finally:
            if cleanup:
                _exec(p, sid, f"rm -f {shlex.quote(remote_tar)}")
        files = size = 0
        skipped = []
        with tarfile.open(archive) as tar:
            for member in tar:
                try:
                    filtered = tarfile.data_filter(member, str(stage))
                    if filtered is None:
                        skipped.append(member.name)
                        continue
                except tarfile.FilterError:
                    skipped.append(member.name)
                    continue
                tar.extract(filtered, stage, filter="fully_trusted")
                if member.isfile():
                    files += 1
                    size += member.size
        backup = Path(temp) / "previous"
        if os.path.lexists(local_dir):
            local_dir.rename(backup)
        try:
            stage.rename(local_dir)
        except Exception:
            if backup.exists():
                backup.rename(local_dir)
            raise
    return {"files": files, "bytes": size, "skipped": skipped}


def platform_exclude_dirs(working_dir: str) -> tuple[str, ...]:
    parts = PurePosixPath(working_dir).parts
    if len(parts) >= 4 and parts[1] == "workspace":
        return ("./delta_logs", f"./{parts[2]}")
    return ("./delta_logs",)
