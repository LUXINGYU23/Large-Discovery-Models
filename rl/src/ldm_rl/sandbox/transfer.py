"""Portable directory transfer using tar and single-file operations."""

import os
import shlex
import tarfile
import tempfile
import uuid
from pathlib import Path, PurePosixPath

from .base import SandboxTransferError


def _exec(p, sid, cmd, *, timeout_sec=60):
    if (res := p.exec(sid, cmd, timeout_sec=timeout_sec)).exit_code != 0:
        raise SandboxTransferError(res.stderr.decode(errors="replace"))
def put_tree(p, sid, local_dir, remote_dir, *, owner=None, mode=None, ensure_transfer_dir=True):
    rtar, dest = f"/ldm/transfer/{uuid.uuid4().hex}.tar", shlex.quote(str(remote_dir))
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(arc := Path(tmp) / "tree.tar", "w") as tar:
            tar.add(local_dir, arcname=".", recursive=True)
        ensure_transfer_dir and _exec(p, sid, "mkdir -p /ldm/transfer")
        p.write(sid, rtar, arc)
        extra = (f" && chown -R {shlex.quote(owner)} {dest}" if owner else "") + (f" && chmod -R {shlex.quote(mode)} {dest}" if mode else "")
        _exec(p, sid, f"mkdir -p {dest} && tar -xf {(qtar := shlex.quote(rtar))} -C {dest}{extra}; rc=$?; rm -f {qtar}; exit $rc")
def _filter(m, stage):
    try:
        return tarfile.data_filter(m, str(stage))
    except tarfile.FilterError:
        return None
def get_tree(p, sid, remote_dir, local_dir, *, exclude=(), cleanup=True):
    rtar, local_dir = f"/ldm/transfer/{uuid.uuid4().hex}.tar", Path(local_dir)
    _exec(p, sid, f"mkdir -p /ldm/transfer && tar -cf {(qtar := shlex.quote(rtar))} {' '.join(f'--exclude={shlex.quote(x)}' for x in exclude)} -C {shlex.quote(str(remote_dir))} .")
    local_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=local_dir.parent) as tmp:
        arc, stage, backup = Path(tmp) / "tree.tar", Path(tmp) / "stage", Path(tmp) / "previous"
        stage.mkdir()
        try:
            p.read(sid, rtar, arc)
        finally:
            cleanup and _exec(p, sid, f"rm -f {qtar}")
        files, size, skipped = 0, 0, []
        with tarfile.open(arc) as tar:
            for m in tar:
                if (filtered := _filter(m, stage)) is None:
                    skipped.append(m.name)
                else:
                    tar.extract(filtered, stage, filter="fully_trusted")
                    files, size = files + int(m.isfile()), size + (m.size if m.isfile() else 0)
        os.path.lexists(local_dir) and local_dir.rename(backup)
        try:
            stage.rename(local_dir)
        except Exception:
            backup.exists() and backup.rename(local_dir)
            raise
    return {"files": files, "bytes": size, "skipped": skipped}
platform_exclude_dirs = lambda wd: ("./delta_logs", f"./{PurePosixPath(wd).parts[2]}") if len(PurePosixPath(wd).parts) >= 4 and PurePosixPath(wd).parts[1] == "workspace" else ("./delta_logs",)
