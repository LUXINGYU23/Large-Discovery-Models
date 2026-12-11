from __future__ import annotations

import errno
import os
import tarfile
from pathlib import Path
from typing import Any

import pytest

from ldm_tts.sandbox import transfer as transfer_mod
from ldm_tts.sandbox.base import (
    ExecResult,
    SandboxGone,
    SandboxSpec,
    SandboxTransferError,
)
from ldm_tts.sandbox.fake import FakeSandboxProvider
from ldm_tts.sandbox.transfer import get_tree, platform_exclude_dirs, put_tree


def test_tree_roundtrip_filter_and_gzip_archive(tmp_path: Path) -> None:
    provider = FakeSandboxProvider()
    try:
        sid = provider.create(SandboxSpec("fake", 1, "1Gi"))
        source = tmp_path / "source"
        source.mkdir()
        (source / "empty").mkdir()
        (source / ".dot").write_text("value", encoding="utf-8")
        (source / "exec").write_text("script", encoding="utf-8")
        (source / "exec").chmod(0o751)
        (source / "link").symlink_to("exec")
        (source / "escape").symlink_to("/etc/passwd")
        (source / "exclude").write_text("no", encoding="utf-8")

        written_paths: list[str] = []
        orig_write = provider.write

        def spy_write(s: str, path: str, src: Path) -> None:
            written_paths.append(path)
            assert path.endswith(".tar.gz")
            # Confirm gzip magic bytes 0x1f 0x8b (never .tar.xz).
            assert Path(src).read_bytes()[:2] == b"\x1f\x8b"
            orig_write(s, path, src)

        provider.write = spy_write  # type: ignore[method-assign]
        put_tree(provider, sid, source, "/workspace/tree")
        assert len(written_paths) == 1

        target = tmp_path / "target"
        target.mkdir()
        (target / "stale").touch()
        result = get_tree(provider, sid, "/workspace/tree", target, exclude=("./exclude",))
        assert (target / "empty").is_dir()
        assert (target / ".dot").read_text(encoding="utf-8") == "value"
        assert (target / "exec").stat().st_mode & 0o777 == 0o751
        assert os.readlink(target / "link") == "exec"
        assert not (target / "escape").exists()
        assert "./escape" in result["skipped"]
        assert not (target / "exclude").exists() and not (target / "stale").exists()
        assert result["files"] == 2 and result["bytes"] > 0

        put_tree(provider, sid, source, "/workspace/tree_mode", owner="root", mode="a+rX")
        assert (provider.sandboxes[sid] / "workspace" / "tree_mode" / "exec").stat().st_mode & 0o777 == 0o755
        provider.kill(sid)
    finally:
        provider.close()


def test_extraction_io_error_preserves_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = FakeSandboxProvider()
    try:
        sid = provider.create(SandboxSpec("fake", 1, "1Gi"))
        source = tmp_path / "source"
        source.mkdir()
        (source / "file").write_text("new", encoding="utf-8")
        put_tree(provider, sid, source, "/workspace/tree")

        target = tmp_path / "target"
        target.mkdir()
        (target / "old").write_text("original", encoding="utf-8")

        extract = tarfile.TarFile.extract

        def fail(self: tarfile.TarFile, member: tarfile.TarInfo, *args: Any, **kwargs: Any) -> None:
            if member.isfile():
                raise OSError(errno.ENOSPC, "disk full")
            extract(self, member, *args, **kwargs)

        monkeypatch.setattr(tarfile.TarFile, "extract", fail)
        with pytest.raises(OSError) as exc:
            get_tree(provider, sid, "/workspace/tree", target)
        assert exc.value.errno == errno.ENOSPC
        assert (target / "old").read_text(encoding="utf-8") == "original"
        assert not (target / "file").exists()
        provider.kill(sid)
    finally:
        provider.close()


def test_extraction_chmod_eio_raises_and_preserves_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HIGH-6: tarfile errorlevel=2 ensures chmod/utime EIO is never silently swallowed."""
    provider = FakeSandboxProvider()
    try:
        sid = provider.create(SandboxSpec("fake", 1, "1Gi"))
        source = tmp_path / "source"
        source.mkdir()
        exe = source / "run.sh"
        exe.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
        exe.chmod(0o755)
        put_tree(provider, sid, source, "/workspace/tree")

        target = tmp_path / "target"
        target.mkdir()
        (target / "old").write_text("keep-me", encoding="utf-8")

        real_chmod = os.chmod

        def fail_chmod(path: Any, mode: int, *args: Any, **kwargs: Any) -> None:
            if str(path).endswith("run.sh"):
                raise OSError(errno.EIO, "chmod I/O error")
            real_chmod(path, mode, *args, **kwargs)

        monkeypatch.setattr(os, "chmod", fail_chmod)
        with pytest.raises(OSError) as exc:
            get_tree(provider, sid, "/workspace/tree", target)
        assert exc.value.errno == errno.EIO
        assert (target / "old").read_text(encoding="utf-8") == "keep-me"
        assert not (target / "run.sh").exists()
        provider.kill(sid)
    finally:
        provider.close()


def test_fallback_filter_path_for_older_python(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(transfer_mod, "_HAS_DATA_FILTER", False)
    provider = FakeSandboxProvider()
    try:
        sid = provider.create(SandboxSpec("fake", 1, "1Gi"))
        source = tmp_path / "src"
        source.mkdir()
        (source / "ok.txt").write_text("good", encoding="utf-8")
        (source / "good_link").symlink_to("ok.txt")
        (source / "bad_link").symlink_to("/etc/passwd")
        put_tree(provider, sid, source, "/workspace/tree")
        out = tmp_path / "out"
        res = get_tree(provider, sid, "/workspace/tree", out)
        assert (out / "ok.txt").read_text(encoding="utf-8") == "good"
        assert os.readlink(out / "good_link") == "ok.txt"
        assert not (out / "bad_link").exists()
        assert "./bad_link" in res["skipped"]
    finally:
        provider.close()

    # Unit-check additional fallback filter rejection branches.
    dest = tmp_path / "stage"
    dest.mkdir()
    for bad_name, kind, link in (
        ("/abs", tarfile.REGTYPE, ""),
        ("../up", tarfile.REGTYPE, ""),
        ("dev", tarfile.CHRTYPE, ""),
        ("fifo", tarfile.FIFOTYPE, ""),
        ("rel_esc", tarfile.SYMTYPE, "../../etc/passwd"),
        ("abs_hl", tarfile.LNKTYPE, "/etc/passwd"),
        ("rel_hl", tarfile.LNKTYPE, "../outside"),
    ):
        info = tarfile.TarInfo(bad_name)
        info.type = kind
        info.linkname = link
        assert transfer_mod._fallback_data_filter(info, dest) is None
    good_hl = tarfile.TarInfo("hard")
    good_hl.type = tarfile.LNKTYPE
    good_hl.linkname = "ok.txt"
    assert transfer_mod._fallback_data_filter(good_hl, dest) is good_hl


def test_transfer_error_paths_and_platform_excludes(tmp_path: Path) -> None:
    assert platform_exclude_dirs("/workspace/12345/sb-1") == ("./delta_logs", "./12345")
    assert platform_exclude_dirs("/workspace/delta_logs/sb-1") == ("./delta_logs",)
    assert platform_exclude_dirs("/workspace") == ("./delta_logs",)
    assert platform_exclude_dirs("/other/dir") == ("./delta_logs",)

    provider = FakeSandboxProvider()
    try:
        sid = provider.create(SandboxSpec("fake", 1, "1Gi"))
        with pytest.raises(SandboxTransferError):
            put_tree(provider, sid, tmp_path / "nonexistent", "/workspace/tree")

        # Corrupt tar.gz from remote raises SandboxTransferError.
        src = tmp_path / "src"
        src.mkdir()
        (src / "f").write_text("hi", encoding="utf-8")
        put_tree(provider, sid, src, "/workspace/tree")
        orig_read = provider.read

        def corrupt_read(s: str, path: str, target: Path) -> None:
            Path(target).write_bytes(b"not-a-gzip-tar")

        provider.read = corrupt_read  # type: ignore[method-assign]
        with pytest.raises(SandboxTransferError):
            get_tree(provider, sid, "/workspace/tree", tmp_path / "out_bad")

        # Read failure preserves original SandboxGone even if cleanup fails.
        provider.read = orig_read  # type: ignore[method-assign]
        provider.read_error = SandboxGone("gone during read")
        with pytest.raises(SandboxGone):
            get_tree(provider, sid, "/workspace/tree", tmp_path / "out_gone")
        provider.read_error = None

        # Remote exec timeout raises SandboxTransferError.
        provider.on_exec = lambda *_a: ExecResult(None, b"", b"", True, 1.0)
        with pytest.raises(SandboxTransferError):
            put_tree(provider, sid, src, "/workspace/tree")
    finally:
        provider.close()


def test_transfer_short_timeout_and_optional_dir_cleanup_flags(tmp_path: Path) -> None:
    provider = FakeSandboxProvider()
    try:
        sid = provider.create(SandboxSpec("fake", 1, "1Gi"))
        src = tmp_path / "src"
        src.mkdir()
        (src / "a.txt").write_text("alpha", encoding="utf-8")

        recorded: list[tuple[str, float, Any]] = []
        orig_exec = provider.exec

        def spy_exec(s: str, cmd: str, *, timeout_sec: float, cancel: Any = None) -> ExecResult:
            recorded.append((cmd, timeout_sec, cancel))
            return orig_exec(s, cmd, timeout_sec=timeout_sec, cancel=cancel)

        provider.exec = spy_exec  # type: ignore[method-assign]

        # Default put_tree runs mkdir -p /ldm/transfer + unpack with timeout_sec=60 and cancel=None.
        put_tree(provider, sid, src, "/workspace/t1")
        assert len(recorded) == 2
        assert recorded[0][0] == "mkdir -p /ldm/transfer"
        assert all(t == 60 and c is None for _, t, c in recorded)

        # ensure_transfer_dir=False skips the separate mkdir -p /ldm/transfer RPC.
        recorded.clear()
        put_tree(provider, sid, src, "/workspace/t2", ensure_transfer_dir=False)
        assert len(recorded) == 1
        assert "tar -xzf" in recorded[0][0]
        assert recorded[0][1] == 60 and recorded[0][2] is None
        assert (provider.sandboxes[sid] / "workspace" / "t2" / "a.txt").read_text(encoding="utf-8") == "alpha"

        # get_tree default cleanup=True runs pack + rm -f with timeout_sec=60.
        recorded.clear()
        out1 = tmp_path / "out1"
        get_tree(provider, sid, "/workspace/t2", out1)
        assert len(recorded) == 2
        assert recorded[1][0].startswith("rm -f /ldm/transfer/")
        assert all(t == 60 and c is None for _, t, c in recorded)
        assert (out1 / "a.txt").read_text(encoding="utf-8") == "alpha"
        assert list((provider.sandboxes[sid] / "ldm" / "transfer").iterdir()) == []

        # get_tree cleanup=False skips trailing rm -f RPC.
        recorded.clear()
        out2 = tmp_path / "out2"
        get_tree(provider, sid, "/workspace/t2", out2, cleanup=False)
        assert len(recorded) == 1
        assert "tar -czf" in recorded[0][0]
        assert recorded[0][1] == 60 and recorded[0][2] is None
        assert (out2 / "a.txt").read_text(encoding="utf-8") == "alpha"
        assert len(list((provider.sandboxes[sid] / "ldm" / "transfer").iterdir())) == 1
    finally:
        provider.close()
