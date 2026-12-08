import os

from ldm_rl.sandbox.base import SandboxSpec
from ldm_rl.sandbox.fake import FakeSandboxProvider
from ldm_rl.sandbox.transfer import get_tree, put_tree


def test_tree_roundtrip_and_filter(tmp_path):
    provider = FakeSandboxProvider()
    sid = provider.create(SandboxSpec("fake", 1, "1Gi"))
    source = tmp_path / "source"
    source.mkdir()
    (source / "empty").mkdir()
    (source / ".dot").write_text("value")
    (source / "exec").write_text("script")
    (source / "exec").chmod(0o751)
    (source / "link").symlink_to("exec")
    (source / "escape").symlink_to("/etc/passwd")
    (source / "exclude").write_text("no")
    put_tree(provider, sid, source, "/workspace/tree")
    target = tmp_path / "target"
    target.mkdir()
    (target / "stale").touch()
    result = get_tree(provider, sid, "/workspace/tree", target, exclude=("./exclude",))
    assert (target / "empty").is_dir()
    assert (target / ".dot").read_text() == "value"
    assert (target / "exec").stat().st_mode & 0o777 == 0o751
    assert os.readlink(target / "link") == "exec"
    assert not (target / "escape").exists()
    assert "./escape" in result["skipped"]
    assert not (target / "exclude").exists() and not (target / "stale").exists()
    provider.kill(sid)


def test_extraction_io_error_preserves_destination(tmp_path, monkeypatch):
    import errno
    import tarfile

    import pytest

    provider = FakeSandboxProvider()
    sid = provider.create(SandboxSpec("fake", 1, "1Gi"))
    source = tmp_path / "source"
    source.mkdir()
    (source / "file").write_text("new")
    put_tree(provider, sid, source, "/workspace/tree")
    target = tmp_path / "target"
    target.mkdir()
    (target / "old").write_text("original")
    extract = tarfile.TarFile.extract
    def fail(self, member, *args, **kwargs):
        if member.isfile():
            raise OSError(errno.ENOSPC, "disk full")
        return extract(self, member, *args, **kwargs)
    monkeypatch.setattr(tarfile.TarFile, "extract", fail)
    with pytest.raises(OSError) as exc:
        get_tree(provider, sid, "/workspace/tree", target)
    assert exc.value.errno == errno.ENOSPC
    assert (target / "old").read_text() == "original"
    assert not (target / "file").exists()
    provider.kill(sid)
