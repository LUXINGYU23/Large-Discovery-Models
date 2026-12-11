from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ldm_tts.sandbox import layout as layout_mod
from ldm_tts.sandbox.base import ExecResult, SandboxError, SandboxSpec
from ldm_tts.sandbox.fake import FakeSandboxProvider
from ldm_tts.sandbox.layout import (
    TaskLayout,
    agent_command,
    apply,
    capture_env,
    put_resource,
)


@pytest.mark.parametrize(
    "setting",
    [
        {"egress": "gateway_only"},
        {"hide_platform_dirs": True},
        {"readonly": "magic"},
        {"user": ""},
        {"user": "root", "readonly": "permissions"},
    ],
)
def test_apply_rejects_invalid_layouts(tmp_path: Path, setting: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        apply(None, "sid", layout=setting, workspace_seed=None, inputs=tmp_path)  # type: ignore[arg-type]


def test_apply_rejects_duplicate_ro_slug_for_non_root_bind_mount(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="duplicate backing slug"):
        apply(
            None,  # type: ignore[arg-type]
            "sid",
            layout={"user": "ldmagent", "readonly": "bind_mount"},
            workspace_seed=None,
            inputs=tmp_path,
            read_only_dirs=("/workspace/.foo", "/workspace/foo"),
        )


@pytest.mark.parametrize(
    "user,readonly,read_only_dirs,inputs_present",
    [
        ("ldmagent", "permissions", ("/workspace/.ldm-resources", "/workspace/.web-evidence"), True),
        ("ldmagent", "permissions", ("/workspace/.ldm-resources",), False),
        ("ldmagent", "bind_mount", ("/workspace/.ldm-resources", "/workspace/.web-evidence"), True),
        ("root", "bind_mount", ("/workspace/.ldm-resources", "/workspace/.web-evidence"), True),
        ("root", "bind_mount", (), True),
    ],
)
def test_layout_apply_generated_commands(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    user: str,
    readonly: str,
    read_only_dirs: tuple[str, ...],
    inputs_present: bool,
) -> None:
    commands: list[str] = []
    timeouts: list[float] = []
    writes: list[str] = []
    put_tree_kwargs: list[dict[str, Any]] = []
    provider = SimpleNamespace(
        exec=lambda sid, cmd, **kw: (
            commands.append(cmd),
            timeouts.append(kw["timeout_sec"]),
            ExecResult(0, b"", b"", False, 0.0),
        )[-1],
        write=lambda sid, path, src: writes.append(path),
        working_dir=lambda sid: "/workspace/123/sid",
    )
    monkeypatch.setattr(layout_mod, "put_tree", lambda *a, **kw: put_tree_kwargs.append(dict(kw)))
    extra_file = tmp_path / "extra.txt"
    extra_file.write_text("x", encoding="utf-8")
    extra_dir = tmp_path / "extra_dir"
    extra_dir.mkdir()

    applied = apply(
        provider,  # type: ignore[arg-type]
        "sid",
        layout={"user": user, "readonly": readonly, "egress": "open", "hide_platform_dirs": False},
        workspace_seed=tmp_path,
        inputs=tmp_path if inputs_present else None,
        extra={"/opt/extra.txt": extra_file, "/opt/extra_dir": extra_dir},
        writable=("/workspace/out",),
        read_only_dirs=read_only_dirs,
        gateway=None,
    )
    assert applied == {"user": user, "readonly": readonly, "egress": "open", "hide_platform_dirs": False}
    assert writes == ["/opt/extra.txt"]
    # Batched: 1 initial mkdir -p (including /ldm/transfer and /opt) + 1 combined post-setup command.
    assert len(commands) == 2
    assert timeouts == [60, 60]
    assert "/ldm/transfer" in commands[0] and "/opt" in commands[0]
    assert put_tree_kwargs and all(kw.get("ensure_transfer_dir") is False for kw in put_tree_kwargs)
    script = "\n".join(commands)
    if readonly == "permissions":
        assert "chmod -R u+rwX /workspace" in script
        assert "chown root:root /workspace && chmod 1777 /workspace" in script
        assert "chmod -R a+rX,a-w" in script
        assert "/workspace/123" in script and "/workspace/delta_logs" in script
        # HIGH-7: writable directories are set BEFORE read-only lock-down.
        assert script.index("/workspace/out") < script.index("chmod -R a+rX,a-w")
    else:
        assert "mount -o remount,bind,ro" in script
        assert script.index("/workspace/out") < script.index("mount -o remount,bind,ro")
        if read_only_dirs:
            assert "/ldm/ro/ldm-resources" in script
            assert "chmod 0700 /ldm /ldm/ro" in script
        elif user == "root":
            assert "/ldm/ro/" not in script
    if user != "root":
        assert "useradd" in script
    if not inputs_present:
        assert "/workspace/inputs" not in script


def test_fake_provider_permissions_layout_and_put_resource(tmp_path: Path) -> None:
    provider = FakeSandboxProvider(platform_uid="999")
    try:
        sid = provider.create(SandboxSpec("fake", 1, "1Gi"))
        inputs = tmp_path / "inputs"
        inputs.mkdir()
        (inputs / "state.json").write_text("state", encoding="utf-8")
        (inputs / "state.json").chmod(0o600)

        seed = tmp_path / "seed"
        (seed / ".ldm-resources" / "records").mkdir(parents=True)
        (seed / ".ldm-resources" / "history.json").write_text("history", encoding="utf-8")
        (seed / ".ldm-resources" / "history.json").chmod(0o600)
        (seed / "writable").write_text("workspace", encoding="utf-8")
        (seed / "writable").chmod(0o400)

        # HIGH-7: writable="/workspace" must not undo read-only permissions on subtrees.
        applied = TaskLayout.apply(
            provider,
            sid,
            layout={"user": "ldmagent", "readonly": "permissions", "egress": "open"},
            workspace_seed=seed,
            inputs=inputs,
            writable=("/workspace",),
        )
        ws = provider.sandboxes[sid] / "workspace"
        assert (ws / "inputs" / "state.json").stat().st_mode & 0o777 == 0o444
        assert (ws / ".ldm-resources" / "history.json").stat().st_mode & 0o777 == 0o444
        assert (ws / "writable").stat().st_mode & 0o600 == 0o600
        assert (ws.stat().st_mode & 0o7777) == 0o1777

        res_file = tmp_path / "new.json"
        res_file.write_text('{"ok": 1}', encoding="utf-8")
        res_file.chmod(0o600)
        # HIGH-8: targeting an existing directory must fail and not move the file inside.
        with pytest.raises(SandboxError, match="existing directory"):
            put_resource(
                provider,
                sid,
                applied,
                root=".ldm-resources",
                relative_path="records",
                source=res_file,
            )
        assert list((ws / ".ldm-resources" / "records").iterdir()) == []
        assert list((provider.sandboxes[sid] / "ldm" / "tmp").iterdir()) == []
        guest = put_resource(
            provider,
            sid,
            applied,
            root=".ldm-resources",
            relative_path="policy/round_01/meta.json",
            source=res_file,
        )
        assert guest == "/workspace/.ldm-resources/policy/round_01/meta.json"
        dest = ws / ".ldm-resources" / "policy" / "round_01" / "meta.json"
        assert dest.read_text(encoding="utf-8") == '{"ok": 1}'
        assert dest.stat().st_mode & 0o777 == 0o444
        assert (ws / ".ldm-resources").stat().st_mode & 0o777 == 0o555

        # Overwriting an existing 0444 resource file succeeds and keeps 0444.
        res_file.write_text('{"ok": 2}', encoding="utf-8")
        put_resource(
            provider,
            sid,
            applied,
            root=".ldm-resources",
            relative_path="./policy/round_01/meta.json",
            source=res_file,
        )
        assert dest.read_text(encoding="utf-8") == '{"ok": 2}'
        assert dest.stat().st_mode & 0o777 == 0o444

        web_file = tmp_path / "web.txt"
        web_file.write_text("evidence", encoding="utf-8")
        web_guest = put_resource(
            provider,
            sid,
            applied,
            root=".web-evidence",
            relative_path="doc.txt",
            source=web_file,
        )
        assert web_guest == "/workspace/.web-evidence/doc.txt"
        assert (ws / ".web-evidence" / "doc.txt").read_text(encoding="utf-8") == "evidence"
    finally:
        provider.close()


def test_fake_provider_bind_mount_layout_and_put_resource(tmp_path: Path) -> None:
    provider = FakeSandboxProvider()
    try:
        sid = provider.create(SandboxSpec("fake", 1, "1Gi"))
        seed = tmp_path / "seed"
        (seed / ".ldm-resources" / "records").mkdir(parents=True)
        (seed / ".ldm-resources" / "seed.txt").write_text("seeded", encoding="utf-8")
        applied = apply(
            provider,
            sid,
            layout={"user": "ldmagent", "readonly": "bind_mount", "egress": "open"},
            workspace_seed=seed,
            inputs=None,
        )
        backing = provider.sandboxes[sid] / "ldm" / "ro" / "ldm-resources" / "seed.txt"
        assert backing.read_text(encoding="utf-8") == "seeded"

        src = tmp_path / "added.json"
        src.write_text('{"k": "v"}', encoding="utf-8")
        # HIGH-8: bind_mount mode also rejects an existing directory target.
        with pytest.raises(SandboxError, match="existing directory"):
            put_resource(provider, sid, applied, root=".ldm-resources", relative_path="records", source=src)
        assert list((provider.sandboxes[sid] / "ldm" / "ro" / "ldm-resources" / "records").iterdir()) == []
        assert list((provider.sandboxes[sid] / "ldm" / "tmp").iterdir()) == []
        guest = put_resource(
            provider,
            sid,
            applied,
            root=".ldm-resources",
            relative_path="sub/added.json",
            source=src,
        )
        assert guest == "/workspace/.ldm-resources/sub/added.json"
        res = provider.exec(sid, agent_command(applied, f"cat {guest}", cwd="/workspace", env=None), timeout_sec=5)
        assert res.exit_code == 0 and res.stdout == b'{"k": "v"}'

        web_src = tmp_path / "ev.txt"
        web_src.write_text("web-ev", encoding="utf-8")
        web_guest = put_resource(
            provider,
            sid,
            applied,
            root=".web-evidence",
            relative_path="fetch/ev.txt",
            source=web_src,
        )
        res_web = provider.exec(sid, agent_command(applied, f"cat {web_guest}", cwd="/workspace", env=None), timeout_sec=5)
        assert res_web.exit_code == 0 and res_web.stdout == b"web-ev"
    finally:
        provider.close()


def test_fake_provider_bind_mount_root_layout_put_resource_and_gateway(tmp_path: Path) -> None:
    """HIGH 3: bind_mount + user=root mounts ro_dirs via /ldm/ro so put_resource updates are immediately visible."""
    provider = FakeSandboxProvider()
    try:
        sid = provider.create(SandboxSpec("fake", 1, "1Gi"))
        inputs = tmp_path / "inputs"
        inputs.mkdir()
        (inputs / "data.txt").write_text("root-input", encoding="utf-8")
        seed = tmp_path / "seed"
        (seed / ".ldm-resources").mkdir(parents=True)
        (seed / ".ldm-resources" / "a").write_text("old", encoding="utf-8")

        applied = apply(
            provider,
            sid,
            layout={"user": "root", "readonly": "bind_mount", "egress": "open"},
            workspace_seed=seed,
            inputs=inputs,
            writable=("/workspace/out",),
            gateway="http://127.0.0.1:8900",
        )
        assert applied == {"user": "root", "readonly": "bind_mount", "egress": "open", "hide_platform_dirs": False}
        assert (provider.sandboxes[sid] / "workspace" / "inputs" / "data.txt").read_text(encoding="utf-8") == "root-input"
        assert (provider.sandboxes[sid] / "workspace" / ".ldm-resources" / "a").read_text(encoding="utf-8") == "old"
        assert (provider.sandboxes[sid] / "workspace" / "out").is_dir()

        updated = tmp_path / "updated.txt"
        updated.write_text("updated", encoding="utf-8")
        guest = put_resource(provider, sid, applied, root=".ldm-resources", relative_path="a", source=updated)
        assert guest == "/workspace/.ldm-resources/a"
        res = provider.exec(sid, agent_command(applied, f"cat {guest}", cwd="/workspace", env=None), timeout_sec=5)
        assert res.exit_code == 0 and res.stdout == b"updated"
    finally:
        provider.close()


def test_bind_mount_skips_duplicate_chown_when_inputs_listed_in_read_only_dirs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """MEDIUM: bind_mount/ldmagent skips redundant chown/self-mount when /workspace/inputs is in read_only_dirs."""
    commands: list[str] = []
    provider = SimpleNamespace(
        exec=lambda sid, cmd, **kw: (commands.append(cmd), ExecResult(0, b"", b"", False, 0.0))[-1],
        write=lambda sid, path, src: None,
        working_dir=lambda sid: "/workspace",
    )
    monkeypatch.setattr(layout_mod, "put_tree", lambda *a, **kw: None)
    apply(
        provider,  # type: ignore[arg-type]
        "sid",
        layout={"user": "ldmagent", "readonly": "bind_mount", "egress": "open"},
        workspace_seed=None,
        inputs=tmp_path,
        read_only_dirs=("/workspace/.ldm-resources", "/workspace/inputs"),
    )
    assert len(commands) == 2
    post_cmd = commands[1]
    assert "mount --bind /ldm/ro/inputs /workspace/inputs && mount -o remount,bind,ro /workspace/inputs" in post_cmd
    assert "chown -R root:root /workspace/inputs" not in post_cmd
    assert "mount --bind /workspace/inputs /workspace/inputs" not in post_cmd


@pytest.mark.parametrize(
    "root,rel",
    [
        (".other", "a.txt"),
        (".ldm-resources", ""),
        (".ldm-resources", "   "),
        (".ldm-resources", "/abs/path"),
        (".ldm-resources", "sub/dir/"),
        (".ldm-resources", "../escape.txt"),
        (".ldm-resources", "a/../b.txt"),
        (".ldm-resources", "a\\b.txt"),
        (".ldm-resources", "."),
        (".ldm-resources", "./"),
        (".web-evidence", "bad\x00name"),
    ],
)
def test_put_resource_validation(tmp_path: Path, root: str, rel: str) -> None:
    src = tmp_path / "f.txt"
    src.write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError):
        put_resource(
            None,  # type: ignore[arg-type]
            "sid",
            {"readonly": "permissions"},
            root=root,  # type: ignore[arg-type]
            relative_path=rel,
            source=src,
        )


def test_put_resource_missing_source_and_bad_readonly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        put_resource(
            None,  # type: ignore[arg-type]
            "sid",
            {"readonly": "permissions"},
            root=".ldm-resources",
            relative_path="a.txt",
            source=tmp_path / "missing.txt",
        )
    src = tmp_path / "f.txt"
    src.write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError):
        put_resource(
            None,  # type: ignore[arg-type]
            "sid",
            {"readonly": "invalid"},
            root=".ldm-resources",
            relative_path="a.txt",
            source=src,
        )


def test_agent_command_and_capture_env(tmp_path: Path) -> None:
    cmd = agent_command({"user": "root"}, 'printf "%s" "${FOO-unset}:${BAR-unset}"', cwd="/", env={"FOO": "yes"})
    env = dict(os.environ, BAR="inherited")
    res = subprocess.run(["bash", "-c", cmd], capture_output=True, env=env, check=True)
    assert res.stdout == b"yes:unset"

    # HIGH-2: non-root uses setpriv (staying inside setsid process group), never `su`.
    nr_cmd = agent_command({"user": "ldmagent"}, "echo hi", cwd="/workspace", env=None)
    assert "setpriv" in nr_cmd and "--init-groups" in nr_cmd and "--inh-caps=-all" in nr_cmd
    assert "su -s" not in nr_cmd
    nr_env_cmd = agent_command({"user": "ldmagent"}, "echo hi", cwd="/workspace", env={"K": "V"})
    assert "setpriv" in nr_env_cmd and "env -i K=V" in nr_env_cmd

    marker = tmp_path / "executed"
    bad_cwd_cmd = agent_command(
        {"user": "root"},
        f"unset SHLVL; touch {shlex.quote(str(marker))}",
        cwd=str(tmp_path / "missing"),
        env=None,
    )
    res2 = subprocess.run(["bash", "-c", bad_cwd_cmd], capture_output=True, check=False)
    assert res2.returncode != 0 and not marker.exists()

    env_payload = {
        "SHLVL": "4",
        "PWD": "/workspace",
        "OLDPWD": "/tmp",
        "_": "/bin/bash",
        "PATH": "/usr/bin",
        "KEEP": "value",
    }
    provider = SimpleNamespace(
        exec=lambda *a, **kw: ExecResult(0, json.dumps(env_payload).encode(), b"", False, 0.0)
    )
    assert capture_env(provider, "sid", {"user": "ldmagent"}) == {"PATH": "/usr/bin", "KEEP": "value"}

    failing = SimpleNamespace(exec=lambda *a, **kw: ExecResult(1, b"", b"boom", False, 0.0))
    with pytest.raises(SandboxError):
        capture_env(failing, "sid", {"user": "root"})
