from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from ldm_tts.sandbox.base import (
    SandboxCreateError,
    SandboxError,
    SandboxGone,
    SandboxSpec,
    SandboxTransferError,
    unregister,
)
from ldm_tts.sandbox.docker import DockerSandbox, _docker_memory
from ldm_tts.sandbox.layout import TaskLayout, agent_command, apply, put_resource
from ldm_tts.sandbox.transfer import get_tree, put_tree


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("8Gi", "8g"),
        ("512Mi", "512m"),
        ("1024Ki", "1024k"),
        ("1Ti", "1024g"),
        ("4G", "4g"),
        ("256m", "256m"),
        ("1048576", "1048576"),
        ("1048576b", "1048576b"),
    ],
)
def test_docker_memory_unit_conversion(raw: str, expected: str) -> None:
    assert _docker_memory(raw) == expected


@pytest.mark.parametrize("bad", ["", "abc", "8Xi"])
def test_docker_memory_rejects_invalid_values(bad: str) -> None:
    with pytest.raises(ValueError):
        _docker_memory(bad)


def test_docker_sandbox_unit_host_caps_quotas_and_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    seen_env: list[dict[str, str] | None] = []
    seen_args: list[tuple[object, ...]] = []

    def fake_subprocess_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        seen_env.append(kwargs.get("env"))
        seen_args.append(tuple(argv))
        if argv[1] == "run":
            return subprocess.CompletedProcess(argv, 0, b"cid-123\n", b"")
        if argv[1] == "inspect":
            return subprocess.CompletedProcess(argv, 0, b"172.17.0.9\n", b"")
        if argv[1] == "rm":
            return subprocess.CompletedProcess(argv, 1, b"", b"Error: No such container: cid-123")
        return subprocess.CompletedProcess(argv, 0, b"", b"")

    monkeypatch.setattr(subprocess, "run", fake_subprocess_run)

    p = DockerSandbox(docker_bin="docker-custom", docker_host="unix:///tmp/custom.sock", caps=["SYS_ADMIN"])
    sid = p.create(SandboxSpec("demo:latest", 2, "4Gi"))
    try:
        assert sid == "cid-123"
        assert p.working_dir(sid) == "/workspace"
        assert seen_env[0] is not None and seen_env[0]["DOCKER_HOST"] == "unix:///tmp/custom.sock"
        assert "--cpus" in seen_args[0] and seen_args[0][seen_args[0].index("--cpus") + 1] == "2"
        assert "--memory" in seen_args[0] and seen_args[0][seen_args[0].index("--memory") + 1] == "4g"
        assert "--cap-add" in seen_args[0] and "SYS_ADMIN" in seen_args[0]
        assert "seccomp=unconfined" in seen_args[0]
        assert p.expose(sid, 8900) == "http://172.17.0.9:8900"
        src = tmp_path / "f.txt"
        src.write_text("hi", encoding="utf-8")
        p.write(sid, "/workspace/sub/f.txt", src)
        p.read(sid, "/workspace/sub/f.txt", tmp_path / "out" / "f.txt")
        p.kill(sid)
    finally:
        unregister(p, sid)

    # Empty docker_host inherits environment (env=None).
    p_inherit = DockerSandbox()
    assert p_inherit._env() is None

    # HIGH-4: create failure must attempt `docker rm -f <name>` to clean up any `created` container.
    fail_calls: list[tuple[object, ...]] = []

    def fail_run(*args: object, **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        fail_calls.append(args)
        if args[0] == "run":
            return subprocess.CompletedProcess(args, 127, b"", b"executable not found")
        return subprocess.CompletedProcess(args, 0, b"", b"")

    monkeypatch.setattr(p_inherit, "_run", fail_run)
    with pytest.raises(SandboxCreateError):
        p_inherit.create(SandboxSpec("missing:latest", 1, "1Gi"))
    assert fail_calls[0][0] == "run"
    created_name = fail_calls[0][fail_calls[0].index("--name") + 1]
    assert fail_calls[1] == ("rm", "-f", created_name)

    # Invalid memory unit raises SandboxCreateError cleanly.
    with pytest.raises(SandboxCreateError):
        p_inherit.create(SandboxSpec("demo:latest", 1, "4BadUnit"))

    # Read / write / expose / kill error mappings.
    monkeypatch.setattr(
        p_inherit,
        "_run",
        lambda *a, **k: subprocess.CompletedProcess(a, 1, b"", b"No such container"),
    )
    with pytest.raises(SandboxGone):
        p_inherit.read("cid", "/x", tmp_path / "y")

    monkeypatch.setattr(
        p_inherit,
        "_run",
        lambda *a, **k: subprocess.CompletedProcess(a, 1, b"", b"Could not find the file"),
    )
    with pytest.raises(SandboxTransferError):
        p_inherit.read("cid", "/x", tmp_path / "y")
    with pytest.raises(SandboxError):
        p_inherit.kill("cid")

    monkeypatch.setattr(
        p_inherit,
        "_run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, b"\n", b""),
    )
    with pytest.raises(SandboxError):
        p_inherit.expose("cid", 8080)

    # Upload / pull delegate to tar transfer.
    delegated: list[str] = []
    monkeypatch.setattr("ldm_tts.sandbox.transfer.put_tree", lambda *a, **k: delegated.append("put_tree"))
    monkeypatch.setattr("ldm_tts.sandbox.transfer.get_tree", lambda *a, **k: delegated.append("get_tree") or {})
    p_inherit.upload("cid", tmp_path, "/workspace/dst")
    p_inherit.pull("cid", "/workspace/src", tmp_path)
    assert delegated == ["put_tree", "get_tree"]

    # Pre-cancelled exec returns immediately without touching docker.
    ev = threading.Event()
    ev.set()
    res = p_inherit.exec("cid", "echo hi", timeout_sec=5, cancel=ev)
    assert res.exit_code is None and not res.timed_out


def test_docker_sandbox_create_interrupt_cleans_up(monkeypatch: pytest.MonkeyPatch) -> None:
    p = DockerSandbox()
    killed: list[str] = []

    def boom(*_a: object, **_k: object) -> subprocess.CompletedProcess[bytes]:
        raise KeyboardInterrupt("stop")

    monkeypatch.setattr(p, "_run", boom)
    monkeypatch.setattr(p, "kill", killed.append)
    with pytest.raises(KeyboardInterrupt):
        p.create(SandboxSpec("demo:latest", 1, "1Gi"))
    assert len(killed) == 1 and killed[0].startswith("ldmsb-")


def _docker_smoke_image() -> str:
    image = os.environ.get("LDM_SANDBOX_DOCKER_IMAGE", "").strip()
    if not image:
        pytest.fail("LDM_SANDBOX_DOCKER_IMAGE must be set when LDM_SANDBOX_DOCKER_SMOKE=1")
    return image


def test_docker_smoke_image_requires_explicit_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LDM_SANDBOX_DOCKER_IMAGE", raising=False)
    with pytest.raises(pytest.fail.Exception):
        _docker_smoke_image()


@pytest.mark.skipif(os.environ.get("LDM_SANDBOX_DOCKER_SMOKE") != "1", reason="explicit Docker smoke only")
def test_docker_real_bind_mount_ldmagent(tmp_path: Path) -> None:
    provider = DockerSandbox(caps=["SYS_ADMIN"])
    sid = provider.create(SandboxSpec(_docker_smoke_image(), 1, "1Gi"))
    try:
        # MEDIUM-1: verify CPU and memory limits are applied to the container.
        limits = subprocess.run(
            ["docker", "inspect", "--format", "{{.HostConfig.NanoCpus}} {{.HostConfig.Memory}}", sid],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip().split()
        assert int(limits[0]) == 1_000_000_000
        assert int(limits[1]) == 1024 * 1024 * 1024

        seed = tmp_path / "seed"
        (seed / ".ldm-resources" / "records").mkdir(parents=True)
        (seed / ".ldm-resources" / "history.json").write_text("seeded-history", encoding="utf-8")
        (seed / ".ldm-resources" / "history.json").chmod(0o600)
        (seed / ".ldm-resources" / "records" / "old.txt").write_text("keep", encoding="utf-8")
        (seed / ".web-evidence").mkdir(parents=True)
        (seed / ".web-evidence" / "note.txt").write_text("seeded-web", encoding="utf-8")
        (seed / ".web-evidence" / "note.txt").chmod(0o600)
        (seed / "writable.txt").write_text("old", encoding="utf-8")
        (seed / "writable.txt").chmod(0o600)

        inputs = tmp_path / "inputs"
        inputs.mkdir()
        (inputs / "data.txt").write_text("input-data", encoding="utf-8")
        (inputs / "data.txt").chmod(0o600)

        extra = tmp_path / "extra.txt"
        extra.write_text("extra-data", encoding="utf-8")
        extra.chmod(0o600)

        layout = {"user": "ldmagent", "readonly": "bind_mount", "egress": "open", "hide_platform_dirs": False}
        applied = apply(
            provider,
            sid,
            layout=layout,
            workspace_seed=seed,
            inputs=inputs,
            extra={"/opt/ldm-extra": extra},
        )
        assert applied["user"] == "ldmagent" and applied["readonly"] == "bind_mount"

        # ldmagent can read all seeded read-only resources (even originally 0600 files).
        read_cmd = (
            "cat /workspace/.ldm-resources/history.json /workspace/.web-evidence/note.txt "
            "/workspace/inputs/data.txt /opt/ldm-extra"
        )
        res = provider.exec(sid, agent_command(applied, read_cmd, cwd="/workspace", env=None), timeout_sec=10)
        assert res.exit_code == 0
        assert res.stdout == b"seeded-historyseeded-webinput-dataextra-data"

        # ldmagent cannot write read-only mount targets or access /ldm/ro.
        for ro_target in (
            "/workspace/.ldm-resources/history.json",
            "/workspace/.ldm-resources/new.txt",
            "/workspace/.web-evidence/new.txt",
            "/workspace/inputs/data.txt",
            "/opt/ldm-extra",
            "/ldm/ro/ldm-resources/history.json",
            "/ldm/ro/ldm-resources/hack.txt",
        ):
            r = provider.exec(
                sid,
                agent_command(applied, f"echo denied > {ro_target}", cwd="/workspace", env=None),
                timeout_sec=10,
            )
            assert r.exit_code != 0

        r_ls = provider.exec(sid, agent_command(applied, "ls /ldm/ro", cwd="/workspace", env=None), timeout_sec=10)
        assert r_ls.exit_code != 0

        # Sticky bit / active mountpoint prevents renaming read-only directories.
        for directory in (".ldm-resources", ".web-evidence", "inputs"):
            r_mv = provider.exec(
                sid,
                agent_command(
                    applied,
                    f"mv /workspace/{directory} /workspace/{directory}.moved",
                    cwd="/workspace",
                    env=None,
                ),
                timeout_sec=10,
            )
            assert r_mv.exit_code != 0

        # ldmagent can write and clean up its own files in /workspace.
        r_ws = provider.exec(
            sid,
            agent_command(
                applied,
                "echo updated > /workspace/writable.txt && touch /workspace/tmp && rm /workspace/tmp",
                cwd="/workspace",
                env=None,
            ),
            timeout_sec=10,
        )
        assert r_ws.exit_code == 0

        # put_resource makes new resources immediately visible read-only without remounting.
        res_src = tmp_path / "policy_res.json"
        res_src.write_text('{"round": 1}', encoding="utf-8")
        res_src.chmod(0o600)
        guest_path = put_resource(
            provider,
            sid,
            applied,
            root=".ldm-resources",
            relative_path="policy/round_01/meta.json",
            source=res_src,
        )
        assert guest_path == "/workspace/.ldm-resources/policy/round_01/meta.json"
        r_read_new = provider.exec(
            sid,
            agent_command(applied, f"cat {guest_path}", cwd="/workspace", env=None),
            timeout_sec=10,
        )
        assert r_read_new.exit_code == 0 and r_read_new.stdout == b'{"round": 1}'
        r_write_new = provider.exec(
            sid,
            agent_command(applied, f"echo hack >> {guest_path}", cwd="/workspace", env=None),
            timeout_sec=10,
        )
        assert r_write_new.exit_code != 0

        # HIGH-8: put_resource targeting an existing directory must fail cleanly.
        with pytest.raises(SandboxError, match="existing directory"):
            put_resource(provider, sid, applied, root=".ldm-resources", relative_path="records", source=res_src)

        web_src = tmp_path / "web_ev.txt"
        web_src.write_text("evidence-body", encoding="utf-8")
        web_guest = TaskLayout.put_resource(
            provider,
            sid,
            applied,
            root=".web-evidence",
            relative_path="fetch/doc.txt",
            source=web_src,
        )
        assert web_guest == "/workspace/.web-evidence/fetch/doc.txt"
        r_web = provider.exec(
            sid,
            agent_command(applied, f"cat {web_guest}", cwd="/workspace", env=None),
            timeout_sec=10,
        )
        assert r_web.exit_code == 0 and r_web.stdout == b"evidence-body"

        # tar.gz transfer roundtrip.
        src_tree = tmp_path / "tree_src"
        src_tree.mkdir()
        (src_tree / "file.txt").write_text("content", encoding="utf-8")
        put_tree(provider, sid, src_tree, "/workspace/tree")
        get_tree(provider, sid, "/workspace/tree", tmp_path / "retrieved")
        assert (tmp_path / "retrieved" / "file.txt").read_text(encoding="utf-8") == "content"

        # HIGH-2: non-root (setpriv) timeout, background child, and cancel kill entire process group.
        t1 = provider.exec(
            sid,
            agent_command(applied, "sleep 3; touch /workspace/late-nr-timeout", cwd="/workspace", env=None),
            timeout_sec=0.5,
        )
        assert t1.timed_out and t1.exit_code is None
        t2 = provider.exec(
            sid,
            agent_command(applied, "(sleep 3; touch /workspace/late-nr-bg) &", cwd="/workspace", env=None),
            timeout_sec=0.5,
        )
        assert t2.timed_out and t2.exit_code is None

        cancel = threading.Event()
        cancel_results: list[Any] = []
        worker = threading.Thread(
            target=lambda: cancel_results.append(
                provider.exec(
                    sid,
                    agent_command(
                        applied,
                        "touch /workspace/nr-started; sleep 3; touch /workspace/late-nr-cancel",
                        cwd="/workspace",
                        env=None,
                    ),
                    timeout_sec=10,
                    cancel=cancel,
                )
            )
        )
        worker.start()
        try:
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                if provider.exec(sid, "test -f /workspace/nr-started", timeout_sec=5).exit_code == 0:
                    break
                time.sleep(0.05)
            else:
                pytest.fail("cancelled non-root command did not start")
        finally:
            cancel.set()
            worker.join(timeout=10)
        assert not worker.is_alive() and cancel_results[0].exit_code is None and not cancel_results[0].timed_out

        time.sleep(3.5)
        check_late = provider.exec(
            sid,
            "test ! -e /workspace/late-nr-timeout && test ! -e /workspace/late-nr-bg "
            "&& test ! -e /workspace/late-nr-cancel",
            timeout_sec=5,
        )
        assert check_late.exit_code == 0
    finally:
        provider.kill(sid)

    leftover = subprocess.run(
        ["docker", "ps", "-a", "-q", "--no-trunc", "--filter", f"id={sid}"],
        capture_output=True,
        check=True,
    )
    assert not leftover.stdout.strip()


@pytest.mark.skipif(os.environ.get("LDM_SANDBOX_DOCKER_SMOKE") != "1", reason="explicit Docker smoke only")
def test_docker_real_permissions_ldmagent_and_failed_create_cleanup(tmp_path: Path) -> None:
    provider = DockerSandbox()

    # HIGH-4: failed docker start leaves zero `created` containers.
    before_created = set(
        subprocess.run(
            ["docker", "ps", "-a", "-q", "--filter", "status=created", "--filter", "name=ldmsb-"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
    )
    orig_run = provider._run

    def bad_entrypoint_run(*args: object, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        if args and args[0] == "run":
            idx = list(args).index("sleep")
            patched = [*args[:idx], "/nonexistent-ldm-entry", *args[idx + 2 :]]
            return orig_run(*patched, **kwargs)
        return orig_run(*args, **kwargs)

    provider._run = bad_entrypoint_run  # type: ignore[method-assign]
    with pytest.raises(SandboxCreateError):
        provider.create(SandboxSpec(_docker_smoke_image(), 1, "512Mi"))
    provider._run = orig_run  # type: ignore[method-assign]

    after_created = set(
        subprocess.run(
            ["docker", "ps", "-a", "-q", "--filter", "status=created", "--filter", "name=ldmsb-"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
    )
    assert after_created == before_created

    sid = provider.create(SandboxSpec(_docker_smoke_image(), 1, "512Mi"))
    try:
        inputs = tmp_path / "inputs"
        inputs.mkdir()
        (inputs / "state.json").write_text("state", encoding="utf-8")
        (inputs / "state.json").chmod(0o600)

        seed = tmp_path / "seed"
        (seed / ".ldm-resources" / "records").mkdir(parents=True)
        (seed / ".ldm-resources" / "history.json").write_text("history", encoding="utf-8")
        (seed / ".ldm-resources" / "history.json").chmod(0o600)
        (seed / ".web-evidence").mkdir(parents=True)
        (seed / ".web-evidence" / "ev.txt").write_text("web", encoding="utf-8")
        (seed / ".web-evidence" / "ev.txt").chmod(0o600)
        (seed / "writable").write_text("old", encoding="utf-8")
        (seed / "writable").chmod(0o600)

        extra = tmp_path / "extra"
        extra.write_text("extra", encoding="utf-8")
        extra.chmod(0o600)

        layout = {"user": "ldmagent", "readonly": "permissions", "egress": "open", "hide_platform_dirs": False}
        # HIGH-7: writable="/workspace" must not revoke read-only subtrees or sticky bit.
        applied = apply(
            provider,
            sid,
            layout=layout,
            workspace_seed=seed,
            inputs=inputs,
            extra={"/opt/ldm-extra": extra},
            writable=("/workspace",),
        )
        cmd = (
            "cat /workspace/inputs/state.json /workspace/.ldm-resources/history.json "
            "/workspace/.web-evidence/ev.txt /opt/ldm-extra"
        )
        res = provider.exec(sid, agent_command(applied, cmd, cwd="/workspace", env=None), timeout_sec=10)
        assert res.exit_code == 0 and res.stdout == b"statehistorywebextra"

        for ro_file in (
            "/workspace/inputs/state.json",
            "/workspace/.ldm-resources/history.json",
            "/workspace/.web-evidence/ev.txt",
            "/opt/ldm-extra",
        ):
            r = provider.exec(
                sid,
                agent_command(applied, f"echo denied > {ro_file}", cwd="/workspace", env=None),
                timeout_sec=10,
            )
            assert r.exit_code != 0 and b"Permission denied" in r.stderr

        # Sticky bit prevents renaming read-only directories.
        for directory in ("inputs", ".ldm-resources", ".web-evidence"):
            r = provider.exec(
                sid,
                agent_command(
                    applied,
                    f"mv /workspace/{directory} /workspace/{directory}.moved",
                    cwd="/workspace",
                    env=None,
                ),
                timeout_sec=10,
            )
            assert r.exit_code != 0 and b"not permitted" in r.stderr.lower()

        # /ldm is 0700 root:root.
        r_ldm = provider.exec(sid, agent_command(applied, "ls /ldm", cwd="/workspace", env=None), timeout_sec=10)
        assert r_ldm.exit_code != 0

        # put_resource creates nested file & updates existing file, readable by ldmagent and still unwritable.
        new_res = tmp_path / "added.json"
        new_res.write_text('{"v": 1}', encoding="utf-8")
        new_res.chmod(0o600)
        guest = put_resource(
            provider,
            sid,
            applied,
            root=".ldm-resources",
            relative_path="research/item.json",
            source=new_res,
        )
        assert guest == "/workspace/.ldm-resources/research/item.json"
        r_read = provider.exec(sid, agent_command(applied, f"cat {guest}", cwd="/workspace", env=None), timeout_sec=10)
        assert r_read.exit_code == 0 and r_read.stdout == b'{"v": 1}'
        r_write = provider.exec(
            sid,
            agent_command(applied, f"echo bad >> {guest}", cwd="/workspace", env=None),
            timeout_sec=10,
        )
        assert r_write.exit_code != 0

        # HIGH-8: put_resource targeting an existing directory fails cleanly.
        with pytest.raises(SandboxError, match="existing directory"):
            put_resource(provider, sid, applied, root=".ldm-resources", relative_path="records", source=new_res)

        # Overwrite existing 0444 resource file cleanly via put_resource.
        new_res.write_text('{"v": 2}', encoding="utf-8")
        put_resource(
            provider,
            sid,
            applied,
            root=".ldm-resources",
            relative_path="research/item.json",
            source=new_res,
        )
        r_read2 = provider.exec(sid, agent_command(applied, f"cat {guest}", cwd="/workspace", env=None), timeout_sec=10)
        assert r_read2.exit_code == 0 and r_read2.stdout == b'{"v": 2}'

        r_ws = provider.exec(
            sid,
            agent_command(
                applied,
                "echo updated > /workspace/writable && touch /workspace/ok && rm /workspace/ok",
                cwd="/workspace",
                env=None,
            ),
            timeout_sec=10,
        )
        assert r_ws.exit_code == 0
    finally:
        provider.kill(sid)

    leftover = subprocess.run(
        ["docker", "ps", "-a", "-q", "--no-trunc", "--filter", f"id={sid}"],
        capture_output=True,
        check=True,
    )
    assert not leftover.stdout.strip()


@pytest.mark.skipif(os.environ.get("LDM_SANDBOX_DOCKER_SMOKE") != "1", reason="explicit Docker smoke only")
def test_docker_real_bind_mount_root(tmp_path: Path) -> None:
    provider = DockerSandbox(caps=["SYS_ADMIN"])
    sid = provider.create(SandboxSpec(_docker_smoke_image(), 1, "1Gi"))
    try:
        seed = tmp_path / "seed"
        (seed / ".ldm-resources").mkdir(parents=True)
        (seed / ".ldm-resources" / "history.json").write_text("root-history", encoding="utf-8")
        (seed / ".ldm-resources" / "a").write_text("old", encoding="utf-8")
        (seed / ".web-evidence").mkdir(parents=True)
        (seed / ".web-evidence" / "note.txt").write_text("root-web", encoding="utf-8")
        (seed / "writable.txt").write_text("old", encoding="utf-8")

        inputs = tmp_path / "inputs"
        inputs.mkdir()
        (inputs / "data.txt").write_text("root-input", encoding="utf-8")

        extra = tmp_path / "extra.txt"
        extra.write_text("root-extra", encoding="utf-8")

        layout = {"user": "root", "readonly": "bind_mount", "egress": "open", "hide_platform_dirs": False}
        applied = apply(
            provider,
            sid,
            layout=layout,
            workspace_seed=seed,
            inputs=inputs,
            extra={"/opt/ldm-extra": extra},
            writable=("/logs/agent",),
            gateway=None,
        )
        assert applied["user"] == "root" and applied["readonly"] == "bind_mount"

        read_cmd = (
            "cat /workspace/.ldm-resources/history.json /workspace/.web-evidence/note.txt "
            "/workspace/inputs/data.txt /opt/ldm-extra"
        )
        res = provider.exec(sid, agent_command(applied, read_cmd, cwd="/workspace", env=None), timeout_sec=10)
        assert res.exit_code == 0 and res.stdout == b"root-historyroot-webroot-inputroot-extra"

        # Kernel read-only bind mounts block writes even as root.
        for ro_target in (
            "/workspace/.ldm-resources/history.json",
            "/workspace/.ldm-resources/new.txt",
            "/workspace/.web-evidence/new.txt",
            "/workspace/inputs/data.txt",
            "/opt/ldm-extra",
        ):
            r = provider.exec(
                sid,
                agent_command(applied, f"echo denied > {ro_target}", cwd="/workspace", env=None),
                timeout_sec=10,
            )
            assert r.exit_code != 0

        # HIGH 3: put_resource updates /ldm/ro/<slug> and is immediately visible read-only as root.
        updated_res = tmp_path / "updated_a.txt"
        updated_res.write_text("updated", encoding="utf-8")
        guest_a = put_resource(
            provider,
            sid,
            applied,
            root=".ldm-resources",
            relative_path="a",
            source=updated_res,
        )
        assert guest_a == "/workspace/.ldm-resources/a"
        r_a = provider.exec(sid, agent_command(applied, f"cat {guest_a}", cwd="/workspace", env=None), timeout_sec=10)
        assert r_a.exit_code == 0 and r_a.stdout == b"updated"
        r_a_deny = provider.exec(
            sid,
            agent_command(applied, f"echo hack > {guest_a}", cwd="/workspace", env=None),
            timeout_sec=10,
        )
        assert r_a_deny.exit_code != 0

        # Writable workspace and extra writable directory remain writable.
        r_ws = provider.exec(
            sid,
            agent_command(
                applied,
                "echo updated > /workspace/writable.txt && echo log > /logs/agent/out.txt",
                cwd="/workspace",
                env=None,
            ),
            timeout_sec=10,
        )
        assert r_ws.exit_code == 0

        # Verify ensure_transfer_dir=False and cleanup=False transfer flags in real Docker.
        src_tree = tmp_path / "tree_src"
        src_tree.mkdir()
        (src_tree / "file.txt").write_text("fast-transfer", encoding="utf-8")
        put_tree(provider, sid, src_tree, "/workspace/tree", ensure_transfer_dir=False)
        get_tree(provider, sid, "/workspace/tree", tmp_path / "retrieved", cleanup=False)
        assert (tmp_path / "retrieved" / "file.txt").read_text(encoding="utf-8") == "fast-transfer"
    finally:
        provider.kill(sid)

    leftover = subprocess.run(
        ["docker", "ps", "-a", "-q", "--no-trunc", "--filter", f"id={sid}"],
        capture_output=True,
        check=True,
    )
    assert not leftover.stdout.strip()


@pytest.mark.skipif(os.environ.get("LDM_SANDBOX_DOCKER_SMOKE") != "1", reason="explicit Docker smoke only")
def test_docker_real_bind_mount_ldmagent_overlapping_inputs_ro_dir(tmp_path: Path) -> None:
    """MEDIUM: bind_mount/ldmagent succeeds when inputs overlaps with read_only_dirs."""
    provider = DockerSandbox(caps=["SYS_ADMIN"])
    sid = provider.create(SandboxSpec(_docker_smoke_image(), 1, "1Gi"))
    try:
        inputs = tmp_path / "inputs"
        inputs.mkdir()
        (inputs / "data.txt").write_text("overlap-input", encoding="utf-8")
        (inputs / "data.txt").chmod(0o600)

        layout = {"user": "ldmagent", "readonly": "bind_mount", "egress": "open", "hide_platform_dirs": False}
        applied = apply(
            provider,
            sid,
            layout=layout,
            workspace_seed=None,
            inputs=inputs,
            read_only_dirs=("/workspace/.ldm-resources", "/workspace/inputs"),
        )
        r_read = provider.exec(
            sid,
            agent_command(applied, "cat /workspace/inputs/data.txt", cwd="/workspace", env=None),
            timeout_sec=10,
        )
        assert r_read.exit_code == 0 and r_read.stdout == b"overlap-input"
        r_write = provider.exec(
            sid,
            agent_command(applied, "echo denied > /workspace/inputs/data.txt", cwd="/workspace", env=None),
            timeout_sec=10,
        )
        assert r_write.exit_code != 0
    finally:
        provider.kill(sid)

    leftover = subprocess.run(
        ["docker", "ps", "-a", "-q", "--no-trunc", "--filter", f"id={sid}"],
        capture_output=True,
        check=True,
    )
    assert not leftover.stdout.strip()
