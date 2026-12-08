import os
import subprocess
import threading
import time

import pytest

from ldm_rl.sandbox.base import SandboxSpec
from ldm_rl.sandbox.docker import DockerSandbox
from ldm_rl.sandbox.layout import agent_command, apply
from ldm_rl.sandbox.transfer import get_tree, put_tree


@pytest.mark.skipif(os.environ.get("LDM_SANDBOX_DOCKER_SMOKE") != "1", reason="explicit Docker smoke only")
def test_docker_real(tmp_path):
    provider = DockerSandbox(caps=["SYS_ADMIN"])
    sid = provider.create(SandboxSpec("ldmrl-dev-agent:d085", 2, "4Gi"))
    try:
        inputs = tmp_path / "inputs"
        inputs.mkdir()
        (inputs / "data").write_text("input")
        layout = {"user": "root", "readonly": "bind_mount", "egress": "open"}
        apply(provider, sid, layout=layout, workspace_seed=None, inputs=inputs)
        assert provider.exec(sid, "cat /workspace/inputs/data", timeout_sec=10).stdout == b"input"
        result = provider.exec(sid, "echo denied > /workspace/inputs/data", timeout_sec=10)
        assert result.exit_code != 0
        source = tmp_path / "source"
        source.mkdir()
        (source / "file").write_text("content")
        put_tree(provider, sid, source, "/workspace/tree")
        get_tree(provider, sid, "/workspace/tree", tmp_path / "retrieved")
        assert (tmp_path / "retrieved/file").read_text() == "content"
        result = provider.exec(sid, "sleep 2; touch /workspace/late-timeout", timeout_sec=0.5)
        assert result.timed_out and result.exit_code is None
        result = provider.exec(sid, "(sleep 2; touch /workspace/late-background) &", timeout_sec=0.5)
        assert result.timed_out and result.exit_code is None
        cancel = threading.Event()
        results = []
        worker = threading.Thread(target=lambda: results.append(provider.exec(
            sid, "touch /workspace/started; sleep 2; touch /workspace/late-cancel", timeout_sec=10,
            cancel=cancel)))
        worker.start()
        try:
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                if provider.exec(sid, "test -f /workspace/started", timeout_sec=5).exit_code == 0:
                    break
                time.sleep(0.05)
            else:
                pytest.fail("cancelled command did not start")
        finally:
            cancel.set()
            worker.join(timeout=10)
        assert not worker.is_alive() and results[0].exit_code is None and not results[0].timed_out
        time.sleep(2.5)
        result = provider.exec(sid, "test ! -e /workspace/late-timeout && test ! -e /workspace/late-cancel "
                               "&& test ! -e /workspace/late-background",
                               timeout_sec=5)
        assert result.exit_code == 0
    finally:
        provider.kill(sid)
    result = subprocess.run(["docker", "ps", "-q", "--no-trunc", "--filter", f"id={sid}"],
                            capture_output=True, check=True)
    assert not result.stdout.strip()


@pytest.mark.skipif(os.environ.get("LDM_SANDBOX_DOCKER_SMOKE") != "1", reason="explicit Docker smoke only")
def test_permissions_layout_reads_private_files(tmp_path):
    provider = DockerSandbox()
    sid = provider.create(SandboxSpec("ldmrl-dev-agent:d085", 2, "4Gi"))
    try:
        inputs = tmp_path / "inputs"
        inputs.mkdir()
        (inputs / "state.json").write_text("state")
        (inputs / "state.json").chmod(0o600)
        seed = tmp_path / "seed"
        (seed / ".ldm-resources").mkdir(parents=True)
        (seed / ".ldm-resources/history.json").write_text("history")
        (seed / ".ldm-resources/history.json").chmod(0o600)
        (seed / "writable").write_text("old")
        (seed / "writable").chmod(0o600)
        extra = tmp_path / "extra"
        extra.write_text("extra")
        extra.chmod(0o600)
        layout = {"user": "ldmagent", "readonly": "permissions", "egress": "open"}
        apply(provider, sid, layout=layout, workspace_seed=seed, inputs=inputs,
              extra={"/opt/ldm-extra": extra})
        command = "cat /workspace/inputs/state.json /workspace/.ldm-resources/history.json /opt/ldm-extra"
        result = provider.exec(sid, agent_command(layout, command, cwd="/workspace", env=None), timeout_sec=10)
        assert result.exit_code == 0 and result.stdout == b"statehistoryextra"
        for path in ("/workspace/inputs/state.json", "/workspace/.ldm-resources/history.json", "/opt/ldm-extra"):
            command = f"echo denied > {path}"
            result = provider.exec(sid, agent_command(layout, command, cwd="/workspace", env=None), timeout_sec=10)
            assert result.exit_code != 0 and b"Permission denied" in result.stderr
        result = provider.exec(sid, agent_command(layout, "echo updated > /workspace/writable",
                                                   cwd="/workspace", env=None), timeout_sec=10)
        assert result.exit_code == 0
        for directory in ("inputs", ".ldm-resources"):
            command = f"mv /workspace/{directory} /workspace/{directory}.moved"
            result = provider.exec(sid, agent_command(layout, command, cwd="/workspace", env=None), timeout_sec=10)
            assert result.exit_code != 0 and b"not permitted" in result.stderr.lower()
        result = provider.exec(sid, agent_command(layout, "touch /workspace/new && rm /workspace/new",
                                                   cwd="/workspace", env=None), timeout_sec=10)
        assert result.exit_code == 0
    finally:
        provider.kill(sid)
    result = subprocess.run(["docker", "ps", "-q", "--no-trunc", "--filter", f"id={sid}"],
                            capture_output=True, check=True)
    assert not result.stdout.strip()
