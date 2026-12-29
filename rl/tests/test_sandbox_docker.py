import os
import subprocess
import threading
import time

import pytest

from ldm_rl.sandbox.base import SandboxError, SandboxSpec
from ldm_rl.sandbox.config import build_provider
from ldm_rl.sandbox.docker import DockerSandbox
from ldm_rl.sandbox.layout import agent_command, apply
from ldm_rl.sandbox.transfer import get_tree, put_tree


def test_docker_sandbox_env_network_and_validation(monkeypatch):
    seen = []

    def fake_run(cmd, capture_output=True, timeout=None, check=False):
        seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=b"cid123\n", stderr=b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    # Default is strictly offline (--network none) and rejects expose().
    offline = DockerSandbox(env={"FOO": "bar", "BIO_TOOL_GATEWAY_URL": "http://172.17.0.1:9000"})
    sid = offline.create(SandboxSpec("bio-agent:v2", 2, "4Gi"))
    assert sid == "cid123"
    cmd = seen[0]
    net_idx = cmd.index("--network")
    assert cmd[net_idx + 1] == "none"
    assert "-e" in cmd
    env_pairs = {cmd[i + 1] for i, tok in enumerate(cmd) if tok == "-e"}
    assert env_pairs == {"FOO=bar", "BIO_TOOL_GATEWAY_URL=http://172.17.0.1:9000"}
    with pytest.raises(SandboxError, match="network='none'"):
        offline.expose(sid, 8080)

    # Custom internal Docker network passes through cleanly.
    custom = DockerSandbox(network="ldm-bio-tools-net")
    custom.create(SandboxSpec("bio-agent:v2", 2, "4Gi"))
    cmd2 = seen[1]
    assert cmd2[cmd2.index("--network") + 1] == "ldm-bio-tools-net"

    for bad_env in ({"BAD=KEY": "1"}, {"": "1"}, {"K": "a\x00b"}, ["not-a-dict"]):
        with pytest.raises(ValueError):
            DockerSandbox(env=bad_env)
    for bad_net in ("", "--host", "my net", "net\x00a", None):
        with pytest.raises(ValueError):
            DockerSandbox(network=bad_net)


def test_build_provider_docker_network_and_env_from_file(tmp_path):
    tok_file = tmp_path / "gw.token"
    tok_file.write_text("ephemeral-secret-token\n", encoding="utf-8")
    deploy = {
        "sandbox": {
            "ledger": str(tmp_path / "ledger.jsonl"),
            "providers": {
                "local": {
                    "type": "docker",
                    "env": {"BIO_TOOL_GATEWAY_URL": "http://172.17.0.1:9000"},
                    "env_from_file": {"BIO_TOOL_GATEWAY_TOKEN": str(tok_file)},
                }
            },
        }
    }
    wrapped = build_provider("local", deploy)
    assert wrapped.provider.network == "none"
    assert wrapped.provider.secret_env_keys == frozenset({"BIO_TOOL_GATEWAY_TOKEN"})
    assert wrapped.provider.env == {
        "BIO_TOOL_GATEWAY_URL": "http://172.17.0.1:9000",
        "BIO_TOOL_GATEWAY_TOKEN": "ephemeral-secret-token",
    }

    deploy["sandbox"]["providers"]["local"]["network"] = "ldm-bio-tools-net"
    wrapped_net = build_provider("local", deploy)
    assert wrapped_net.provider.network == "ldm-bio-tools-net"

    bad_net_deploy = {
        "sandbox": {"providers": {"local": {"type": "docker", "network": ""}}}
    }
    with pytest.raises(ValueError, match="network"):
        build_provider("local", bad_net_deploy)

    missing_deploy = {
        "sandbox": {
            "providers": {
                "local": {
                    "type": "docker",
                    "env_from_file": {"BIO_TOOL_GATEWAY_TOKEN": str(tmp_path / "missing.token")},
                }
            }
        }
    }
    with pytest.raises(FileNotFoundError):
        build_provider("local", missing_deploy)

    empty_file = tmp_path / "empty.token"
    empty_file.write_text("   \n", encoding="utf-8")
    empty_deploy = {
        "sandbox": {
            "providers": {
                "local": {
                    "type": "docker",
                    "env_from_file": {"BIO_TOOL_GATEWAY_TOKEN": str(empty_file)},
                }
            }
        }
    }
    with pytest.raises(ValueError, match="empty"):
        build_provider("local", empty_deploy)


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
