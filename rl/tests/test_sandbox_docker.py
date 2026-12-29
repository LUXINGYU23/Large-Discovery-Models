import os
import subprocess
import threading
import time

import pytest

from ldm_rl.sandbox.base import SandboxCreateError, SandboxError, SandboxSpec, unregister
from ldm_rl.sandbox.config import assert_provider_allows_case, build_provider
from ldm_rl.sandbox.docker import GUEST_ENV_FILE, DockerSandbox
from ldm_rl.sandbox.layout import agent_command, apply
from ldm_rl.sandbox.transfer import get_tree, put_tree


def test_docker_sandbox_env_network_and_validation(monkeypatch):
    seen = []

    def fake_run(cmd, capture_output=True, timeout=None, check=False):
        seen.append((cmd, timeout))
        return subprocess.CompletedProcess(cmd, 0, stdout=b"cid123\n", stderr=b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    secret = "tok-super-secret-xyz"
    # Default is strictly offline (--network none), keeps env out of docker run argv, and rejects expose().
    offline = DockerSandbox(
        env={"FOO": "bar", "BIO_TOOL_GATEWAY_URL": "http://172.17.0.1:9000", "BIO_TOOL_GATEWAY_TOKEN": secret},
        secret_env_keys=("BIO_TOOL_GATEWAY_TOKEN",),
    )
    custom = DockerSandbox(network="ldm-bio-tools-net")
    try:
        sid = offline.create(SandboxSpec("bio-agent:v2", 2, "4Gi"))
        assert sid == "cid123"
        run_cmd, _ = seen[0]
        assert run_cmd[run_cmd.index("--network") + 1] == "none"
        assert "-e" not in run_cmd
        assert secret not in " ".join(map(str, run_cmd))
        assert offline.guest_env_file() == GUEST_ENV_FILE
        # /ldm/guest_env.json provisioned via mkdir -> cp -> chown/chmod 0600
        assert any("cp" in c and f"cid123:{GUEST_ENV_FILE}" in c for c, _ in seen[1:])
        assert any("chmod 0600" in " ".join(map(str, c)) for c, _ in seen[1:])
        with pytest.raises(SandboxError, match="network='none'"):
            offline.expose(sid, 8080)

        # Custom internal Docker network passes through cleanly.
        custom.create(SandboxSpec("bio-agent:v2", 2, "4Gi"))
        cmd2, _ = next((c, t) for c, t in seen[1:] if c[:2] == ["docker", "run"])
        assert cmd2[cmd2.index("--network") + 1] == "ldm-bio-tools-net"

        # Timeout on docker run must NOT leak argv/secret, attempts rm -f <cname>, and keeps cname registered if rm fails.
        from ldm_rl.sandbox.base import _live
        rm_targets = []

        def fake_timeout_and_fail_rm(cmd, capture_output=True, timeout=None, check=False):
            if cmd[:2] == ["docker", "run"]:
                raise subprocess.TimeoutExpired(cmd=["docker", "run", secret], timeout=timeout or 1)
            if cmd[:3] == ["docker", "rm", "-f"]:
                rm_targets.append(cmd[3])
                return subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"daemon busy")
            return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

        monkeypatch.setattr(subprocess, "run", fake_timeout_and_fail_rm)
        with pytest.raises(SandboxCreateError) as exc_info:
            offline.create(SandboxSpec("bio-agent:v2", 2, "4Gi", ready_timeout_sec=5))
        assert secret not in str(exc_info.value)
        assert "timed out" in str(exc_info.value)
        assert len(rm_targets) == 1 and rm_targets[0].startswith("ldmsb-")
        assert (id(offline), rm_targets[0]) in _live
        unregister(offline, rm_targets[0])

        # kill() always passes a timeout and retains sid in _live on non-missing failure.
        seen.clear()
        monkeypatch.setattr(
            subprocess, "run",
            lambda cmd, capture_output=True, timeout=None, check=False: subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"daemon unreachable"),
        )
        register_sid = "cid-sticky"
        from ldm_rl.sandbox.base import register
        register(offline, register_sid)
        with pytest.raises(SandboxError, match="daemon unreachable"):
            offline.kill(register_sid)
        assert (id(offline), register_sid) in _live
        unregister(offline, register_sid)

        monkeypatch.setattr(subprocess, "run", fake_run)
        offline.kill(sid)
        assert seen[0][0][:3] == ["docker", "rm", "-f"]
        assert seen[0][1] == 30
    finally:
        unregister(offline, "cid123")
        unregister(custom, "cid123")

    for bad_env in (
        {"BAD=KEY": "1"},
        {"BAD KEY": "1"},
        {"BAD\nKEY": "1"},
        {"VALID_NAME\n": "1"},
        {"1BAD": "1"},
        {"": "1"},
        {"K": "a\x00b"},
        ["not-a-dict"],
    ):
        with pytest.raises(ValueError):
            DockerSandbox(env=bad_env)
    for bad_net in ("", "--host", "my net", "net\x00a", None):
        with pytest.raises(ValueError):
            DockerSandbox(network=bad_net)


def test_build_provider_docker_network_and_env_from_file(tmp_path, monkeypatch):
    tok_file = tmp_path / "gw.token"
    tok_file.write_text("  spaced-secret-token  \r\n", encoding="utf-8")
    deploy = {
        "sandbox": {
            "ledger": str(tmp_path / "ledger.jsonl"),
            "providers": {
                "local": {
                    "type": "docker",
                    "env": {"BIO_TOOL_GATEWAY_URL": "http://172.17.0.1:9000"},
                    "env_from_file": {"BIO_TOOL_GATEWAY_TOKEN": str(tok_file)},
                    "allowed_tool_profiles": ["tools-design-v1"],
                }
            },
        }
    }
    wrapped = build_provider("local", deploy)
    assert wrapped.provider.network == "none"
    assert wrapped.provider.secret_env_keys == frozenset({"BIO_TOOL_GATEWAY_TOKEN"})
    assert wrapped.provider.env == {
        "BIO_TOOL_GATEWAY_URL": "http://172.17.0.1:9000",
        "BIO_TOOL_GATEWAY_TOKEN": "  spaced-secret-token  ",
    }
    assert wrapped.provider.allowed_tool_profiles == frozenset({"tools-design-v1"})

    # assert_provider_allows_case blocks base profile, untagged metadata={}, and permits tools-design-v1
    with pytest.raises(ValueError, match="allowed_tool_profiles|design-tool"):
        assert_provider_allows_case(wrapped, {"metadata": {"tool_profile": "tools-a-v1-base", "task_family": "M"}}, provider_name="local")
    with pytest.raises(ValueError, match="allowed_tool_profiles|design-tool"):
        assert_provider_allows_case(wrapped, {"metadata": {}}, provider_name="local")
    assert_provider_allows_case(wrapped, {"metadata": {"tool_profile": "tools-design-v1", "task_family": "M"}}, provider_name="local")
    # Even without allowed_tool_profiles, design env fails closed on untagged cases (H16).
    no_allow = DockerSandbox(
        env={"BIO_TOOL_GATEWAY_URL": "http://172.17.0.1:9000", "BIO_TOOL_GATEWAY_TOKEN": "tok"},
        secret_env_keys=("BIO_TOOL_GATEWAY_TOKEN",),
    )
    with pytest.raises(ValueError, match="tools-design-v1"):
        assert_provider_allows_case(no_allow, {"metadata": {}}, provider_name="design_no_allow")
    # Bidirectional guard: tools-design-v1 rejected on base Docker provider missing BIO_TOOL_GATEWAY_URL (M10).
    base_docker = DockerSandbox(network="ldm-bio-net")
    with pytest.raises(ValueError, match="BIO_TOOL_GATEWAY_URL"):
        assert_provider_allows_case(base_docker, {"metadata": {"tool_profile": "tools-design-v1"}}, provider_name="base_docker")

    # Deleting token file breaks normal build_provider, but load_env=False and reap_sandboxes succeed.
    from ldm_rl.sandbox.ledger import append
    from ldm_rl.scheduler.backend import reap_sandboxes
    tok_file.unlink()
    reaped = []
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, capture_output=True, timeout=None, check=False: (reaped.append(cmd), subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b""))[1],
    )
    append(tmp_path / "ledger.jsonl", "create", "orphan-cid", "local", pid=99999999)
    assert build_provider("local", deploy, load_env=False).provider.env == {}
    assert reap_sandboxes(deploy) == ["orphan-cid"]
    assert any(c[:3] == ["docker", "rm", "-f"] and "orphan-cid" in c for c in reaped)

    deploy["sandbox"]["providers"]["local"]["network"] = "ldm-bio-tools-net"
    tok_file.write_text("ephemeral-secret-token\n", encoding="utf-8")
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


def test_ledger_provider_docker_pending_survives_failed_create_and_reaps(tmp_path, monkeypatch):
    from ldm_rl.sandbox.ledger import LedgerProvider, reap
    from ldm_rl.sandbox.base import unregister

    ledger = tmp_path / "ledger.jsonl"
    dp = DockerSandbox(env={"FOO": "bar"})
    lp = LedgerProvider(dp, "docker", ledger, owner="test")

    def fail_env_and_rm(cmd, capture_output=True, timeout=None, check=False):
        if cmd[:2] == ["docker", "run"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=b"cid-pending-999\n", stderr=b"")
        if cmd[:2] == ["docker", "exec"]:
            return subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"exec failed")
        if cmd[:3] == ["docker", "rm", "-f"]:
            return subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"daemon down")
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(subprocess, "run", fail_env_and_rm)
    try:
        with pytest.raises(SandboxCreateError):
            lp.create(SandboxSpec("bio-agent:v2", 2, "4Gi"))
        # Rewrite pid in ledger to a dead PID and verify reap() discovers and kills cid-pending-999.
        rows = [line for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
        patched = []
        import json
        for line in rows:
            ev = json.loads(line)
            ev["pid"] = 99999999
            patched.append(json.dumps(ev))
        ledger.write_text("\n".join(patched) + "\n", encoding="utf-8")
        killed = []
        assert "cid-pending-999" in reap(ledger, {"docker": type("P", (), {"kill": lambda self, sid: killed.append(sid)})()})
        assert "cid-pending-999" in killed
    finally:
        unregister(dp, "cid-pending-999")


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
