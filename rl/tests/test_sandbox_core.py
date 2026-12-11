import json
import os
import shlex
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ldm_rl.providers.config import load_deploy
from ldm_rl.sandbox.base import (
    ExecResult,
    SandboxCreateError,
    SandboxError,
    SandboxGone,
    SandboxSpec,
    SandboxTransferError,
    SandboxUnknownState,
)
from ldm_rl.sandbox.config import Execution, map_image, resolve_layout, resolve_profile
from ldm_rl.sandbox.delta import DeltaCliSandbox
from ldm_rl.sandbox.layout import agent_command, capture_env
from ldm_rl.sandbox.ledger import append, reap
from ldm_rl.sandbox.transfer import platform_exclude_dirs


def response(rc=0, data=None, error=None):
    return rc, {"ok": rc == 0, "data": data or {}, "error": error or {}}


def test_create_retry_and_quota(monkeypatch):
    p = DeltaCliSandbox()
    calls = []
    replies = iter([response(7, error={"details": {"retryable": True}}), response(data={"sandbox_id": "sid"})])
    monkeypatch.setattr(p, "_call", lambda args, **kw: (calls.append(args), next(replies))[1])
    assert p.create(SandboxSpec("image", 2, "4Gi")) == "sid"
    assert calls[0] == calls[1]
    assert "--shared-workspace=false" in calls[0]
    assert calls[0][calls[0].index("--idempotency-key") + 1]
    monkeypatch.setattr(p, "_call", lambda *a, **k: response(7, error={"code": "TIER_DENIED", "details": {"retryable": True}}))
    with pytest.raises(SandboxCreateError) as exc:
        p.create(SandboxSpec("image", 2, "4Gi"))
    assert not exc.value.retryable
    from ldm_rl.sandbox.base import unregister
    unregister(p, "sid")


def test_exec_results(monkeypatch, tmp_path):
    p = DeltaCliSandbox()
    calls = []
    reply = response(data={"result_summary": {"rc": 42, "out": 1, "err": 0}})
    def call(args, **kwargs):
        calls.append(args)
        return reply
    monkeypatch.setattr(p, "_call", call)
    monkeypatch.setattr(p, "read", lambda sid, path, target: target.write_bytes(b"x"))
    result = p.exec("sid", "exit 42", timeout_sec=3)
    assert (result.exit_code, result.stdout) == (42, b"x")
    assert "--log-file" not in calls[0]
    reply = response(8, data={"exit_code": -1}, error={"type": "command_failed"})
    result = p.exec("sid", "sleep 3", timeout_sec=3)
    assert result.timed_out and result.exit_code is None and result.stdout == b"x"
    bg_replies = iter([
        response(data={"execution_id": "exec-61"}),
        response(data={"finished": True, "exit_code": -1, "status": "timeout"}),
    ])
    def bg_call(args, **kwargs):
        calls.append(args)
        return next(bg_replies)
    monkeypatch.setattr(p, "_call", bg_call)
    assert p.exec("sid", "sleep 61", timeout_sec=61).timed_out
    assert calls[-2][0] == "run-bg" and "--wait" not in calls[-2]
    assert calls[-1][0] == "logs"
    monkeypatch.setattr(p, "_call", call)
    reply = response(13, error={"type": "unknown_execution_state"})
    with pytest.raises(SandboxUnknownState):
        p.exec("sid", "true", timeout_sec=1)
    reply = response(8, data={"exit_code": 3}, error={"type": "command_failed"})
    with pytest.raises(SandboxError):
        p.exec("sid", "true", timeout_sec=1)


def test_read_retry_missing_and_kill(monkeypatch, tmp_path):
    p = DeltaCliSandbox()
    replies = iter([response(12), response(12), response(data={"size": 0, "digest_verified": False}),
                    response(5, error={"type": "not_found"})])
    calls = []
    def call(args, **kwargs):
        calls.append(args)
        if args[0] == "read":
            Path(args[-1]).touch()
        return next(replies)
    monkeypatch.setattr(p, "_call", call)
    target = tmp_path / "missing"
    with pytest.raises(SandboxTransferError):
        p.read("sid", "/missing", target)
    assert not target.exists() and [x[0] for x in calls] == ["read", "read", "read", "stat"]
    for data in ({"reason": "already_gone"}, {"already_gone": True}, {"error_code": "sandbox_already_gone"}):
        monkeypatch.setattr(p, "_call", lambda *a, **k: response(data=data))
        p.kill("sid")


def test_config_layout_and_ledger(tmp_path):
    path = tmp_path / "deploy.yaml"
    path.write_text('data_root: /x\nscheduler: {backend: {type: local_docker}}\nvalue: "{data_root}/a"\n')
    assert load_deploy(path) == {"data_root": "/x", "scheduler": {"backend": {"type": "local_docker"}}, "value": "/x/a"}
    assert Execution().episode == "harbor"
    deploy = {"sandbox": {"profiles": {"a": {"provider": "p"}}, "images": {"p": {"a": "b"}}}}
    assert resolve_profile("a", deploy) == {"provider": "p"}
    assert map_image("a", "p", deploy) == "b"
    assert platform_exclude_dirs("/workspace/123/sid") == ("./delta_logs", "./123")
    assert platform_exclude_dirs("/other") == ("./delta_logs",)
    assert "env -i" in agent_command({"user": "root"}, "true", cwd="/workspace", env={"X": "v"})
    non_root_cmd = agent_command({"user": "ldmagent"}, "true", cwd="/workspace", env=None)
    assert "setpriv" in non_root_cmd and "--init-groups" in non_root_cmd and "su -s" not in non_root_cmd
    ledger = tmp_path / "ledger"
    append(ledger, "create", "dead", "p", pid=99999999)
    append(ledger, "create", "alive", "p", pid=os.getpid())
    append(ledger, "create", "gone", "p", pid=99999999)
    append(ledger, "kill", "gone", "p", pid=99999999)
    killed = []
    assert reap(ledger, {"p": SimpleNamespace(kill=killed.append)}) == ["dead"]
    assert killed == ["dead"]


def test_signal_cleanup(tmp_path):
    output = tmp_path / "cleaned"
    script = '''import os, signal, sys\nfrom ldm_rl.sandbox.base import register\nclass P:\n def kill(self, sid):\n  with open(sys.argv[1], "a") as f: f.write(sid)\np=P()\nregister(p, "one")\nregister(p, "two")\nos.kill(os.getpid(), signal.SIGTERM)\n'''
    proc = subprocess.run([sys.executable, "-c", script, str(output)], check=False)
    assert proc.returncode == -signal.SIGTERM
    assert set((output.read_text()[:3], output.read_text()[3:])) == {"one", "two"}


def test_recorded_provider_lifecycle(tmp_path):
    from ldm_rl.sandbox.fake import FakeSandboxProvider
    from ldm_rl.sandbox.ledger import LedgerProvider

    path = tmp_path / "ledger"
    provider = LedgerProvider(FakeSandboxProvider(), "fake", path)
    sid = provider.create(SandboxSpec("image", 1, "1Gi"))
    provider.kill(sid)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [item["event"] for item in records] == ["create", "kill"]
    assert records[0]["key"] == records[1]["key"] and records[0]["key"]
    assert records[0]["sandbox_id"] == sid


@pytest.mark.parametrize("user,readonly", [("root", "bind_mount"), ("agent", "bind_mount"),
                                         ("root", "permissions"), ("agent", "permissions")])
def test_layout_commands(monkeypatch, tmp_path, user, readonly):
    from ldm_rl.sandbox import layout as module

    commands = []
    provider = SimpleNamespace(
        exec=lambda sid, command, **kw: (commands.append(command) or ExecResult(0, b"", b"", False, 0)),
        working_dir=lambda sid: "/workspace/123/sid",
    )
    monkeypatch.setattr(module, "put_tree", lambda *a, **kw: None)
    layout = {"user": user, "readonly": readonly, "egress": "open", "hide_platform_dirs": False}
    if user == "root" and readonly == "permissions":
        with pytest.raises(ValueError):
            module.apply(provider, "sid", layout=layout, workspace_seed=None, inputs=tmp_path)
        return
    kwargs = {"read_only_dirs": ()} if (user == "root" and readonly == "bind_mount") else {}
    assert module.apply(provider, "sid", layout=layout, workspace_seed=None, inputs=tmp_path, **kwargs) == layout
    script = "\n".join(commands)
    if readonly == "permissions":
        assert "chmod -R u+rwX /workspace" in script and "chmod -R a+rX,a-w" in script
        assert "chown root:root /workspace && chmod 1777 /workspace" in script
        assert "/workspace/123" in script and "/workspace/delta_logs" in script
    else:
        assert "mount -o remount,bind,ro" in script
    if user != "root":
        assert "useradd" in script



def test_capture_env_excludes_transient_shell_variables():
    environment = {"SHLVL": "4", "PWD": "/workspace", "OLDPWD": "/tmp", "_": "/bin/bash",
                   "PATH": "/usr/bin", "HOME": "/home/agent", "KEEP": "value"}
    provider = SimpleNamespace(exec=lambda *a, **kw: ExecResult(
        0, json.dumps(environment).encode(), b"", False, 0))
    assert capture_env(provider, "sid", {"user": "root"}) == {
        "PATH": "/usr/bin", "HOME": "/home/agent", "KEEP": "value"}

def test_agent_environment_replaced():
    command = agent_command({"user": "root"}, "printf '%s' \"${FOO-unset}:${BAR-unset}\"", cwd="/", env={"FOO": "yes"})
    env = dict(os.environ, BAR="inherited")
    result = subprocess.run(["bash", "-c", command], capture_output=True, env=env, check=True)
    assert result.stdout == b"yes:unset"


def test_agent_command_does_not_run_after_cd_failure(tmp_path):
    marker = tmp_path / "executed"
    command = agent_command({"user": "root"}, f"unset SHLVL; touch {shlex.quote(str(marker))}",
                            cwd=str(tmp_path / "missing"), env=None)
    result = subprocess.run(["bash", "-c", command], capture_output=True, check=False)
    assert result.returncode != 0
    assert not marker.exists()


@pytest.mark.parametrize("setting", [{"egress": "gateway_only"}, {"hide_platform_dirs": True}])
def test_unsupported_layout_rejected(tmp_path, setting):
    from ldm_rl.sandbox.layout import apply

    with pytest.raises(ValueError):
        apply(None, "sid", layout=setting, workspace_seed=None, inputs=tmp_path)


@pytest.mark.parametrize("exc", [FileNotFoundError, SandboxGone, SandboxTransferError])
@pytest.mark.parametrize("stream", ["out", "err"])
def test_exec_does_not_hide_output_read_failure(monkeypatch, exc, stream):
    provider = DeltaCliSandbox()
    summary = {"rc": 0, "out": 0, "err": 0, stream: 4}
    monkeypatch.setattr(provider, "_call", lambda *a, **kw: response(data={"result_summary": summary}))
    def fail(*args):
        raise exc("output unavailable")
    monkeypatch.setattr(provider, "read", fail)
    with pytest.raises(exc):
        provider.exec("sid", "echo x", timeout_sec=2)


def test_timeout_missing_output_only(monkeypatch):
    provider = DeltaCliSandbox()
    monkeypatch.setattr(provider, "_call", lambda *a, **kw: response(11, error={"type": "timeout"}))
    def missing(*args):
        raise FileNotFoundError("missing")
    monkeypatch.setattr(provider, "read", missing)
    assert provider.exec("sid", "sleep 2", timeout_sec=2).timed_out
    def gone(*args):
        raise SandboxGone("gone")
    monkeypatch.setattr(provider, "read", gone)
    with pytest.raises(SandboxGone):
        provider.exec("sid", "sleep 2", timeout_sec=2)


@pytest.mark.parametrize("reply,exception", [
    (response(13, error={"type": "unknown_execution_state"}), SandboxUnknownState),
    (response(5, error={"type": "sandbox_not_found"}), SandboxGone),
    (response(5, error={"type": "not_found", "code": "sandbox_not_found"}), SandboxGone),
    (response(5, error={"type": "not_found"}), SandboxTransferError),
    (response(7, error={"type": "api"}), SandboxError),
])
def test_read_stat_errors(monkeypatch, tmp_path, reply, exception):
    provider = DeltaCliSandbox()
    calls = iter([response(data={"size": 0, "digest_verified": False}), reply])
    monkeypatch.setattr(provider, "_call", lambda *a, **kw: next(calls))
    target = tmp_path / "target"
    target.write_bytes(b"prior")
    with pytest.raises(exception):
        provider.read("sid", "/path", target)
    assert target.read_bytes() == b"prior"


@pytest.mark.parametrize("error", [
    {"type": "sandbox_not_found"},
    {"type": "not_found", "code": "sandbox_not_found"},
    {"type": "not_found", "message": "sandbox sid not found"},
])
def test_read_sandbox_gone_propagates(monkeypatch, tmp_path, error):
    provider = DeltaCliSandbox()
    monkeypatch.setattr(provider, "_call", lambda *a, **kw: response(5, error=error))
    with pytest.raises(SandboxGone):
        provider.read("sid", "/path", tmp_path / "target")


def test_read_missing_file_raises_file_not_found(monkeypatch, tmp_path):
    provider = DeltaCliSandbox()
    monkeypatch.setattr(provider, "_call", lambda *a, **kw: response(5, error={"type": "not_found"}))
    with pytest.raises(FileNotFoundError):
        provider.read("sid", "/path", tmp_path / "target")


def test_signal_cleanup_with_worker_registration(tmp_path):
    output = tmp_path / "cleaned"
    script = '''import os, signal, sys, threading
from ldm_rl.sandbox.base import register, reset_cleanup, install_cleanup, _signal_handler
assert signal.getsignal(signal.SIGTERM) is _signal_handler
reset_cleanup()
install_cleanup()
handler = signal.getsignal(signal.SIGTERM)
install_cleanup()
assert signal.getsignal(signal.SIGTERM) is handler
class P:
 def kill(self, sid):
  with open(sys.argv[1], "a") as f: f.write(sid)
p = P()
t = threading.Thread(target=register, args=(p, "worker"))
t.start()
t.join()
os.kill(os.getpid(), signal.SIGTERM)
'''
    proc = subprocess.run([sys.executable, "-c", script, str(output)], check=False)
    assert proc.returncode == -signal.SIGTERM
    assert output.read_text() == "worker"


def test_permissions_layout_converts_private_file_modes(tmp_path, monkeypatch):
    import getpass

    from ldm_rl.sandbox.fake import FakeSandboxProvider
    from ldm_rl.sandbox.layout import apply

    user = getpass.getuser()
    if user == "root":
        pytest.skip("requires a non-root test user")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    chown = bin_dir / "chown"
    chown.write_text("#!/bin/sh\nexit 0\n")
    chown.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "state.json").write_text("state")
    (inputs / "state.json").chmod(0o600)
    seed = tmp_path / "seed"
    (seed / ".ldm-resources").mkdir(parents=True)
    (seed / ".ldm-resources/history.json").write_text("history")
    (seed / ".ldm-resources/history.json").chmod(0o600)
    (seed / "writable").write_text("workspace")
    (seed / "writable").chmod(0o400)
    provider = FakeSandboxProvider()
    sid = provider.create(SandboxSpec("fake", 1, "1Gi"))
    try:
        apply(provider, sid, layout={"user": user, "readonly": "permissions", "egress": "open"},
              workspace_seed=seed, inputs=inputs)
        workspace = provider.root / sid / "workspace"
        assert (workspace / "inputs/state.json").stat().st_mode & 0o777 == 0o444
        assert (workspace / ".ldm-resources/history.json").stat().st_mode & 0o777 == 0o444
        assert (workspace / "writable").stat().st_mode & 0o600 == 0o600
        assert (workspace.stat().st_mode & 0o7777) == 0o1777
    finally:
        subprocess.run(["chmod", "-R", "u+w", str(provider.root / sid)], check=True)
        provider.kill(sid)


@pytest.mark.parametrize("configured,wrapped", [(None, True), (False, False), ("", False), ("custom", True)])
def test_build_provider_ledger_defaults_and_opt_out(tmp_path, monkeypatch, configured, wrapped):
    from ldm_rl.sandbox import config
    from ldm_rl.sandbox.fake import FakeSandboxProvider
    from ldm_rl.sandbox.ledger import LedgerProvider

    monkeypatch.setattr(config, "DockerSandbox", lambda **kwargs: FakeSandboxProvider())
    sandbox = {"providers": {"p": {"type": "docker"}}}
    if configured is not None:
        sandbox["ledger"] = str(tmp_path / configured) if configured else configured
    deploy = {"data_root": str(tmp_path), "sandbox": sandbox}
    provider = config.build_provider("p", deploy)
    assert isinstance(provider, LedgerProvider) is wrapped
    if wrapped:
        path = Path(provider.ledger)
        assert path == (tmp_path / configured if configured else tmp_path / "sandbox/ledger.jsonl")
        sid = provider.create(SandboxSpec("image", 1, "1Gi"))
        records = [json.loads(line) for line in path.read_text().splitlines()]
        assert records[0]["event"] == "create" and records[0]["sandbox_id"] == sid
        provider.kill(sid)
    assert not isinstance(config.build_provider("p", {"sandbox": {"providers": {"p": {"type": "docker"}}}}),
                          LedgerProvider)


def test_reap_is_host_scoped_and_legacy_compatible(tmp_path, monkeypatch):
    import socket

    ledger = tmp_path / "ledger"
    monkeypatch.setattr(socket, "gethostname", lambda: "machine-a")
    monkeypatch.delenv("OPENSANDBOX_ID", raising=False)
    append(ledger, "create", "local", "p", pid=99999999)
    monkeypatch.setenv("OPENSANDBOX_ID", "container-b")
    append(ledger, "create", "remote", "p", pid=99999999)
    monkeypatch.setenv("OPENSANDBOX_ID", "container-a")
    append(ledger, "create", "container-local", "p", pid=99999999)
    with ledger.open("a") as stream:
        stream.write(json.dumps({"event": "create", "sandbox_id": "legacy", "provider": "p", "pid": 99999999}) + "\n")
    killed = []
    providers = {"p": SimpleNamespace(kill=killed.append)}
    assert reap(ledger, providers) == ["container-local", "legacy"]
    assert reap(ledger, providers, all_hosts=True) == ["local", "remote"]
    assert killed == ["container-local", "legacy", "local", "remote"]
    assert json.loads(ledger.read_text().splitlines()[0])["host"] == "machine-a"


def test_sandbox_module_aliases_share_identity_and_monkeypatching(monkeypatch, tmp_path):
    import importlib

    for name in ("base", "delta", "docker", "fake", "layout", "ledger", "transfer"):
        rl_mod = importlib.import_module(f"ldm_rl.sandbox.{name}")
        tts_mod = importlib.import_module(f"ldm_tts.sandbox.{name}")
        assert rl_mod is tts_mod
        assert sys.modules[f"ldm_rl.sandbox.{name}"] is tts_mod

    import ldm_tts.sandbox.base as tts_base
    import ldm_tts.sandbox.delta as tts_delta

    import ldm_rl.sandbox.base as rl_base

    assert rl_base._signal_handler is tts_base._signal_handler

    sentinel = lambda _sec: None
    monkeypatch.setattr("ldm_rl.sandbox.delta.time.sleep", sentinel)
    assert tts_delta.time.sleep is sentinel

    put_calls = []
    monkeypatch.setattr("ldm_rl.sandbox.layout.put_tree", lambda *a, **kw: put_calls.append(a))
    provider = SimpleNamespace(
        exec=lambda sid, command, **kw: ExecResult(0, b"", b"", False, 0.0),
        working_dir=lambda sid: "/workspace",
    )
    from ldm_rl.sandbox.layout import apply

    apply(
        provider,
        "sid",
        layout={"user": "ldmagent", "readonly": "permissions", "egress": "open", "hide_platform_dirs": False},
        workspace_seed=None,
        inputs=tmp_path,
    )
    assert len(put_calls) == 1


def test_resolve_layout_defaults_overrides_and_validation(tmp_path):
    from ldm_rl.sandbox.fake import FakeSandboxProvider
    from ldm_rl.sandbox.layout import apply
    from ldm_rl.sandbox.ledger import LedgerProvider

    expected_delta = {
        "user": "ldmagent",
        "readonly": "permissions",
        "egress": "open",
        "hide_platform_dirs": False,
    }
    expected_docker = {
        "user": "root",
        "readonly": "bind_mount",
        "egress": "open",
        "hide_platform_dirs": False,
    }

    deploy = {
        "sandbox": {
            "providers": {
                "cloud": {"type": "delta_cli"},
                "local": {"type": "docker"},
            },
            "profiles": {
                "cloud-cpu": {"provider": "cloud"},
                "cloud-custom": {"provider": "cloud", "layout": {"user": "runner"}},
            },
        }
    }
    assert resolve_layout(deploy, "cloud") == expected_delta
    assert resolve_layout(deploy, "local") == expected_docker
    assert resolve_layout({}) == expected_docker
    assert resolve_layout(deploy, profile_name="cloud-cpu") == expected_delta
    assert resolve_layout(deploy, profile_name="cloud-custom") == {**expected_delta, "user": "runner"}

    # Provider instance fallback (including LedgerProvider wrapper) when provider_name is absent.
    delta_obj = DeltaCliSandbox()
    wrapped_delta = LedgerProvider(delta_obj, "ad-hoc", tmp_path / "ledger.jsonl")
    assert resolve_layout({}, provider=delta_obj) == expected_delta
    assert resolve_layout({}, provider=wrapped_delta) == expected_delta

    # Reloading ldm_rl.sandbox.delta keeps instance-based DeltaCliSandbox detection working.
    import importlib

    import ldm_rl.sandbox.delta as delta_mod

    reloaded = importlib.reload(delta_mod)
    assert reloaded is sys.modules["ldm_tts.sandbox.delta"]
    assert resolve_layout({}, provider=reloaded.DeltaCliSandbox()) == expected_delta

    # Sandbox layout + profile_layout overlay fills missing hide_platform_dirs consistently.
    deploy_partial = {
        "sandbox": {
            "providers": {"local": {"type": "docker"}},
            "layout": {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
        }
    }
    resolved = resolve_layout(deploy_partial, "local")
    assert resolved == expected_delta
    assert resolve_layout(deploy_partial, "local", profile_layout={"user": "worker"}) == {
        **expected_delta,
        "user": "worker",
    }

    # Resolved layout matches shared TaskLayout.apply() return value verbatim (no resume drift).
    fake = FakeSandboxProvider()
    try:
        sid = fake.create(SandboxSpec("fake", 1, "1Gi"))
        applied = apply(fake, sid, layout=resolved, workspace_seed=None, inputs=tmp_path)
        assert applied == resolved
    finally:
        fake.close()

    # Invalid settings are rejected consistently.
    for bad_layout in (
        {"egress": "gateway_only"},
        {"hide_platform_dirs": True},
        {"readonly": "magic"},
        {"user": ""},
        {"user": "root", "readonly": "permissions"},
    ):
        with pytest.raises(ValueError):
            resolve_layout({"sandbox": {"layout": bad_layout}})
