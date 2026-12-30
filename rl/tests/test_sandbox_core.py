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
from ldm_rl.sandbox.config import Execution, map_image, resolve_profile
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
    reply = response(11, error={"type": "timeout"})
    assert p.exec("sid", "sleep 61", timeout_sec=61).timed_out
    assert calls[-1][0] == "run-bg" and "--cancel-on-timeout" in calls[-1]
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
    with pytest.raises(FileNotFoundError):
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
    layout = {"user": user, "readonly": readonly, "egress": "open"}
    if user == "root" and readonly == "permissions":
        with pytest.raises(ValueError):
            module.apply(provider, "sid", layout=layout, workspace_seed=None, inputs=tmp_path)
        return
    assert module.apply(provider, "sid", layout=layout, workspace_seed=None, inputs=tmp_path) == layout
    assert len(commands) <= 2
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
    (response(5, error={"type": "not_found"}), FileNotFoundError),
    (response(7, error={"type": "api"}), SandboxError),
])
def test_read_stat_errors(monkeypatch, tmp_path, reply, exception):
    provider = DeltaCliSandbox()
    calls = iter([response(data={"size": 0, "digest_verified": False}), reply])
    monkeypatch.setattr(provider, "_call", lambda *a, **kw: next(calls))
    target = tmp_path / "target"
    target.touch()
    with pytest.raises(exception):
        provider.read("sid", "/path", target)
    assert target.exists() is (exception is not FileNotFoundError)


@pytest.mark.parametrize("error_type", ["sandbox_not_found", "not_found"])
def test_read_sandbox_gone_propagates(monkeypatch, tmp_path, error_type):
    provider = DeltaCliSandbox()
    monkeypatch.setattr(provider, "_call", lambda *a, **kw: response(5, error={"type": error_type}))
    with pytest.raises(SandboxGone):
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


def test_parallel_cleanup_kills_all_even_on_error():
    import threading

    from ldm_rl.sandbox.base import cleanup, register, reset_cleanup

    reset_cleanup()
    lock = threading.Lock()
    killed = []

    class _P:
        def kill(self, sid):
            if sid == "s2":
                raise RuntimeError("boom")
            with lock:
                killed.append(sid)

    p = _P()
    for sid in ("s1", "s2", "s3", "s4"):
        register(p, sid)
    try:
        cleanup()
        assert sorted(killed) == ["s1", "s3", "s4"]
    finally:
        reset_cleanup()


def test_atexit_cleanup_multi_sandbox_no_shutdown_error(tmp_path):
    out = tmp_path / "atexit.txt"
    script = (
        "import sys\n"
        "from ldm_rl.sandbox.base import register\n"
        "class P:\n"
        "    def kill(self, sid):\n"
        "        with open(sys.argv[1], 'a') as f: f.write(sid + '\\n')\n"
        "p = P()\n"
        "for sid in ('a1', 'a2', 'a3'):\n"
        "    register(p, sid)\n"
    )
    proc = subprocess.run([sys.executable, "-c", script, str(out)], capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, proc.stderr
    assert "RuntimeError" not in proc.stderr
    assert sorted(out.read_text(encoding="utf-8").splitlines()) == ["a1", "a2", "a3"]


def test_signal_cleanup_while_lock_held_and_duplicate_sigterm(tmp_path):
    out = tmp_path / "sig.txt"
    script = (
        "import os, signal, sys\n"
        "from ldm_rl.sandbox.base import _lock, register, unregister\n"
        "class P:\n"
        "    def kill(self, sid):\n"
        "        with open(sys.argv[1], 'a') as f: f.write(sid + '\\n')\n"
        "        unregister(self, sid)\n"
        "        if sid == 's1':\n"
        "            os.kill(os.getpid(), signal.SIGTERM)\n"
        "p = P()\n"
        "register(p, 's1')\n"
        "register(p, 's2')\n"
        "with _lock:\n"
        "    os.kill(os.getpid(), signal.SIGTERM)\n"
    )
    proc = subprocess.run([sys.executable, "-c", script, str(out)], capture_output=True, text=True, timeout=10)
    assert proc.returncode in (-signal.SIGTERM, 128 + signal.SIGTERM)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert "s1" in lines


def test_cleanup_retains_failed_entry_and_agent_command_isolates_python():
    from ldm_rl.sandbox.base import _live, cleanup, register, reset_cleanup

    reset_cleanup()
    killed = []

    class _P:
        def kill(self, sid):
            if sid == "s2":
                raise RuntimeError("busy")
            killed.append(sid)

    p = _P()
    register(p, "s1")
    register(p, "s2")
    try:
        cleanup(parallel=False)
        assert killed == ["s1"]
        assert (id(p), "s1") not in _live
        assert (id(p), "s2") in _live
    finally:
        reset_cleanup()

    cmd = agent_command({"user": "ldmagent"}, "echo hi", cwd="/workspace", env={"PATH": "/usr/bin"}, env_file="/ldm/guest_env.json")
    assert cmd.startswith("{ cd / && ")
    assert "-I -S -c" in cmd
    assert "-u PYTHONPATH" in cmd


def test_ledger_reconcile_persists_create_before_reconciled(tmp_path, monkeypatch):
    """H04: crashing between _on_reconciled ledger appends must leave new_sid tracked for reap()."""
    from ldm_rl.sandbox import ledger as ledger_mod
    from ldm_rl.sandbox.base import unregister
    from ldm_rl.sandbox.docker import DockerSandbox
    from ldm_rl.sandbox.ledger import LedgerProvider

    class _FakeDocker(DockerSandbox):
        def create(self, spec, *, _on_pending=None, _on_reconciled=None):
            if callable(_on_pending):
                _on_pending("ldmsb-pending-1")
            if callable(_on_reconciled):
                _on_reconciled("ldmsb-pending-1", "cid-live-1")
            return "cid-live-1"

        def kill(self, sid):
            killed.append(sid)

    killed = []
    # Normal path: create event must precede reconciled event.
    ledger_ok = tmp_path / "ok.jsonl"
    lp_ok = LedgerProvider(_FakeDocker(), "docker", ledger_ok)
    sid = lp_ok.create(SandboxSpec("img:v1", 1, "1Gi"))
    unregister(lp_ok, sid)
    events = [json.loads(ln)["event"] for ln in ledger_ok.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert events == ["pending", "create", "reconciled"]

    # Crash simulation: fail on the second append inside _on_reconciled (the "reconciled" write).
    ledger_crash = tmp_path / "crash.jsonl"
    orig_append = ledger_mod.append

    def crash_on_reconciled(ledger, event, sandbox_id, provider, **kw):
        if event == "reconciled":
            raise RuntimeError("simulated crash after create append")
        return orig_append(ledger, event, sandbox_id, provider, pid=99999999, **kw)

    monkeypatch.setattr(ledger_mod, "append", crash_on_reconciled)
    lp_crash = LedgerProvider(_FakeDocker(), "docker", ledger_crash)
    with pytest.raises(RuntimeError, match="simulated crash after create append"):
        lp_crash.create(SandboxSpec("img:v1", 1, "1Gi"))

    monkeypatch.setattr(ledger_mod, "append", orig_append)
    reaped = reap(ledger_crash, {"docker": SimpleNamespace(kill=killed.append)})
    assert "cid-live-1" in reaped
    assert "cid-live-1" in killed
