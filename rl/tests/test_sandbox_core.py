import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ldm_rl.providers.config import load_deploy
from ldm_rl.sandbox.base import SandboxCreateError, SandboxError, SandboxSpec, SandboxUnknownState
from ldm_rl.sandbox.config import Execution, map_image, resolve_profile
from ldm_rl.sandbox.delta import DeltaCliSandbox
from ldm_rl.sandbox.layout import agent_command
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
