import json
import os
import threading
import time

import pytest

from ldm_rl.sandbox.base import (
    SandboxError,
    SandboxSpec,
    SandboxTransferError,
    SandboxUnknownState,
    unregister,
)
from ldm_rl.sandbox.delta import DeltaCliSandbox


@pytest.fixture
def cli(tmp_path):
    script = tmp_path / "delta-cli"
    script.write_text('''#!/usr/bin/env python3
import json, os, pathlib, sys, time
args = sys.argv[1:]
root = pathlib.Path(os.environ["FAKE_ROOT"])
with (root / "calls").open("a") as f:
    f.write(json.dumps(args) + "\\n")
command = args[1]
mode = os.environ.get("FAKE_MODE", "ok")
rc, data, error = 0, {}, {}
if command == "create":
    data = {"sandbox_id": "fake-id"}
elif command == "run":
    if mode == "unknown":
        rc, error = 13, {"type": "unknown_execution_state"}
    elif mode == "failure":
        rc, error, data = 8, {"type": "command_failed"}, {"exit_code": 2}
    elif mode == "sync_timeout":
        rc, error, data = 8, {"type": "command_failed"}, {"exit_code": -1}
    else:
        data = {"result_summary": {"rc": 23, "out": 4, "err": 0}}
elif command == "run-bg":
    if "--wait" not in args:
        data = {"execution_id": "exec-fake-1"}
    elif mode == "bg_timeout":
        rc, error = 11, {"type": "timeout"}
    else:
        data = {"result_summary": {"rc": 23, "out": 4, "err": 0}}
elif command == "logs":
    if "--stream" in args:
        if mode == "cancel":
            (root / "pid").write_text(str(os.getpid()))
            print('data: {"type":"init","execution_id":"exec-fake-1"}', flush=True)
            time.sleep(60)
        else:
            print('data: {"type":"init","execution_id":"exec-fake-1"}', flush=True)
            payload = json.dumps({"type": "stdout", "text": json.dumps({"rc": 23, "out": 4, "err": 0}) + "\\n"})
            print("data: " + payload, flush=True)
            print('data: {"type":"complete","finished":true,"exit_code":0}', flush=True)
            sys.exit(0)
    else:
        data = {"finished": True, "exit_code": 0, "stdout_tail": '{"rc": 23, "out": 4, "err": 0}\\n'}
elif command == "cancel":
    data = {"cancelled": True}
elif command == "read":
    if mode == "retry":
        count = root / "read_count"
        n = int(count.read_text()) if count.exists() else 0
        count.write_text(str(n + 1))
        if n < 2:
            rc, error = 12, {"type": "transfer"}
    if rc == 0:
        path = pathlib.Path(args[args.index("--output") + 1])
        if mode == "missing":
            path.write_bytes(b"")
            data = {"size": 0, "digest_verified": False}
        else:
            path.write_bytes(b"data")
            data = {"size": 4, "digest_verified": True}
elif command == "stat":
    rc, error = 5, {"type": "not_found"}
elif command == "kill":
    data = {"reason": "already_gone"}
print(json.dumps({"ok": rc == 0, "data": data, "error": error}))
sys.exit(rc)
''')
    script.chmod(0o755)
    provider = DeltaCliSandbox(str(script))
    provider.env["FAKE_ROOT"] = str(tmp_path)
    return provider, tmp_path


def test_executable_cli_protocol(cli):
    provider, root = cli
    sid = provider.create(SandboxSpec("test-image", 2, "4Gi", key="same-key"))
    assert sid == "fake-id"
    result = provider.exec(sid, "exit 23", timeout_sec=3)
    assert (result.exit_code, result.stdout, result.stderr) == (23, b"data", b"")
    provider.env["FAKE_MODE"] = "retry"
    target = root / "download"
    provider.read(sid, "/file", target)
    assert target.read_bytes() == b"data" and (root / "read_count").read_text() == "3"
    # Atomic read preserves existing local target on remote missing file.
    provider.env["FAKE_MODE"] = "missing"
    with pytest.raises(SandboxTransferError):
        provider.read(sid, "/missing", target)
    assert target.read_bytes() == b"data"
    fresh = root / "fresh-missing"
    with pytest.raises(SandboxTransferError):
        provider.read(sid, "/missing", fresh)
    assert not fresh.exists()
    provider.env["FAKE_MODE"] = "failure"
    with pytest.raises(SandboxError):
        provider.exec(sid, "false", timeout_sec=3)
    provider.env["FAKE_MODE"] = "sync_timeout"
    result = provider.exec(sid, "sleep 3", timeout_sec=3)
    assert result.exit_code is None and result.timed_out and result.stdout == b"data"
    provider.env["FAKE_MODE"] = "bg_timeout"
    result = provider.exec(sid, "sleep 61", timeout_sec=61)
    assert result.exit_code is None and result.timed_out
    provider.env["FAKE_MODE"] = "unknown"
    with pytest.raises(SandboxUnknownState):
        provider.exec(sid, "true", timeout_sec=3)
    provider.kill(sid)
    calls = [json.loads(line) for line in (root / "calls").read_text().splitlines()]
    create = calls[0]
    assert "--shared-workspace=false" in create
    assert create[create.index("--idempotency-key") + 1] == "same-key"
    assert all("--log-file" not in args for args in calls)
    assert any(args[1] == "run-bg" and "--cancel-on-timeout" in args for args in calls)
    assert any(args[1] == "stat" for args in calls)
    assert calls[-1][1] == "kill"


def test_executable_cli_cancel_terminates_child_and_cancels_remote(cli):
    provider, root = cli
    provider.env["FAKE_MODE"] = "cancel"
    cancel = threading.Event()
    results = []
    thread = threading.Thread(
        target=lambda: results.append(provider.exec("fake-id", "sleep 60", timeout_sec=60, cancel=cancel))
    )
    thread.start()
    deadline = time.monotonic() + 10
    while not (root / "pid").exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    try:
        assert (root / "pid").exists()
        pid = int((root / "pid").read_text())
        start = time.monotonic()
        cancel.set()
        thread.join(timeout=5)
        assert not thread.is_alive() and time.monotonic() - start < 5
        assert results[0].exit_code is None and not results[0].timed_out
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    finally:
        cancel.set()
        thread.join(timeout=5)
    calls = [json.loads(line) for line in (root / "calls").read_text().splitlines()]
    assert any(
        args[1:4] == ["cancel", "fake-id", "--execution-id"] and args[4] == "exec-fake-1"
        for args in calls
    )


@pytest.mark.skipif(
    not hasattr(DeltaCliSandbox, "_call_retry"),
    reason="requires DC10 network retry upgrade in ldm_tts.sandbox.delta",
)
def test_transient_network_retries_and_post_connect_unknown(monkeypatch, tmp_path):
    provider = DeltaCliSandbox()
    monkeypatch.setattr("ldm_rl.sandbox.delta.time.sleep", lambda _: None)
    calls = []

    def make_responder(sequence):
        it = iter(sequence)

        def fake_call(args, **kw):
            calls.append(args[0])
            return next(it)

        return fake_call

    net_dns = (6, {"ok": False, "error": {"type": "network", "message": "dial tcp: lookup api: i/o timeout"}})
    net_sse = (6, {"ok": False, "error": {"type": "network", "message": "read SSE stream: context deadline exceeded"}})

    monkeypatch.setattr(provider, "_call", make_responder([
        net_dns, (0, {"ok": True, "data": {"sandbox_id": "s1"}}),
        net_dns, (0, {"ok": True, "data": {"path": "/workspace"}}),
        net_dns, (0, {"ok": True, "data": {}}),
        net_dns, (0, {"ok": True, "data": {"public_url": "http://pub"}}),
        net_dns, (0, {"ok": True, "data": {"result_summary": {"rc": 0, "out": 0, "err": 0}}}),
        net_sse,
    ]))

    try:
        assert provider.create(SandboxSpec("img", 1, "1Gi")) == "s1"
        assert provider.working_dir("s1") == "/workspace"
        provider.write("s1", "/a", tmp_path / "a")
        assert provider.expose("s1", 8900) == "http://pub"
        assert provider.exec("s1", "true", timeout_sec=10).exit_code == 0
        with pytest.raises(SandboxUnknownState):
            provider.exec("s1", "true", timeout_sec=10)
    finally:
        unregister(provider, "s1")
    assert calls == [
        "create", "create",
        "working-directory", "working-directory",
        "write", "write",
        "expose", "expose",
        "run", "run",
        "run",
    ]


@pytest.mark.skipif(
    not hasattr(DeltaCliSandbox, "_call_retry"),
    reason="requires DC10 inline exec output upgrade in ldm_tts.sandbox.delta",
)
def test_exec_inlines_small_output_without_read(monkeypatch):
    import base64

    provider = DeltaCliSandbox()
    b64 = base64.b64encode(b'{"ok": true}').decode("ascii")
    monkeypatch.setattr(
        provider, "_call",
        lambda *a, **kw: (0, {"ok": True, "data": {"result_summary": {
            "rc": 0, "out": 12, "err": 0, "out_b64": b64, "err_b64": "",
        }}}),
    )

    def fail_read(*args):
        raise AssertionError("read should not be called when output is inlined")

    monkeypatch.setattr(provider, "read", fail_read)
    res = provider.exec("s1", "echo hi", timeout_sec=10)
    assert (res.exit_code, res.stdout, res.stderr) == (0, b'{"ok": true}', b"")
