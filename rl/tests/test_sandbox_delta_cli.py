import json
import os
import threading
import time

import pytest

from ldm_rl.sandbox.base import SandboxError, SandboxSpec, SandboxUnknownState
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
elif command in ("run", "run-bg"):
    if mode == "cancel":
        (root / "pid").write_text(str(os.getpid()))
        time.sleep(60)
    elif mode == "unknown":
        rc, error = 13, {"type": "unknown_execution_state"}
    elif mode == "failure":
        rc, error, data = 8, {"type": "command_failed"}, {"exit_code": 2}
    elif mode == "sync_timeout":
        rc, error, data = 8, {"type": "command_failed"}, {"exit_code": -1}
    elif mode == "bg_timeout":
        rc, error = 11, {"type": "timeout"}
    else:
        data = {"result_summary": {"rc": 23, "out": 4, "err": 0}}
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
    provider.env["FAKE_MODE"] = "missing"
    with pytest.raises(FileNotFoundError):
        provider.read(sid, "/missing", target)
    assert not target.exists()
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


def test_executable_cli_cancel_terminates_child(cli):
    provider, root = cli
    provider.env["FAKE_MODE"] = "cancel"
    cancel = threading.Event()
    results = []
    thread = threading.Thread(target=lambda: results.append(provider.exec("fake-id", "sleep 60", timeout_sec=60,
                                                                          cancel=cancel)))
    thread.start()
    deadline = time.monotonic() + 10
    while not (root / "pid").exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    try:
        assert (root / "pid").exists()
        pid = int((root / "pid").read_text())
        start = time.monotonic()
        cancel.set()
        thread.join(timeout=3)
        assert not thread.is_alive() and time.monotonic() - start < 3
        assert results[0].exit_code is None and not results[0].timed_out
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    finally:
        cancel.set()
        thread.join(timeout=3)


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

    assert provider.create(SandboxSpec("img", 1, "1Gi")) == "s1"
    assert provider.working_dir("s1") == "/workspace"
    provider.write("s1", "/a", tmp_path / "a")
    assert provider.expose("s1", 8900) == "http://pub"
    assert provider.exec("s1", "true", timeout_sec=10).exit_code == 0
    with pytest.raises(SandboxUnknownState):
        provider.exec("s1", "true", timeout_sec=10)
    assert calls == [
        "create", "create",
        "working-directory", "working-directory",
        "write", "write",
        "expose", "expose",
        "run", "run",
        "run",
    ]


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


def test_concurrency_transient_429_503_retries_with_backoff_and_excludes_quota(monkeypatch):
    from ldm_rl.sandbox.base import SandboxCreateError

    provider = DeltaCliSandbox()
    sleeps = []
    monkeypatch.setattr("ldm_rl.sandbox.delta.time.sleep", sleeps.append)

    # 3 consecutive concurrent rate-limit / 503 / connection reset failures recover on 4th attempt.
    replies = iter([
        (7, {"ok": False, "error": {"type": "api", "message": "HTTP 429 too many requests"}}),
        (7, {"ok": False, "error": {"type": "api", "message": "503 service temporarily unavailable"}}),
        (7, {"ok": False, "error": {"type": "api", "message": "connection reset by peer"}}),
        (0, {"ok": True, "data": {"sandbox_id": "s-burst"}}),
    ])
    monkeypatch.setattr(provider, "_call", lambda *a, **kw: next(replies))
    assert provider.create(SandboxSpec("img", 2, "4Gi")) == "s-burst"
    assert len(sleeps) == 3

    # Quota/tier limit containing 429 must STILL fail fast without retrying.
    calls = []
    monkeypatch.setattr(
        provider,
        "_call",
        lambda *a, **kw: calls.append(1) or (7, {"ok": False, "error": {"code": "TIER_MAX_SANDBOXES", "message": "429 quota"}}),
    )
    with pytest.raises(SandboxCreateError) as exc:
        provider.create(SandboxSpec("img", 2, "4Gi"))
    assert exc.value.retryable is False
    assert len(calls) == 1

    # Expose retries both frpc download failures and 503 gateway blips.
    exp_replies = iter([
        (7, {"ok": False, "error": {"type": "api", "message": "frpc download failed"}}),
        (7, {"ok": False, "error": {"type": "api", "message": "503 bad gateway"}}),
        (0, {"ok": True, "data": {"public_url": "http://1.2.3.4:18080"}}),
    ])
    monkeypatch.setattr(provider, "_call", lambda *a, **kw: next(exp_replies))
    assert provider.expose("s-burst", 18080) == "http://1.2.3.4:18080"
    from ldm_rl.sandbox.base import unregister
    unregister(provider, "s-burst")


def test_create_empty_sandbox_id_retries_and_kill_empty_is_noop(monkeypatch):
    from ldm_rl.sandbox.base import SandboxCreateError, _live, unregister

    provider = DeltaCliSandbox()
    sleeps = []
    monkeypatch.setattr("ldm_rl.sandbox.delta.time.sleep", sleeps.append)

    # Empty sandbox_id on create retries and recovers without registering "".
    replies = iter([
        (0, {"ok": True, "data": {"sandbox_id": "", "status": "creating"}}),
        (0, {"ok": True, "data": {"sandbox_id": "s-recovered"}}),
    ])
    monkeypatch.setattr(provider, "_call", lambda *a, **kw: next(replies))
    assert provider.create(SandboxSpec("img", 2, "4Gi")) == "s-recovered"
    assert len(sleeps) == 1
    assert all(sid != "" for _, sid in _live.values())
    unregister(provider, "s-recovered")

    # Exhausting retries with empty sandbox_id raises retryable SandboxCreateError and leaves ledger clean.
    sleeps.clear()
    monkeypatch.setattr(provider, "_call", lambda *a, **kw: (0, {"ok": True, "data": {"sandbox_id": ""}}))
    with pytest.raises(SandboxCreateError, match="empty sandbox_id") as exc:
        provider.create(SandboxSpec("img", 2, "4Gi"))
    assert exc.value.retryable is True
    assert len(sleeps) == 5
    assert all(sid != "" for _, sid in _live.values())

    # kill("") must return without invoking the CLI.
    called = []
    monkeypatch.setattr(provider, "_call", lambda *a, **kw: called.append(a))
    provider.kill("")
    assert called == []


def test_create_retries_failed_operation_with_fresh_idempotency_key(monkeypatch):
    from ldm_rl.sandbox.base import unregister

    provider = DeltaCliSandbox()
    sleeps = []
    seen_keys = []
    monkeypatch.setattr("ldm_rl.sandbox.delta.time.sleep", sleeps.append)

    replies = iter([
        (1, {"ok": False, "error": {"type": "api", "message": "Failed to create the sandbox. Please retry; contact support if the problem persists.", "details": {"operation_status": "failed"}}}),
        (0, {"ok": True, "data": {"sandbox_id": "", "status": "creating"}}),
        (0, {"ok": True, "data": {"sandbox_id": "", "status": ""}}),
        (0, {"ok": True, "data": {"sandbox_id": "s-ok"}}),
    ])

    def fake_call(args, **kw):
        idx = args.index("--idempotency-key")
        seen_keys.append(args[idx + 1])
        return next(replies)

    monkeypatch.setattr(provider, "_call", fake_call)
    assert provider.create(SandboxSpec("img", 2, "4Gi", key="fixed-key")) == "s-ok"
    assert len(sleeps) == 3
    assert seen_keys[0] == "fixed-key"
    assert seen_keys[1] != "fixed-key"
    # status=creating keeps idem_key to avoid double allocation; terminal empty status rotates it.
    assert seen_keys[2] == seen_keys[1]
    assert seen_keys[3] != seen_keys[2]
    unregister(provider, "s-ok")


def test_create_timeout_and_idempotent_retry_timeout(monkeypatch, tmp_path):
    from ldm_rl.sandbox.base import unregister

    provider = DeltaCliSandbox()
    monkeypatch.setattr("ldm_rl.sandbox.delta.time.sleep", lambda _: None)

    # create() retries both local CLI wait timeout and pre-connect dial tcp WITHOUT rotating idem_key.
    seen_keys = []
    create_seq = iter([
        SandboxUnknownState("local CLI wait timed out"),
        (6, {"ok": False, "error": {"type": "network", "message": "dial tcp: lookup api: i/o timeout"}}),
        (0, {"ok": True, "data": {"sandbox_id": "s-tm"}}),
    ])

    def fake_create_call(args, **kw):
        seen_keys.append(args[args.index("--idempotency-key") + 1])
        item = next(create_seq)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(provider, "_call", fake_create_call)
    assert provider.create(SandboxSpec("img", 2, "4Gi", key="sticky-key")) == "s-tm"
    assert seen_keys == ["sticky-key", "sticky-key", "sticky-key"]
    unregister(provider, "s-tm")

    # Idempotent ops retry local CLI wait timed out; exec() does NOT.
    ops_calls = []
    seq = iter([
        SandboxUnknownState("local CLI wait timed out"),
        (0, {"ok": True, "data": {"path": "/workspace"}}),
        SandboxUnknownState("local CLI wait timed out"),
        (0, {"ok": True, "data": {}}),
        SandboxUnknownState("local CLI wait timed out"),
        (0, {"ok": True, "data": {"public_url": "http://pub"}}),
        SandboxUnknownState("local CLI wait timed out"),
    ])

    def fake_op_call(args, **kw):
        ops_calls.append(args[0])
        item = next(seq)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(provider, "_call", fake_op_call)
    assert provider.working_dir("s-tm") == "/workspace"
    provider.write("s-tm", "/a", tmp_path / "a")
    assert provider.expose("s-tm", 18080) == "http://pub"
    with pytest.raises(SandboxUnknownState, match="local CLI wait timed out"):
        provider.exec("s-tm", "echo hi", timeout_sec=10)
    assert ops_calls == [
        "working-directory", "working-directory",
        "write", "write",
        "expose", "expose",
        "run",
    ]


def test_stuck_creating_empty_id_rotates_key_and_expose_retry_policy(monkeypatch):
    from ldm_rl.sandbox.base import SandboxCreateError, unregister

    provider = DeltaCliSandbox()
    sleeps = []
    seen_keys = []
    monkeypatch.setattr("ldm_rl.sandbox.delta.time.sleep", sleeps.append)

    # Persistent empty sandbox_id with status=creating keeps key for i=0,1 then rotates at i>=2.
    def fake_stuck(args, **kw):
        seen_keys.append(args[args.index("--idempotency-key") + 1])
        return (0, {"ok": True, "data": {"sandbox_id": "", "status": "creating"}})

    monkeypatch.setattr(provider, "_call", fake_stuck)
    with pytest.raises(SandboxCreateError, match="empty sandbox_id"):
        provider.create(SandboxSpec("img", 2, "4Gi", key="sticky-stuck"))
    assert len(seen_keys) == 6
    assert seen_keys[0] == seen_keys[1] == seen_keys[2] == "sticky-stuck"
    assert seen_keys[3] != "sticky-stuck"
    assert seen_keys[4] != seen_keys[3]
    assert seen_keys[5] != seen_keys[4]

    # expose() retries FRP/tunnel/connection refused/bad gateway, but NOT rc=5 not_found.
    expose_errs = iter([
        (1, {"ok": False, "error": {"type": "api", "message": "frp tunnel init failed"}}),
        (1, {"ok": False, "error": {"type": "api", "message": "dial: connection refused"}}),
        (1, {"ok": False, "error": {"type": "api", "message": "502 bad gateway"}}),
        (0, {"ok": True, "data": {"public_url": "https://ok.example"}}),
    ])
    calls = []
    monkeypatch.setattr(provider, "_call", lambda args, **kw: (calls.append(args[0]), next(expose_errs))[1])
    assert provider.expose("s-1", 18080) == "https://ok.example"
    assert len(calls) == 4

    calls.clear()
    monkeypatch.setattr(provider, "_call", lambda args, **kw: (calls.append(args[0]), (5, {"ok": False, "error": {"type": "not_found", "message": "sandbox not found"}}))[1])
    with pytest.raises(SandboxError):
        provider.expose("s-gone", 18080)
    assert len(calls) == 1
    unregister(provider, "s-1")
