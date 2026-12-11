from __future__ import annotations

import base64
import json
import os
import signal
import subprocess
import sys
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
    SandboxUnknownState,
    unregister,
)
from ldm_tts.sandbox.delta import DeltaCliSandbox


def _reply(
    rc: int = 0,
    data: dict[str, Any] | None = None,
    error: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    return rc, {"ok": rc == 0, "data": data or {}, "error": error or {}}


def test_proxy_configuration_preserves_uppercase_no_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("http_proxy", "http://proxy:8080")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy:8443")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setenv("NO_PROXY", "internal.local")

    provider = DeltaCliSandbox(bypass_proxy=True, no_proxy=["10.0.0.1", "example.test"])
    assert "http_proxy" not in provider.env
    assert "HTTPS_PROXY" not in provider.env
    assert provider.env["no_proxy"] == "internal.local,10.0.0.1,example.test"
    assert provider.env["NO_PROXY"] == "internal.local,10.0.0.1,example.test"

    provider_single = DeltaCliSandbox(no_proxy="single.host")
    assert provider_single.env["no_proxy"] == "internal.local,single.host"


def test_create_retry_gpu_flags_and_quota(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = DeltaCliSandbox()
    calls: list[list[object]] = []
    replies = iter(
        [
            _reply(7, error={"details": {"retryable": True}}),
            _reply(7, error={"hint": "image not cached on target node"}),
            _reply(data={"sandbox_id": "sid-1"}),
        ]
    )

    def fake_call(args: list[object], **kwargs: Any) -> tuple[int, dict[str, Any]]:
        calls.append(list(args))
        return next(replies)

    monkeypatch.setattr(provider, "_call", fake_call)
    sid = provider.create(SandboxSpec("image", 4, "8Gi", gpu=1, gpu_mem=16000, gpu_type="H20"))
    try:
        assert sid == "sid-1"
        assert calls[0] == calls[1] == calls[2]
        assert "--shared-workspace=false" in calls[0]
        assert "--gpu-mem" in calls[0] and "--gpu-type" in calls[0]
        assert calls[0][calls[0].index("--idempotency-key") + 1]
    finally:
        unregister(provider, "sid-1")

    monkeypatch.setattr(
        provider,
        "_call",
        lambda *a, **k: _reply(7, error={"code": "TIER_CPU_TOTAL_EXCEEDED", "details": {"retryable": True}}),
    )
    with pytest.raises(SandboxCreateError) as exc:
        provider.create(SandboxSpec("image", 2, "4Gi"))
    assert exc.value.retryable is False

    monkeypatch.setattr(
        provider,
        "_call",
        lambda *a, **k: _reply(7, error={"code": "SUBACCOUNT_GPU_TYPE_DENIED", "details": {"retryable": True}}),
    )
    with pytest.raises(SandboxCreateError) as exc2:
        provider.create(SandboxSpec("image", 2, "4Gi"))
    assert exc2.value.retryable is False


def test_create_sigterm_defers_until_id_and_kills_sandbox(tmp_path: Path) -> None:
    log_file = tmp_path / "events.jsonl"
    script = """import json, os, pathlib, signal, sys
from ldm_tts.sandbox.base import SandboxSpec
from ldm_tts.sandbox.delta import DeltaCliSandbox

log_path = pathlib.Path(sys.argv[1])
p = DeltaCliSandbox()
def fake_call(args, **kw):
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps([str(x) for x in args]) + "\\n")
    if args[0] == "create":
        os.kill(os.getpid(), signal.SIGTERM)
        return 0, {"ok": True, "data": {"sandbox_id": "sb-sigterm"}, "error": {}}
    if args[0] == "kill":
        return 0, {"ok": True, "data": {"status": "killed"}, "error": {}}
    raise AssertionError(f"unexpected call: {args}")
p._call = fake_call
p.create(SandboxSpec("img", 2, "4Gi", key="key-term"))
"""
    proc = subprocess.run([sys.executable, "-c", script, str(log_file)], check=False)
    assert proc.returncode == -signal.SIGTERM
    calls = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert calls[0][0] == "create"
    assert calls[1] == ["kill", "sb-sigterm"]


def test_create_main_thread_then_later_sigterm_terminates_process(tmp_path: Path) -> None:
    """HIGH-3a: after normal main-thread create(), a later SIGTERM must kill sandbox AND exit -15."""
    log_file = tmp_path / "events.jsonl"
    script = """import json, os, pathlib, signal, sys
from ldm_tts.sandbox.base import SandboxSpec
from ldm_tts.sandbox.delta import DeltaCliSandbox

log_path = pathlib.Path(sys.argv[1])
p = DeltaCliSandbox()
def fake_call(args, **kw):
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps([str(x) for x in args]) + "\\n")
    if args[0] == "create":
        return 0, {"ok": True, "data": {"sandbox_id": "sb-later"}, "error": {}}
    if args[0] == "kill":
        return 0, {"ok": True, "data": {"status": "killed"}, "error": {}}
    raise AssertionError(f"unexpected call: {args}")
p._call = fake_call
sid = p.create(SandboxSpec("img", 2, "4Gi", key="key-later"))
assert sid == "sb-later"
os.kill(os.getpid(), signal.SIGTERM)
sys.exit(0)
"""
    proc = subprocess.run([sys.executable, "-c", script, str(log_file)], check=False)
    assert proc.returncode == -signal.SIGTERM
    calls = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert calls[0][0] == "create"
    assert calls[1] == ["kill", "sb-later"]


def test_create_worker_thread_inflight_sigterm_waits_and_kills(tmp_path: Path) -> None:
    """HIGH-3b: SIGTERM on main thread while a worker thread is mid-create must kill the new sandbox."""
    log_file = tmp_path / "events.jsonl"
    script = """import json, os, pathlib, signal, sys, threading, time
from ldm_tts.sandbox.base import SandboxSpec
from ldm_tts.sandbox.delta import DeltaCliSandbox

log_path = pathlib.Path(sys.argv[1])
started = threading.Event()
p = DeltaCliSandbox()
def fake_call(args, **kw):
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps([str(x) for x in args]) + "\\n")
    if args[0] == "create":
        started.set()
        time.sleep(0.3)
        return 0, {"ok": True, "data": {"sandbox_id": "sb-worker-inflight"}, "error": {}}
    if args[0] == "kill":
        return 0, {"ok": True, "data": {"status": "killed"}, "error": {}}
    raise AssertionError(f"unexpected call: {args}")
p._call = fake_call

def worker():
    try:
        p.create(SandboxSpec("img", 2, "4Gi", key="key-worker"))
    except Exception:
        pass

t = threading.Thread(target=worker)
t.start()
assert started.wait(timeout=5)
os.kill(os.getpid(), signal.SIGTERM)
t.join(timeout=5)
"""
    proc = subprocess.run([sys.executable, "-c", script, str(log_file)], check=False)
    assert proc.returncode == -signal.SIGTERM
    calls = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert calls[0][0] == "create"
    assert ["kill", "sb-worker-inflight"] in calls


def test_create_sigint_replays_idempotency_key_and_kills(tmp_path: Path) -> None:
    log_file = tmp_path / "events.jsonl"
    script = """import json, os, pathlib, signal, sys
from ldm_tts.sandbox.base import SandboxError, SandboxSpec
from ldm_tts.sandbox.delta import DeltaCliSandbox

log_path = pathlib.Path(sys.argv[1])
p = DeltaCliSandbox()
count = 0
def fake_call(args, **kw):
    global count
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps([str(x) for x in args]) + "\\n")
    if args[0] == "create":
        count += 1
        if count == 1:
            os.kill(os.getpid(), signal.SIGINT)
            raise SandboxError("sandbox CLI returned invalid JSON (exit 130)")
        return 0, {"ok": True, "data": {"sandbox_id": "sb-sigint", "replayed": True}, "error": {}}
    if args[0] == "kill":
        return 0, {"ok": True, "data": {"reason": "already_gone"}, "error": {}}
    raise AssertionError(f"unexpected call: {args}")
p._call = fake_call
try:
    p.create(SandboxSpec("img", 2, "4Gi", key="key-int"))
except KeyboardInterrupt:
    sys.exit(99)
"""
    proc = subprocess.run([sys.executable, "-c", script, str(log_file)], check=False)
    assert proc.returncode == 99
    calls = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert calls[0][0] == "create" and calls[1][0] == "create"
    assert calls[0][calls[0].index("--idempotency-key") + 1] == "key-int"
    assert calls[1][calls[1].index("--idempotency-key") + 1] == "key-int"
    assert calls[2] == ["kill", "sb-sigint"]


def test_exec_contracts_and_error_propagation(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = DeltaCliSandbox()
    calls: list[list[object]] = []
    current = _reply(data={"result_summary": json.dumps({"rc": 42, "out": 1, "err": 0})})

    def fake_call(args: list[object], **kwargs: Any) -> tuple[int, dict[str, Any]]:
        calls.append(list(args))
        return current

    monkeypatch.setattr(provider, "_call", fake_call)
    monkeypatch.setattr(provider, "read", lambda sid, path, target: Path(target).write_bytes(b"x"))

    result = provider.exec("sid", "exit 42", timeout_sec=3)
    assert (result.exit_code, result.stdout, result.stderr, result.timed_out) == (42, b"x", b"", False)
    assert "--log-file" not in calls[0]

    # Sync run timeout: rc=8 + exit_code=-1
    current = _reply(8, data={"exit_code": -1}, error={"type": "command_failed"})
    timed = provider.exec("sid", "sleep 3", timeout_sec=3)
    assert timed.timed_out and timed.exit_code is None and timed.stdout == b"x"

    # Background run timeout (timeout_sec > 60 splits submit run-bg + poll logs without --wait).
    bg_replies = iter(
        [
            _reply(data={"execution_id": "exec-bg-to"}),
            _reply(data={"finished": True, "exit_code": -1, "status": "timeout"}),
        ]
    )
    monkeypatch.setattr(provider, "_call", lambda args, **kw: (calls.append(list(args)), next(bg_replies))[1])
    bg_timed = provider.exec("sid", "sleep 61", timeout_sec=61)
    assert bg_timed.timed_out and bg_timed.exit_code is None
    assert calls[-2][0] == "run-bg" and "--wait" not in calls[-2]
    assert calls[-1][:4] == ["logs", "sid", "--execution-id", "exec-bg-to"]
    monkeypatch.setattr(provider, "_call", fake_call)

    # Unknown execution state: rc=13
    current = _reply(13, error={"type": "unknown_execution_state"})
    with pytest.raises(SandboxUnknownState):
        provider.exec("sid", "true", timeout_sec=1)

    # Missing result summary on non-timeout
    current = _reply(0, data={})
    with pytest.raises(SandboxUnknownState):
        provider.exec("sid", "true", timeout_sec=1)

    # Real command failure from CLI wrapper itself
    current = _reply(8, data={"exit_code": 3}, error={"type": "command_failed"})
    with pytest.raises(SandboxError):
        provider.exec("sid", "true", timeout_sec=1)

    # Sandbox gone must propagate
    current = _reply(5, error={"type": "sandbox_not_found"})
    with pytest.raises(SandboxGone):
        provider.exec("sid", "true", timeout_sec=1)


@pytest.mark.parametrize("exc", [FileNotFoundError, SandboxGone, SandboxUnknownState, SandboxTransferError])
@pytest.mark.parametrize("stream", ["out", "err"])
def test_exec_never_swallows_output_read_failure_on_completed_command(
    monkeypatch: pytest.MonkeyPatch,
    exc: type[Exception],
    stream: str,
) -> None:
    provider = DeltaCliSandbox()
    summary = {"rc": 0, "out": 0, "err": 0, stream: 4}
    monkeypatch.setattr(provider, "_call", lambda *a, **kw: _reply(data={"result_summary": summary}))

    def fail(*_args: Any) -> None:
        raise exc("output unavailable")

    monkeypatch.setattr(provider, "read", fail)
    with pytest.raises(exc):
        provider.exec("sid", "echo x", timeout_sec=2)


def test_exec_timeout_tolerates_missing_output_but_propagates_gone_and_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = DeltaCliSandbox()
    monkeypatch.setattr(provider, "_call", lambda *a, **kw: _reply(11, error={"type": "timeout"}))

    for missing_exc in (SandboxTransferError("missing"), FileNotFoundError("missing")):
        monkeypatch.setattr(provider, "read", lambda *_a, _e=missing_exc: (_ for _ in ()).throw(_e))
        res = provider.exec("sid", "sleep 2", timeout_sec=2)
        assert res.timed_out and res.stdout == b"" and res.stderr == b""

    for fatal_exc in (SandboxGone("gone"), SandboxUnknownState("unknown")):
        monkeypatch.setattr(provider, "read", lambda *_a, _e=fatal_exc: (_ for _ in ()).throw(_e))
        with pytest.raises(type(fatal_exc)):
            provider.exec("sid", "sleep 2", timeout_sec=2)


@pytest.mark.parametrize(
    "reply,exception",
    [
        (_reply(13, error={"type": "unknown_execution_state"}), SandboxUnknownState),
        (_reply(5, error={"type": "sandbox_not_found"}), SandboxGone),
        (_reply(5, error={"type": "not_found", "code": "sandbox_not_found"}), SandboxGone),
        (_reply(5, data={"error_code": "sandbox_not_found"}, error={"type": "not_found"}), SandboxGone),
        (_reply(5, error={"type": "not_found"}), SandboxTransferError),
        (_reply(7, error={"type": "api"}), SandboxError),
    ],
)
def test_read_zero_size_unverified_stat_preserves_existing_target(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    reply: tuple[int, dict[str, Any]],
    exception: type[Exception],
) -> None:
    """HIGH-5: failed/missing read must never delete or overwrite an existing local target."""
    provider = DeltaCliSandbox()
    calls = iter([_reply(data={"size": 0, "digest_verified": False}), reply])
    monkeypatch.setattr(provider, "_call", lambda *a, **kw: next(calls))
    target = tmp_path / "target"
    target.write_bytes(b"prior-result")
    with pytest.raises(exception):
        provider.read("sid", "/path", target)
    assert target.read_bytes() == b"prior-result"
    # No leftover temporary files in target.parent.
    assert list(tmp_path.iterdir()) == [target]


def test_read_legitimate_empty_file_and_retry_exhaustion(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    provider = DeltaCliSandbox()
    calls = iter([_reply(data={"size": 0, "digest_verified": False}), _reply(data={"size": 0})])
    monkeypatch.setattr(provider, "_call", lambda *a, **kw: next(calls))
    target = tmp_path / "empty.txt"
    provider.read("sid", "/empty", target)
    assert target.exists() and target.read_bytes() == b""

    monkeypatch.setattr(provider, "_call", lambda *a, **kw: _reply(12, error={"type": "content_integrity_mismatch"}))
    with pytest.raises(SandboxTransferError):
        provider.read("sid", "/corrupt", tmp_path / "bad")

    with pytest.raises(SandboxTransferError):
        provider.write("sid", "/corrupt", target)


def test_kill_idempotent_variants_and_retry_exhaustion(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = DeltaCliSandbox()
    for rc, data in (
        (0, {"reason": "already_gone"}),
        (0, {"already_gone": True}),
        (0, {"error_code": "sandbox_already_gone"}),
        (0, {"error_code": "already_gone"}),
        (5, {}),
    ):
        monkeypatch.setattr(provider, "_call", lambda *a, _rc=rc, _d=data, **k: _reply(_rc, data=_d))
        provider.kill("sid")

    attempts = 0

    def fail_always(*_a: Any, **_k: Any) -> tuple[int, dict[str, Any]]:
        nonlocal attempts
        attempts += 1
        return _reply(6, error={"type": "network"})

    monkeypatch.setattr(provider, "_call", fail_always)
    with pytest.raises(SandboxError):
        provider.kill("sid")
    assert attempts == 4


def test_working_dir_expose_upload_pull_delegate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    provider = DeltaCliSandbox()
    monkeypatch.setattr(provider, "_call", lambda args, **k: _reply(data={"path": "/workspace/99/sid"}))
    assert provider.working_dir("sid") == "/workspace/99/sid"

    monkeypatch.setattr(provider, "_call", lambda args, **k: _reply(data={"public_url": "http://1.2.3.4:20001"}))
    assert provider.expose("sid", 8900) == "http://1.2.3.4:20001"

    called: list[str] = []
    monkeypatch.setattr("ldm_tts.sandbox.transfer.put_tree", lambda *a, **k: called.append("put_tree"))
    monkeypatch.setattr("ldm_tts.sandbox.transfer.get_tree", lambda *a, **k: called.append("get_tree") or {})
    provider.upload("sid", tmp_path, "/workspace/dst")
    provider.pull("sid", "/workspace/src", tmp_path)
    assert called == ["put_tree", "get_tree"]


@pytest.fixture
def fake_delta_cli(tmp_path: Path) -> tuple[DeltaCliSandbox, Path]:
    script = tmp_path / "delta-cli"
    script.write_text(
        '''#!/usr/bin/env python3
import json, os, pathlib, sys, time
args = sys.argv[1:]
root = pathlib.Path(os.environ["FAKE_ROOT"])
with (root / "calls").open("a", encoding="utf-8") as f:
    f.write(json.dumps(args) + "\\n")
command = args[1]
mode = os.environ.get("FAKE_MODE", "ok")
rc, data, error = 0, {}, {}
if mode == "bad_json":
    print("not-json")
    sys.exit(0)
if mode == "non_obj":
    print("[1, 2, 3]")
    sys.exit(0)
if command == "create":
    data = {"sandbox_id": "fake-id"}
elif command == "run":
    if mode == "local_timeout":
        time.sleep(5)
    elif mode == "unknown":
        rc, error = 13, {"type": "unknown_execution_state"}
    elif mode == "failure":
        rc, error, data = 8, {"type": "command_failed"}, {"exit_code": 2}
    elif mode == "sync_timeout":
        rc, error, data = 8, {"type": "command_failed"}, {"exit_code": -1}
    else:
        data = {"result_summary": {"rc": 23, "out": 4, "err": 0}}
elif command == "run-bg":
    data = {"execution_id": "exec-fake-1"}
elif command == "logs":
    if "--stream" in args:
        if mode == "cancel":
            (root / "pid").write_text(str(os.getpid()), encoding="utf-8")
            print('data: {"type":"init","execution_id":"exec-fake-1"}', flush=True)
            time.sleep(60)
        elif mode == "stream_drop":
            print('data: {"type":"init","execution_id":"exec-fake-1"}', flush=True)
            sys.exit(0)
        elif mode == "stream_timeout":
            print('data: {"type":"complete","finished":true,"exit_code":-1,"error":"timeout"}', flush=True)
            sys.exit(0)
        else:
            print('data: {"type":"init","execution_id":"exec-fake-1"}', flush=True)
            payload = json.dumps({"type": "stdout", "text": json.dumps({"rc": 23, "out": 4, "err": 0}) + "\\n"})
            print("data: " + payload, flush=True)
            print('data: {"type":"complete","finished":true,"exit_code":0}', flush=True)
            sys.exit(0)
    elif mode == "bg_timeout":
        data = {"finished": True, "exit_code": -1, "error": "timeout"}
    else:
        data = {
            "finished": True,
            "exit_code": 0,
            "stdout_tail": '{"rc": 23, "out": 4, "err": 0}\\n',
        }
elif command == "cancel":
    data = {"cancelled": True}
elif command == "read":
    if mode == "retry":
        count = root / "read_count"
        n = int(count.read_text(encoding="utf-8")) if count.exists() else 0
        count.write_text(str(n + 1), encoding="utf-8")
        if n < 2:
            rc, error = 12, {"type": "content_integrity_mismatch"}
    if rc == 0:
        path = pathlib.Path(args[args.index("--output") + 1])
        if mode == "missing":
            path.write_bytes(b"")
            data = {"size": 0, "digest_verified": False}
        else:
            path.write_bytes(b"data")
            data = {"size": 4, "digest_verified": True}
elif command == "write":
    if mode == "write_retry":
        count = root / "write_count"
        n = int(count.read_text(encoding="utf-8")) if count.exists() else 0
        count.write_text(str(n + 1), encoding="utf-8")
        if n < 1:
            rc, error = 12, {"type": "content_size_mismatch"}
    if rc == 0:
        data = {"size_verified": True}
elif command == "stat":
    rc, error = 5, {"type": "not_found"}
elif command == "kill":
    data = {"reason": "already_gone"}
print(json.dumps({"ok": rc == 0, "data": data, "error": error}))
sys.exit(rc)
''',
        encoding="utf-8",
    )
    script.chmod(0o755)
    provider = DeltaCliSandbox(str(script))
    provider.env["FAKE_ROOT"] = str(tmp_path)
    return provider, tmp_path


def test_executable_cli_protocol_and_errors(fake_delta_cli: tuple[DeltaCliSandbox, Path]) -> None:
    provider, root = fake_delta_cli
    sid = provider.create(SandboxSpec("test-image", 2, "4Gi", key="same-key"))
    assert sid == "fake-id"
    result = provider.exec(sid, "exit 23", timeout_sec=3)
    assert (result.exit_code, result.stdout, result.stderr) == (23, b"data", b"")

    src = root / "upload.bin"
    src.write_bytes(b"payload")
    provider.env["FAKE_MODE"] = "write_retry"
    provider.write(sid, "/file", src)
    assert (root / "write_count").read_text(encoding="utf-8") == "2"

    provider.env["FAKE_MODE"] = "retry"
    target = root / "download"
    provider.read(sid, "/file", target)
    assert target.read_bytes() == b"data" and (root / "read_count").read_text(encoding="utf-8") == "3"

    # HIGH-5: missing file read leaves existing local file untouched.
    provider.env["FAKE_MODE"] = "missing"
    with pytest.raises(SandboxTransferError):
        provider.read(sid, "/missing", target)
    assert target.read_bytes() == b"data"

    # Missing file read with non-existent target creates nothing.
    fresh_target = root / "fresh_missing"
    with pytest.raises(SandboxTransferError):
        provider.read(sid, "/missing", fresh_target)
    assert not fresh_target.exists()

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

    provider.env["FAKE_MODE"] = "bad_json"
    with pytest.raises(SandboxError):
        provider._call(["status", sid])

    provider.env["FAKE_MODE"] = "non_obj"
    with pytest.raises(SandboxError):
        provider._call(["status", sid])

    provider.env["FAKE_MODE"] = "local_timeout"
    with pytest.raises(SandboxUnknownState):
        provider._call(["run", sid], timeout=0.2)
    with pytest.raises(SandboxUnknownState):
        provider._call(["run", sid], timeout=0.2, cancel=threading.Event())

    provider.env["FAKE_MODE"] = "ok"
    provider.kill(sid)

    calls = [json.loads(line) for line in (root / "calls").read_text(encoding="utf-8").splitlines()]
    assert "--shared-workspace=false" in calls[0]
    assert calls[0][calls[0].index("--idempotency-key") + 1] == "same-key"
    assert all("--log-file" not in args for args in calls)
    assert any(args[1] == "run-bg" and "--wait" not in args for args in calls)
    assert any(args[1] == "logs" and "--execution-id" in args for args in calls)
    assert any(args[1] == "stat" for args in calls)
    assert calls[-1][1] == "kill"

    missing_cli = DeltaCliSandbox("/nonexistent/delta-cli-bin")
    with pytest.raises(SandboxError):
        missing_cli._call(["list"])


def test_executable_cli_cancellable_exec_streams_polls_and_cancels_remote(
    fake_delta_cli: tuple[DeltaCliSandbox, Path],
) -> None:
    """HIGH-1: exec with cancel event uses run-bg + logs --stream + explicit sandbox cancel."""
    provider, root = fake_delta_cli

    # Pre-set cancel returns immediately without invoking CLI.
    pre = threading.Event()
    pre.set()
    res_pre = provider.exec("fake-id", "echo never", timeout_sec=5, cancel=pre)
    assert res_pre.exit_code is None and not res_pre.timed_out

    # Normal completion with non-None cancel event.
    provider.env["FAKE_MODE"] = "ok"
    res_ok = provider.exec("fake-id", "exit 23", timeout_sec=10, cancel=threading.Event())
    assert (res_ok.exit_code, res_ok.stdout, res_ok.timed_out) == (23, b"data", False)

    # Stream drop falls back to snapshot polling and still succeeds.
    provider.env["FAKE_MODE"] = "stream_drop"
    res_poll = provider.exec("fake-id", "exit 23", timeout_sec=10, cancel=threading.Event())
    assert (res_poll.exit_code, res_poll.stdout, res_poll.timed_out) == (23, b"data", False)

    # Remote timeout in stream complete frame maps to timed_out=True.
    provider.env["FAKE_MODE"] = "stream_timeout"
    res_to = provider.exec("fake-id", "sleep 20", timeout_sec=3, cancel=threading.Event())
    assert res_to.exit_code is None and res_to.timed_out

    # Active cancel terminates local logs process AND issues `sandbox cancel --execution-id`.
    provider.env["FAKE_MODE"] = "cancel"
    cancel = threading.Event()
    results: list[Any] = []
    thread = threading.Thread(
        target=lambda: results.append(provider.exec("fake-id", "sleep 60", timeout_sec=60, cancel=cancel))
    )
    thread.start()
    deadline = time.monotonic() + 10
    while not (root / "pid").exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    try:
        assert (root / "pid").exists()
        pid = int((root / "pid").read_text(encoding="utf-8"))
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

    calls = [json.loads(line) for line in (root / "calls").read_text(encoding="utf-8").splitlines()]
    assert any(
        args[1:4] == ["cancel", "fake-id", "--execution-id"] and args[4] == "exec-fake-1"
        for args in calls
    )


def test_cancellable_exec_falls_back_to_summary_file_when_stream_and_poll_omit_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When SSE ends early and poll logs omit result_summary/stdout, fall back to {path}/summary."""
    provider = DeltaCliSandbox()
    captured_commands: list[str] = []
    read_paths: list[str] = []

    def fake_call(args: list[object], **kwargs: Any) -> tuple[int, dict[str, Any]]:
        cmd = str(args[0])
        if cmd == "run-bg":
            captured_commands.append(str(args[args.index("--command") + 1]))
            return _reply(data={"execution_id": "exec-race-1"})
        if cmd == "logs":
            return _reply(
                data={
                    "finished": True,
                    "exit_code": 0,
                    "log_file": "/workspace/u/sandbox_logs/delta-result-exec-race-1.json",
                }
            )
        raise AssertionError(f"unexpected _call: {args}")

    def fake_read(sid: str, remote_path: str, target: Path) -> None:
        assert sid == "sid-race"
        read_paths.append(remote_path)
        if remote_path.endswith("/summary"):
            Path(target).write_text('{"rc":17,"out":5,"err":3}\n', encoding="utf-8")
        elif remote_path.endswith("/out"):
            Path(target).write_bytes(b"hello")
        elif remote_path.endswith("/err"):
            Path(target).write_bytes(b"err")
        else:
            raise AssertionError(f"unexpected remote_path: {remote_path}")

    monkeypatch.setattr(provider, "_call", fake_call)
    monkeypatch.setattr(provider, "_stream_execution", lambda *a, **kw: (False, None, "", 0))
    monkeypatch.setattr(provider, "read", fake_read)

    res = provider.exec("sid-race", "echo hello", timeout_sec=10, cancel=threading.Event())
    assert (res.exit_code, res.stdout, res.stderr, res.timed_out) == (17, b"hello", b"err", False)
    assert len(captured_commands) == 1
    assert "/summary; cat " in captured_commands[0]
    assert len(read_paths) == 3
    assert read_paths[0].endswith("/summary")
    assert read_paths[1].endswith("/out")
    assert read_paths[2].endswith("/err")


def test_exec_summary_fallback_to_log_file_sync_exec_and_error_propagation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fallback reads log_file if {path}/summary is absent, covers sync exec, and propagates fatal errors."""
    provider = DeltaCliSandbox()
    log_path = "/workspace/u/sandbox_logs/delta-result-2.json"

    def fake_call_bg(args: list[object], **kwargs: Any) -> tuple[int, dict[str, Any]]:
        if args[0] == "run-bg":
            return _reply(data={"execution_id": "exec-log-1"})
        if args[0] == "logs":
            return _reply(data={"finished": True, "exit_code": 0, "log_file": log_path})
        raise AssertionError(f"unexpected _call: {args}")

    def fake_read_log_json(sid: str, remote_path: str, target: Path) -> None:
        if remote_path.endswith("/summary"):
            raise SandboxTransferError("summary missing")
        if remote_path == log_path:
            Path(target).write_text(
                json.dumps({"stdout": 'noise\n{"rc":9,"out":2,"err":0}\n'}),
                encoding="utf-8",
            )
            return
        if remote_path.endswith("/out"):
            Path(target).write_bytes(b"ok")
            return
        raise AssertionError(f"unexpected read: {remote_path}")

    monkeypatch.setattr(provider, "_call", fake_call_bg)
    monkeypatch.setattr(provider, "_stream_execution", lambda *a, **kw: (False, None, "", 0))
    monkeypatch.setattr(provider, "read", fake_read_log_json)

    res = provider.exec("sid-log", "echo ok", timeout_sec=10, cancel=threading.Event())
    assert (res.exit_code, res.stdout, res.stderr, res.timed_out) == (9, b"ok", b"", False)

    # Sync exec (cancel=None) also falls back to {path}/summary when data omits result_summary.
    monkeypatch.setattr(provider, "_call", lambda *a, **kw: _reply(data={"exit_code": 0}))

    def fake_read_sync_summary(sid: str, remote_path: str, target: Path) -> None:
        if remote_path.endswith("/summary"):
            Path(target).write_text('{"rc":0,"out":4,"err":0}\n', encoding="utf-8")
        elif remote_path.endswith("/out"):
            Path(target).write_bytes(b"sync")
        else:
            raise AssertionError(f"unexpected read: {remote_path}")

    monkeypatch.setattr(provider, "read", fake_read_sync_summary)
    res_sync = provider.exec("sid-sync", "echo sync", timeout_sec=5)
    assert (res_sync.exit_code, res_sync.stdout, res_sync.stderr) == (0, b"sync", b"")

    # When both {path}/summary and log_file lack a valid summary, raise SandboxUnknownState.
    monkeypatch.setattr(provider, "_call", fake_call_bg)

    def fake_read_empty(sid: str, remote_path: str, target: Path) -> None:
        if remote_path.endswith("/summary"):
            raise FileNotFoundError("no summary")
        Path(target).write_text('{"stdout":"no-json-summary"}\n', encoding="utf-8")

    monkeypatch.setattr(provider, "read", fake_read_empty)
    with pytest.raises(SandboxUnknownState, match="missing command result summary"):
        provider.exec("sid-miss", "true", timeout_sec=10, cancel=threading.Event())

    # Fatal SandboxGone during fallback read must propagate instead of turning into missing summary.
    def fake_read_gone(sid: str, remote_path: str, target: Path) -> None:
        raise SandboxGone("sandbox vanished")

    monkeypatch.setattr(provider, "read", fake_read_gone)
    with pytest.raises(SandboxGone):
        provider.exec("sid-gone", "true", timeout_sec=10, cancel=threading.Event())


@pytest.mark.parametrize("use_cancel", [False, True])
def test_exec_inline_base64_skips_read_and_falls_back_on_mismatch_or_large(
    monkeypatch: pytest.MonkeyPatch,
    use_cancel: bool,
) -> None:
    """Both sync and cancellable exec decode <=4KB base64 inline and fall back to read on invalid/large/timeout."""
    provider = DeltaCliSandbox()
    out_bytes = b'{"ok": true}\n'
    err_bytes = b"warn\x00line"
    out_b64 = base64.b64encode(out_bytes).decode("ascii")
    err_b64 = base64.b64encode(err_bytes).decode("ascii")

    def run_exec(summary: dict[str, Any], *, timed_out: bool = False) -> tuple[Any, list[str]]:
        reads: list[str] = []

        def fake_read(sid: str, remote_path: str, target: Path) -> None:
            reads.append(remote_path)
            if remote_path.endswith("/out"):
                Path(target).write_bytes(b"from-read-out")
            elif remote_path.endswith("/err"):
                Path(target).write_bytes(b"from-read-err")
            else:
                raise AssertionError(f"unexpected read: {remote_path}")

        monkeypatch.setattr(provider, "read", fake_read)
        if use_cancel:
            monkeypatch.setattr(provider, "_call", lambda args, **kw: _reply(data={"execution_id": "exec-b64"}))
            frame = (
                {"type": "complete", "finished": True, "exit_code": -1, "error": "timeout"}
                if timed_out
                else {"type": "complete", "finished": True, "exit_code": 0, "result_summary": summary}
            )
            monkeypatch.setattr(provider, "_stream_execution", lambda *a, **kw: (False, frame, "", 0))
            res = provider.exec("sid-b64", "echo ok", timeout_sec=10, cancel=threading.Event())
        else:
            reply = (
                _reply(11, error={"type": "timeout"}, data={"result_summary": summary})
                if timed_out
                else _reply(data={"result_summary": summary})
            )
            monkeypatch.setattr(provider, "_call", lambda args, **kw: reply)
            res = provider.exec("sid-b64", "echo ok", timeout_sec=10)
        return res, reads

    # 1. Valid inline stdout + stderr (including NUL bytes) skips read() completely.
    res_ok, reads_ok = run_exec(
        {
            "rc": 0,
            "out": len(out_bytes),
            "err": len(err_bytes),
            "out_b64": out_b64,
            "err_b64": err_b64,
        }
    )
    assert (res_ok.exit_code, res_ok.stdout, res_ok.stderr, res_ok.timed_out) == (0, out_bytes, err_bytes, False)
    assert reads_ok == []

    # 2. >4KB output (empty *_b64) falls back to read().
    res_large, reads_large = run_exec({"rc": 0, "out": 5000, "err": 0, "out_b64": "", "err_b64": ""})
    assert res_large.stdout == b"from-read-out" and res_large.stderr == b""
    assert len(reads_large) == 1 and reads_large[0].endswith("/out")

    # 3. Corrupted base64 falls back to read().
    res_bad_b64, reads_bad_b64 = run_exec({"rc": 0, "out": 5, "err": 0, "out_b64": "not!valid!b64", "err_b64": ""})
    assert res_bad_b64.stdout == b"from-read-out"
    assert len(reads_bad_b64) == 1 and reads_bad_b64[0].endswith("/out")

    # 4. Decoded byte length mismatch against summary["out"] falls back to read().
    res_len_mismatch, reads_len_mismatch = run_exec(
        {"rc": 0, "out": len(out_bytes) + 1, "err": 0, "out_b64": out_b64, "err_b64": ""}
    )
    assert res_len_mismatch.stdout == b"from-read-out"
    assert len(reads_len_mismatch) == 1 and reads_len_mismatch[0].endswith("/out")

    # 5. Timed-out execution never trusts inline base64 and falls back to read().
    res_to, reads_to = run_exec(
        {"rc": 0, "out": len(out_bytes), "err": 0, "out_b64": out_b64, "err_b64": ""},
        timed_out=True,
    )
    assert res_to.timed_out and res_to.exit_code is None
    assert res_to.stdout == b"from-read-out" and res_to.stderr == b"from-read-err"
    assert len(reads_to) == 2


@pytest.mark.parametrize("use_cancel", [False, True])
def test_exec_summary_file_fallback_still_decodes_inline_base64(
    monkeypatch: pytest.MonkeyPatch,
    use_cancel: bool,
) -> None:
    """When CLI response omits result_summary, reading {path}/summary still decodes inline base64 without /out read."""
    provider = DeltaCliSandbox()
    payload = b"inline-via-summary-file"
    summary_json = json.dumps(
        {
            "rc": 3,
            "out": len(payload),
            "err": 0,
            "out_b64": base64.b64encode(payload).decode("ascii"),
            "err_b64": "",
        }
    )
    read_paths: list[str] = []

    def fake_read(sid: str, remote_path: str, target: Path) -> None:
        read_paths.append(remote_path)
        if remote_path.endswith("/summary"):
            Path(target).write_text(summary_json + "\n", encoding="utf-8")
            return
        raise AssertionError(f"should not read /out or /err when summary has inline b64: {remote_path}")

    monkeypatch.setattr(provider, "read", fake_read)
    if use_cancel:
        def fake_call(args: list[object], **kw: Any) -> tuple[int, dict[str, Any]]:
            if args[0] == "run-bg":
                return _reply(data={"execution_id": "exec-fb-b64"})
            if args[0] == "logs":
                return _reply(data={"finished": True, "exit_code": 0})
            raise AssertionError(f"unexpected call: {args}")

        monkeypatch.setattr(provider, "_call", fake_call)
        monkeypatch.setattr(provider, "_stream_execution", lambda *a, **kw: (False, None, "", 0))
        res = provider.exec("sid-fb", "echo hi", timeout_sec=10, cancel=threading.Event())
    else:
        monkeypatch.setattr(provider, "_call", lambda *a, **kw: _reply(data={"exit_code": 0}))
        res = provider.exec("sid-fb", "echo hi", timeout_sec=10)

    assert (res.exit_code, res.stdout, res.stderr, res.timed_out) == (3, payload, b"", False)
    assert len(read_paths) == 1 and read_paths[0].endswith("/summary")


def test_exec_shell_wrapper_inlines_small_and_skips_over_4096_in_real_bash(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Execute the real generated shell wrapper in bash to verify 4096B threshold, binary data, and /summary file."""
    provider = DeltaCliSandbox()

    def run_wrapper(command: str) -> tuple[dict[str, Any], dict[str, Any], Path]:
        captured: list[str] = []

        def fake_call(args: list[object], **kw: Any) -> tuple[int, dict[str, Any]]:
            captured.append(str(args[args.index("--command") + 1]))
            return _reply(data={"result_summary": {"rc": 0, "out": 0, "err": 0}})

        monkeypatch.setattr(provider, "_call", fake_call)
        provider.exec("sid-wrap", command, timeout_sec=10)
        wrapper = captured[0].replace("/ldm/exec/", f"{tmp_path}/exec/")
        proc = subprocess.run(["bash", "-c", wrapper], capture_output=True, text=True, check=True)
        stdout_summary = json.loads(proc.stdout.strip())
        exec_dirs = sorted((tmp_path / "exec").iterdir(), key=lambda p: p.stat().st_mtime)
        exec_dir = exec_dirs[-1]
        file_summary = json.loads((exec_dir / "summary").read_text(encoding="utf-8").strip())
        return stdout_summary, file_summary, exec_dir

    # Exact 4096 bytes stdout + binary stderr (with NUL) -> both inlined and written to /summary.
    s_small, f_small, _ = run_wrapper(
        "python3 -c 'import sys; sys.stdout.buffer.write(b\"A\" * 4096); sys.stderr.buffer.write(b\"x\\x00y\")'; exit 7"
    )
    assert s_small == f_small
    assert s_small["rc"] == 7 and s_small["out"] == 4096 and s_small["err"] == 3
    assert base64.b64decode(s_small["out_b64"]) == b"A" * 4096
    assert base64.b64decode(s_small["err_b64"]) == b"x\x00y"

    # 4097 bytes stdout -> NOT inlined (out_b64 == ""), raw file still intact at {path}/out.
    s_big, f_big, big_dir = run_wrapper("python3 -c 'import sys; sys.stdout.buffer.write(b\"B\" * 4097)'")
    assert s_big == f_big
    assert s_big["rc"] == 0 and s_big["out"] == 4097 and s_big["out_b64"] == ""
    assert (big_dir / "out").read_bytes() == b"B" * 4097


def test_transient_network_retries_idempotent_ops_and_exec_safety(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Idempotent ops retry transient network errors; exec retries pre-connect only and turns post-connect into unknown."""
    provider = DeltaCliSandbox()
    sleeps: list[float] = []
    monkeypatch.setattr("ldm_tts.sandbox.delta.time.sleep", sleeps.append)

    net_dns = _reply(6, error={"type": "network", "message": "dial tcp: lookup api.delta: i/o timeout"})
    net_no_host = _reply(6, error={"type": "network", "message": "no such host"})
    net_post = _reply(6, error={"type": "network", "message": "read SSE stream: context deadline exceeded"})

    calls: list[str] = []
    sequence = iter(
        [
            # create retries network error
            net_dns,
            _reply(data={"sandbox_id": "s1"}),
            # working_dir retries network error
            net_dns,
            _reply(data={"path": "/workspace"}),
            # write retries network error
            net_dns,
            _reply(data={}),
            # read retries network error, then empty unverified triggers stat which also retries network error
            net_dns,
            _reply(data={"size": 0, "digest_verified": False}),
            net_dns,
            _reply(data={"size": 0}),
            # expose retries network error
            net_dns,
            _reply(data={"public_url": "http://pub"}),
            # sync exec retries pre-connect DNS error
            net_dns,
            _reply(data={"result_summary": {"rc": 0, "out": 0, "err": 0}}),
            # sync exec post-connect network error does NOT retry and raises SandboxUnknownState
            net_post,
            # sync exec exhausted pre-connect DNS error raises SandboxError (not UnknownState) after 3 tries
            net_no_host,
            net_no_host,
            net_no_host,
            # kill retries network error
            net_post,
            _reply(data={"status": "killed"}),
        ]
    )

    def fake_call(args: list[object], **kw: Any) -> tuple[int, dict[str, Any]]:
        calls.append(str(args[0]))
        return next(sequence)

    monkeypatch.setattr(provider, "_call", fake_call)
    src = tmp_path / "src.txt"
    src.write_text("hi", encoding="utf-8")

    try:
        assert provider.create(SandboxSpec("img", 1, "1Gi")) == "s1"
        assert provider.working_dir("s1") == "/workspace"
        provider.write("s1", "/a", src)
        dst = tmp_path / "empty.txt"
        provider.read("s1", "/empty", dst)
        assert dst.exists()
        assert provider.expose("s1", 8900) == "http://pub"
        assert provider.exec("s1", "true", timeout_sec=10).exit_code == 0
        with pytest.raises(SandboxUnknownState):
            provider.exec("s1", "true", timeout_sec=10)
        with pytest.raises(SandboxError) as exc_pre:
            provider.exec("s1", "true", timeout_sec=10)
        assert not isinstance(exc_pre.value, SandboxUnknownState)
        provider.kill("s1")
    finally:
        unregister(provider, "s1")

    assert calls == [
        "create",
        "create",
        "working-directory",
        "working-directory",
        "write",
        "write",
        "read",
        "read",
        "stat",
        "stat",
        "expose",
        "expose",
        "run",
        "run",
        "run",
        "run",
        "run",
        "run",
        "kill",
        "kill",
    ]
    assert sleeps and all(d in (0.5, 1.0) for d in sleeps)


def test_cancellable_exec_retry_rules_and_no_resubmit_after_execution_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_exec_cancellable retries pre-connect run-bg, never resubmits after post-connect or execution_id, retries logs."""
    provider = DeltaCliSandbox()
    monkeypatch.setattr("ldm_tts.sandbox.delta.time.sleep", lambda _: None)

    net_dns = _reply(6, error={"type": "network", "message": "dial tcp 10.0.0.1:443: i/o timeout"})
    net_post = _reply(6, error={"type": "network", "message": "unexpected EOF reading response"})

    # 1. Pre-connect DNS error on run-bg retries -> gets execution_id -> stream drops -> logs retries network -> ok!
    calls: list[str] = []
    out_b64 = base64.b64encode(b"ok").decode("ascii")
    seq = iter(
        [
            net_dns,
            _reply(data={"execution_id": "exec-once"}),
            net_post,
            _reply(
                data={
                    "finished": True,
                    "exit_code": 0,
                    "result_summary": {"rc": 0, "out": 2, "err": 0, "out_b64": out_b64, "err_b64": ""},
                }
            ),
        ]
    )

    def fake_call(args: list[object], **kw: Any) -> tuple[int, dict[str, Any]]:
        calls.append(str(args[0]))
        return next(seq)

    monkeypatch.setattr(provider, "_call", fake_call)
    monkeypatch.setattr(provider, "_stream_execution", lambda *a, **kw: (False, None, "", 1))
    res = provider.exec("sid-c", "echo ok", timeout_sec=10, cancel=threading.Event())
    assert (res.exit_code, res.stdout, res.timed_out) == (0, b"ok", False)
    assert calls == ["run-bg", "run-bg", "logs", "logs"]

    # 2. Post-connect network error on run-bg does NOT retry and raises SandboxUnknownState.
    post_calls: list[str] = []

    def fake_post(args: list[object], **kw: Any) -> tuple[int, dict[str, Any]]:
        post_calls.append(str(args[0]))
        return net_post

    monkeypatch.setattr(provider, "_call", fake_post)
    with pytest.raises(SandboxUnknownState):
        provider.exec("sid-c", "echo once", timeout_sec=10, cancel=threading.Event())
    assert post_calls == ["run-bg"]

    # 3. Exhausted network errors on logs polling after getting execution_id raise SandboxUnknownState without resubmit.
    poll_calls: list[str] = []
    poll_seq = iter([_reply(data={"execution_id": "exec-poll-fail"}), net_post, net_post, net_post])

    def fake_poll_fail(args: list[object], **kw: Any) -> tuple[int, dict[str, Any]]:
        poll_calls.append(str(args[0]))
        return next(poll_seq)

    monkeypatch.setattr(provider, "_call", fake_poll_fail)
    with pytest.raises(SandboxUnknownState):
        provider.exec("sid-c", "echo once", timeout_sec=10, cancel=threading.Event())
    assert poll_calls == ["run-bg", "logs", "logs", "logs"]

    # 4. Cancel firing during pre-connect retry backoff aborts immediately without resubmitting.
    cancel = threading.Event()
    cancel_calls: list[str] = []

    def fake_cancel_during_retry(args: list[object], **kw: Any) -> tuple[int, dict[str, Any]]:
        cancel_calls.append(str(args[0]))
        cancel.set()
        return net_dns

    monkeypatch.setattr(provider, "_call", fake_cancel_during_retry)
    res_cancel = provider.exec("sid-c", "echo cancel", timeout_sec=10, cancel=cancel)
    assert res_cancel.exit_code is None and not res_cancel.timed_out
    assert cancel_calls == ["run-bg"]


def test_long_exec_without_cancel_splits_run_bg_and_polls_without_resubmit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HIGH 1: timeout_sec > 60 with cancel=None splits run-bg submit and logs poll; logs dial tcp never resubmits."""
    provider = DeltaCliSandbox()
    monkeypatch.setattr("ldm_tts.sandbox.delta.time.sleep", lambda _: None)

    net_dial = _reply(6, error={"type": "network", "message": "dial tcp 127.0.0.1:8080: connect: connection refused"})
    payload = b"long-ok"
    out_b64 = base64.b64encode(payload).decode("ascii")

    calls: list[list[object]] = []
    seq = iter(
        [
            _reply(data={"execution_id": "exec-1"}),
            net_dial,
            _reply(data={"finished": False, "running": True}),
            net_dial,
            _reply(
                data={
                    "finished": True,
                    "exit_code": 0,
                    "result_summary": {"rc": 0, "out": len(payload), "err": 0, "out_b64": out_b64, "err_b64": ""},
                }
            ),
        ]
    )

    def fake_call(args: list[object], **kw: Any) -> tuple[int, dict[str, Any]]:
        calls.append(list(args))
        return next(seq)

    monkeypatch.setattr(provider, "_call", fake_call)
    res = provider.exec("sid-long", "echo long-ok", timeout_sec=61, cancel=None)
    assert (res.exit_code, res.stdout, res.stderr, res.timed_out) == (0, payload, b"", False)
    assert [c[0] for c in calls] == ["run-bg", "logs", "logs", "logs", "logs"]
    assert "--wait" not in calls[0]
    assert all("--execution-id" in c and c[c.index("--execution-id") + 1] == "exec-1" for c in calls[1:])

    # Exhausted dial tcp on logs raises SandboxUnknownState and still submits run-bg only once.
    fail_calls: list[str] = []
    fail_seq = iter([_reply(data={"execution_id": "exec-2"}), net_dial, net_dial, net_dial])
    monkeypatch.setattr(provider, "_call", lambda args, **kw: (fail_calls.append(str(args[0])), next(fail_seq))[1])
    with pytest.raises(SandboxUnknownState):
        provider.exec("sid-long", "echo once", timeout_sec=61, cancel=None)
    assert fail_calls == ["run-bg", "logs", "logs", "logs"]


def test_cancel_execution_unconfirmed_raises_sandbox_unknown_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HIGH 2: unconfirmed remote cancel (3x network error or API rejection) raises SandboxUnknownState."""
    provider = DeltaCliSandbox()
    monkeypatch.setattr("ldm_tts.sandbox.delta.time.sleep", lambda _: None)

    net_err = _reply(6, error={"type": "network", "message": "dial tcp: i/o timeout"})
    reject_err = _reply(7, error={"type": "api", "message": "cancel rejected by endpoint"})

    # 1. Cancel set immediately after execution_id, 3x network errors on cancel -> SandboxUnknownState.
    cancel_ev = threading.Event()
    calls: list[str] = []
    seq = iter([_reply(data={"execution_id": "exec-c1"}), net_err, net_err, net_err])

    def fake_call_net(args: list[object], **kw: Any) -> tuple[int, dict[str, Any]]:
        calls.append(str(args[0]))
        reply = next(seq)
        if args[0] == "run-bg":
            cancel_ev.set()
        return reply

    monkeypatch.setattr(provider, "_call", fake_call_net)
    with pytest.raises(SandboxUnknownState):
        provider.exec("sid-c", "sleep 60", timeout_sec=60, cancel=cancel_ev)
    assert calls == ["run-bg", "cancel", "cancel", "cancel"]

    # 2. Endpoint rejects cancel (rc=7 api error) -> SandboxUnknownState (no silent cancel success).
    cancel_ev2 = threading.Event()
    calls2: list[str] = []
    seq2 = iter([_reply(data={"execution_id": "exec-c2"}), reject_err])

    def fake_call_reject(args: list[object], **kw: Any) -> tuple[int, dict[str, Any]]:
        calls2.append(str(args[0]))
        reply = next(seq2)
        if args[0] == "run-bg":
            cancel_ev2.set()
        return reply

    monkeypatch.setattr(provider, "_call", fake_call_reject)
    with pytest.raises(SandboxUnknownState):
        provider.exec("sid-c", "sleep 60", timeout_sec=60, cancel=cancel_ev2)
    assert calls2 == ["run-bg", "cancel"]

    # 3. Cancel when sandbox is already gone -> SandboxGone.
    cancel_ev3 = threading.Event()
    seq3 = iter(
        [
            _reply(data={"execution_id": "exec-c3"}),
            _reply(5, error={"type": "not_found", "code": "sandbox_already_gone"}),
        ]
    )

    def fake_call_gone(args: list[object], **kw: Any) -> tuple[int, dict[str, Any]]:
        reply = next(seq3)
        if args[0] == "run-bg":
            cancel_ev3.set()
        return reply

    monkeypatch.setattr(provider, "_call", fake_call_gone)
    with pytest.raises(SandboxGone):
        provider.exec("sid-c", "sleep 60", timeout_sec=60, cancel=cancel_ev3)

    # 4. Cancel when execution explicitly already finished -> confirmed stopped (returns cancelled ExecResult).
    cancel_ev4 = threading.Event()
    seq4 = iter(
        [
            _reply(data={"execution_id": "exec-c4"}),
            _reply(7, error={"type": "api", "code": "execution_already_finished", "message": "already finished"}),
        ]
    )

    def fake_call_finished(args: list[object], **kw: Any) -> tuple[int, dict[str, Any]]:
        reply = next(seq4)
        if args[0] == "run-bg":
            cancel_ev4.set()
        return reply

    monkeypatch.setattr(provider, "_call", fake_call_finished)
    res_fin = provider.exec("sid-c", "sleep 60", timeout_sec=60, cancel=cancel_ev4)
    assert res_fin.exit_code is None and not res_fin.timed_out


@pytest.mark.parametrize("use_cancel", [False, True])
def test_read_file_not_found_falls_back_to_log_file_and_sandbox_gone_propagates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    use_cancel: bool,
) -> None:
    """HIGH 4: rc=5 file not_found on {path}/summary falls back to log_file; sandbox_already_gone raises SandboxGone."""
    provider = DeltaCliSandbox()
    log_path = "/workspace/u/sandbox_logs/delta-result-fb.json"
    out_bytes = b"from-log-fallback"
    out_b64 = base64.b64encode(out_bytes).decode("ascii")
    log_body = json.dumps(
        {
            "stdout": json.dumps(
                {"rc": 11, "out": len(out_bytes), "err": 0, "out_b64": out_b64, "err_b64": ""}
            )
            + "\n"
        }
    )

    read_targets: list[str] = []

    def fake_call(args: list[object], **kw: Any) -> tuple[int, dict[str, Any]]:
        cmd = str(args[0])
        if cmd == "run":
            return _reply(data={"exit_code": 0, "log_file": log_path})
        if cmd == "run-bg":
            return _reply(data={"execution_id": "exec-fb-nf"})
        if cmd == "logs":
            return _reply(data={"finished": True, "exit_code": 0, "log_file": log_path})
        if cmd == "read":
            remote_path = str(args[args.index("--path") + 1])
            output_path = Path(str(args[args.index("--output") + 1]))
            read_targets.append(remote_path)
            if remote_path.endswith("/summary"):
                return _reply(5, error={"type": "not_found", "message": f"path not found: {remote_path}"})
            if remote_path == log_path:
                output_path.write_text(log_body, encoding="utf-8")
                return _reply(data={"size": len(log_body), "digest_verified": True})
        raise AssertionError(f"unexpected _call: {args}")

    monkeypatch.setattr(provider, "_call", fake_call)
    if use_cancel:
        monkeypatch.setattr(provider, "_stream_execution", lambda *a, **kw: (False, None, "", 0))
        res = provider.exec("sid-nf", "echo hi", timeout_sec=10, cancel=threading.Event())
    else:
        res = provider.exec("sid-nf", "echo hi", timeout_sec=10)

    assert (res.exit_code, res.stdout, res.stderr, res.timed_out) == (11, out_bytes, b"", False)
    assert len(read_targets) == 2
    assert read_targets[0].endswith("/summary")
    assert read_targets[1] == log_path

    # Direct read() on missing file (including path containing 'sandbox_logs') raises FileNotFoundError atomically.
    existing = tmp_path / "keep.txt"
    existing.write_bytes(b"preserve-me")
    monkeypatch.setattr(
        provider,
        "_call",
        lambda args, **kw: _reply(5, error={"type": "not_found", "message": f"open {log_path}: no such file"}),
    )
    with pytest.raises(FileNotFoundError):
        provider.read("sid-nf", log_path, existing)
    assert existing.read_bytes() == b"preserve-me"

    # Real sandbox_already_gone (or sandbox message) MUST still raise SandboxGone and stop fallback.
    for gone_reply in (
        _reply(5, error={"type": "not_found", "code": "sandbox_already_gone"}),
        _reply(5, data={"error_code": "sandbox_already_gone"}, error={"type": "not_found"}),
        _reply(5, error={"type": "not_found", "message": "sandbox sid-nf not found"}),
    ):
        def fake_call_gone(args: list[object], _r: tuple[int, dict[str, Any]] = gone_reply, **kw: Any) -> tuple[int, dict[str, Any]]:
            cmd = str(args[0])
            if cmd == "run":
                return _reply(data={"exit_code": 0, "log_file": log_path})
            if cmd == "run-bg":
                return _reply(data={"execution_id": "exec-fb-gone"})
            if cmd == "logs":
                return _reply(data={"finished": True, "exit_code": 0, "log_file": log_path})
            if cmd == "read":
                return _r
            raise AssertionError(f"unexpected _call: {args}")

        monkeypatch.setattr(provider, "_call", fake_call_gone)
        with pytest.raises(SandboxGone):
            if use_cancel:
                provider.exec("sid-nf", "echo hi", timeout_sec=10, cancel=threading.Event())
            else:
                provider.exec("sid-nf", "echo hi", timeout_sec=10)


def test_working_dir_timeout_checks_status_and_raises_gone_for_killed_sandbox(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When delta-cli working-directory hangs on a just-killed sandbox, status check converts timeout to SandboxGone."""
    provider = DeltaCliSandbox()
    calls: list[list[object]] = []

    def fake_call_killed(args: list[object], **kw: Any) -> tuple[int, dict[str, Any]]:
        calls.append(list(args))
        if args[0] == "working-directory":
            assert kw.get("timeout") == 15
            raise SandboxUnknownState("local CLI wait timed out")
        if args[0] == "status":
            return _reply(data={"sandbox_id": "sid-killed", "status": "killed"})
        raise AssertionError(f"unexpected _call: {args}")

    monkeypatch.setattr(provider, "_call", fake_call_killed)
    with pytest.raises(SandboxGone, match="killed"):
        provider.working_dir("sid-killed")
    assert [c[0] for c in calls] == ["working-directory", "status"]

    calls.clear()

    def fake_call_running(args: list[object], **kw: Any) -> tuple[int, dict[str, Any]]:
        calls.append(list(args))
        if args[0] == "working-directory":
            raise SandboxUnknownState("local CLI wait timed out")
        if args[0] == "status":
            return _reply(data={"sandbox_id": "sid-live", "status": "running"})
        raise AssertionError(f"unexpected _call: {args}")

    monkeypatch.setattr(provider, "_call", fake_call_running)
    with pytest.raises(SandboxUnknownState, match="local CLI wait timed out"):
        provider.working_dir("sid-live")
    assert [c[0] for c in calls] == ["working-directory", "status"]

    calls.clear()

    def fake_exec_terminating(args: list[object], **kw: Any) -> tuple[int, dict[str, Any]]:
        calls.append(list(args))
        if args[0] == "run":
            raise SandboxUnknownState("local CLI wait timed out")
        if args[0] == "status":
            return _reply(data={"sandbox_id": "sid-term", "status": "terminating"})
        raise AssertionError(f"unexpected _call: {args}")

    monkeypatch.setattr(provider, "_call", fake_exec_terminating)
    with pytest.raises(SandboxGone, match="terminating"):
        provider.exec("sid-term", "true", timeout_sec=30)
    assert [c[0] for c in calls] == ["run", "status"]
