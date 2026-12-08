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
