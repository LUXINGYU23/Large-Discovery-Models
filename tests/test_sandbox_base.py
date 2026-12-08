from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from ldm_tts.sandbox import (
    ExecResult,
    FakeSandboxProvider,
    LedgerProvider,
    SandboxCreateError,
    SandboxError,
    SandboxGone,
    SandboxSpec,
    SandboxTransferError,
    SandboxUnknownState,
    append,
    reap,
)
from ldm_tts.sandbox.__main__ import main as sandbox_cli_main
from ldm_tts.sandbox.base import (
    cleanup,
    install_cleanup,
    register,
    reset_cleanup,
    unregister,
)


def test_spec_and_exception_hierarchy() -> None:
    spec = SandboxSpec("img", 2, "4Gi")
    assert (spec.gpu, spec.max_life_min, spec.ready_timeout_sec, spec.shared_workspace, spec.key) == (
        0,
        60,
        600,
        False,
        "",
    )
    err = SandboxCreateError("boom", retryable=True)
    assert isinstance(err, SandboxError) and err.retryable is True
    assert issubclass(SandboxGone, SandboxError)
    assert issubclass(SandboxUnknownState, SandboxError)
    assert issubclass(SandboxTransferError, SandboxError)


def test_cleanup_continues_past_provider_errors() -> None:
    killed: list[str] = []

    class BrokenProvider:
        def kill(self, sid: str) -> None:
            raise RuntimeError("broken")

    class GoodProvider:
        def kill(self, sid: str) -> None:
            killed.append(sid)

    bad = BrokenProvider()
    good = GoodProvider()
    register(bad, "s-bad")
    register(good, "s-good")
    try:
        cleanup()
        assert killed == ["s-good"]
    finally:
        unregister(bad, "s-bad")
        unregister(good, "s-good")


def test_reset_and_install_cleanup_roundtrip() -> None:
    try:
        reset_cleanup()
        install_cleanup()
        install_cleanup()
    finally:
        install_cleanup()


def test_signal_cleanup_main_and_worker_registration(tmp_path: Path) -> None:
    output = tmp_path / "cleaned"
    script = """import os, signal, sys, threading
from ldm_tts.sandbox.base import register, reset_cleanup, install_cleanup, _signal_handler
assert signal.getsignal(signal.SIGTERM) is _signal_handler
reset_cleanup()
install_cleanup()
handler = signal.getsignal(signal.SIGTERM)
install_cleanup()
assert signal.getsignal(signal.SIGTERM) is handler
class P:
    def kill(self, sid):
        with open(sys.argv[1], "a", encoding="utf-8") as f:
            f.write(sid + "\\n")
p = P()
register(p, "main")
t = threading.Thread(target=register, args=(p, "worker"))
t.start()
t.join()
os.kill(os.getpid(), signal.SIGTERM)
"""
    proc = subprocess.run([sys.executable, "-c", script, str(output)], check=False)
    assert proc.returncode == -signal.SIGTERM
    assert set(output.read_text(encoding="utf-8").splitlines()) == {"main", "worker"}


def test_signal_handler_chains_previous_callable(tmp_path: Path) -> None:
    output = tmp_path / "chained"
    script = """import os, signal, sys
from ldm_tts.sandbox.base import reset_cleanup, install_cleanup, register
reset_cleanup()
def prev(signum, frame):
    with open(sys.argv[1], "a", encoding="utf-8") as f:
        f.write(f"prev:{signum}\\n")
    raise SystemExit(42)
signal.signal(signal.SIGTERM, prev)
install_cleanup()
class P:
    def kill(self, sid):
        with open(sys.argv[1], "a", encoding="utf-8") as f:
            f.write(f"kill:{sid}\\n")
register(P(), "s1")
os.kill(os.getpid(), signal.SIGTERM)
"""
    proc = subprocess.run([sys.executable, "-c", script, str(output)], check=False)
    assert proc.returncode == 42
    assert output.read_text(encoding="utf-8").splitlines() == ["kill:s1", f"prev:{signal.SIGTERM}"]


def test_fake_provider_lifecycle_cancel_timeout_and_faults(tmp_path: Path) -> None:
    provider = FakeSandboxProvider(platform_uid="1001")
    try:
        sid = provider.create(SandboxSpec("fake-img", 2, "4Gi"))
        assert provider.working_dir(sid) == f"/workspace/1001/{sid}"
        assert provider.expose(sid, 8900) == "http://127.0.0.1:8900"

        src = tmp_path / "in.bin"
        src.write_bytes(b"hello\x00world")
        provider.write(sid, "/workspace/data.bin", src)
        dst = tmp_path / "nested" / "out.bin"
        provider.read(sid, "/workspace/data.bin", dst)
        assert dst.read_bytes() == b"hello\x00world"

        with pytest.raises(SandboxTransferError):
            provider.read(sid, "/workspace/does-not-exist", tmp_path / "missing")

        tree_src = tmp_path / "tree_src"
        tree_src.mkdir()
        (tree_src / "a.txt").write_text("alpha", encoding="utf-8")
        provider.upload(sid, tree_src, "/workspace/tree")
        tree_dst = tmp_path / "tree_dst"
        provider.pull(sid, "/workspace/tree", tree_dst)
        assert (tree_dst / "a.txt").read_text(encoding="utf-8") == "alpha"

        timed = provider.exec(sid, "sleep 5", timeout_sec=0.2)
        assert timed.timed_out and timed.exit_code is None

        already_cancelled = threading.Event()
        already_cancelled.set()
        res_pre = provider.exec(sid, "echo hi", timeout_sec=5, cancel=already_cancelled)
        assert res_pre.exit_code is None and not res_pre.timed_out

        cancel = threading.Event()
        results: list[ExecResult] = []
        worker = threading.Thread(
            target=lambda: results.append(
                provider.exec(sid, "touch /workspace/started; sleep 10", timeout_sec=10, cancel=cancel)
            )
        )
        worker.start()
        deadline = time.monotonic() + 5
        while not (provider.sandboxes[sid] / "workspace" / "started").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        cancel.set()
        worker.join(timeout=5)
        assert not worker.is_alive()
        assert results[0].exit_code is None and not results[0].timed_out

        provider.exec_error = SandboxUnknownState("injected")
        with pytest.raises(SandboxUnknownState):
            provider.exec(sid, "true", timeout_sec=1)
        provider.exec_error = None

        provider.on_exec = lambda *_a: ExecResult(7, b"override", b"", False, 0.0)
        assert provider.exec(sid, "true", timeout_sec=1).exit_code == 7
        provider.on_exec = None

        provider.write_error = SandboxTransferError("write fail")
        with pytest.raises(SandboxTransferError):
            provider.write(sid, "/workspace/x", src)
        provider.write_error = None

        provider.read_error = SandboxTransferError("read fail")
        with pytest.raises(SandboxTransferError):
            provider.read(sid, "/workspace/data.bin", dst)
        provider.read_error = None

        provider.create_error = SandboxCreateError("quota", retryable=False)
        with pytest.raises(SandboxCreateError):
            provider.create(SandboxSpec("fake-img", 1, "1Gi"))
        provider.create_error = None

        provider.on_create = lambda _spec: "custom-sid"
        assert provider.create(SandboxSpec("fake-img", 1, "1Gi")) == "custom-sid"
        provider.on_create = None

        provider.kill_error = SandboxError("kill fail")
        with pytest.raises(SandboxError):
            provider.kill(sid)
        provider.kill_error = None

        provider.kill(sid)
        assert sid in provider.killed
        with pytest.raises(SandboxGone):
            provider.working_dir(sid)
    finally:
        provider.close()


def test_ledger_provider_and_host_scoped_reap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = tmp_path / "sandbox_ledger.jsonl"
    assert reap(ledger, {}) == []

    fake = FakeSandboxProvider()
    try:
        recorded = LedgerProvider(fake, "fake", ledger, owner="test-run")
        sid = recorded.create(SandboxSpec("img", 1, "1Gi"))
        assert recorded.working_dir(sid) == "/workspace"
        recorded.kill(sid)
    finally:
        fake.close()

    rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    assert [row["event"] for row in rows] == ["create", "kill"]
    assert rows[0]["sandbox_id"] == sid and rows[0]["key"] == rows[1]["key"] and rows[0]["owner"] == "test-run"

    host_ledger = tmp_path / "host_ledger.jsonl"
    monkeypatch.setattr(socket, "gethostname", lambda: "machine-a")
    monkeypatch.delenv("OPENSANDBOX_ID", raising=False)
    append(host_ledger, "create", "local-dead", "p", pid=99999999)
    append(host_ledger, "create", "local-alive", "p", pid=os.getpid())
    monkeypatch.setenv("OPENSANDBOX_ID", "container-b")
    append(host_ledger, "create", "remote-other", "p", pid=1)
    monkeypatch.setenv("OPENSANDBOX_ID", "container-a")
    append(host_ledger, "create", "container-local", "p", pid=99999999)
    with host_ledger.open("a", encoding="utf-8") as stream:
        stream.write(
            "\n" + json.dumps({"event": "create", "sandbox_id": "legacy", "provider": "p", "pid": 99999999}) + "\n"
        )

    killed: list[str] = []
    providers = {"p": SimpleNamespace(kill=killed.append)}
    assert reap(host_ledger, providers) == ["container-local", "legacy"]
    # Remote hosts are reaped under all_hosts=True even if their PID matches a live local PID (e.g. PID 1).
    assert reap(host_ledger, providers, all_hosts=True) == ["local-dead", "local-alive", "remote-other"]
    assert killed == ["container-local", "legacy", "local-dead", "local-alive", "remote-other"]


def test_sandbox_cli_reap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    cfg_path = tmp_path / "runtime.json"
    ledger = tmp_path / "ledger.jsonl"
    cfg_path.write_text(
        json.dumps(
            {
                "mode": "remote_sandbox",
                "sandbox": {
                    "provider": "local_docker",
                    "profile": "cpu",
                    "ledger": str(ledger),
                    "providers": {"local_docker": {"type": "docker"}},
                    "profiles": {"cpu": {"cpu": 2, "memory": "4Gi"}},
                },
            }
        ),
        encoding="utf-8",
    )
    append(ledger, "create", "sb-dead", "local_docker", pid=99999999)
    killed: list[str] = []
    monkeypatch.setattr(
        "ldm_tts.sandbox.__main__._build_raw_provider",
        lambda name, cfg: SimpleNamespace(kill=killed.append),
    )

    rc = sandbox_cli_main(["reap", "--config", str(cfg_path)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"reaped": ["sb-dead"], "count": 1}
    assert killed == ["sb-dead"]

    # Explicit --ledger overrides placeholder in config.
    cfg_placeholder = tmp_path / "placeholder.json"
    cfg_placeholder.write_text(
        json.dumps(
            {
                "mode": "remote_sandbox",
                "sandbox": {
                    "provider": "local_docker",
                    "profile": "cpu",
                    "ledger": "{run_dir}/sandbox_ledger.jsonl",
                    "providers": {"local_docker": {"type": "docker"}},
                    "profiles": {"cpu": {"cpu": 2, "memory": "4Gi"}},
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        sandbox_cli_main(["reap", "--config", str(cfg_placeholder)])
    rc2 = sandbox_cli_main(["reap", "--config", str(cfg_placeholder), "--ledger", str(ledger), "--all-hosts"])
    assert rc2 == 0
    assert json.loads(capsys.readouterr().out) == {"reaped": [], "count": 0}


def test_sandbox_package_import_is_dependency_light() -> None:
    script = """
import builtins, sys
blocked = {"tasks", "numpy", "openai", "torch", "yaml"}
orig = builtins.__import__
def guard(name, *args, **kwargs):
    if name.split(".", 1)[0] in blocked:
        raise AssertionError(f"unexpected import: {name}")
    return orig(name, *args, **kwargs)
builtins.__import__ = guard
import ldm_tts.sandbox
assert not blocked.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-c", script], check=True)
