"""Unit tests for RemoteToolHost, SidecarTransport, TeacherPi remote mode, and Evaluator pause/resume."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from ldm_tts.campaign import CampaignBudget, CampaignRecipe, CampaignRequest, run_campaign
from ldm_tts.contracts import RawProposal
from ldm_tts.contracts.evaluation import EvaluationPaused
from ldm_tts.engine.expansion import ExpansionResult
from ldm_tts.harness.protocol import HarnessInfraError, HarnessToolError, HarnessToolRequest
from ldm_tts.harness.research_runtime import research_contract

from ldm_rl.cases.adapter import CaseAdapter
from ldm_rl.cases.config import load_case
from ldm_rl.cases.scorer import ScorerInfraError
from ldm_rl.profile import PROFILE_DIR, load_profile
from ldm_rl.providers.config import ModelSpec
from ldm_rl.sandbox.base import SandboxSpec
from ldm_rl.sandbox.fake import FakeSandboxProvider
from ldm_rl.sandbox.ledger import LedgerProvider
from ldm_rl.tts import campaign as campaign_module
from ldm_rl.tts import runtime as runtime_module
from ldm_rl.tts.tool_host import RemoteToolHost
from ldm_rl.tts.transport import DockerTransport, ProcessTransport


def _req(profile_id: str, op: str, args: dict, *, turn_id: str | None = "turn_01", cancel=None):
    return HarnessToolRequest(
        profile_id=profile_id,
        turn_id=turn_id,
        op=op,
        args=args,
        cancelled=cancel or threading.Event(),
    )


def _make_workspace(artifact_root: Path, profile_id: str) -> Path:
    ws = artifact_root / "sessions" / profile_id / "workspace"
    (ws / ".ldm-resources").mkdir(parents=True, exist_ok=True)
    (ws / ".ldm-resources" / "AGENTS.md").write_text("host agents", encoding="utf-8")
    (ws / "inputs").mkdir(parents=True, exist_ok=True)
    return ws


def test_remote_tool_host_all_ops_and_permissions_and_sync(tmp_path):
    provider = FakeSandboxProvider(platform_uid="u42")
    ledger_path = tmp_path / "ledger.jsonl"
    tracked = LedgerProvider(provider, "fake", ledger_path, owner="test")
    artifact_root = tmp_path / "artifacts"
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "state.json").write_text('{"round": 0}', encoding="utf-8")
    ws = _make_workspace(artifact_root, "research_01")
    (ws / ".web-evidence").mkdir(parents=True, exist_ok=True)
    (ws / ".web-evidence" / "ev.txt").write_text("host evidence", encoding="utf-8")

    host = RemoteToolHost(
        tracked,
        lambda pid: SandboxSpec(image="fake-agent", cpu=2, memory="2Gi", key=f"k-{pid}"),
        {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
        artifact_root=artifact_root,
        mounts={"/workspace/inputs": inputs},
        guest_env={"PATH": f"{provider._bin_dir}:{os.environ.get('PATH', '')}", "CUSTOM_FLAG": "ok"},
        max_rpc_bytes=1024,
    )
    try:
        opened = host(_req("research_01", "open", {"workspace": "sessions/research_01/workspace", "readOnly": ["/workspace/inputs"]}))
        sid = opened["sandbox_id"]
        assert opened["sandboxId"] == sid
        assert sid in provider.sandboxes
        assert opened["image"] == "fake-agent"
        assert opened["reseeded"] is False
        assert opened["opened_at"]
        assert opened["readOnly"] == ["/workspace/inputs"]

        # open persists pending-sync state to tool_backend.json.
        turn_dir = artifact_root / "sessions/research_01/turns/turn_01"
        persisted_open = json.loads((turn_dir / "tool_backend.json").read_text(encoding="utf-8"))
        assert persisted_open["sandbox_id"] == sid
        assert persisted_open["synced"] is False
        assert persisted_open["read_only"] == ["/workspace/inputs"]

        # Populate files inside platform dirs to verify exclusion during sync.
        (provider.sandboxes[sid] / "workspace" / "delta_logs" / "run.log").write_text("log", encoding="utf-8")
        (provider.sandboxes[sid] / "workspace" / "u42" / sid / "meta.txt").write_text("platform", encoding="utf-8")

        # Re-open in same host (e.g. sidecar restart) reuses sandbox with reseeded=False.
        reopened = host(_req("research_01", "open", {"workspace": "sessions/research_01/workspace", "readOnly": ["/workspace/inputs"]}))
        assert reopened["sandbox_id"] == sid
        assert reopened["reseeded"] is False

        # Read-only /workspace/inputs refuses write_file and mkdir.
        with pytest.raises(HarnessToolError) as exc_info:
            host(_req("research_01", "write_file", {
                "path": "/workspace/inputs/evil.txt",
                "dataBase64": base64.b64encode(b"nope").decode("ascii"),
            }))
        assert exc_info.value.code in ("EACCES", "EROFS")
        assert not (provider.sandboxes[sid] / "workspace" / "inputs" / "evil.txt").exists()

        with pytest.raises(HarnessToolError) as exc_info:
            host(_req("research_01", "mkdir", {"path": "/workspace/inputs/newdir"}))
        assert exc_info.value.code in ("EACCES", "EROFS")

        # put_resource writes read-only file into .web-evidence and .ldm-resources.
        put_res = host(_req("research_01", "put_resource", {
            "root": ".web-evidence",
            "relativePath": "nested/doc.txt",
            "dataBase64": base64.b64encode(b"evidence-body").decode("ascii"),
        }))
        assert put_res == {"path": "/workspace/.web-evidence/nested/doc.txt"}
        read_ev = host(_req("research_01", "read_file", {"path": "/workspace/.web-evidence/nested/doc.txt"}))
        assert base64.b64decode(read_ev["dataBase64"]) == b"evidence-body"
        with pytest.raises(HarnessToolError) as e_ro_res:
            host(_req("research_01", "write_file", {
                "path": "/workspace/.web-evidence/nested/doc.txt",
                "dataBase64": base64.b64encode(b"tamper").decode("ascii"),
            }))
        assert e_ro_res.value.code in ("EACCES", "EROFS")

        # mkdir + write_file (binary) + read_file + access + stat
        assert host(_req("research_01", "mkdir", {"path": "/workspace/sub/dir"})) == {}
        binary = b"\x00\x01hello\xff\nworld"
        assert host(_req("research_01", "write_file", {
            "path": "/workspace/sub/dir/data.bin",
            "dataBase64": base64.b64encode(binary).decode("ascii"),
        })) == {}
        # Temp staging directory in /ldm/tmp must be cleaned immediately.
        assert list((provider.sandboxes[sid] / "ldm" / "tmp").iterdir()) == []

        read_res = host(_req("research_01", "read_file", {"path": "/workspace/sub/dir/data.bin"}))
        assert base64.b64decode(read_res["dataBase64"]) == binary
        assert host(_req("research_01", "access", {"path": "/workspace/sub/dir/data.bin"})) == {}

        st_file = host(_req("research_01", "stat", {"path": "/workspace/sub/dir/data.bin"}))
        assert st_file == {"type": "file", "size": len(binary), "realpath": "/workspace/sub/dir/data.bin"}
        st_dir = host(_req("research_01", "stat", {"path": "/workspace/sub/dir"}))
        assert st_dir["type"] == "dir" and st_dir["realpath"] == "/workspace/sub/dir"

        # Error mappings: ENOENT, EISDIR, EACCES, EFBIG
        with pytest.raises(HarnessToolError) as e_noent:
            host(_req("research_01", "read_file", {"path": "/workspace/does_not_exist"}))
        assert e_noent.value.code == "ENOENT"

        with pytest.raises(HarnessToolError) as e_isdir:
            host(_req("research_01", "read_file", {"path": "/workspace/sub/dir"}))
        assert e_isdir.value.code == "EISDIR"

        secret = provider.sandboxes[sid] / "workspace" / "unreadable.txt"
        secret.write_text("hidden", encoding="utf-8")
        secret.chmod(0o000)
        try:
            with pytest.raises(HarnessToolError) as e_acc:
                host(_req("research_01", "read_file", {"path": "/workspace/unreadable.txt"}))
            assert e_acc.value.code == "EACCES"
            with pytest.raises(HarnessToolError) as e_acc2:
                host(_req("research_01", "access", {"path": "/workspace/unreadable.txt"}))
            assert e_acc2.value.code == "EACCES"
        finally:
            secret.chmod(0o644)
            secret.unlink()

        big = provider.sandboxes[sid] / "workspace" / "big.bin"
        big.write_bytes(b"a" * 2048)
        with pytest.raises(HarnessToolError) as e_big:
            host(_req("research_01", "read_file", {"path": "/workspace/big.bin"}))
        assert e_big.value.code == "EFBIG"
        big.unlink()

        # exec: merged stdout+stderr order, exit code, env, truncation (>max_rpc_bytes), cancel
        ex = host(_req("research_01", "exec", {
            "command": "printf 'one\\n'; printf 'two\\n' >&2; printf '%s\\n' \"$CUSTOM_FLAG\"; exit 7",
            "cwd": "/workspace",
            "timeoutSec": 10,
            "shell": ["/bin/bash", "-c"],
            "env": None,
        }))
        assert ex["exitCode"] == 7
        assert ex["timedOut"] is False
        assert ex["truncatedHead"] is False
        assert base64.b64decode(ex["outputBase64"]) == b"one\ntwo\nok\n"

        shlvl = host(_req("research_01", "exec", {
            "command": "printf '%s' \"$SHLVL\"",
            "cwd": "/workspace",
            "env": {"PATH": f"{provider._bin_dir}:{os.environ.get('PATH', '')}", "SHLVL": "42"},
        }))
        assert shlvl["exitCode"] == 0
        assert base64.b64decode(shlvl["outputBase64"]) == b"1"

        big_out = host(_req("research_01", "exec", {
            "command": "python3 -c \"import sys; sys.stdout.write('A'*1500 + 'TAIL')\"",
            "cwd": "/workspace",
            "timeoutSec": 10,
            "shell": ["/bin/bash", "-c"],
            "env": None,
        }))
        assert big_out["exitCode"] == 0
        assert big_out["truncatedHead"] is True
        decoded = base64.b64decode(big_out["outputBase64"])
        assert len(decoded) == 1024 and decoded.endswith(b"TAIL")

        cancel_ev = threading.Event()
        timer = threading.Timer(0.2, cancel_ev.set)
        timer.start()
        try:
            cancelled_res = host(_req("research_01", "exec", {
                "command": "sleep 30",
                "cwd": "/workspace",
                "timeoutSec": 30,
                "shell": ["/bin/bash", "-c"],
                "env": None,
            }, cancel=cancel_ev))
        finally:
            timer.cancel()
        assert cancelled_res["exitCode"] is None
        assert cancelled_res["timedOut"] is False

        # sync: excludes ./inputs, ./.ldm-resources, ./.web-evidence, ./delta_logs, ./u42; preserves host dirs
        sync_res = host(_req("research_01", "sync", {}))
        assert sync_res["files"] >= 1
        assert (ws / "sub/dir/data.bin").read_bytes() == binary
        assert (ws / ".ldm-resources/AGENTS.md").read_text(encoding="utf-8") == "host agents"
        assert (ws / ".web-evidence/ev.txt").read_text(encoding="utf-8") == "host evidence"
        assert (ws / "inputs").is_dir() and list((ws / "inputs").iterdir()) == []
        assert not (ws / "delta_logs").exists()
        assert not (ws / "u42").exists()
        assert json.loads((turn_dir / "tool_backend.json").read_text(encoding="utf-8"))["synced"] is True

        # release destroys sid idempotently.
        assert host(_req("research_01", "release", {"turnId": "turn_01"})) == {"released": True}
        assert sid not in provider.sandboxes
        assert host(_req("research_01", "release", {"turnId": "turn_01"})) == {"released": False}

        # tool_rpc.jsonl logged every call (success and error) without big output bodies.
        rpc_log = artifact_root / "sessions/research_01/turns/turn_01/tool_rpc.jsonl"
        rows = [json.loads(line) for line in rpc_log.read_text(encoding="utf-8").splitlines()]
        ops = [row["op"] for row in rows]
        assert {
            "open", "write_file", "mkdir", "read_file", "access", "stat", "put_resource", "exec", "sync", "release",
        } <= set(ops)
        assert any(row["error"] and row["error"]["code"] in ("EACCES", "EROFS") for row in rows)
        assert all("outputBase64" not in row and "dataBase64" not in row for row in rows)

        # New host on same turn after input.json + prior open sets reseeded=True, persists synced=False,
        # close() preserves pending-sync sid2, and a third host recovers via sync(resumeSandboxId) + release.
        (turn_dir / "input.json").write_text("{}", encoding="utf-8")
        host2 = RemoteToolHost(
            tracked,
            lambda pid: SandboxSpec(image="fake-agent", cpu=2, memory="2Gi", key=f"k2-{pid}"),
            {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
            artifact_root=artifact_root,
            mounts={"/workspace/inputs": inputs},
        )
        res2 = host2(_req("research_01", "open", {"workspace": "sessions/research_01/workspace", "readOnly": ["/workspace/inputs"]}))
        sid2 = res2["sandbox_id"]
        assert res2["reseeded"] is True
        assert sid2 != sid
        host2.close()
        assert sid2 in provider.sandboxes  # pending-sync sandbox preserved across close()!

        host3 = RemoteToolHost(
            tracked,
            lambda pid: SandboxSpec(image="fake-agent", cpu=2, memory="2Gi", key=f"k3-{pid}"),
            {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
            artifact_root=artifact_root,
            mounts={"/workspace/inputs": inputs},
        )
        try:
            host3(_req("research_01", "sync", {"turnId": "turn_01", "resumeSandboxId": sid2}))
            assert host3(_req("research_01", "release", {"turnId": "turn_01"})) == {"released": True}
        finally:
            host3.close()
    finally:
        host.close()
        host.close()  # idempotent
        provider.close()

    # Every create in ledger has a matching kill.
    assert provider.sandboxes == {}
    events = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines()]
    created = {e["sandbox_id"] for e in events if e["event"] == "create"}
    killed = {e["sandbox_id"] for e in events if e["event"] == "kill"}
    assert created and created == killed


def test_remote_tool_host_short_rpcs_omit_cancel_and_precheck_cancelled(tmp_path):
    provider = FakeSandboxProvider()
    artifact_root = tmp_path / "artifacts"
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    _make_workspace(artifact_root, "research_01")

    exec_calls: list[tuple[str, float, object]] = []
    orig_exec = provider.exec

    def spy_exec(sid, command, *, timeout_sec, cancel=None):
        exec_calls.append((command, timeout_sec, cancel))
        return orig_exec(sid, command, timeout_sec=timeout_sec, cancel=cancel)

    provider.exec = spy_exec
    host = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="fake-agent", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
        artifact_root=artifact_root,
        mounts={"/workspace/inputs": inputs},
    )
    try:
        host(_req("research_01", "open", {"workspace": "sessions/research_01/workspace", "readOnly": ["/workspace/inputs"]}))
        exec_calls.clear()

        # Short internal file RPCs omit cancel (None) and pass timeout_sec=60 to hit sync fast path.
        host(_req("research_01", "mkdir", {"path": "/workspace/d"}))
        host(_req("research_01", "write_file", {
            "path": "/workspace/d/f.txt",
            "dataBase64": base64.b64encode(b"hi").decode("ascii"),
        }))
        host(_req("research_01", "read_file", {"path": "/workspace/d/f.txt"}))
        host(_req("research_01", "access", {"path": "/workspace/d/f.txt"}))
        host(_req("research_01", "stat", {"path": "/workspace/d/f.txt"}))
        assert len(exec_calls) == 5
        assert all(timeout == 60 and cancel is None for _, timeout, cancel in exec_calls)

        # Bash exec forwards request.cancelled to provider.exec.
        exec_calls.clear()
        ev = threading.Event()
        host(_req("research_01", "exec", {"command": "echo ok", "cwd": "/workspace", "timeoutSec": 15}, cancel=ev))
        assert len(exec_calls) == 1
        assert exec_calls[0][1] == 15.0
        assert exec_calls[0][2] is ev

        # Pre-cancelled short RPCs fail fast with ECANCELED without calling provider.exec.
        exec_calls.clear()
        cancelled = threading.Event()
        cancelled.set()
        for op, args in (
            ("mkdir", {"path": "/workspace/x"}),
            ("write_file", {"path": "/workspace/x.txt", "dataBase64": base64.b64encode(b"1").decode("ascii")}),
            ("read_file", {"path": "/workspace/d/f.txt"}),
            ("access", {"path": "/workspace/d/f.txt"}),
            ("stat", {"path": "/workspace/d/f.txt"}),
            ("put_resource", {"root": ".web-evidence", "relativePath": "a.txt", "dataBase64": base64.b64encode(b"1").decode("ascii")}),
        ):
            with pytest.raises(HarnessToolError) as exc_info:
                host(_req("research_01", op, args, cancel=cancelled))
            assert exc_info.value.code == "ECANCELED"
        assert exec_calls == []

        host(_req("research_01", "sync", {}))
        host(_req("research_01", "release", {"turnId": "turn_01"}))
    finally:
        host.close()
        provider.close()


def test_remote_tool_host_cross_restart_sync_preserves_readonly_and_release_by_sid(tmp_path):
    provider = FakeSandboxProvider()
    artifact_root = tmp_path / "artifacts"
    ws = _make_workspace(artifact_root, "research_01")

    host1 = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="fake-agent", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
        artifact_root=artifact_root,
    )
    opened = host1(_req(
        "research_01",
        "open",
        {"workspace": "sessions/research_01/workspace", "readOnly": ["/workspace/reference"]},
        turn_id="turn_01",
    ))
    sid = opened["sandboxId"]
    ref_dir = provider.sandboxes[sid] / "workspace" / "reference"
    ref_dir.chmod(0o755)
    (ref_dir / "secret_ref.txt").write_text("do-not-pull", encoding="utf-8")
    host1(_req(
        "research_01",
        "write_file",
        {"path": "/workspace/candidate.json", "dataBase64": base64.b64encode(b'{"x":1}').decode("ascii")},
        turn_id="turn_01",
    ))
    # Close host1 before sync completes -> pending-sync sid must NOT be destroyed!
    host1.close()
    assert sid in provider.sandboxes

    # Fresh host2 skips open and calls sync(turnId, resumeSandboxId) directly.
    host2 = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="fake-agent", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
        artifact_root=artifact_root,
    )
    try:
        sync_res = host2(_req(
            "research_01",
            "sync",
            {"turnId": "turn_01", "resumeSandboxId": sid},
            turn_id="turn_01",
        ))
        assert sync_res["files"] >= 1
        assert (ws / "candidate.json").read_text(encoding="utf-8") == '{"x":1}'
        assert (ws / "reference").is_dir()
        assert not (ws / "reference" / "secret_ref.txt").exists()
        tb = json.loads((artifact_root / "sessions/research_01/turns/turn_01/tool_backend.json").read_text())
        assert tb["synced"] is True

        # Release by explicit resumeSandboxId on a third fresh host also works idempotently.
        host3 = RemoteToolHost(
            provider,
            lambda pid: SandboxSpec(image="fake-agent", cpu=1, memory="1Gi", key=pid),
            {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
            artifact_root=artifact_root,
        )
        try:
            assert host3(_req("research_01", "release", {"resumeSandboxId": sid}, turn_id="turn_01")) == {"released": True}
            assert sid not in provider.sandboxes
            assert host3(_req("research_01", "release", {"turnId": "turn_01"}, turn_id="turn_01")) == {"released": False}
        finally:
            host3.close()
    finally:
        host2.close()
        provider.close()


def test_remote_tool_host_four_way_concurrent_open_and_exec(tmp_path):
    provider = FakeSandboxProvider()
    artifact_root = tmp_path / "artifacts"
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    profiles = [f"research_{i:02d}" for i in range(1, 5)]
    for pid in profiles:
        _make_workspace(artifact_root, pid)

    barrier = threading.Barrier(4, timeout=10)
    orig_exec = provider.exec

    def sync_exec(sid, cmd, *, timeout_sec, cancel=None):
        if "CONCURRENT_MARKER" in cmd:
            barrier.wait()
        return orig_exec(sid, cmd, timeout_sec=timeout_sec, cancel=cancel)

    provider.exec = sync_exec
    host = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="fake-agent", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
        artifact_root=artifact_root,
        mounts={"/workspace/inputs": inputs},
    )

    def run_profile(pid: str):
        opened = host(_req(pid, "open", {"workspace": f"sessions/{pid}/workspace", "readOnly": ["/workspace/inputs"]}, turn_id=f"t_{pid}"))
        host(_req(pid, "write_file", {
            "path": "/workspace/mine.txt",
            "dataBase64": base64.b64encode(pid.encode()).decode("ascii"),
        }, turn_id=f"t_{pid}"))
        ex = host(_req(pid, "exec", {
            "command": "echo CONCURRENT_MARKER && cat /workspace/mine.txt",
            "cwd": "/workspace",
            "timeoutSec": 10,
            "shell": ["/bin/bash", "-c"],
            "env": None,
        }, turn_id=f"t_{pid}"))
        host(_req(pid, "sync", {}, turn_id=f"t_{pid}"))
        return opened["sandbox_id"], base64.b64decode(ex["outputBase64"]).decode()

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = dict(zip(profiles, pool.map(run_profile, profiles), strict=True))
        sids = [sid for sid, _ in results.values()]
        assert len(set(sids)) == 4
        for pid, (_, out) in results.items():
            assert pid in out
            assert (artifact_root / "sessions" / pid / "workspace" / "mine.txt").read_text() == pid
    finally:
        host.close()
        provider.close()
    assert provider.sandboxes == {}


def test_transports_and_teacher_pi_remote_probe_and_resume(tmp_path, monkeypatch):
    # 1. ProcessTransport never invokes docker, keeps base_url stable across exposed port changes,
    # and freezes resources into run_dir/pi-runtime/resources.
    def forbid_docker(*args, **kwargs):
        cmd = args[0] if args else kwargs.get("args", [])
        if cmd and str(cmd[0]) == "docker":
            raise AssertionError("ProcessTransport must never invoke docker")
        return subprocess.CompletedProcess(cmd, 0, stdout="v24.0.0\n", stderr="")

    monkeypatch.setattr("ldm_rl.tts.transport.subprocess.run", forbid_docker)
    snap_a = tmp_path / "snap_a"
    snap_b = tmp_path / "snap_b"
    for snap, marker in ((snap_a, "v1"), (snap_b, "v2")):
        (snap / "skills" / "experimental-design").mkdir(parents=True)
        (snap / "AGENTS.md").write_text(f"agents-{marker}", encoding="utf-8")
        (snap / "runtime.md").write_text("runtime", encoding="utf-8")
        (snap / "settings.json").write_text(json.dumps({"compaction": {"enabled": True}}), encoding="utf-8")
        (snap / "skills" / "experimental-design" / "SKILL.md").write_text(marker, encoding="utf-8")

    run_dir = tmp_path / "run"
    harness_dir = tmp_path / "harnesses" / "pi"
    (harness_dir / "dist").mkdir(parents=True)
    (harness_dir / "dist" / "main.js").write_text("", encoding="utf-8")

    pt1 = ProcessTransport(run_dir, harness_dir=harness_dir, local_url="http://127.0.0.1:8900", profile_dir=snap_a, code_commit="abc")
    res1 = pt1.resources()
    assert res1 == run_dir / "pi-runtime/resources"
    assert (res1 / "AGENTS.md").read_text() == "agents-v1"
    assert pt1.base_url("http://tunnel.example:21111/k/tok123/r/camp1") == "http://127.0.0.1:8900/k/tok123/r/camp1"
    assert pt1.identity() == {
        "transport": "process",
        "node": "v24.0.0",
        "harness_dir": str(harness_dir.resolve()),
        "code_commit": "abc",
    }

    # Resuming from snap_b with a different exposed port keeps resources & base_url identical.
    pt2 = ProcessTransport(run_dir, harness_dir=harness_dir, local_url="http://127.0.0.1:8900", profile_dir=snap_b, code_commit="abc")
    assert pt2.resources() == res1
    assert (pt2.resources() / "AGENTS.md").read_text() == "agents-v1"
    assert pt2.base_url("http://tunnel.example:29999/k/tok123/r/camp1") == "http://127.0.0.1:8900/k/tok123/r/camp1"
    pt2.close()

    # 2. DockerTransport omits /dev/kvm and guest_cache mounts when tool_backend="remote".
    dt = DockerTransport(
        "ldm-pi-harness:0.5.0",
        tmp_path / "docker_run",
        sidecar_resources={"cpus": 4, "memory_mb": 4096},
        tool_backend="remote",
        guest_cache=None,
        image_id="sha256:abc",
    )
    dt.start("http://127.0.0.1:8900/k/tok/r/camp")
    try:
        inputs = tmp_path / "in"
        inputs.mkdir()
        cmd = dt.command(tmp_path / "pool", inputs=inputs, agents_file=None)
        assert "/dev/kvm" not in cmd
        mounts = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--mount"]
        assert not any("gondolin/images" in m or "gondolin/task-builds" in m for m in mounts)
        assert dt.base_url("http://172.17.0.1:8900/k/tok/r/camp") == "http://127.0.0.1:8900/k/tok/r/camp"
        assert dt.identity() == {"transport": "docker", "image": "sha256:abc"}
    finally:
        dt.close(cleanup=False)

    # 3. TeacherPi remote mode: no load_pi_guest_runtime, probes sandbox_env.json once, reuses on resume,
    # removes guestResources, widens timeout to wall+900, and closes RemoteToolHost in finally.
    monkeypatch.setattr(runtime_module, "load_pi_guest_runtime", lambda *a, **k: pytest.fail("must not load gondolin guest"))
    provider = FakeSandboxProvider()
    profile = load_profile()
    model = ModelSpec("fake", 131072, 32768, "high", "plaintext", {}, {})
    case = SimpleNamespace(case_id="dev_d085", campaign={"leaves": 4}, images={"agent": "logical-agent"})
    deploy = {
        "sandbox": {
            "images": {"fake": {"logical-agent": "mapped-agent"}},
            "layout": {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
        }
    }
    sb_profile = {"provider": "fake", "cpu": 2, "memory": "4Gi"}
    pt = ProcessTransport(tmp_path / "remote_run", harness_dir=harness_dir, profile_dir=PROFILE_DIR, code_commit="abc")
    teacher = runtime_module.TeacherPi(
        case,
        profile,
        SimpleNamespace(base_url="http://127.0.0.1:8900/r/c", model="fake"),
        tmp_path / "remote_run",
        provider=SimpleNamespace(api="openai-responses"),
        model=model,
        transport=pt,
        tool_backend="remote",
        sandbox_provider=provider,
        sandbox_profile=sb_profile,
        sandbox_provider_name="fake",
        sandbox_profile_name="cpu-2",
        deploy=deploy,
    )
    try:
        with teacher:
            assert teacher.guest is None
            assert "guestResources" not in teacher.alignment
            assert (tmp_path / "remote_run" / "sandbox_env.json").is_file()
            assert len(provider.created_specs) == 1
            assert provider.created_specs[0].image == "mapped-agent"
            assert provider.sandboxes == {}  # probe sandbox killed

            profiles = teacher.profiles(ids=("main_research",))
            managed = teacher.client(tmp_path / "remote_run/pool", inputs, profiles, research_contract())
            assert managed.config.tool_backend == "remote"
            assert managed.config.guest_runtime is None
            expected_remote_env = {
                "provider": "fake",
                "profile": "cpu-2",
                "image": "mapped-agent",
                "layout": {
                    "user": "ldmagent",
                    "readonly": "permissions",
                    "egress": "open",
                    "hide_platform_dirs": False,
                },
            }
            assert managed.config.remote_environment == expected_remote_env
            assert managed.response_timeout_seconds == profile["limits"]["wall_time_sec"] + 900
            # Open + sync a sandbox directly on the managed tool_handler and ensure close() kills it.
            _make_workspace(tmp_path / "remote_run/pool", "main_research")
            managed._tool_handler(_req("main_research", "open", {"workspace": "sessions/main_research/workspace", "readOnly": ["/workspace/inputs"]}))
            assert len(provider.sandboxes) == 1
            managed._tool_handler(_req("main_research", "sync", {}))
            managed.close()
            assert provider.sandboxes == {}

        # Resume reuses sandbox_env.json without launching a second probe sandbox and keeps remote_environment identical.
        creates_before = len(provider.created_specs)
        teacher2 = runtime_module.TeacherPi(
            case,
            profile,
            SimpleNamespace(base_url="http://127.0.0.1:8900/r/c", model="fake"),
            tmp_path / "remote_run",
            provider=SimpleNamespace(api="openai-responses"),
            model=model,
            transport=pt,
            tool_backend="remote",
            sandbox_provider=provider,
            sandbox_profile=sb_profile,
            sandbox_provider_name="fake",
            sandbox_profile_name="cpu-2",
            deploy=deploy,
        )
        with teacher2:
            assert len(provider.created_specs) == creates_before
            assert teacher2.remote_environment == teacher.remote_environment
            assert teacher2.alignment["guestEnv"] == json.loads((tmp_path / "remote_run/sandbox_env.json").read_text())
    finally:
        provider.close()


def test_evaluator_scorer_infra_error_pauses_and_resumes_without_budget_loss(tmp_path):
    from discovery_suite.campaign import candidate_task_spec

    case = load_case(Path("src/ldm_rl/cases/dev_d085/case.yaml"))
    case = replace(case, bo={**case.bo, "selector": {**case.bo["selector"], "k": 2}}, campaign={**case.campaign, "rounds": 1})
    base = {"model_weights": [1, 1, 1], "model_share": 1.0, "memory": 1, "penetration": 1,
            "surface_share": 0, "mix": 1, "wind_power": 1, "strat": 1, "mix_depth": 1, "weather": 0}
    c1 = json.dumps({**base, "model_share": 1.0})
    c2 = json.dumps({**base, "model_share": 1.5})

    adapter = CaseAdapter(case)
    calls: list[str] = []
    fail_second = True

    def fake_evaluate(candidate):
        cand = adapter._candidate(candidate)
        calls.append(cand.canonical_key)
        if fail_second and len(calls) == 2:
            raise ScorerInfraError("transient sandbox create failure")
        public = {"status": "succeeded", "reason": None, "metrics": {"objective": 0.25}}
        private = {"status": "succeeded", "metrics": {"objective": 0.25}, "scorer": {"runner": "sandbox", "image": "img"}}
        return public, private

    adapter.evaluate = fake_evaluate

    class StaticExpander:
        def expand(self, request):
            return ExpansionResult(proposals=(RawProposal(c1, "tts_leaf"), RawProposal(c2, "tts_leaf")))

    run_dir = tmp_path / "run"
    budget = CampaignBudget(rounds=1, reservoir_size=8, batch_size=2, target_observations=2, max_empty_reservoir_rounds=1)
    task_spec = candidate_task_spec(adapter.ds_id, bo_pool_size=case.bo["selector"]["pool_size"], seed=0)
    recipe = CampaignRecipe(
        task_spec=task_spec,
        expander=StaticExpander(),
        candidate_domain=adapter.domain,
        evaluator=campaign_module._Evaluator(adapter, run_dir),
        selector=campaign_module._Selector(adapter),
        surrogate_encoder=adapter.encoder,
    )

    with pytest.raises(EvaluationPaused, match="transient sandbox create failure"):
        run_campaign(CampaignRequest(run_dir=run_dir, budget=budget, resume=False), recipe)

    # Only candidate 1 was written to receipts; no failed observation written.
    r1_lines = [json.loads(line) for line in (run_dir / "receipts/r1.jsonl").read_text().splitlines()]
    assert len(r1_lines) == 1
    checkpoint = json.loads((run_dir / "checkpoint.json").read_text())
    assert len(checkpoint["state"]["observations"]) == 1
    assert checkpoint["state"]["observations"][0]["evaluation"]["status"] == "succeeded"
    assert checkpoint["state"]["next_round"] == 0

    # Resume: only candidate 2 is evaluated, candidate 1 is NOT re-scored, budget does not double charge.
    fail_second = False
    result = run_campaign(CampaignRequest(run_dir=run_dir, budget=budget, resume=True), recipe)
    assert result.engine.state.next_round == 1
    assert len(result.engine.state.observations) == 2
    assert all(obs.evaluation.succeeded for obs in result.engine.state.observations)
    r1_lines_after = [json.loads(line) for line in (run_dir / "receipts/r1.jsonl").read_text().splitlines()]
    assert len(r1_lines_after) == 2
    assert len(calls) == 3  # cand1 once, cand2 failed once, cand2 succeeded once
    assert calls[0] != calls[1] and calls[1] == calls[2]
    budget_data = json.loads((run_dir / "budget.json").read_text())
    assert budget_data["counters"]["external_evaluations"] == 2
    assert budget_data["counters"]["selected_candidates"] == 2


def test_evaluator_replays_saved_receipt_if_crash_before_commit(tmp_path):
    case = load_case(Path("src/ldm_rl/cases/dev_d085/case.yaml"))
    adapter = CaseAdapter(case)
    cand = adapter._candidate(json.dumps({
        "model_weights": [1, 1, 1], "model_share": 1.0, "memory": 1, "penetration": 1,
        "surface_share": 0, "mix": 1, "wind_power": 1, "strat": 1, "mix_depth": 1, "weather": 0,
    }))
    run_dir = tmp_path / "run"
    (run_dir / "receipts").mkdir(parents=True)
    (run_dir / "budget.json").write_text(json.dumps({"metadata": {"engine_active_selection": {"round_idx": 0}}}))
    (run_dir / "receipts/r1.jsonl").write_text(
        json.dumps({"candidate_id": cand.canonical_key, "status": "succeeded", "metrics": {"objective": 0.42}}) + "\n"
    )
    adapter.evaluate = lambda *_: pytest.fail("must replay saved receipt without re-scoring")
    ev = campaign_module._Evaluator(adapter, run_dir)
    assert ev.evaluation_attempt_usage_key(cand) == f"r1:{cand.canonical_key}"
    res = ev.evaluate(cand)
    assert res.status == "succeeded" and res.metrics == {"objective": 0.42}


def test_teacher_pi_delta_cli_default_layout_and_overrides(tmp_path):
    from ldm_rl.sandbox.delta import DeltaCliSandbox

    profile = load_profile()
    model = ModelSpec("fake", 131072, 32768, "high", "plaintext", {}, {})
    case = SimpleNamespace(case_id="dev_d085", campaign={"leaves": 4}, images={"agent": "logical-agent"})
    harness_dir = tmp_path / "harnesses/pi"
    (harness_dir / "dist").mkdir(parents=True)
    (harness_dir / "dist/main.js").write_text("", encoding="utf-8")

    def make_teacher(run_name: str, provider, provider_name: str, deploy: dict, sb_profile: dict):
        pt = ProcessTransport(tmp_path / run_name, harness_dir=harness_dir, profile_dir=PROFILE_DIR, code_commit="abc")
        return runtime_module.TeacherPi(
            case,
            profile,
            SimpleNamespace(base_url="http://127.0.0.1:8900/r/c", model="fake"),
            tmp_path / run_name,
            provider=SimpleNamespace(api="openai-responses"),
            model=model,
            transport=pt,
            tool_backend="remote",
            sandbox_provider=provider,
            sandbox_profile=sb_profile,
            sandbox_provider_name=provider_name,
            sandbox_profile_name="cloud-cpu",
            deploy=deploy,
        )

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
    # 1. Provider type delta_cli in deploy with no layout configured anywhere -> Delta default layout.
    fake_p = FakeSandboxProvider()
    try:
        t_delta_cfg = make_teacher(
            "r_delta_cfg",
            fake_p,
            "cloud",
            {"sandbox": {"providers": {"cloud": {"type": "delta_cli"}}}},
            {"provider": "cloud", "cpu": 2, "memory": "4Gi"},
        )
        assert t_delta_cfg.sandbox_layout == expected_delta
        assert t_delta_cfg.remote_environment["layout"] == expected_delta

        # 2. Direct LedgerProvider(DeltaCliSandbox) without providers config -> Delta default layout.
        delta_wrapped = LedgerProvider(DeltaCliSandbox(cli_bin="delta-cli"), "cloud", tmp_path / "ledger.jsonl")
        t_delta_obj = make_teacher(
            "r_delta_obj",
            delta_wrapped,
            "cloud",
            {},
            {"provider": "cloud", "cpu": 2, "memory": "4Gi"},
        )
        assert t_delta_obj.sandbox_layout == expected_delta

        # 3. Explicit sandbox.layout and profile.layout overlay on top of Delta defaults.
        t_override = make_teacher(
            "r_delta_override",
            fake_p,
            "cloud",
            {
                "sandbox": {
                    "providers": {"cloud": {"type": "delta_cli"}},
                    "layout": {"user": "sandbox_user"},
                }
            },
            {"provider": "cloud", "cpu": 2, "memory": "4Gi", "layout": {"user": "profile_user"}},
        )
        assert t_override.sandbox_layout == {**expected_delta, "user": "profile_user"}

        # 4. Non-delta_cli provider (docker) with omitted layout resolves consistently to root/bind_mount
        # on BOTH initial probe and cached sandbox_env.json resume.
        docker_deploy = {"sandbox": {"providers": {"docker": {"type": "docker"}}}}
        docker_profile = {"provider": "docker", "cpu": 2, "memory": "4Gi"}
        t_docker = make_teacher("r_docker", fake_p, "docker", docker_deploy, docker_profile)
        assert t_docker.sandbox_layout == expected_docker
        with t_docker:
            first_env = dict(t_docker.remote_environment)
        assert first_env["layout"] == expected_docker
        t_docker_resume = make_teacher("r_docker", fake_p, "docker", docker_deploy, docker_profile)
        with t_docker_resume:
            resumed_env = dict(t_docker_resume.remote_environment)
        assert resumed_env == first_env
    finally:
        fake_p.close()


def test_remote_tool_host_close_retains_failed_sids_and_preserves_pending_sync(tmp_path, caplog):
    provider = FakeSandboxProvider()
    artifact_root = tmp_path / "artifacts"
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    _make_workspace(artifact_root, "research_01")
    _make_workspace(artifact_root, "research_02")
    _make_workspace(artifact_root, "research_03")

    host = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="fake-agent", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
        artifact_root=artifact_root,
        mounts={"/workspace/inputs": inputs},
    )
    try:
        sid1 = host(_req("research_01", "open", {"workspace": "sessions/research_01/workspace", "readOnly": ["/workspace/inputs"]}))["sandbox_id"]
        sid2 = host(_req("research_02", "open", {"workspace": "sessions/research_02/workspace", "readOnly": ["/workspace/inputs"]}))["sandbox_id"]
        sid3 = host(_req("research_03", "open", {"workspace": "sessions/research_03/workspace", "readOnly": ["/workspace/inputs"]}))["sandbox_id"]
        # Mark sid1 and sid2 synced so close() kills them; leave sid3 synced=False so close() preserves it.
        host(_req("research_01", "sync", {}))
        host(_req("research_02", "sync", {}))

        kill_calls: list[str] = []
        fail_sid1 = True
        orig_kill = provider.kill

        def flaky_kill(sid: str) -> None:
            kill_calls.append(sid)
            if sid == sid1 and fail_sid1:
                raise RuntimeError("transient docker rm failure")
            orig_kill(sid)

        provider.kill = flaky_kill

        with caplog.at_level("WARNING"):
            host.close()

        # sid2 was killed and removed; sid1 failed and remains tracked for retry; sid3 was preserved (not killed).
        assert sid2 not in provider.sandboxes
        assert sid2 not in host._created_sids
        assert "research_02" not in host._sessions
        assert sid1 in provider.sandboxes
        assert sid1 in host._created_sids
        assert host._sessions["research_01"].sandbox_id == sid1
        assert sid3 in provider.sandboxes
        assert sid3 not in kill_calls
        assert any(sid1 in rec.message for rec in caplog.records)

        # Second close() retries only sid1 and never touches preserved sid3.
        fail_sid1 = False
        kill_calls.clear()
        host.close()
        assert kill_calls == [sid1]
        assert host._created_sids == set()
        assert host._sessions == {}
        assert list(provider.sandboxes) == [sid3]
    finally:
        provider.close()


def test_remote_tool_host_sync_corrupt_tar_maps_to_harness_tool_error(tmp_path):
    provider = FakeSandboxProvider()
    artifact_root = tmp_path / "artifacts"
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    _make_workspace(artifact_root, "research_01")

    host = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="fake-agent", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
        artifact_root=artifact_root,
        mounts={"/workspace/inputs": inputs},
    )
    try:
        sid = host(_req("research_01", "open", {"workspace": "sessions/research_01/workspace", "readOnly": ["/workspace/inputs"]}))["sandbox_id"]
        provider.read = lambda s, remote_path, target: Path(target).write_bytes(b"corrupted-not-a-tar-stream")
        with pytest.raises(HarnessToolError) as exc_info:
            host(_req("research_01", "sync", {}))
        assert exc_info.value.code == "EIO"
        assert exc_info.value.syscall == "sync"
        assert exc_info.value.path == "/workspace"
        host.close()
        assert sid in provider.sandboxes  # failed sync keeps sandbox alive for recovery
    finally:
        host.close()
        provider.close()


def test_process_transport_preserves_symlink_paths_and_frozen_profile(tmp_path):
    import yaml

    vol_a = tmp_path / "vol_a"
    vol_b = tmp_path / "vol_b"
    vol_a.mkdir()
    link = tmp_path / "fixed_mount"
    os.symlink(vol_a, link)

    snap_a = tmp_path / "snap_a"
    snap_b = tmp_path / "snap_b"
    for snap, nudge_max, wall_sec, runtime_txt, reserve in (
        (snap_a, 2, 120, "runtime-v1", 20000),
        (snap_b, 9, 999, "runtime-v2", 50000),
    ):
        (snap / "skills/experimental-design").mkdir(parents=True)
        (snap / "AGENTS.md").write_text("agents", encoding="utf-8")
        (snap / "runtime.md").write_text(runtime_txt, encoding="utf-8")
        (snap / "settings.json").write_text(json.dumps({"compaction": {"enabled": True, "reserveTokens": reserve}}))
        (snap / "skills/experimental-design/SKILL.md").write_text("skill", encoding="utf-8")
        (snap / "profile.yaml").write_text(
            yaml.safe_dump({
                "version": "v1",
                "agents_md": "AGENTS.md",
                "runtime_md": "runtime.md",
                "skills": ["experimental-design"],
                "nudge": {"max": nudge_max},
                "limits": {"wall_time_sec": wall_sec},
            }),
            encoding="utf-8",
        )

    harness_dir = tmp_path / "harnesses/pi"
    (harness_dir / "dist").mkdir(parents=True)
    (harness_dir / "dist/main.js").write_text("", encoding="utf-8")

    run_link = link / "campaigns/dev_d085/run1"
    pt1 = ProcessTransport(run_link, harness_dir=harness_dir, profile_dir=snap_a, code_commit="abc")
    assert pt1.run_dir == run_link
    assert pt1.resources() == run_link / "pi-runtime/resources"
    assert pt1.artifact_root(run_link / "harness/main") == run_link / "harness/main"
    assert pt1.agents_path(run_link / "harness/main-research.md", "AGENTS.md") == run_link / "harness/main-research.md"
    assert pt1.agents_path(None, "AGENTS.md") == run_link / "pi-runtime/resources/AGENTS.md"
    assert str(vol_a) not in str(pt1.resources())

    # Migrate physical storage from vol_a -> vol_b while keeping fixed_mount symlink path unchanged.
    import shutil

    shutil.copytree(vol_a, vol_b)
    shutil.rmtree(vol_a)
    link.unlink()
    os.symlink(vol_b, link)

    pt2 = ProcessTransport(run_link, harness_dir=harness_dir, profile_dir=snap_b, code_commit="abc")
    assert pt2.run_dir == run_link
    assert pt2.resources() == run_link / "pi-runtime/resources"
    assert str(vol_b) not in str(pt2.resources())

    # TeacherPi reads frozen profile.yaml, runtime.md, settings.json even if live profile dict changed.
    live_changed_profile = yaml.safe_load((snap_b / "profile.yaml").read_text())
    provider = FakeSandboxProvider()
    case = SimpleNamespace(case_id="dev_d085", campaign={"leaves": 4}, images={"agent": "img"})
    model = ModelSpec("fake", 131072, 32768, "high", "plaintext", {}, {})
    teacher = runtime_module.TeacherPi(
        case,
        live_changed_profile,
        SimpleNamespace(base_url="http://127.0.0.1:8900/r/c", model="fake"),
        run_link,
        provider=SimpleNamespace(api="openai-responses"),
        model=model,
        transport=pt2,
        tool_backend="remote",
        sandbox_provider=provider,
        sandbox_profile={"provider": "fake", "cpu": 2, "memory": "4Gi"},
        sandbox_provider_name="fake",
        sandbox_profile_name="cpu",
        deploy={"sandbox": {"layout": {"user": "ldmagent", "readonly": "permissions", "egress": "open"}}},
    )
    assert teacher.run_dir == run_link
    assert teacher.alignment["maxContinuations"] == 2
    assert teacher.alignment["appendSystemPrompt"] == "runtime-v1"
    assert teacher.alignment["compaction"]["reserveTokens"] == 20000
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    managed = teacher.client(run_link / "harness/main", inputs, teacher.profiles(ids=("main_research",)), research_contract())
    try:
        assert managed.config.artifact_root == run_link / "harness/main"
        assert managed.config.limits.wall_time_seconds == 120
    finally:
        managed.close()
        provider.close()


@pytest.mark.parametrize("primary,legacy,expected", [
    ("snapshot", "legacy", "snapshot"), (None, "legacy", "legacy"), (None, None, "unknown"),
])
def test_tts_commits_without_git(monkeypatch, tmp_path, primary, legacy, expected):
    from ldm_rl.tts import transport

    for name, value in (("LDM_RL_COMMIT", primary), ("LDMRL_CODE_COMMIT", legacy)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)

    def missing(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", missing)
    assert campaign_module._code_commit() == expected
    assert transport._git_commit(tmp_path) == expected


def test_tts_commits_from_git(monkeypatch, tmp_path):
    from ldm_rl.tts import transport

    monkeypatch.delenv("LDM_RL_COMMIT", raising=False)
    monkeypatch.delenv("LDMRL_CODE_COMMIT", raising=False)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0, stdout="revision\n"))
    assert campaign_module._code_commit() == "revision"
    assert transport._git_commit(tmp_path) == "revision"


def test_batch_evaluator_parallel_and_resume_replays_saved_receipts(tmp_path):
    from ldm_tts.contracts.evaluation import BatchCandidateEvaluator

    case_dir = tmp_path / "batch_case"
    (case_dir / "public").mkdir(parents=True)
    (case_dir / "public" / "task.md").write_text("Generic batch evaluation fixture.\n", encoding="utf-8")
    case_yaml = case_dir / "case.yaml"
    case_yaml.write_text(
        yaml.safe_dump({
            "case_id": "dev_d085",
            "version": "1",
            "metric": "objective",
            "direction": "minimize",
            "candidate": {"format": "json", "suffixes": [".json"], "max_bytes": 8192, "submit_max": 4},
            "images": {
                "scorer": "generic-scorer:test",
                "task_image": "generic-task:test",
                "agent": "generic-agent:test",
            },
            "scorer": {"argv": ["python3", "/opt/bench/evaluate.py", "{candidate}"], "timeout_sec": 300},
            "bo": {
                "encoder": {"name": "ScienceEncoder", "version": "discovery-science-features-v1:D085"},
                "gp": {"kernel": "rbf", "lengthscale": "sqrt_d", "feature_scale_floor": 0.2, "min_fit": 2},
                "selector": {"name": "ucb_topk", "beta": 1.0, "pool_size": 16, "k": 4, "seed": 0},
            },
            "reward": {"utility": "improvement_over_incumbent"},
            "public": {
                "instruction": "public/task.md",
                "files": [],
                "metric_keys": ["objective"],
                "failure_reasons": ["invalid_candidate", "scorer_failed", "timeout"],
            },
            "campaign": {"rounds": 1, "leaves": 4},
        }),
        encoding="utf-8",
    )

    case = load_case(case_yaml)
    adapter = CaseAdapter(case)
    base = {
        "model_weights": [1, 1, 1], "model_share": 1.0, "memory": 1, "penetration": 1,
        "surface_share": 0, "mix": 1, "wind_power": 1, "strat": 1, "mix_depth": 1, "weather": 0,
    }
    candidates = [
        json.dumps({**base, "model_share": share}, separators=(",", ":"))
        for share in (1.0, 1.2, 1.4, 1.6)
    ]
    fail_key = adapter._candidate(candidates[2]).canonical_key
    calls = []
    calls_lock = threading.Lock()
    active = [0]
    peak = [0]
    fail_third = [True]

    def fake_evaluate(candidate):
        with calls_lock:
            calls.append(candidate.canonical_key)
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        try:
            time.sleep(0.05)
            if fail_third[0] and candidate.canonical_key == fail_key:
                raise ScorerInfraError("transient cloud scorer failure")
            score = -10.0 - candidates.index(candidate.payload)
            pub = {"status": "succeeded", "reason": None, "metrics": {"objective": score}}
            return pub, {"status": "succeeded", "metrics": {"objective": score}, "public_receipt": pub}
        finally:
            with calls_lock:
                active[0] -= 1

    adapter.evaluate = fake_evaluate

    class StaticExpander:
        def expand(self, request):
            return ExpansionResult(proposals=tuple(RawProposal(p, "tts_leaf") for p in candidates))

    run_dir = tmp_path / "run"
    ev = campaign_module._BatchEvaluator(adapter, run_dir, max_workers=4)
    assert isinstance(ev, BatchCandidateEvaluator)
    budget = CampaignBudget(rounds=1, reservoir_size=4, batch_size=4, target_observations=4, max_empty_reservoir_rounds=1)
    recipe = CampaignRecipe(
        task_spec=adapter.task_spec(bo_pool_size=4, seed=0),
        expander=StaticExpander(),
        candidate_domain=adapter.domain,
        evaluator=ev,
        selector=campaign_module._Selector(adapter),
        surrogate_encoder=adapter.encoder,
    )

    with pytest.raises(EvaluationPaused, match="transient cloud scorer failure"):
        run_campaign(CampaignRequest(run_dir=run_dir, budget=budget, resume=False), recipe)

    assert peak[0] >= 2
    saved_lines = [json.loads(line) for line in (run_dir / "receipts/r1.jsonl").read_text().splitlines()]
    assert len(saved_lines) == 3

    fail_third[0] = False
    result = run_campaign(CampaignRequest(run_dir=run_dir, budget=budget, resume=True), recipe)
    assert result.engine.state.next_round == 1
    assert len(result.engine.state.observations) == 4
    assert len(calls) == 5  # 4 initial + 1 retry of failed candidate only


def test_expander_propagates_harness_infra_error_without_finalizing_leaves(tmp_path, monkeypatch):
    from contextlib import nullcontext

    from ldm_tts.engine.expansion import ExpansionRequest

    import ldm_rl.tts.expander as expander_module

    case = load_case(Path("src/ldm_rl/cases/dev_d085/case.yaml"))
    profiles = [SimpleNamespace(profile_id=f"research_{i:02d}") for i in range(1, 5)]
    root = tmp_path / "harness/branches/round_0001"
    assignments = [{"profile_id": p.profile_id, "parent_id": "main_0001"} for p in profiles]
    prepared = {
        "root": root,
        "sources": {p.profile_id: SimpleNamespace(history_cursor=0) for p in profiles},
        "plan": {"assignments": assignments},
    }
    # Sibling leaves 1-3 committed; leaf 4 has synced=False.
    for profile in profiles[:3]:
        turn_id = f"round_0001_{profile.profile_id}"
        commit_path = root / "turns" / turn_id / "turn_committed.json"
        commit_path.parent.mkdir(parents=True, exist_ok=True)
        commit_path.write_text(
            json.dumps({"submissionStatus": "accepted", "submittedArtifacts": [], "replayed": False}),
            encoding="utf-8",
        )
    tb4 = root / "sessions/research_04/turns/round_0001_research_04/tool_backend.json"
    tb4.parent.mkdir(parents=True, exist_ok=True)
    tb4.write_text(json.dumps({"sandboxId": "sid-pending", "synced": False, "error": "sync failed"}), encoding="utf-8")

    def fail_turn(*args, **kwargs):
        raise HarnessInfraError("tool backend sync failed")

    client = SimpleNamespace(config=SimpleNamespace(limits=SimpleNamespace(wall_time_seconds=1)), run_turn=fail_turn)
    fake_runtime = SimpleNamespace(run_dir=tmp_path, case=case, client=lambda *args, **kwargs: nullcontext(client))
    committed_called = []
    coordinator = SimpleNamespace(
        profiles=profiles,
        prepare=lambda *args: prepared,
        commit=lambda *args: committed_called.append(True),
    )
    monkeypatch.setattr(expander_module, "TeacherCoordinator", lambda _: coordinator)

    expander = expander_module.TeacherTreeExpander(fake_runtime, CaseAdapter(case))
    with pytest.raises(HarnessInfraError, match="tool backend sync failed") as exc_info:
        expander.expand(ExpansionRequest(round_idx=0, reservoir_size=16))

    assert not (root / "leaves.json").exists()
    assert committed_called == []
    results = exc_info.value.leaf_results
    assert [(r.profile_id, r.status, r.failure) for r in results] == [
        ("research_01", "ok", None),
        ("research_02", "ok", None),
        ("research_03", "ok", None),
        ("research_04", "infra_failure", "env_error"),
    ]


def test_close_unregisters_preserved_sid_from_atexit_cleanup_and_cross_provider_release_appends_kill(tmp_path):
    from ldm_rl.sandbox import base as sb_base
    from ldm_rl.sandbox.ledger import reap

    provider = FakeSandboxProvider()
    ledger_path = tmp_path / "ledger.jsonl"
    tracked1 = LedgerProvider(provider, "fake", ledger_path, owner="proc1")
    artifact_root = tmp_path / "artifacts"
    ws = _make_workspace(artifact_root, "research_01")

    host1 = RemoteToolHost(
        tracked1,
        lambda pid: SandboxSpec(image="fake-agent", cpu=1, memory="1Gi", key=f"k-{pid}"),
        {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
        artifact_root=artifact_root,
    )
    try:
        sid = host1(_req(
            "research_01",
            "open",
            {"workspace": "sessions/research_01/workspace", "readOnly": []},
            turn_id="turn_01",
        ))["sandboxId"]
        host1(_req(
            "research_01",
            "write_file",
            {"path": "/workspace/saved.txt", "dataBase64": base64.b64encode(b"keep-across-exit").decode("ascii")},
            turn_id="turn_01",
        ))
        assert (id(tracked1), sid) in sb_base._live

        # close() preserves pending-sync sid AND unregisters it from process-exit cleanup.
        host1.close()
        assert sid in provider.sandboxes
        assert (id(tracked1), sid) not in sb_base._live
        assert (id(provider), sid) not in sb_base._live

        # Trigger process-exit cleanup drain explicitly: preserved sid must survive with no kill event.
        sb_base.cleanup(shutdown=False)
        assert sid in provider.sandboxes
        events_before = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines()]
        assert [(e["event"], e["sandbox_id"]) for e in events_before] == [("create", sid)]

        # Fresh LedgerProvider instance (empty .keys) syncs and releases sid, appending "kill" to the ledger.
        tracked2 = LedgerProvider(provider, "fake", ledger_path, owner="proc2")
        assert sid not in tracked2.keys
        host2 = RemoteToolHost(
            tracked2,
            lambda pid: SandboxSpec(image="fake-agent", cpu=1, memory="1Gi", key=f"k2-{pid}"),
            {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
            artifact_root=artifact_root,
        )
        try:
            host2(_req("research_01", "sync", {"turnId": "turn_01", "resumeSandboxId": sid}, turn_id="turn_01"))
            assert (ws / "saved.txt").read_text(encoding="utf-8") == "keep-across-exit"
            assert host2(_req("research_01", "release", {"turnId": "turn_01"}, turn_id="turn_01")) == {"released": True}
            assert sid not in provider.sandboxes
            # Second release is idempotent and does not append a duplicate kill.
            assert host2(_req("research_01", "release", {"turnId": "turn_01"}, turn_id="turn_01")) == {"released": False}
        finally:
            host2.close()

        events_after = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines()]
        assert [(e["event"], e["sandbox_id"]) for e in events_after] == [("create", sid), ("kill", sid)]
        assert reap(ledger_path, {"fake": provider}) == []
    finally:
        provider.close()


def test_remote_tool_host_rejects_stale_turn_sync_across_active_session_and_restart(tmp_path):
    provider = FakeSandboxProvider()
    artifact_root = tmp_path / "artifacts"
    ws = _make_workspace(artifact_root, "research_01")

    host1 = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="fake-agent", cpu=1, memory="1Gi", key=f"a-{pid}"),
        {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
        artifact_root=artifact_root,
    )
    host2 = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="fake-agent", cpu=1, memory="1Gi", key=f"b-{pid}"),
        {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
        artifact_root=artifact_root,
    )
    host3 = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="fake-agent", cpu=1, memory="1Gi", key=f"c-{pid}"),
        {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
        artifact_root=artifact_root,
    )
    try:
        # Turn A opens SID_A, writes content A, and closes host1 without sync (SID_A preserved).
        sid_a = host1(_req(
            "research_01",
            "open",
            {"workspace": "sessions/research_01/workspace", "readOnly": []},
            turn_id="turn_A",
        ))["sandboxId"]
        host1(_req(
            "research_01",
            "write_file",
            {"path": "/workspace/note.txt", "dataBase64": base64.b64encode(b"content-A").decode("ascii")},
            turn_id="turn_A",
        ))
        host1.close()
        assert sid_a in provider.sandboxes

        # Host2 advances the same profile to turn B, writes content B, and syncs B.
        host2(_req(
            "research_01",
            "open",
            {"workspace": "sessions/research_01/workspace", "readOnly": []},
            turn_id="turn_B",
        ))
        host2(_req(
            "research_01",
            "write_file",
            {"path": "/workspace/note.txt", "dataBase64": base64.b64encode(b"content-B").decode("ascii")},
            turn_id="turn_B",
        ))
        host2(_req("research_01", "sync", {}, turn_id="turn_B"))
        assert (ws / "note.txt").read_text(encoding="utf-8") == "content-B"

        # 1. Stale sync(turn_A, SID_A) while turn_B is active in host2 must fail with ESTALE.
        with pytest.raises(HarnessToolError) as exc_active:
            host2(_req("research_01", "sync", {"turnId": "turn_A", "resumeSandboxId": sid_a}, turn_id="turn_A"))
        assert exc_active.value.code == "ESTALE"
        assert (ws / "note.txt").read_text(encoding="utf-8") == "content-B"

        # 2. Even after turn_B is released and a fresh host3 has empty _sessions, stale sync(turn_A, SID_A) fails ESTALE.
        assert host2(_req("research_01", "release", {"turnId": "turn_B"}, turn_id="turn_B")) == {"released": True}
        with pytest.raises(HarnessToolError) as exc_restarted:
            host3(_req("research_01", "sync", {"turnId": "turn_A", "resumeSandboxId": sid_a}, turn_id="turn_A"))
        assert exc_restarted.value.code == "ESTALE"
        assert (ws / "note.txt").read_text(encoding="utf-8") == "content-B"

        # Clean up SID_A explicitly.
        assert host3(_req("research_01", "release", {"resumeSandboxId": sid_a}, turn_id="turn_A")) == {"released": True}
        assert provider.sandboxes == {}
    finally:
        host3.close()
        host2.close()
        host1.close()
        provider.close()


def test_expander_sidecar_startup_failure_raises_infra_error_without_committing_round(tmp_path, monkeypatch):
    from ldm_tts.engine.expansion import ExpansionRequest
    from ldm_tts.harness import HarnessError

    import ldm_rl.tts.expander as expander_module

    case = load_case(Path("src/ldm_rl/cases/dev_d085/case.yaml"))
    profiles = [SimpleNamespace(profile_id=f"research_{i:02d}") for i in range(1, 5)]
    root = tmp_path / "harness/branches/round_0001"
    assignments = [{"profile_id": p.profile_id, "parent_id": "main_0001"} for p in profiles]
    prepared = {
        "root": root,
        "sources": {p.profile_id: SimpleNamespace(history_cursor=0) for p in profiles},
        "plan": {"assignments": assignments},
    }

    class FailingStartClient:
        def __enter__(self):
            raise HarnessError("harness sidecar exited before declaring a release version")

        def __exit__(self, *exc):
            return False

    fake_runtime = SimpleNamespace(run_dir=tmp_path, case=case, client=lambda *args, **kwargs: FailingStartClient())
    committed = []
    coordinator = SimpleNamespace(
        profiles=profiles,
        prepare=lambda *args: prepared,
        commit=lambda *args: committed.append(True),
    )
    monkeypatch.setattr(expander_module, "TeacherCoordinator", lambda _: coordinator)

    expander = expander_module.TeacherTreeExpander(fake_runtime, CaseAdapter(case))
    with pytest.raises(HarnessInfraError, match="exited before declaring a release version") as exc_info:
        expander.expand(ExpansionRequest(round_idx=0, reservoir_size=16))

    assert not (root / "leaves.json").exists()
    assert committed == []
    assert [(r.status, r.failure) for r in exc_info.value.leaf_results] == [("infra_failure", "env_error")] * 4


def test_batch_evaluator_receipt_write_oserror_pauses_without_recording_failed_scores(tmp_path, monkeypatch):
    case = load_case(Path("src/ldm_rl/cases/dev_d085/case.yaml"))
    case = replace(case, bo={**case.bo, "selector": {**case.bo["selector"], "k": 2}}, campaign={**case.campaign, "rounds": 1})
    adapter = CaseAdapter(case)
    base = {
        "model_weights": [1, 1, 1], "model_share": 1.0, "memory": 1, "penetration": 1,
        "surface_share": 0, "mix": 1, "wind_power": 1, "strat": 1, "mix_depth": 1, "weather": 0,
    }
    candidates = [
        json.dumps({**base, "model_share": 1.0}, separators=(",", ":")),
        json.dumps({**base, "model_share": 1.5}, separators=(",", ":")),
    ]

    def fake_evaluate(candidate):
        score = 0.25 if candidate.payload == candidates[0] else 0.75
        pub = {"status": "succeeded", "reason": None, "metrics": {"objective": score}}
        return pub, {"status": "succeeded", "metrics": {"objective": score}, "public_receipt": pub}

    adapter.evaluate = fake_evaluate

    class StaticExpander:
        def expand(self, request):
            return ExpansionResult(proposals=tuple(RawProposal(p, "tts_leaf") for p in candidates))

    run_dir = tmp_path / "run"
    ev = campaign_module._BatchEvaluator(adapter, run_dir, max_workers=2)
    budget = CampaignBudget(rounds=1, reservoir_size=4, batch_size=2, target_observations=2, max_empty_reservoir_rounds=1)
    recipe = CampaignRecipe(
        task_spec=adapter.task_spec(bo_pool_size=4, seed=0),
        expander=StaticExpander(),
        candidate_domain=adapter.domain,
        evaluator=ev,
        selector=campaign_module._Selector(adapter),
        surrogate_encoder=adapter.encoder,
    )

    orig_open = Path.open
    fail_receipt_write = [True]

    def flaky_open(self, mode="r", *args, **kwargs):
        if fail_receipt_write[0] and "a" in mode and self.name == "r1.jsonl" and self.parent.name == "receipts":
            raise OSError("simulated disk full on receipt append")
        return orig_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", flaky_open)
    with pytest.raises(EvaluationPaused, match="simulated disk full"):
        run_campaign(CampaignRequest(run_dir=run_dir, budget=budget, resume=False), recipe)

    checkpoint = json.loads((run_dir / "checkpoint.json").read_text(encoding="utf-8"))
    assert checkpoint["state"]["next_round"] == 0
    assert checkpoint["state"]["observations"] == []

    # Clear I/O fault and resume: both candidates succeed with real metrics and valid receipts.
    fail_receipt_write[0] = False
    result = run_campaign(CampaignRequest(run_dir=run_dir, budget=budget, resume=True), recipe)
    assert result.engine.state.next_round == 1
    assert len(result.engine.state.observations) == 2
    assert all(obs.evaluation.succeeded for obs in result.engine.state.observations)
    assert sorted(obs.metrics["objective"] for obs in result.engine.state.observations) == [0.25, 0.75]
    receipt_rows = [json.loads(line) for line in (run_dir / "receipts/r1.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(receipt_rows) == 2
