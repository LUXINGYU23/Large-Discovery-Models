"""Unit and gated real-Docker integration tests for RemoteToolHost."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from ldm_tts.harness.client import HarnessClient
from ldm_tts.harness.pi import PiHarnessConfig
from ldm_tts.harness.protocol import (
    HarnessArtifactRule,
    HarnessLimits,
    HarnessProfile,
    HarnessSubmissionContract,
    HarnessSubmissionValidation,
    HarnessToolError,
    HarnessToolExtension,
    HarnessToolRequest,
    HarnessTurn,
    file_sha256,
)
from ldm_tts.harness.tool_host import RemoteToolHost
from ldm_tts.sandbox.base import (
    ExecResult,
    SandboxError,
    SandboxGone,
    SandboxSpec,
    SandboxTransferError,
)
from ldm_tts.sandbox.docker import DockerSandbox
from ldm_tts.sandbox.fake import FakeSandboxProvider
from ldm_tts.sandbox.ledger import LedgerProvider

REPO_ROOT = Path(__file__).resolve().parents[1]


def _req(
    profile_id: str,
    op: str,
    args: dict[str, Any],
    *,
    turn_id: str | None = "turn_01",
    cancel: threading.Event | None = None,
) -> HarnessToolRequest:
    return HarnessToolRequest(
        profile_id=profile_id,
        turn_id=turn_id,
        op=op,
        args=args,
        cancelled=cancel or threading.Event(),
    )


def _make_workspace(
    artifact_root: Path,
    profile_id: str,
    *,
    with_inputs: bool = True,
    with_web_evidence: bool = True,
) -> Path:
    ws = artifact_root / "sessions" / profile_id / "workspace"
    (ws / ".ldm-resources").mkdir(parents=True, exist_ok=True)
    (ws / ".ldm-resources" / "AGENTS.md").write_text("host agents", encoding="utf-8")
    if with_web_evidence:
        (ws / ".web-evidence").mkdir(parents=True, exist_ok=True)
        (ws / ".web-evidence" / "seed.md").write_text("seeded web evidence", encoding="utf-8")
    if with_inputs:
        (ws / "inputs").mkdir(parents=True, exist_ok=True)
    return ws


def _b64(data: bytes | str) -> str:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return base64.b64encode(raw).decode("ascii")


def test_remote_tool_host_all_ten_ops_errors_permissions_and_rpc_log(tmp_path: Path) -> None:
    provider = FakeSandboxProvider(platform_uid="u42")
    ledger_path = tmp_path / "ledger.jsonl"
    tracked = LedgerProvider(provider, "fake", ledger_path, owner="dc4-test")
    artifact_root = tmp_path / "artifacts"
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "state.json").write_text('{"round": 0}', encoding="utf-8")
    extra_ro = tmp_path / "extra_ro"
    extra_ro.mkdir()
    (extra_ro / "guide.txt").write_text("extra guide", encoding="utf-8")
    ws = _make_workspace(artifact_root, "research_01")

    host = RemoteToolHost(
        tracked,
        lambda pid: SandboxSpec(image="fake-agent", cpu=2, memory="2Gi", key=f"k-{pid}"),
        {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
        artifact_root=artifact_root,
        mounts={"/workspace/inputs": inputs, "/workspace/extra_ro": extra_ro},
        owner="dc4-test",
        guest_env={"PATH": f"{provider._bin_dir}:{os.environ.get('PATH', '')}", "CUSTOM_FLAG": "ok"},
        max_rpc_bytes=1024,
    )
    try:
        # Unsupported op raises EINVAL.
        with pytest.raises(HarnessToolError) as e_op:
            host(_req("research_01", "bogus_op", {}))
        assert e_op.value.code == "EINVAL"

        # Calls before open fail with EIO.
        with pytest.raises(HarnessToolError) as e_unopened:
            host(_req("research_01", "read_file", {"path": "/workspace/a.txt"}))
        assert e_unopened.value.code == "EIO"

        # open creates sandbox, returns camelCase fields, and exposes platform workingDir.
        opened = host(
            _req(
                "research_01",
                "open",
                {
                    "workspace": "sessions/research_01/workspace",
                    "readOnly": [
                        "/workspace/inputs",
                        "/workspace/.web-evidence",
                        "/workspace/.ldm-resources",
                        "/workspace/custom_ro",
                    ],
                },
            )
        )
        sid = opened["sandboxId"]
        assert sid in provider.sandboxes
        assert opened["workingDir"] == f"/workspace/u42/{sid}"
        assert opened["image"] == "fake-agent"
        assert opened["reseeded"] is False
        assert opened["openedAt"].endswith("+00:00")

        # Seed platform dirs inside fake sandbox to verify sync excludes them.
        (provider.sandboxes[sid] / "workspace" / "delta_logs" / "run.log").write_text("log", encoding="utf-8")
        (provider.sandboxes[sid] / "workspace" / "u42" / sid / "meta.txt").write_text("meta", encoding="utf-8")

        # Same turn re-open reuses existing sandbox.
        reopened = host(
            _req(
                "research_01",
                "open",
                {
                    "workspace": "sessions/research_01/workspace",
                    "readOnly": ["/workspace/inputs", "/workspace/.web-evidence"],
                },
            )
        )
        assert reopened["sandboxId"] == sid
        assert reopened["workingDir"] == opened["workingDir"]
        assert reopened["reseeded"] is False

        # Read-only directories refuse write_file and mkdir.
        for ro_file in (
            "/workspace/inputs/evil.txt",
            "/workspace/.ldm-resources/evil.txt",
            "/workspace/.web-evidence/evil.txt",
            "/workspace/custom_ro/evil.txt",
        ):
            with pytest.raises(HarnessToolError) as exc_info:
                host(_req("research_01", "write_file", {"path": ro_file, "dataBase64": _b64("nope")}))
            assert exc_info.value.code in ("EACCES", "EROFS")

        with pytest.raises(HarnessToolError) as exc_info:
            host(_req("research_01", "mkdir", {"path": "/workspace/inputs/newdir"}))
        assert exc_info.value.code in ("EACCES", "EROFS")

        # mkdir + write_file (binary) + read_file + access + stat
        assert host(_req("research_01", "mkdir", {"path": "/workspace/sub/dir"})) == {}
        binary = b"\x00\x01hello\xff\nworld"
        assert (
            host(
                _req(
                    "research_01",
                    "write_file",
                    {"path": "/workspace/sub/dir/data.bin", "dataBase64": _b64(binary)},
                )
            )
            == {}
        )
        assert list((provider.sandboxes[sid] / "ldm" / "tmp").iterdir()) == []

        read_res = host(_req("research_01", "read_file", {"path": "/workspace/sub/dir/data.bin"}))
        assert base64.b64decode(read_res["dataBase64"]) == binary
        assert host(_req("research_01", "access", {"path": "/workspace/sub/dir/data.bin"})) == {}

        st_file = host(_req("research_01", "stat", {"path": "/workspace/sub/dir/data.bin"}))
        assert st_file == {"type": "file", "size": len(binary), "realpath": "/workspace/sub/dir/data.bin"}
        st_dir = host(_req("research_01", "stat", {"path": "/workspace/sub/dir"}))
        assert st_dir["type"] == "dir" and st_dir["realpath"] == "/workspace/sub/dir"

        # put_resource works for BOTH .ldm-resources and .web-evidence and stays read-only to agent.
        res_ldm = host(
            _req(
                "research_01",
                "put_resource",
                {
                    "root": ".ldm-resources",
                    "relativePath": "research/exp1.json",
                    "dataBase64": _b64('{"score": 1.5}'),
                },
            )
        )
        assert res_ldm == {"path": "/workspace/.ldm-resources/research/exp1.json"}
        read_ldm = host(_req("research_01", "read_file", {"path": res_ldm["path"]}))
        assert base64.b64decode(read_ldm["dataBase64"]) == b'{"score": 1.5}'

        res_web = host(
            _req(
                "research_01",
                "put_resource",
                {
                    "root": ".web-evidence",
                    "relativePath": "fetched/page.md",
                    "dataBase64": _b64("# Paper notes\n"),
                },
            )
        )
        assert res_web == {"path": "/workspace/.web-evidence/fetched/page.md"}
        read_web = host(_req("research_01", "read_file", {"path": res_web["path"]}))
        assert base64.b64decode(read_web["dataBase64"]) == b"# Paper notes\n"

        # Also mirror host exports (as host tools/ContextPressureController do on host).
        (ws / ".ldm-resources" / "research").mkdir(parents=True, exist_ok=True)
        (ws / ".ldm-resources" / "research" / "exp1.json").write_text('{"score": 1.5}', encoding="utf-8")
        (ws / ".web-evidence" / "fetched").mkdir(parents=True, exist_ok=True)
        (ws / ".web-evidence" / "fetched" / "page.md").write_text("# Paper notes\n", encoding="utf-8")

        # POSIX error mappings: ENOENT, EISDIR, EACCES, EFBIG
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

        # exec: merged stdout+stderr order, exit code, guest_env, SHLVL unset, truncation, cancel
        ex = host(
            _req(
                "research_01",
                "exec",
                {
                    "command": "printf 'one\\n'; printf 'two\\n' >&2; printf '%s\\n' \"$CUSTOM_FLAG\"; exit 7",
                    "cwd": "/workspace",
                    "timeoutSec": 10,
                    "shell": ["/bin/bash", "-c"],
                    "env": None,
                },
            )
        )
        assert ex["exitCode"] == 7
        assert ex["timedOut"] is False
        assert ex["truncatedHead"] is False
        assert base64.b64decode(ex["outputBase64"]) == b"one\ntwo\nok\n"

        shlvl = host(
            _req(
                "research_01",
                "exec",
                {
                    "command": "printf '%s' \"$SHLVL\"",
                    "cwd": "/workspace",
                    "env": {"PATH": f"{provider._bin_dir}:{os.environ.get('PATH', '')}", "SHLVL": "42"},
                },
            )
        )
        assert shlvl["exitCode"] == 0
        assert base64.b64decode(shlvl["outputBase64"]) == b"1"

        big_out = host(
            _req(
                "research_01",
                "exec",
                {
                    "command": "python3 -c \"import sys; sys.stdout.write('A'*1500 + 'TAIL')\"",
                    "cwd": "/workspace",
                    "timeoutSec": 10,
                    "shell": ["/bin/bash", "-c"],
                    "env": None,
                },
            )
        )
        assert big_out["exitCode"] == 0
        assert big_out["truncatedHead"] is True
        decoded = base64.b64decode(big_out["outputBase64"])
        assert len(decoded) == 1024 and decoded.endswith(b"TAIL")

        cancel_ev = threading.Event()
        timer = threading.Timer(0.2, cancel_ev.set)
        timer.start()
        try:
            cancelled_res = host(
                _req(
                    "research_01",
                    "exec",
                    {
                        "command": "sleep 30",
                        "cwd": "/workspace",
                        "timeoutSec": 30,
                        "shell": ["/bin/bash", "-c"],
                        "env": None,
                    },
                    cancel=cancel_ev,
                )
            )
        finally:
            timer.cancel()
        assert cancelled_res["exitCode"] is None
        assert cancelled_res["timedOut"] is False

        # sync: excludes platform dirs & ro dirs; preserves host .ldm-resources AND .web-evidence verbatim;
        # restores non-authoritative placeholders (inputs, extra_ro, custom_ro); does NOT destroy sandbox!
        sync_res = host(_req("research_01", "sync", {}))
        assert sync_res["files"] >= 1
        assert sid in provider.sandboxes  # sync must NOT destroy sandbox!
        assert (ws / "sub/dir/data.bin").read_bytes() == binary
        assert (ws / ".ldm-resources/AGENTS.md").read_text(encoding="utf-8") == "host agents"
        assert (ws / ".ldm-resources/research/exp1.json").read_text(encoding="utf-8") == '{"score": 1.5}'
        assert (ws / ".web-evidence/seed.md").read_text(encoding="utf-8") == "seeded web evidence"
        assert (ws / ".web-evidence/fetched/page.md").read_text(encoding="utf-8") == "# Paper notes\n"
        assert (ws / "inputs").is_dir() and list((ws / "inputs").iterdir()) == []
        assert (ws / "extra_ro").is_dir() and list((ws / "extra_ro").iterdir()) == []
        assert (ws / "custom_ro").is_dir() and list((ws / "custom_ro").iterdir()) == []
        assert not (ws / "delta_logs").exists()
        assert not (ws / "u42").exists()

        # release: mismatched turnId is no-op; matching turnId destroys; repeat release is idempotent.
        assert host(_req("research_01", "release", {"turnId": "other_turn"})) == {"released": False}
        assert sid in provider.sandboxes
        assert host(_req("research_01", "release", {"turnId": "turn_01"})) == {"released": True}
        assert sid not in provider.sandboxes
        assert host(_req("research_01", "release", {"turnId": "turn_01"})) == {"released": False}

        # tool_rpc.jsonl logged all 10 ops with UTC timestamps and without payload bodies.
        rpc_log = artifact_root / "sessions/research_01/turns/turn_01/tool_rpc.jsonl"
        rows = [json.loads(line) for line in rpc_log.read_text(encoding="utf-8").splitlines()]
        ops = {row["op"] for row in rows}
        assert {
            "open",
            "write_file",
            "mkdir",
            "read_file",
            "access",
            "stat",
            "exec",
            "put_resource",
            "sync",
            "release",
        } <= ops
        assert all(row["t"].endswith("+00:00") for row in rows)
        assert any(row["error"] and row["error"]["code"] in ("EACCES", "EROFS") for row in rows)
        assert all("outputBase64" not in row and "dataBase64" not in row for row in rows)
        put_rows = [row for row in rows if row["op"] == "put_resource"]
        assert any(row["path"] == "/workspace/.web-evidence/fetched/page.md" for row in put_rows)
    finally:
        host.close()
        host.close()  # idempotent
        provider.close()

    # Ledger has matching create and kill for every created sandbox.
    events = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines()]
    created = {e["sandbox_id"] for e in events if e["event"] == "create"}
    killed = {e["sandbox_id"] for e in events if e["event"] == "kill"}
    assert created and created == killed


def test_remote_tool_host_validation_errors_and_default_empty_mounts(tmp_path: Path) -> None:
    provider = FakeSandboxProvider()
    artifact_root = tmp_path / "artifacts"
    ws = _make_workspace(artifact_root, "p1", with_inputs=False)
    host = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="img", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions"},
        artifact_root=artifact_root,
        # mounts omitted -> defaults to empty tuple
    )
    try:
        # Invalid open args
        with pytest.raises(HarnessToolError) as exc:
            host(_req("p1", "open", {"workspace": ""}))
        assert exc.value.code == "EINVAL"

        with pytest.raises(HarnessToolError) as exc:
            host(_req("p1", "open", {"workspace": "../../outside"}))
        assert exc.value.code == "EACCES"

        with pytest.raises(HarnessToolError) as exc:
            host(_req("p1", "open", {"workspace": "sessions/p1/workspace", "readOnly": "not-a-list"}))
        assert exc.value.code == "EINVAL"

        with pytest.raises(HarnessToolError) as exc:
            host(_req("p1", "open", {"workspace": "sessions/p1/workspace", "resumeSandboxId": "   "}))
        assert exc.value.code == "EINVAL"

        rpc_log_p1 = artifact_root / "sessions/p1/turns/turn_01/tool_rpc.jsonl"
        prior_log_lines = len(rpc_log_p1.read_text(encoding="utf-8").splitlines()) if rpc_log_p1.is_file() else 0

        opened = host(
            _req(
                "p1",
                "open",
                {
                    "workspace": "sessions/p1/workspace",
                    "readOnly": ["/workspace/.web-evidence", "relative_ignored", "/workspace"],
                },
                turn_id=None,
            )
        )
        assert opened["sandboxId"] in provider.sandboxes
        # No RPC log entry appended when turn_id is None.
        assert len(rpc_log_p1.read_text(encoding="utf-8").splitlines()) == prior_log_lines

        # Invalid exec args
        for bad_exec in (
            {"command": 123},
            {"command": "echo hi", "cwd": 123},
            {"command": "echo hi", "shell": "bash"},
            {"command": "echo hi", "timeoutSec": True},
            {"command": "echo hi", "timeoutSec": -1},
            {"command": "echo hi", "timeoutSec": float("nan")},
            {"command": "echo hi", "env": {"K": 1}},
        ):
            with pytest.raises(HarnessToolError) as exc:
                host(_req("p1", "exec", bad_exec))
            assert exc.value.code == "EINVAL"

        # Invalid file op args
        for op in ("read_file", "mkdir", "access", "stat"):
            with pytest.raises(HarnessToolError) as exc:
                host(_req("p1", op, {"path": ""}))
            assert exc.value.code == "EINVAL"

        for bad_write in (
            {"path": "", "dataBase64": _b64("x")},
            {"path": "/workspace/a.txt", "dataBase64": 123},
            {"path": "/workspace/a.txt", "dataBase64": "!!!not-base64!!!"},
        ):
            with pytest.raises(HarnessToolError) as exc:
                host(_req("p1", "write_file", bad_write))
            assert exc.value.code == "EINVAL"

        host_small = RemoteToolHost(
            provider,
            lambda pid: SandboxSpec(image="img", cpu=1, memory="1Gi", key=pid),
            {"user": "ldmagent", "readonly": "permissions"},
            artifact_root=artifact_root,
            max_rpc_bytes=4,
        )
        host_small._sessions["p1"] = host._sessions["p1"]
        with pytest.raises(HarnessToolError) as exc:
            host_small(_req("p1", "write_file", {"path": "/workspace/a.txt", "dataBase64": _b64("12345")}))
        assert exc.value.code == "EFBIG"

        with pytest.raises(HarnessToolError) as exc:
            host_small(
                _req(
                    "p1",
                    "put_resource",
                    {"root": ".ldm-resources", "relativePath": "a.txt", "dataBase64": _b64("12345")},
                )
            )
        assert exc.value.code == "EFBIG"

        # Invalid put_resource args
        for bad_put in (
            {"root": ".other", "relativePath": "a.txt", "dataBase64": _b64("x")},
            {"root": ".ldm-resources", "relativePath": "", "dataBase64": _b64("x")},
            {"root": ".ldm-resources", "relativePath": "/abs.txt", "dataBase64": _b64("x")},
            {"root": ".ldm-resources", "relativePath": "sub/", "dataBase64": _b64("x")},
            {"root": ".ldm-resources", "relativePath": "a/../b.txt", "dataBase64": _b64("x")},
            {"root": ".ldm-resources", "relativePath": "a\\b.txt", "dataBase64": _b64("x")},
            {"root": ".ldm-resources", "relativePath": ".", "dataBase64": _b64("x")},
            {"root": ".ldm-resources", "relativePath": "a.txt", "dataBase64": 99},
            {"root": ".ldm-resources", "relativePath": "a.txt", "dataBase64": "%%%"},
        ):
            with pytest.raises(HarnessToolError) as exc:
                host(_req("p1", "put_resource", bad_put))
            assert exc.value.code == "EINVAL"

        # put_resource targeting existing directory fails with EIO.
        host(
            _req(
                "p1",
                "put_resource",
                {"root": ".ldm-resources", "relativePath": "nested/file.txt", "dataBase64": _b64("ok")},
            )
        )
        with pytest.raises(HarnessToolError) as exc:
            host(
                _req(
                    "p1",
                    "put_resource",
                    {"root": ".ldm-resources", "relativePath": "nested", "dataBase64": _b64("bad")},
                )
            )
        assert exc.value.code == "EIO"

        # Invalid release / sync args
        with pytest.raises(HarnessToolError) as exc:
            host(_req("p1", "release", {"turnId": ""}))
        assert exc.value.code == "EINVAL"

        with pytest.raises(HarnessToolError) as exc:
            host(_req("p1", "sync", {"sandboxId": "  "}))
        assert exc.value.code == "EINVAL"

        # Default mounts=() with no host inputs/ dir does not spuriously create inputs/ on sync.
        host(_req("p1", "sync", {}, turn_id=None))
        assert not (ws / "inputs").exists()
        assert (ws / ".web-evidence" / "seed.md").read_text(encoding="utf-8") == "seeded web evidence"

        # Omitted turnId in release destroys active session unconditionally.
        assert host(_req("p1", "release", {}, turn_id=None)) == {"released": True}
        assert provider.sandboxes == {}
    finally:
        host.close()
        provider.close()


def test_sync_preserves_host_resources_and_web_evidence_across_four_leaf_forks(tmp_path: Path) -> None:
    provider = FakeSandboxProvider()
    artifact_root = tmp_path / "artifacts"
    parent_ws = _make_workspace(artifact_root, "main_research", with_inputs=False)
    (parent_ws / ".ldm-resources" / "research").mkdir(parents=True, exist_ok=True)
    (parent_ws / ".ldm-resources" / "research" / "history.json").write_text('{"n": 42}', encoding="utf-8")
    (parent_ws / ".web-evidence" / "paper_01.md").write_text("evidence body from parent", encoding="utf-8")

    host = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="agent-img", cpu=2, memory="2Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
        artifact_root=artifact_root,
    )
    try:
        # Parent turn opens with readOnly=["/workspace/.web-evidence"] (matching harnesses/pi session.ts).
        host(
            _req(
                "main_research",
                "open",
                {
                    "workspace": "sessions/main_research/workspace",
                    "readOnly": ["/workspace/.web-evidence"],
                },
                turn_id="round_01_main",
            )
        )
        host(
            _req(
                "main_research",
                "write_file",
                {"path": "/workspace/research.md", "dataBase64": _b64("parent analysis")},
                turn_id="round_01_main",
            )
        )
        # Simulate ContextPressureController / host tool adding new host files mid-turn and pushing them.
        (parent_ws / ".web-evidence" / "paper_02.md").write_text("archived web snippet", encoding="utf-8")
        host(
            _req(
                "main_research",
                "put_resource",
                {
                    "root": ".web-evidence",
                    "relativePath": "paper_02.md",
                    "dataBase64": _b64("archived web snippet"),
                },
                turn_id="round_01_main",
            )
        )
        host(_req("main_research", "sync", {}, turn_id="round_01_main"))
        host(_req("main_research", "release", {"turnId": "round_01_main"}, turn_id="round_01_main"))

        # Verify parent workspace retained BOTH authoritative dirs verbatim AND synced research.md.
        assert (parent_ws / "research.md").read_text(encoding="utf-8") == "parent analysis"
        assert (parent_ws / ".ldm-resources/research/history.json").read_text(encoding="utf-8") == '{"n": 42}'
        assert (parent_ws / ".web-evidence/paper_01.md").read_text(encoding="utf-8") == "evidence body from parent"
        assert (parent_ws / ".web-evidence/paper_02.md").read_text(encoding="utf-8") == "archived web snippet"

        # Fork parent workspace into 4 leaves and verify all 4 leaves read verbatim originals concurrently.
        leaves = [f"leaf_{i:02d}" for i in range(1, 5)]
        for leaf in leaves:
            shutil.copytree(parent_ws, artifact_root / "sessions" / leaf / "workspace")

        barrier = threading.Barrier(4, timeout=10)
        orig_exec = provider.exec

        def sync_exec(sid: str, cmd: str, *, timeout_sec: float, cancel: threading.Event | None = None):
            if "LEAF_BARRIER" in cmd:
                barrier.wait()
            return orig_exec(sid, cmd, timeout_sec=timeout_sec, cancel=cancel)

        provider.exec = sync_exec

        def run_leaf(leaf: str) -> tuple[str, str, str, str]:
            tid = f"round_01_{leaf}"
            opened = host(
                _req(
                    leaf,
                    "open",
                    {
                        "workspace": f"sessions/{leaf}/workspace",
                        "readOnly": ["/workspace/.web-evidence"],
                    },
                    turn_id=tid,
                )
            )
            r_hist = base64.b64decode(
                host(_req(leaf, "read_file", {"path": "/workspace/.ldm-resources/research/history.json"}, turn_id=tid))[
                    "dataBase64"
                ]
            ).decode("utf-8")
            r_ev1 = base64.b64decode(
                host(_req(leaf, "read_file", {"path": "/workspace/.web-evidence/paper_01.md"}, turn_id=tid))[
                    "dataBase64"
                ]
            ).decode("utf-8")
            r_ev2 = base64.b64decode(
                host(_req(leaf, "read_file", {"path": "/workspace/.web-evidence/paper_02.md"}, turn_id=tid))[
                    "dataBase64"
                ]
            ).decode("utf-8")
            ex = host(
                _req(
                    leaf,
                    "exec",
                    {"command": f"echo LEAF_BARRIER && cat /workspace/research.md && echo ':{leaf}'"},
                    turn_id=tid,
                )
            )
            assert ex["exitCode"] == 0
            host(_req(leaf, "sync", {}, turn_id=tid))
            host(_req(leaf, "release", {"turnId": tid}, turn_id=tid))
            return opened["sandboxId"], r_hist, r_ev1, r_ev2

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = dict(zip(leaves, pool.map(run_leaf, leaves), strict=True))

        assert len({sid for sid, *_ in results.values()}) == 4
        for leaf, (_, r_hist, r_ev1, r_ev2) in results.items():
            assert r_hist == '{"n": 42}'
            assert r_ev1 == "evidence body from parent"
            assert r_ev2 == "archived web snippet"
            # Leaf workspace still has verbatim originals after sync.
            leaf_ws = artifact_root / "sessions" / leaf / "workspace"
            assert (leaf_ws / ".web-evidence/paper_02.md").read_text(encoding="utf-8") == "archived web snippet"
        assert provider.sandboxes == {}
    finally:
        host.close()
        provider.close()


def test_sync_failure_preserves_sid_for_same_host_and_cross_process_resync_and_open_resume(
    tmp_path: Path,
) -> None:
    provider = FakeSandboxProvider()
    artifact_root = tmp_path / "artifacts"
    ws = _make_workspace(artifact_root, "research_01")

    host1 = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="agent-img", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions"},
        artifact_root=artifact_root,
    )
    try:
        opened = host1(
            _req(
                "research_01",
                "open",
                {"workspace": "sessions/research_01/workspace", "readOnly": ["/workspace/.web-evidence"]},
                turn_id="turn_01",
            )
        )
        sid = opened["sandboxId"]
        host1(
            _req(
                "research_01",
                "write_file",
                {"path": "/workspace/result.txt", "dataBase64": _b64("critical work")},
                turn_id="turn_01",
            )
        )

        # 1) Corrupt tar during sync fails with EIO and MUST NOT kill sandbox or pop _sessions.
        orig_read = provider.read
        provider.read = lambda _sid, _path, target: Path(target).write_bytes(b"corrupt-tar-stream")
        with pytest.raises(HarnessToolError) as exc:
            host1(_req("research_01", "sync", {}, turn_id="turn_01"))
        assert exc.value.code == "EIO"
        assert exc.value.syscall == "sync"
        assert sid in provider.sandboxes
        assert "research_01" in host1._sessions
        provider.read = orig_read

        # 2) Same-host retry sync with resumeSandboxId succeeds, preserves .web-evidence, keeps SID until release.
        resync = host1(_req("research_01", "sync", {"resumeSandboxId": sid}, turn_id="turn_01"))
        assert resync["files"] >= 1
        assert (ws / "result.txt").read_text(encoding="utf-8") == "critical work"
        assert (ws / ".web-evidence/seed.md").read_text(encoding="utf-8") == "seeded web evidence"
        assert sid in provider.sandboxes

        # 3) Cross-process recovery: new RemoteToolHost with empty _sessions resyncs via sandboxId/resumeSandboxId
        # and then release destroys the recovered sandbox!
        (ws / "result.txt").unlink()
        host2 = RemoteToolHost(
            provider,
            lambda pid: SandboxSpec(image="agent-img", cpu=1, memory="1Gi", key=pid),
            {"user": "ldmagent", "readonly": "permissions"},
            artifact_root=artifact_root,
        )
        try:
            # Missing session without sandboxId fails.
            with pytest.raises(HarnessToolError) as e_nosess:
                host2(_req("research_01", "sync", {}, turn_id="turn_01"))
            assert e_nosess.value.code == "EIO"

            # Invalid profile_id derivation rejected without writing outside artifact_root.
            with pytest.raises(HarnessToolError) as e_bad_pid:
                host2(_req("../escape", "sync", {"sandboxId": sid}, turn_id="turn_01"))
            assert e_bad_pid.value.code == "EINVAL"

            # Dead sandboxId maps SandboxGone -> ENOENT.
            with pytest.raises(HarnessToolError) as e_gone:
                host2(_req("research_01", "sync", {"resumeSandboxId": "missing-sid"}, turn_id="turn_01"))
            assert e_gone.value.code == "ENOENT"

            # Live sandboxId succeeds via cross-process sync (testing both alias and workspace preservation).
            res_cross = host2(_req("research_01", "sync", {"sandboxId": sid}, turn_id="turn_01"))
            assert res_cross["files"] >= 1
            assert (ws / "result.txt").read_text(encoding="utf-8") == "critical work"
            assert (ws / ".web-evidence/seed.md").read_text(encoding="utf-8") == "seeded web evidence"
            # Following release destroys the recovered sandbox cleanly.
            assert host2(_req("research_01", "release", {"turnId": "turn_01"}, turn_id="turn_01")) == {
                "released": True
            }
            assert sid not in provider.sandboxes
        finally:
            host2.close()
    finally:
        host1.close()

    # 4) Cross-process open(resumeSandboxId): alive -> reattach, transient error -> EIO (no reseed),
    # SandboxGone -> create fresh sandbox with reseeded=True.
    host_a = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="agent-img", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions"},
        artifact_root=artifact_root,
    )
    sid_live = host_a(
        _req(
            "research_01",
            "open",
            {"workspace": "sessions/research_01/workspace", "readOnly": []},
            turn_id="turn_02",
        )
    )["sandboxId"]
    host_a(
        _req(
            "research_01",
            "write_file",
            {"path": "/workspace/draft.txt", "dataBase64": _b64("in-progress")},
            turn_id="turn_02",
        )
    )

    host_b = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="agent-img", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions"},
        artifact_root=artifact_root,
    )
    try:
        # Transient error during resume probe MUST raise EIO rather than silently creating a replacement.
        orig_wd = provider.working_dir
        provider.working_dir = lambda _sid: (_ for _ in ()).throw(SandboxError("temporary api timeout"))
        creates_before = len(provider.created_specs)
        with pytest.raises(HarnessToolError) as e_trans:
            host_b(
                _req(
                    "research_01",
                    "open",
                    {"workspace": "sessions/research_01/workspace", "resumeSandboxId": sid_live},
                    turn_id="turn_02",
                )
            )
        assert e_trans.value.code == "EIO"
        assert len(provider.created_specs) == creates_before
        provider.working_dir = orig_wd

        # Now resume succeeds and reattaches to sid_live without creating a new sandbox.
        reattached = host_b(
            _req(
                "research_01",
                "open",
                {"workspace": "sessions/research_01/workspace", "resumeSandboxId": sid_live},
                turn_id="turn_02",
            )
        )
        assert reattached["sandboxId"] == sid_live
        assert reattached["reseeded"] is False
        assert len(provider.created_specs) == creates_before
        draft = host_b(_req("research_01", "read_file", {"path": "/workspace/draft.txt"}, turn_id="turn_02"))
        assert base64.b64decode(draft["dataBase64"]) == b"in-progress"
    finally:
        host_b.close()
        host_a.close()

    # Now sid_live is dead -> cross-process open(resumeSandboxId=sid_live) falls back to fresh sandbox.
    host_c = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="agent-img", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions"},
        artifact_root=artifact_root,
    )
    try:
        fresh = host_c(
            _req(
                "research_01",
                "open",
                {"workspace": "sessions/research_01/workspace", "resumeSandboxId": sid_live},
                turn_id="turn_02",
            )
        )
        assert fresh["sandboxId"] != sid_live
        assert fresh["reseeded"] is True
    finally:
        host_c.close()
        provider.close()


def test_per_profile_lock_serializes_sync_with_concurrent_open_and_release(tmp_path: Path) -> None:
    provider = FakeSandboxProvider()
    artifact_root = tmp_path / "artifacts"
    _make_workspace(artifact_root, "profile_a")
    _make_workspace(artifact_root, "profile_b")

    host = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="agent-img", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions"},
        artifact_root=artifact_root,
    )
    try:
        sid_a = host(
            _req("profile_a", "open", {"workspace": "sessions/profile_a/workspace"}, turn_id="turn_01")
        )["sandboxId"]

        sync_entered = threading.Event()
        allow_sync_finish = threading.Event()
        timeline: list[str] = []
        orig_read = provider.read

        def blocking_read(sid: str, remote_path: str, target: Path) -> None:
            if sid == sid_a:
                timeline.append("sync_start")
                sync_entered.set()
                assert allow_sync_finish.wait(timeout=5)
            orig_read(sid, remote_path, target)
            if sid == sid_a:
                timeline.append("sync_end")

        provider.read = blocking_read

        errors: list[BaseException] = []

        def run_sync() -> None:
            try:
                host(_req("profile_a", "sync", {}, turn_id="turn_01"))
            except BaseException as exc:  # noqa: BLE001  # pragma: no cover
                errors.append(exc)

        def run_open_same_turn() -> None:
            try:
                res = host(
                    _req("profile_a", "open", {"workspace": "sessions/profile_a/workspace"}, turn_id="turn_01")
                )
                assert res["sandboxId"] == sid_a
                timeline.append("open_end")
            except BaseException as exc:  # noqa: BLE001  # pragma: no cover
                errors.append(exc)

        t_sync = threading.Thread(target=run_sync)
        t_sync.start()
        assert sync_entered.wait(timeout=5)

        # Unrelated profile_b MUST NOT be blocked while profile_a is syncing.
        sid_b = host(
            _req("profile_b", "open", {"workspace": "sessions/profile_b/workspace"}, turn_id="turn_01")
        )["sandboxId"]
        assert sid_b != sid_a

        # Concurrent open on profile_a must block until sync completes.
        t_open = threading.Thread(target=run_open_same_turn)
        t_open.start()
        time.sleep(0.1)
        assert "open_end" not in timeline

        allow_sync_finish.set()
        t_sync.join(timeout=5)
        t_open.join(timeout=5)
        assert not errors
        assert timeline == ["sync_start", "sync_end", "open_end"]

        # Also verify release blocks behind an in-flight sync.
        provider.read = orig_read
        sync_entered.clear()
        allow_sync_finish.clear()
        timeline.clear()
        provider.read = blocking_read

        def run_release() -> None:
            try:
                res = host(_req("profile_a", "release", {"turnId": "turn_01"}, turn_id="turn_01"))
                assert res == {"released": True}
                timeline.append("release_end")
            except BaseException as exc:  # noqa: BLE001  # pragma: no cover
                errors.append(exc)

        t_sync2 = threading.Thread(target=run_sync)
        t_sync2.start()
        assert sync_entered.wait(timeout=5)
        t_rel = threading.Thread(target=run_release)
        t_rel.start()
        time.sleep(0.1)
        assert "release_end" not in timeline
        assert sid_a in provider.sandboxes

        allow_sync_finish.set()
        t_sync2.join(timeout=5)
        t_rel.join(timeout=5)
        assert not errors
        assert timeline == ["sync_start", "sync_end", "release_end"]
        assert sid_a not in provider.sandboxes
    finally:
        host.close()
        provider.close()


def test_cross_turn_open_destroys_old_sandbox_and_seeds_new_sandbox(tmp_path: Path) -> None:
    provider = FakeSandboxProvider()
    artifact_root = tmp_path / "artifacts"
    ws = _make_workspace(artifact_root, "research_01")

    host = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="agent-img", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions"},
        artifact_root=artifact_root,
    )
    try:
        sid1 = host(
            _req("research_01", "open", {"workspace": "sessions/research_01/workspace"}, turn_id="turn_01")
        )["sandboxId"]
        host(
            _req(
                "research_01",
                "write_file",
                {"path": "/workspace/round1.txt", "dataBase64": _b64("from round 1")},
                turn_id="turn_01",
            )
        )
        host(_req("research_01", "sync", {}, turn_id="turn_01"))
        assert sid1 in provider.sandboxes

        # Without calling release, opening turn_02 destroys sid1 and seeds sid2 with synced round1.txt.
        opened2 = host(
            _req("research_01", "open", {"workspace": "sessions/research_01/workspace"}, turn_id="turn_02")
        )
        sid2 = opened2["sandboxId"]
        assert sid2 != sid1
        assert sid1 not in provider.sandboxes
        assert sid1 not in host._created_sids
        assert sid2 in provider.sandboxes
        read_back = host(_req("research_01", "read_file", {"path": "/workspace/round1.txt"}, turn_id="turn_02"))
        assert base64.b64decode(read_back["dataBase64"]) == b"from round 1"
        assert (ws / "round1.txt").read_text(encoding="utf-8") == "from round 1"

        # New host on same turn_01 after input.json + prior open log sets reseeded=True.
        turn1_dir = artifact_root / "sessions/research_01/turns/turn_01"
        (turn1_dir / "input.json").write_text("{}", encoding="utf-8")
        host2 = RemoteToolHost(
            provider,
            lambda pid: SandboxSpec(image="agent-img", cpu=1, memory="1Gi", key=pid),
            {"user": "ldmagent", "readonly": "permissions"},
            artifact_root=artifact_root,
        )
        try:
            res_reseed = host2(
                _req("research_01", "open", {"workspace": "sessions/research_01/workspace"}, turn_id="turn_01")
            )
            assert res_reseed["reseeded"] is True
        finally:
            host2.close()
    finally:
        host.close()
        provider.close()


def test_close_waits_for_inflight_sync_and_retries_failed_kills_including_release_failure(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider = FakeSandboxProvider()
    artifact_root = tmp_path / "artifacts"
    _make_workspace(artifact_root, "research_01")
    _make_workspace(artifact_root, "research_02")

    host = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="agent-img", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions"},
        artifact_root=artifact_root,
    )
    sid1 = host(
        _req("research_01", "open", {"workspace": "sessions/research_01/workspace"}, turn_id="turn_01")
    )["sandboxId"]
    sid2 = host(
        _req("research_02", "open", {"workspace": "sessions/research_02/workspace"}, turn_id="turn_01")
    )["sandboxId"]

    # 1) Release kill failure pops session, retains sid2 in _created_sids, raises EIO.
    orig_kill = provider.kill
    fail_sids = {sid1, sid2}
    kill_calls: list[str] = []

    def flaky_kill(sid: str) -> None:
        kill_calls.append(sid)
        if sid in fail_sids:
            raise RuntimeError(f"transient kill failure for {sid}")
        orig_kill(sid)

    provider.kill = flaky_kill
    with caplog.at_level("WARNING"), pytest.raises(HarnessToolError) as e_rel:
        host(_req("research_02", "release", {"turnId": "turn_01"}, turn_id="turn_01"))
    assert e_rel.value.code == "EIO"
    assert "research_02" not in host._sessions
    assert sid2 in host._created_sids
    assert sid2 in provider.sandboxes

    # 2) close() must wait for an in-flight sync on research_01 before attempting kill!
    sync_entered = threading.Event()
    allow_sync_finish = threading.Event()
    sync_done = threading.Event()
    orig_read = provider.read

    def blocking_read(sid: str, remote_path: str, target: Path) -> None:
        if sid == sid1:
            sync_entered.set()
            assert allow_sync_finish.wait(timeout=5)
        orig_read(sid, remote_path, target)

    provider.read = blocking_read
    sync_errors: list[BaseException] = []

    def run_sync() -> None:
        try:
            host(_req("research_01", "sync", {}, turn_id="turn_01"))
        except BaseException as exc:  # noqa: BLE001  # pragma: no cover
            sync_errors.append(exc)
        finally:
            sync_done.set()

    t_sync = threading.Thread(target=run_sync)
    t_sync.start()
    assert sync_entered.wait(timeout=5)

    # Allow sid2 to succeed on first close(), keep sid1 failing so we test close() retry too.
    fail_sids.discard(sid2)
    kill_calls.clear()
    t_close = threading.Thread(target=host.close)
    t_close.start()
    time.sleep(0.1)
    assert t_close.is_alive()
    assert kill_calls == []  # close() waited for in-flight sync!

    allow_sync_finish.set()
    t_sync.join(timeout=5)
    t_close.join(timeout=5)
    assert sync_done.is_set() and not sync_errors

    # After first close(): sid2 was killed and removed; sid1 failed and remains tracked.
    assert sid2 not in provider.sandboxes
    assert sid2 not in host._created_sids
    assert sid1 in provider.sandboxes
    assert sid1 in host._created_sids
    assert host._sessions["research_01"].sandbox_id == sid1

    # Operations after close() fail with EIO.
    with pytest.raises(HarnessToolError) as e_closed_open:
        host(_req("research_01", "open", {"workspace": "sessions/research_01/workspace"}))
    assert e_closed_open.value.code == "EIO"
    with pytest.raises(HarnessToolError) as e_closed_sync:
        host(_req("research_01", "sync", {}))
    assert e_closed_sync.value.code == "EIO"
    with pytest.raises(HarnessToolError) as e_closed_read:
        host(_req("research_01", "read_file", {"path": "/workspace/a.txt"}))
    assert e_closed_read.value.code == "EIO"

    # Second close() retries ONLY sid1 and cleans up completely.
    fail_sids.clear()
    kill_calls.clear()
    host.close()
    assert kill_calls == [sid1]
    assert host._created_sids == set()
    assert host._sessions == {}
    assert provider.sandboxes == {}
    provider.close()


def test_open_aborts_and_cleans_up_if_closed_during_create_or_layout_fails(tmp_path: Path) -> None:
    provider = FakeSandboxProvider()
    artifact_root = tmp_path / "artifacts"
    _make_workspace(artifact_root, "research_01")

    host = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="agent-img", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions"},
        artifact_root=artifact_root,
    )
    create_started = threading.Event()
    allow_create_return = threading.Event()
    orig_create = provider.create

    def slow_create(spec: SandboxSpec) -> str:
        sid = orig_create(spec)
        create_started.set()
        assert allow_create_return.wait(timeout=5)
        return sid

    provider.create = slow_create
    open_exc: list[BaseException] = []

    def run_open() -> None:
        try:
            host(_req("research_01", "open", {"workspace": "sessions/research_01/workspace"}, turn_id="turn_01"))
        except BaseException as exc:  # noqa: BLE001
            open_exc.append(exc)

    t_open = threading.Thread(target=run_open)
    t_open.start()
    assert create_started.wait(timeout=5)
    t_close = threading.Thread(target=host.close)
    t_close.start()
    time.sleep(0.05)
    allow_create_return.set()
    t_open.join(timeout=5)
    t_close.join(timeout=5)

    assert len(open_exc) == 1 and isinstance(open_exc[0], HarnessToolError)
    assert open_exc[0].code == "EIO"
    assert provider.sandboxes == {}

    # Layout failure during open must immediately kill the newly created sandbox.
    provider.create = orig_create
    host2 = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="agent-img", cpu=1, memory="1Gi", key=pid),
        {"user": "root", "readonly": "permissions"},  # invalid: permissions requires non-root
        artifact_root=artifact_root,
    )
    try:
        with pytest.raises(HarnessToolError) as exc:
            host2(_req("research_01", "open", {"workspace": "sessions/research_01/workspace"}, turn_id="turn_01"))
        assert exc.value.code == "EIO"
        assert provider.sandboxes == {}
    finally:
        host2.close()
        provider.close()


def test_helper_error_branches_map_to_harness_tool_error(tmp_path: Path) -> None:
    provider = FakeSandboxProvider()
    artifact_root = tmp_path / "artifacts"
    _make_workspace(artifact_root, "p1")
    host = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="agent-img", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions"},
        artifact_root=artifact_root,
    )
    try:
        host(_req("p1", "open", {"workspace": "sessions/p1/workspace"}, turn_id="t1"))

        # Helper non-zero exit -> EIO
        provider.on_exec = lambda *_a: ExecResult(1, b"", b"boom", False, 0.01)
        with pytest.raises(HarnessToolError) as exc:
            host(_req("p1", "stat", {"path": "/workspace/x"}, turn_id="t1"))
        assert exc.value.code == "EIO" and "boom" in exc.value.message

        # Helper invalid JSON -> EIO
        provider.on_exec = lambda *_a: ExecResult(0, b"not-json", b"", False, 0.01)
        with pytest.raises(HarnessToolError) as exc:
            host(_req("p1", "stat", {"path": "/workspace/x"}, turn_id="t1"))
        assert exc.value.code == "EIO"

        # Helper non-dict JSON -> EIO
        provider.on_exec = lambda *_a: ExecResult(0, b"[1, 2]", b"", False, 0.01)
        with pytest.raises(HarnessToolError) as exc:
            host(_req("p1", "stat", {"path": "/workspace/x"}, turn_id="t1"))
        assert exc.value.code == "EIO"

        # Provider exec raising SandboxError -> EIO
        provider.on_exec = None
        provider.exec_error = SandboxTransferError("transport dropped")
        with pytest.raises(HarnessToolError) as exc:
            host(_req("p1", "exec", {"command": "echo hi"}, turn_id="t1"))
        assert exc.value.code == "EIO"
        with pytest.raises(HarnessToolError) as exc:
            host(_req("p1", "stat", {"path": "/workspace/x"}, turn_id="t1"))
        assert exc.value.code == "EIO"
        provider.exec_error = None

        # Provider write raising SandboxError -> EIO on write_file and put_resource
        provider.write_error = SandboxTransferError("write failed")
        with pytest.raises(HarnessToolError) as exc:
            host(_req("p1", "write_file", {"path": "/workspace/a.txt", "dataBase64": _b64("hi")}, turn_id="t1"))
        assert exc.value.code == "EIO"
        with pytest.raises(HarnessToolError) as exc:
            host(
                _req(
                    "p1",
                    "put_resource",
                    {"root": ".ldm-resources", "relativePath": "a.txt", "dataBase64": _b64("hi")},
                    turn_id="t1",
                )
            )
        assert exc.value.code == "EIO"
        provider.write_error = None

        # Provider create raising SandboxError -> EIO on open
        provider.create_error = SandboxError("quota full")
        with pytest.raises(HarnessToolError) as exc:
            host(_req("p2", "open", {"workspace": "sessions/p2/workspace"}, turn_id="t1"))
        assert exc.value.code == "EIO"
        provider.create_error = None

        # SandboxGone on sync for active session -> ENOENT without killing
        provider.exec_error = SandboxGone("expired")
        with pytest.raises(HarnessToolError) as exc:
            host(_req("p1", "sync", {}, turn_id="t1"))
        assert exc.value.code == "ENOENT"
        provider.exec_error = None
    finally:
        host.close()
        provider.close()


def test_late_old_turn_sync_rejected_as_stale_without_leaking_new_turn_workspace(tmp_path: Path) -> None:
    provider = FakeSandboxProvider()
    artifact_root = tmp_path / "artifacts"
    ws = _make_workspace(artifact_root, "research_01", with_inputs=False)
    host = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="agent-img", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions"},
        artifact_root=artifact_root,
    )
    try:
        sid_a = host(
            _req("research_01", "open", {"workspace": "sessions/research_01/workspace"}, turn_id="turn_A")
        )["sandboxId"]
        sid_b = host(
            _req("research_01", "open", {"workspace": "sessions/research_01/workspace"}, turn_id="turn_B")
        )["sandboxId"]
        assert sid_b != sid_a
        host(
            _req(
                "research_01",
                "write_file",
                {"path": "/workspace/from_b.txt", "dataBase64": _b64("turn-b-marker")},
                turn_id="turn_B",
            )
        )

        # Late sync for turn_A without SID (and even with sid_b) MUST be rejected with ESTALE.
        for args in ({}, {"resumeSandboxId": sid_b}):
            with pytest.raises(HarnessToolError) as exc:
                host(_req("research_01", "sync", args, turn_id="turn_A"))
            assert exc.value.code == "ESTALE"
            assert exc.value.syscall == "sync"

        assert not (ws / "from_b.txt").exists()
        rpc_a = artifact_root / "sessions/research_01/turns/turn_A/tool_rpc.jsonl"
        sync_rows = [json.loads(line) for line in rpc_a.read_text(encoding="utf-8").splitlines() if '"sync"' in line]
        assert len(sync_rows) == 2
        assert all(row["sandbox_id"] is None and row["error"]["code"] == "ESTALE" for row in sync_rows)
    finally:
        host.close()
        provider.close()


def test_same_turn_reopen_probes_liveness_and_rebuilds_when_expired(tmp_path: Path) -> None:
    provider = FakeSandboxProvider()
    artifact_root = tmp_path / "artifacts"
    _make_workspace(artifact_root, "research_01", with_inputs=False)
    host = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="agent-img", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions"},
        artifact_root=artifact_root,
    )
    try:
        sid1 = host(
            _req("research_01", "open", {"workspace": "sessions/research_01/workspace"}, turn_id="turn_01")
        )["sandboxId"]
        assert sid1 in provider.sandboxes

        # Transient probe error MUST raise EIO and retain existing session without spawning a duplicate.
        orig_wd = provider.working_dir
        provider.working_dir = lambda _sid: (_ for _ in ()).throw(SandboxError("temporary network hiccup"))
        creates_before = len(provider.created_specs)
        with pytest.raises(HarnessToolError) as e_trans:
            host(_req("research_01", "open", {"workspace": "sessions/research_01/workspace"}, turn_id="turn_01"))
        assert e_trans.value.code == "EIO"
        assert len(provider.created_specs) == creates_before
        assert host._sessions["research_01"].sandbox_id == sid1
        provider.working_dir = orig_wd

        # Simulate sandbox expiration (SandboxGone) while host process stays alive.
        provider.kill(sid1)
        assert sid1 not in provider.sandboxes

        rebuilt = host(
            _req(
                "research_01",
                "open",
                {"workspace": "sessions/research_01/workspace", "resumeSandboxId": sid1},
                turn_id="turn_01",
            )
        )
        sid2 = rebuilt["sandboxId"]
        assert sid2 != sid1
        assert rebuilt["reseeded"] is True
        assert sid1 not in host._created_sids
        assert sid2 in provider.sandboxes
        ex = host(_req("research_01", "exec", {"command": "echo alive"}, turn_id="turn_01"))
        assert ex["exitCode"] == 0 and base64.b64decode(ex["outputBase64"]).strip() == b"alive"
    finally:
        host.close()
        provider.close()


def test_cross_turn_open_aborts_if_killing_previous_sandbox_fails(tmp_path: Path) -> None:
    provider = FakeSandboxProvider()
    artifact_root = tmp_path / "artifacts"
    _make_workspace(artifact_root, "research_01", with_inputs=False)
    host = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="agent-img", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions"},
        artifact_root=artifact_root,
    )
    try:
        sid_a = host(
            _req("research_01", "open", {"workspace": "sessions/research_01/workspace"}, turn_id="turn_A")
        )["sandboxId"]

        orig_kill = provider.kill
        fail_kill = True

        def flaky_kill(sid: str) -> None:
            if fail_kill:
                raise RuntimeError("transient kill error")
            orig_kill(sid)

        provider.kill = flaky_kill
        creates_before = len(provider.created_specs)
        with pytest.raises(HarnessToolError) as exc:
            host(_req("research_01", "open", {"workspace": "sessions/research_01/workspace"}, turn_id="turn_B"))
        assert exc.value.code == "EIO"
        assert len(provider.created_specs) == creates_before
        assert list(provider.sandboxes.keys()) == [sid_a]
        assert host._sessions["research_01"].sandbox_id == sid_a
        assert sid_a in host._created_sids

        # Once kill recovers, retrying open(turn_B) cleanly destroys sid_a and opens sid_b.
        fail_kill = False
        sid_b = host(
            _req("research_01", "open", {"workspace": "sessions/research_01/workspace"}, turn_id="turn_B")
        )["sandboxId"]
        assert sid_b != sid_a
        assert list(provider.sandboxes.keys()) == [sid_b]
    finally:
        host.close()
        provider.close()


def test_recovery_paths_track_sids_for_cleanup_on_transfer_or_close_failure(tmp_path: Path) -> None:
    provider = FakeSandboxProvider()
    artifact_root = tmp_path / "artifacts"
    _make_workspace(artifact_root, "research_01", with_inputs=False)

    # Part A: cross-process sync fails during get_tree -> sid MUST be tracked in _created_sids so close() kills it.
    host1 = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="agent-img", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions"},
        artifact_root=artifact_root,
    )
    sid1 = host1(
        _req("research_01", "open", {"workspace": "sessions/research_01/workspace"}, turn_id="turn_01")
    )["sandboxId"]

    host2 = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="agent-img", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions"},
        artifact_root=artifact_root,
    )
    orig_read = provider.read
    provider.read = lambda *_a: (_ for _ in ()).throw(SandboxTransferError("broken pipe"))
    try:
        with pytest.raises(HarnessToolError) as exc:
            host2(_req("research_01", "sync", {"resumeSandboxId": sid1}, turn_id="turn_01"))
        assert exc.value.code == "EIO"
        assert sid1 in provider.sandboxes
        assert sid1 in host2._created_sids
    finally:
        provider.read = orig_read
        host2.close()
    assert sid1 not in provider.sandboxes
    host1.close()

    # Part B: cross-process open(resumeSandboxId) closed concurrently during probe + first kill fails ->
    # sid MUST remain in _created_sids so a subsequent close() retry destroys it.
    host3 = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="agent-img", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions"},
        artifact_root=artifact_root,
    )
    sid2 = host3(
        _req("research_01", "open", {"workspace": "sessions/research_01/workspace"}, turn_id="turn_02")
    )["sandboxId"]

    host4 = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="agent-img", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions"},
        artifact_root=artifact_root,
    )
    probe_entered = threading.Event()
    allow_probe_finish = threading.Event()
    orig_wd = provider.working_dir
    orig_kill = provider.kill
    fail_kills = True

    def slow_wd(sid: str) -> str:
        if sid == sid2:
            probe_entered.set()
            assert allow_probe_finish.wait(timeout=5)
        return orig_wd(sid)

    def flaky_kill(sid: str) -> None:
        if sid == sid2 and fail_kills:
            raise RuntimeError("transient kill failure during close")
        orig_kill(sid)

    provider.working_dir = slow_wd
    provider.kill = flaky_kill
    open_errors: list[BaseException] = []

    def run_resume_open() -> None:
        try:
            host4(
                _req(
                    "research_01",
                    "open",
                    {"workspace": "sessions/research_01/workspace", "resumeSandboxId": sid2},
                    turn_id="turn_02",
                )
            )
        except BaseException as exc:  # noqa: BLE001
            open_errors.append(exc)

    t_open = threading.Thread(target=run_resume_open)
    t_open.start()
    assert probe_entered.wait(timeout=5)

    t_close = threading.Thread(target=host4.close)
    t_close.start()
    time.sleep(0.05)
    allow_probe_finish.set()
    t_open.join(timeout=5)
    t_close.join(timeout=5)

    assert len(open_errors) == 1 and isinstance(open_errors[0], HarnessToolError)
    assert open_errors[0].code == "EIO"
    assert sid2 in provider.sandboxes
    assert sid2 in host4._created_sids

    # Recover provider.kill and retry host4.close() -> sid2 MUST be killed now!
    fail_kills = False
    provider.working_dir = orig_wd
    host4.close()
    assert sid2 not in provider.sandboxes
    assert host4._created_sids == set()
    host3.close()
    provider.close()


def test_cross_process_sync_preserves_readonly_exclusions_from_backend_json_and_rpc_log(
    tmp_path: Path,
) -> None:
    provider = FakeSandboxProvider()
    artifact_root = tmp_path / "artifacts"
    ws = _make_workspace(artifact_root, "research_01", with_inputs=False)

    # Part A: sidecar persists openResult (including readOnly) into tool_backend.json.
    host1 = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="agent-img", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions"},
        artifact_root=artifact_root,
    )
    open_res = host1(
        _req(
            "research_01",
            "open",
            {"workspace": "sessions/research_01/workspace", "readOnly": ["/workspace/reference"]},
            turn_id="turn_01",
        )
    )
    assert open_res["readOnly"] == ["/workspace/reference"]
    sid1 = open_res["sandboxId"]
    # Populate reference files inside sandbox (simulating pre-populated readonly mount).
    ref_dir = provider.sandboxes[sid1] / "workspace" / "reference"
    ref_dir.chmod(0o755)
    (ref_dir / "ref_data.txt").write_text("do-not-pull-to-host", encoding="utf-8")
    host1(
        _req(
            "research_01",
            "write_file",
            {"path": "/workspace/agent_out.txt", "dataBase64": _b64("keep-me")},
            turn_id="turn_01",
        )
    )
    turn1_root = artifact_root / "sessions/research_01/turns/turn_01"
    turn1_root.mkdir(parents=True, exist_ok=True)
    (turn1_root / "tool_backend.json").write_text(
        json.dumps({**open_res, "synced": False}),
        encoding="utf-8",
    )

    host2 = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="agent-img", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions"},
        artifact_root=artifact_root,
    )
    try:
        host2(_req("research_01", "sync", {"resumeSandboxId": sid1}, turn_id="turn_01"))
        assert (ws / "agent_out.txt").read_text(encoding="utf-8") == "keep-me"
        assert (ws / "reference").is_dir()
        assert not (ws / "reference" / "ref_data.txt").exists()
        assert host2(_req("research_01", "release", {"turnId": "turn_01"}, turn_id="turn_01")) == {
            "released": True
        }
    finally:
        host2.close()
        host1.close()

    # Part B: without tool_backend.json (direct Python host), fallback to tool_rpc.jsonl recovers readOnly.
    host3 = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="agent-img", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions"},
        artifact_root=artifact_root,
    )
    sid2 = host3(
        _req(
            "research_01",
            "open",
            {"workspace": "sessions/research_01/workspace", "readOnly": ["/workspace/ref_rpc"]},
            turn_id="turn_02",
        )
    )["sandboxId"]
    ref2 = provider.sandboxes[sid2] / "workspace" / "ref_rpc"
    ref2.chmod(0o755)
    (ref2 / "secret.txt").write_text("exclude-me", encoding="utf-8")

    host4 = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="agent-img", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions"},
        artifact_root=artifact_root,
    )
    try:
        assert not (artifact_root / "sessions/research_01/turns/turn_02/tool_backend.json").exists()
        host4(_req("research_01", "sync", {"resumeSandboxId": sid2}, turn_id="turn_02"))
        assert (ws / "ref_rpc").is_dir()
        assert not (ws / "ref_rpc" / "secret.txt").exists()
    finally:
        host4.close()
        host3.close()
        provider.close()


def test_single_file_mount_does_not_create_empty_directory_placeholder(tmp_path: Path) -> None:
    provider = FakeSandboxProvider()
    artifact_root = tmp_path / "artifacts"
    ws = _make_workspace(artifact_root, "research_01", with_inputs=False)
    schema_file = tmp_path / "schema.json"
    schema_file.write_text('{"type": "object"}', encoding="utf-8")

    host = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="agent-img", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions"},
        artifact_root=artifact_root,
        mounts={"/workspace/schema.json": schema_file},
    )
    try:
        # Round 1: open with single-file mount (also listed in readOnly), read file, sync, release.
        host(
            _req(
                "research_01",
                "open",
                {
                    "workspace": "sessions/research_01/workspace",
                    "readOnly": ["/workspace/schema.json"],
                },
                turn_id="turn_01",
            )
        )
        r1 = host(_req("research_01", "read_file", {"path": "/workspace/schema.json"}, turn_id="turn_01"))
        assert base64.b64decode(r1["dataBase64"]) == b'{"type": "object"}'

        host(_req("research_01", "sync", {}, turn_id="turn_01"))
        # Host workspace must NOT contain an empty directory named schema.json!
        assert not (ws / "schema.json").exists()
        host(_req("research_01", "release", {"turnId": "turn_01"}, turn_id="turn_01"))

        # Round 2: open MUST succeed (not fail with EIO trying to write file over directory).
        host(
            _req(
                "research_01",
                "open",
                {
                    "workspace": "sessions/research_01/workspace",
                    "readOnly": ["/workspace/schema.json"],
                },
                turn_id="turn_02",
            )
        )
        r2 = host(_req("research_01", "read_file", {"path": "/workspace/schema.json"}, turn_id="turn_02"))
        assert base64.b64decode(r2["dataBase64"]) == b'{"type": "object"}'
    finally:
        host.close()
        provider.close()


def test_normalized_readonly_aliases_never_wipe_web_evidence_or_ldm_resources(tmp_path: Path) -> None:
    provider = FakeSandboxProvider()
    artifact_root = tmp_path / "artifacts"
    ws = _make_workspace(artifact_root, "research_01", with_inputs=False)
    (ws / ".web-evidence" / "keep.md").write_text("precious-evidence", encoding="utf-8")
    (ws / ".ldm-resources" / "keep.json").write_text('{"keep": true}', encoding="utf-8")

    host = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="agent-img", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions"},
        artifact_root=artifact_root,
    )
    try:
        host(
            _req(
                "research_01",
                "open",
                {
                    "workspace": "sessions/research_01/workspace",
                    "readOnly": [
                        "/workspace/sub/../.web-evidence",
                        "/workspace/a/b/../../.ldm-resources",
                        "/workspace/sub/../.web-evidence/nested",
                        "//workspace/.web-evidence",
                        "/workspace/../etc/passwd",
                    ],
                },
                turn_id="turn_01",
            )
        )
        host(_req("research_01", "mkdir", {"path": "/workspace/sub"}, turn_id="turn_01"))
        host(
            _req(
                "research_01",
                "write_file",
                {"path": "/workspace/sub/ok.txt", "dataBase64": _b64("ok")},
                turn_id="turn_01",
            )
        )
        host(_req("research_01", "sync", {}, turn_id="turn_01"))

        assert (ws / "sub" / "ok.txt").read_text(encoding="utf-8") == "ok"
        assert (ws / ".web-evidence" / "keep.md").read_text(encoding="utf-8") == "precious-evidence"
        assert (ws / ".ldm-resources" / "keep.json").read_text(encoding="utf-8") == '{"keep": true}'
    finally:
        host.close()
        provider.close()


def test_short_file_rpcs_omit_cancel_and_use_sync_timeout_while_exec_forwards_cancel(
    tmp_path: Path,
) -> None:
    provider = FakeSandboxProvider()
    artifact_root = tmp_path / "artifacts"
    _make_workspace(artifact_root, "research_01", with_inputs=False)
    host = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="agent-img", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions"},
        artifact_root=artifact_root,
    )
    try:
        host(
            _req(
                "research_01",
                "open",
                {"workspace": "sessions/research_01/workspace"},
                turn_id="turn_01",
            )
        )

        orig_exec = provider.exec
        recorded: list[dict[str, Any]] = []

        def spy_exec(
            sid: str,
            cmd: str,
            *,
            timeout_sec: float,
            **kwargs: Any,
        ) -> ExecResult:
            recorded.append(
                {
                    "timeout_sec": timeout_sec,
                    "has_cancel_kwarg": "cancel" in kwargs,
                    "cancel": kwargs.get("cancel"),
                }
            )
            return orig_exec(sid, cmd, timeout_sec=timeout_sec, **kwargs)

        provider.exec = spy_exec

        short_calls: list[tuple[str, dict[str, Any]]] = [
            ("mkdir", {"path": "/workspace/fast_dir"}),
            ("write_file", {"path": "/workspace/fast_dir/note.txt", "dataBase64": _b64("hello")}),
            ("read_file", {"path": "/workspace/fast_dir/note.txt"}),
            ("access", {"path": "/workspace/fast_dir/note.txt"}),
            ("stat", {"path": "/workspace/fast_dir/note.txt"}),
        ]
        for op, args in short_calls:
            recorded.clear()
            host(_req("research_01", op, args, turn_id="turn_01"))
            assert len(recorded) == 1, f"expected single exec call for {op}"
            assert recorded[0]["timeout_sec"] <= 60
            assert recorded[0]["has_cancel_kwarg"] is False
            assert recorded[0]["cancel"] is None

        recorded.clear()
        bash_cancel = threading.Event()
        exec_res = host(
            _req(
                "research_01",
                "exec",
                {"command": "printf ok", "cwd": "/workspace", "timeoutSec": 15},
                turn_id="turn_01",
                cancel=bash_cancel,
            )
        )
        assert exec_res["exitCode"] == 0
        assert base64.b64decode(exec_res["outputBase64"]) == b"ok"
        assert len(recorded) == 1
        assert recorded[0]["timeout_sec"] == 15.0
        assert recorded[0]["has_cancel_kwarg"] is True
        assert recorded[0]["cancel"] is bash_cancel
    finally:
        host.close()
        provider.close()


def test_short_file_rpcs_short_circuit_when_request_already_cancelled(tmp_path: Path) -> None:
    provider = FakeSandboxProvider()
    artifact_root = tmp_path / "artifacts"
    _make_workspace(artifact_root, "research_01", with_inputs=False)
    host = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="agent-img", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions"},
        artifact_root=artifact_root,
    )
    try:
        sid = host(
            _req(
                "research_01",
                "open",
                {"workspace": "sessions/research_01/workspace"},
                turn_id="turn_01",
            )
        )["sandboxId"]
        host(
            _req(
                "research_01",
                "write_file",
                {"path": "/workspace/existing.txt", "dataBase64": _b64("seed")},
                turn_id="turn_01",
            )
        )

        exec_calls = 0
        write_calls = 0
        orig_exec = provider.exec
        orig_write = provider.write

        def counting_exec(
            sandbox_id: str,
            cmd: str,
            *,
            timeout_sec: float,
            cancel: threading.Event | None = None,
        ) -> ExecResult:
            nonlocal exec_calls
            exec_calls += 1
            return orig_exec(sandbox_id, cmd, timeout_sec=timeout_sec, cancel=cancel)

        def counting_write(sandbox_id: str, path: str, source: Path) -> None:
            nonlocal write_calls
            write_calls += 1
            orig_write(sandbox_id, path, source)

        provider.exec = counting_exec
        provider.write = counting_write

        cancelled = threading.Event()
        cancelled.set()
        for op, args in (
            ("mkdir", {"path": "/workspace/cancelled_dir"}),
            ("write_file", {"path": "/workspace/cancelled.txt", "dataBase64": _b64("nope")}),
            ("read_file", {"path": "/workspace/existing.txt"}),
            ("access", {"path": "/workspace/existing.txt"}),
            ("stat", {"path": "/workspace/existing.txt"}),
        ):
            with pytest.raises(HarnessToolError) as exc:
                host(_req("research_01", op, args, turn_id="turn_01", cancel=cancelled))
            assert exc.value.code == "ECANCELED"
            assert exc.value.syscall == op

        assert exec_calls == 0
        assert write_calls == 0

        # If cancelled while staging write_file payload, _run_agent_python still aborts before exec.
        cancel_during_stage = threading.Event()

        def cancelling_write(sandbox_id: str, path: str, source: Path) -> None:
            nonlocal write_calls
            write_calls += 1
            orig_write(sandbox_id, path, source)
            cancel_during_stage.set()

        provider.write = cancelling_write
        with pytest.raises(HarnessToolError) as exc_mid:
            host(
                _req(
                    "research_01",
                    "write_file",
                    {"path": "/workspace/mid_cancel.txt", "dataBase64": _b64("staged")},
                    turn_id="turn_01",
                    cancel=cancel_during_stage,
                )
            )
        assert exc_mid.value.code == "ECANCELED"
        assert exc_mid.value.syscall == "write_file"
        assert write_calls == 1
        assert exec_calls == 0

        rpc_log = artifact_root / "sessions/research_01/turns/turn_01/tool_rpc.jsonl"
        rows = [json.loads(line) for line in rpc_log.read_text(encoding="utf-8").splitlines()]
        cancelled_rows = [row for row in rows if row["error"] and row["error"]["code"] == "ECANCELED"]
        assert len(cancelled_rows) == 6
        assert all(row["sandbox_id"] == sid for row in cancelled_rows)
    finally:
        host.close()
        provider.close()


def _docker_smoke_image() -> str:
    image = os.environ.get("LDM_SANDBOX_DOCKER_IMAGE", "").strip()
    if not image:
        pytest.fail("LDM_SANDBOX_DOCKER_IMAGE must be set when LDM_TOOL_HOST_DOCKER_SMOKE=1")
    return image


class _TrackingDockerSandbox(DockerSandbox):
    def __init__(self) -> None:
        super().__init__()
        self.created_sids: list[str] = []

    def create(self, spec: SandboxSpec) -> str:
        sid = super().create(spec)
        self.created_sids.append(sid)
        return sid


@pytest.mark.skipif(
    os.environ.get("LDM_TOOL_HOST_DOCKER_SMOKE") != "1",
    reason="explicit H20 Docker + real Pi sidecar integration test only",
)
def test_docker_sandbox_with_real_pi_sidecar_multi_turn_host_tool_bridge(tmp_path: Path) -> None:
    """Real H20 integration: Node harnesses/pi/dist/main.js + RemoteToolHost(DockerSandbox) + 2 turns."""
    image = _docker_smoke_image()
    sidecar_entry = REPO_ROOT / "harnesses" / "pi" / "dist" / "main.js"
    assert sidecar_entry.is_file(), f"build harnesses/pi first: missing {sidecar_entry}"

    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    agents_path = tmp_path / "AGENTS.md"
    agents_path.write_text("# Docker Integration Agent\n", encoding="utf-8")
    ws_seed = artifact_root / "sessions" / "main_research" / "workspace"

    # Real task extension writing .ldm-resources/research/<digest>.json and compiling /workspace/sub/designs.json.
    ext_path = tmp_path / "task_ext.mjs"
    ext_source = '''import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
export default function (pi) {
  pi.registerTool({
    name: "export_research",
    label: "Export research",
    description: "Write research data into .ldm-resources/research",
    parameters: { type: "object", properties: { tag: { type: "string" } }, required: ["tag"], additionalProperties: false },
    async execute(_id, params, _signal, _update, ctx) {
      const body = JSON.stringify({ tag: params.tag });
      const digest = createHash("sha256").update(body).digest("hex");
      const dir = join(ctx.cwd, ".ldm-resources", "research");
      mkdirSync(dir, { recursive: true });
      writeFileSync(join(dir, `${digest}.json`), body);
      const details = { guest_file: { path: `/workspace/.ldm-resources/research/${digest}.json`, sha256: digest } };
      return { content: [{ type: "text", text: JSON.stringify(details) }], details };
    },
  });
  pi.registerTool({
    name: "compile_candidate_panel",
    label: "Compile candidate panel",
    description: "Read designs_path and write candidates.json",
    parameters: { type: "object", properties: { designs_path: { type: "string" } }, required: ["designs_path"], additionalProperties: false },
    async execute(_id, params, _signal, _update, ctx) {
      const rel = params.designs_path.startsWith("/workspace/") ? params.designs_path.slice("/workspace/".length) : params.designs_path;
      const parsed = JSON.parse(readFileSync(join(ctx.cwd, rel), "utf8"));
      writeFileSync(join(ctx.cwd, "candidates.json"), JSON.stringify({ candidates: parsed.designs }));
      const details = { artifact_path: "candidates.json", candidate_count: parsed.designs.length };
      return { content: [{ type: "text", text: JSON.stringify(details) }], details };
    },
  });
}
'''
    ext_path.write_text(ext_source, encoding="utf-8")

    exported_body = json.dumps({"tag": "round1"}, separators=(",", ":"))
    exported_digest = hashlib.sha256(exported_body.encode("utf-8")).hexdigest()
    exported_guest_path = f"/workspace/.ldm-resources/research/{exported_digest}.json"

    observed_tool_results: list[str] = []
    step_lock = threading.Lock()
    step_counter = {"n": 0}

    class _FakeOpenAIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8")
            payload = json.loads(raw_body)
            messages = payload.get("messages") or []
            for msg in reversed(messages):
                if msg.get("role") == "tool":
                    observed_tool_results.append(str(msg.get("content", "")))
                    break

            with step_lock:
                step_counter["n"] += 1
                step = step_counter["n"]

            def send_tool(call_id: str, name: str, args: dict[str, Any]) -> None:
                c1 = {
                    "id": f"cmpl-{step}",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "fake-model",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": call_id,
                                        "type": "function",
                                        "function": {"name": name, "arguments": json.dumps(args)},
                                    }
                                ],
                            },
                            "finish_reason": None,
                        }
                    ],
                }
                c2 = {
                    "id": f"cmpl-{step}",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "fake-model",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }
                body = f"data: {json.dumps(c1)}\n\ndata: {json.dumps(c2)}\n\ndata: [DONE]\n\n".encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def send_text(text: str) -> None:
                c1 = {
                    "id": f"cmpl-{step}",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "fake-model",
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}],
                }
                c2 = {
                    "id": f"cmpl-{step}",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "fake-model",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }
                body = f"data: {json.dumps(c1)}\n\ndata: {json.dumps(c2)}\n\ndata: [DONE]\n\n".encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            # Turn 1: export_research -> bash read .ldm-resources + write note -> write sub/designs.json -> compile -> submit -> done
            if step == 1:
                send_tool("c1", "export_research", {"tag": "round1"})
            elif step == 2:
                send_tool(
                    "c2",
                    "bash",
                    {
                        "command": (
                            f"cat {exported_guest_path} && printf '\\n' && "
                            "cat /workspace/.web-evidence/prior_web.md && "
                            "printf 'round1-marker' > /workspace/round1_note.txt"
                        )
                    },
                )
            elif step == 3:
                send_tool(
                    "c3",
                    "write",
                    {"path": "sub/designs.json", "content": json.dumps({"designs": ["A1", "B1"]})},
                )
            elif step == 4:
                send_tool("c4", "compile_candidate_panel", {"designs_path": "/workspace/sub/designs.json"})
            elif step == 5:
                send_tool("c5", "submit_candidates", {"candidates_path": "candidates.json"})
            elif step == 6:
                send_text("Round 1 complete.")
            # Turn 2: bash verifies round1_note.txt + exported .ldm-resources + .web-evidence survived into fresh container
            elif step == 7:
                send_tool(
                    "c7",
                    "bash",
                    {
                        "command": (
                            "cat /workspace/round1_note.txt && printf '|' && "
                            f"cat {exported_guest_path} && printf '|' && "
                            "cat /workspace/.web-evidence/prior_web.md"
                        )
                    },
                )
            elif step == 8:
                send_tool(
                    "c8",
                    "write",
                    {"path": "sub/designs.json", "content": json.dumps({"designs": ["C2", "D2"]})},
                )
            elif step == 9:
                send_tool("c9", "compile_candidate_panel", {"designs_path": "/workspace/sub/designs.json"})
            elif step == 10:
                send_tool("c10", "submit_candidates", {"candidates_path": "candidates.json"})
            else:
                send_text("Round 2 complete.")

    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOpenAIHandler)
    port = server.server_address[1]
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    provider = _TrackingDockerSandbox()
    tool_host = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image=image, cpu=1, memory="1Gi", key=f"dc4-docker-{pid}"),
        {"user": "ldmagent", "readonly": "permissions", "egress": "open", "hide_platform_dirs": False},
        artifact_root=artifact_root,
    )

    contract = HarnessSubmissionContract(
        contract_id="candidate_panel",
        tool_name="submit_candidates",
        payload_schema={
            "type": "object",
            "properties": {"candidates_path": {"type": "string"}},
            "required": ["candidates_path"],
            "additionalProperties": False,
        },
        artifact_rules=(HarnessArtifactRule("/candidates_path", (".json",), 4096),),
    )
    config = PiHarnessConfig(
        artifact_root=artifact_root,
        profiles=(HarnessProfile("main_research", agents_path, (), file_sha256(agents_path), ()),),
        campaign_id="camp-dc4-docker",
        task_id="dc4_smoke",
        case_id="case_01",
        seed=0,
        submission_contract=contract,
        limits=HarnessLimits(
            wall_time_seconds=120,
            tool_call_budgets={"web_search": 0, "web_fetch": 0},
        ),
        base_url=f"http://127.0.0.1:{port}/v1",
        model="fake-model",
        api="openai-completions",
        tool_backend="remote",
        guest_runtime=None,
        remote_environment={"provider": "docker", "image": image},
        context7_enabled=False,
        tool_extensions=(
            HarnessToolExtension(ext_path, file_sha256(ext_path), ("export_research", "compile_candidate_panel")),
        ),
        force_first_tool_call=False,
    )

    def _alive_containers(sids: list[str]) -> list[str]:
        alive: list[str] = []
        for sid in sids:
            proc = subprocess.run(["docker", "inspect", sid], capture_output=True, check=False)
            if proc.returncode == 0:
                alive.append(sid)
        return alive

    try:
        with HarnessClient(
            ["node", str(sidecar_entry)],
            api_key="test-key",
            config=config,
            response_timeout_seconds=120,
            tool_handler=tool_host,
            on_close=tool_host.close,
        ) as client:
            # Seed host .web-evidence after initialize so we verify preservation across both turns.
            (ws_seed / ".web-evidence").mkdir(parents=True, exist_ok=True)
            (ws_seed / ".web-evidence" / "prior_web.md").write_text("prior-web-evidence-body", encoding="utf-8")

            # Round 1
            res1 = client.run_turn(
                [
                    HarnessTurn(
                        profile_id="main_research",
                        turn_id="turn_01",
                        round_index=0,
                        history_from_seq=0,
                        history_to_seq=0,
                        history_digest="a" * 64,
                        message="Run round 1",
                    )
                ],
                submission_validator=lambda _req: HarnessSubmissionValidation("accept"),
            )
            assert len(res1) == 1 and res1[0].submission_status == "accepted"
            snap1 = json.loads((artifact_root / res1[0].submitted_artifacts[0].snapshot_path).read_text())
            assert snap1 == {"candidates": ["A1", "B1"]}
            # Release destroyed Round 1's container immediately after commit!
            assert len(provider.created_sids) == 1
            assert _alive_containers(provider.created_sids) == []

            # Round 2 on the SAME persistent HarnessClient spawns a fresh container seeded with Round 1 state!
            res2 = client.run_turn(
                [
                    HarnessTurn(
                        profile_id="main_research",
                        turn_id="turn_02",
                        round_index=1,
                        history_from_seq=0,
                        history_to_seq=1,
                        history_digest="b" * 64,
                        message="Run round 2",
                    )
                ],
                submission_validator=lambda _req: HarnessSubmissionValidation("accept"),
            )
            assert len(res2) == 1 and res2[0].submission_status == "accepted"
            snap2 = json.loads((artifact_root / res2[0].submitted_artifacts[0].snapshot_path).read_text())
            assert snap2 == {"candidates": ["C2", "D2"]}
            assert len(provider.created_sids) == 2
            assert _alive_containers(provider.created_sids) == []

        # Verify remote bash in both rounds actually read the exported .ldm-resources & .web-evidence!
        assert any('{"tag":"round1"}' in item and "prior-web-evidence-body" in item for item in observed_tool_results)
        assert any(
            'round1-marker|{"tag":"round1"}|prior-web-evidence-body' in item for item in observed_tool_results
        )
        assert (ws_seed / "round1_note.txt").read_text(encoding="utf-8") == "round1-marker"
        assert (ws_seed / ".web-evidence" / "prior_web.md").read_text(encoding="utf-8") == "prior-web-evidence-body"
        assert (ws_seed / ".ldm-resources" / "research" / f"{exported_digest}.json").read_text(
            encoding="utf-8"
        ) == exported_body
    finally:
        tool_host.close()
        server.shutdown()
        server.server_close()
        assert _alive_containers(provider.created_sids) == []
