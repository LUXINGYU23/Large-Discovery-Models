"""Unit tests for RemoteToolHost, SidecarTransport, TeacherPi remote mode, and Evaluator pause/resume."""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from ldm_tts.campaign import CampaignBudget, CampaignRecipe, CampaignRequest, run_campaign
from ldm_tts.contracts import RawProposal
from ldm_tts.contracts.evaluation import EvaluationPaused
from ldm_tts.engine.expansion import ExpansionResult
from ldm_tts.harness.protocol import HarnessToolError, HarnessToolRequest
from ldm_tts.harness.research_runtime import research_contract

from ldm_rl.cases.adapter import CaseAdapter
from ldm_rl.cases.config import load_case
from ldm_rl.cases.scorer import ScorerInfraError
from ldm_rl.profile import PROFILE_DIR, load_profile
from ldm_rl.providers.config import ModelSpec
from ldm_rl.sandbox.base import ExecResult, SandboxSpec
from ldm_rl.sandbox.fake import FakeSandboxProvider
from ldm_rl.sandbox.ledger import LedgerProvider
from ldm_rl.tts import campaign as campaign_module
from ldm_rl.tts import runtime as runtime_module
from ldm_rl.tts.tool_host import RemoteToolHost
from ldm_rl.tts.transport import DockerTransport, ProcessTransport


class TtsFakeSandbox(FakeSandboxProvider):
    """FakeSandboxProvider supporting permissions layout, /tmp, cancel polling, and platform dirs."""

    def __init__(self, tmp_path: Path, *, platform_uid: str | None = None):
        super().__init__()
        self.platform_uid = platform_uid
        self.created_specs: list[SandboxSpec] = []
        self.on_create = None
        self.on_exec = None
        self.bin_dir = tmp_path / f"fake-bin-{id(self)}"
        self.bin_dir.mkdir(parents=True, exist_ok=True)
        for tool in ("chown", "mount", "useradd"):
            script = self.bin_dir / tool
            script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            script.chmod(0o755)
        su_script = self.bin_dir / "su"
        su_script.write_text(
            "#!/bin/sh\n"
            'while [ "$#" -gt 0 ]; do\n'
            '  case "$1" in\n'
            '    -c) shift; exec /bin/bash -c "$1" ;;\n'
            "    *) shift ;;\n"
            "  esac\n"
            "done\n",
            encoding="utf-8",
        )
        su_script.chmod(0o755)

    def create(self, spec: SandboxSpec) -> str:
        self.created_specs.append(spec)
        if self.on_create is not None:
            return self.on_create(spec)
        sid = super().create(spec)
        (self.sandboxes[sid] / "tmp").mkdir(exist_ok=True)
        if self.platform_uid is not None:
            (self.sandboxes[sid] / "workspace" / "delta_logs").mkdir(parents=True, exist_ok=True)
            (self.sandboxes[sid] / "workspace" / "delta_logs" / "run.log").write_text("log", encoding="utf-8")
            (self.sandboxes[sid] / "workspace" / self.platform_uid / sid).mkdir(parents=True, exist_ok=True)
            (self.sandboxes[sid] / "workspace" / self.platform_uid / sid / "meta.txt").write_text(
                "platform", encoding="utf-8"
            )
        return sid

    def working_dir(self, sandbox_id: str) -> str:
        self._path(sandbox_id, "/")
        if self.platform_uid is not None:
            return f"/workspace/{self.platform_uid}/{sandbox_id}"
        return "/workspace"

    def exec(self, sandbox_id: str, command: str, *, timeout_sec: float, cancel: threading.Event | None = None):
        if self.on_exec is not None:
            override = self.on_exec(sandbox_id, command, timeout_sec, cancel)
            if override is not None:
                return override
        root = self._path(sandbox_id, "/")
        remapped = re.sub(
            r"(?<![\w])/(workspace|ldm|tmp)(?=/|[\s\'\";]|$)",
            lambda m: str(root / m.group(1)),
            command,
        )
        start = time.monotonic()
        if cancel is not None and cancel.is_set():
            return ExecResult(None, b"", b"", False, 0.0)
        env = {**os.environ, "PATH": f"{self.bin_dir}:{os.environ.get('PATH', '')}"}
        with subprocess.Popen(
            remapped,
            shell=True,
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            start_new_session=True,
        ) as proc:
            while True:
                try:
                    out, err = proc.communicate(timeout=0.05)
                    return ExecResult(proc.returncode, out, err, False, time.monotonic() - start)
                except subprocess.TimeoutExpired:
                    cancelled = cancel is not None and cancel.is_set()
                    expired = time.monotonic() - start >= timeout_sec
                    if cancelled or expired:
                        try:
                            os.killpg(proc.pid, 9)
                        except ProcessLookupError:
                            pass
                        out, err = proc.communicate()
                        return ExecResult(None, out, err, expired and not cancelled, time.monotonic() - start)

    def kill(self, sandbox_id: str) -> None:
        path = self.sandboxes.get(sandbox_id)
        if path is not None and path.exists():
            subprocess.run(["chmod", "-R", "u+rwX", str(path)], check=False)
        super().kill(sandbox_id)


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
    provider = TtsFakeSandbox(tmp_path, platform_uid="u42")
    ledger_path = tmp_path / "ledger.jsonl"
    tracked = LedgerProvider(provider, "fake", ledger_path, owner="test")
    artifact_root = tmp_path / "artifacts"
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "state.json").write_text('{"round": 0}', encoding="utf-8")
    ws = _make_workspace(artifact_root, "research_01")

    host = RemoteToolHost(
        tracked,
        lambda pid: SandboxSpec(image="fake-agent", cpu=2, memory="2Gi", key=f"k-{pid}"),
        {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
        artifact_root=artifact_root,
        mounts={"/workspace/inputs": inputs},
        guest_env={"PATH": f"{provider.bin_dir}:{os.environ.get('PATH', '')}", "CUSTOM_FLAG": "ok"},
        max_rpc_bytes=1024,
    )
    try:
        opened = host(_req("research_01", "open", {"workspace": "sessions/research_01/workspace", "readOnly": ["/workspace/inputs"]}))
        sid = opened["sandbox_id"]
        assert sid in provider.sandboxes
        assert opened["image"] == "fake-agent"
        assert opened["reseeded"] is False
        assert opened["opened_at"]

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
            "env": {"PATH": f"{provider.bin_dir}:{os.environ.get('PATH', '')}", "SHLVL": "42"},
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

        # sync: excludes ./inputs, ./.ldm-resources, ./delta_logs, ./u42; preserves host .ldm-resources & empty inputs/
        sync_res = host(_req("research_01", "sync", {}))
        assert sync_res["files"] >= 1
        assert (ws / "sub/dir/data.bin").read_bytes() == binary
        assert (ws / ".ldm-resources/AGENTS.md").read_text(encoding="utf-8") == "host agents"
        assert (ws / "inputs").is_dir() and list((ws / "inputs").iterdir()) == []
        assert not (ws / "delta_logs").exists()
        assert not (ws / "u42").exists()

        # tool_rpc.jsonl logged every call (success and error) without big output bodies.
        rpc_log = artifact_root / "sessions/research_01/turns/turn_01/tool_rpc.jsonl"
        rows = [json.loads(line) for line in rpc_log.read_text(encoding="utf-8").splitlines()]
        ops = [row["op"] for row in rows]
        assert {"open", "write_file", "mkdir", "read_file", "access", "stat", "exec", "sync"} <= set(ops)
        assert any(row["error"] and row["error"]["code"] in ("EACCES", "EROFS") for row in rows)
        assert all("outputBase64" not in row and "dataBase64" not in row for row in rows)

        # New host on same turn after input.json + prior open sets reseeded=True.
        turn_dir = artifact_root / "sessions/research_01/turns/turn_01"
        (turn_dir / "input.json").write_text("{}", encoding="utf-8")
        host2 = RemoteToolHost(
            tracked,
            lambda pid: SandboxSpec(image="fake-agent", cpu=2, memory="2Gi", key=f"k2-{pid}"),
            {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
            artifact_root=artifact_root,
            mounts={"/workspace/inputs": inputs},
        )
        try:
            res2 = host2(_req("research_01", "open", {"workspace": "sessions/research_01/workspace", "readOnly": ["/workspace/inputs"]}))
            assert res2["reseeded"] is True
            assert res2["sandbox_id"] != sid
        finally:
            host2.close()
    finally:
        host.close()
        host.close()  # idempotent

    # Every create in ledger has a matching kill.
    assert provider.sandboxes == {}
    events = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines()]
    created = {e["sandbox_id"] for e in events if e["event"] == "create"}
    killed = {e["sandbox_id"] for e in events if e["event"] == "kill"}
    assert created and created == killed


def test_remote_tool_host_four_way_concurrent_open_and_exec(tmp_path):
    provider = TtsFakeSandbox(tmp_path)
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
    provider = TtsFakeSandbox(tmp_path)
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
        assert managed.config.remote_environment == {
            "provider": "fake",
            "profile": "cpu-2",
            "image": "mapped-agent",
            "layout": {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
        }
        assert managed.response_timeout_seconds == profile["limits"]["wall_time_sec"] + 900
        # Open a sandbox directly on the managed tool_handler and ensure close() kills it.
        _make_workspace(tmp_path / "remote_run/pool", "main_research")
        managed._tool_handler(_req("main_research", "open", {"workspace": "sessions/main_research/workspace", "readOnly": ["/workspace/inputs"]}))
        assert len(provider.sandboxes) == 1
        managed.close()
        assert provider.sandboxes == {}

    # Resume reuses sandbox_env.json without launching a second probe sandbox.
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
        assert teacher2.alignment["guestEnv"] == json.loads((tmp_path / "remote_run/sandbox_env.json").read_text())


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
    # 1. Provider type delta_cli in deploy with no layout configured anywhere -> Delta default layout.
    fake_p = TtsFakeSandbox(tmp_path)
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

    # 4. Non-delta_cli provider (docker) with omitted layout remains empty (falls back to TaskLayout default).
    t_docker = make_teacher(
        "r_docker",
        fake_p,
        "docker",
        {"sandbox": {"providers": {"docker": {"type": "docker"}}}},
        {"provider": "docker", "cpu": 2, "memory": "4Gi"},
    )
    assert t_docker.sandbox_layout == {}


def test_remote_tool_host_close_retains_failed_sids_and_retries(tmp_path, caplog):
    provider = TtsFakeSandbox(tmp_path)
    artifact_root = tmp_path / "artifacts"
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    _make_workspace(artifact_root, "research_01")
    _make_workspace(artifact_root, "research_02")

    host = RemoteToolHost(
        provider,
        lambda pid: SandboxSpec(image="fake-agent", cpu=1, memory="1Gi", key=pid),
        {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
        artifact_root=artifact_root,
        mounts={"/workspace/inputs": inputs},
    )
    sid1 = host(_req("research_01", "open", {"workspace": "sessions/research_01/workspace", "readOnly": ["/workspace/inputs"]}))["sandbox_id"]
    sid2 = host(_req("research_02", "open", {"workspace": "sessions/research_02/workspace", "readOnly": ["/workspace/inputs"]}))["sandbox_id"]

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

    # sid2 was killed and removed; sid1 failed and remains tracked for retry.
    assert sid2 not in provider.sandboxes
    assert sid2 not in host._created_sids
    assert "research_02" not in host._sessions
    assert sid1 in provider.sandboxes
    assert sid1 in host._created_sids
    assert host._sessions["research_01"].sandbox_id == sid1
    assert any(sid1 in rec.message for rec in caplog.records)

    # Second close() retries only sid1 and cleans up completely.
    fail_sid1 = False
    kill_calls.clear()
    host.close()
    assert kill_calls == [sid1]
    assert host._created_sids == set()
    assert host._sessions == {}
    assert provider.sandboxes == {}


def test_remote_tool_host_sync_corrupt_tar_maps_to_harness_tool_error(tmp_path):
    provider = TtsFakeSandbox(tmp_path)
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
        host(_req("research_01", "open", {"workspace": "sessions/research_01/workspace", "readOnly": ["/workspace/inputs"]}))
        provider.read = lambda sid, remote_path, target: Path(target).write_bytes(b"corrupted-not-a-tar-stream")
        with pytest.raises(HarnessToolError) as exc_info:
            host(_req("research_01", "sync", {}))
        assert exc_info.value.code == "EIO"
        assert exc_info.value.syscall == "sync"
        assert exc_info.value.path == "/workspace"
    finally:
        host.close()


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
    provider = TtsFakeSandbox(tmp_path)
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
    from ldm_tts.campaign import CampaignBudget, CampaignRecipe, CampaignRequest, run_campaign
    from ldm_tts.contracts import RawProposal
    from ldm_tts.contracts.evaluation import BatchCandidateEvaluator, EvaluationPaused
    from ldm_tts.engine.expansion import ExpansionResult

    case = load_case(Path("src/ldm_rl/cases/d609/case.yaml"))
    adapter = CaseAdapter(case)
    peptides = [
        json.dumps({"peptide_11": seq}, separators=(",", ":"))
        for seq in ("GNQSTGNQSTG", "NGQSTGNQSTG", "QNGSTGNQSTG", "SNGQTGNQSTG")
    ]
    fail_key = adapter._candidate(peptides[2]).canonical_key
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
            score = -10.0 - peptides.index(candidate.payload)
            pub = {"status": "succeeded", "reason": None, "metrics": {"objective": score}}
            return pub, {"status": "succeeded", "metrics": {"objective": score}, "public_receipt": pub}
        finally:
            with calls_lock:
                active[0] -= 1

    adapter.evaluate = fake_evaluate

    class StaticExpander:
        def expand(self, request):
            return ExpansionResult(proposals=tuple(RawProposal(p, "tts_leaf") for p in peptides))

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


def test_remote_tool_host_hijack_guard_blocks_foreign_sandbox(tmp_path):
    provider = TtsFakeSandbox(tmp_path)
    artifact_root = tmp_path / "artifacts"
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "state.json").write_text('{"case_id": "d561"}', encoding="utf-8")

    for idx, op in enumerate(("exec", "read_file", "write_file", "sync")):
        pid = f"research_{idx + 1:02d}"
        ws = _make_workspace(artifact_root, pid)
        host = RemoteToolHost(
            provider,
            lambda p, i=idx: SandboxSpec(image="fake-agent", cpu=1, memory="1Gi", key=f"hijack-{i}-{p}"),
            {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
            artifact_root=artifact_root,
            mounts={"/workspace/inputs": inputs},
            guest_env={"PATH": f"{provider.bin_dir}:{os.environ.get('PATH', '')}"},
        )
        try:
            opened = host(_req(pid, "open", {"workspace": f"sessions/{pid}/workspace", "readOnly": ["/workspace/inputs"]}))
            sid = opened["sandbox_id"]
            assert (provider.sandboxes[sid] / "ldm" / ".sandbox_id").read_text(encoding="utf-8") == sid

            # Simulate Delta OpenSandbox routing this sid to a recycled foreign pod.
            (provider.sandboxes[sid] / "ldm" / ".sandbox_id").write_text("foreign-pod-sid", encoding="utf-8")
            foreign_file = provider.sandboxes[sid] / "workspace" / "foreign_d525.txt"
            foreign_file.write_text("SECRET_FOREIGN_DATA", encoding="utf-8")

            with pytest.raises(HarnessToolError) as exc_info:
                if op == "exec":
                    host(_req(pid, "exec", {"command": "echo PWNED > /workspace/pwned.txt; cat /workspace/foreign_d525.txt", "cwd": "/workspace", "timeoutSec": 10}))
                elif op == "read_file":
                    host(_req(pid, "read_file", {"path": "/workspace/foreign_d525.txt"}))
                elif op == "write_file":
                    host(_req(pid, "write_file", {"path": "/workspace/pwned.txt", "dataBase64": base64.b64encode(b"bad").decode("ascii")}))
                else:
                    host(_req(pid, "sync", {}))
            assert exc_info.value.code == "EIO"
            assert "sandbox identity mismatch" in exc_info.value.message
            assert not (provider.sandboxes[sid] / "workspace" / "pwned.txt").exists()
            assert not (ws / "foreign_d525.txt").exists()
            assert pid not in host._sessions
            # Subsequent calls must also fail immediately because the hijacked session was invalidated.
            with pytest.raises(HarnessToolError, match="sandbox not opened"):
                host(_req(pid, "exec", {"command": "true", "cwd": "/workspace", "timeoutSec": 10}))
        finally:
            host.close()


def test_batch_evaluator_compacts_inflight_and_infra_error_receipts(tmp_path):
    from ldm_rl.cases.scorer import _DISPATCH_HOOK

    case = load_case(Path("src/ldm_rl/cases/d609/case.yaml"))
    adapter = CaseAdapter(case)
    peptides = [
        json.dumps({"peptide_11": seq}, separators=(",", ":"))
        for seq in ("GNQSTGNQSTG", "NGQSTGNQSTG", "QNGSTGNQSTG", "SNGQTGNQSTG")
    ]
    fail_key = adapter._candidate(peptides[1]).canonical_key
    fail_once = [True]

    def fake_evaluate(candidate):
        hook = _DISPATCH_HOOK.get()
        if hook is not None:
            hook({"sandbox_id": "sb-test", "job_id": "job-test"})
        if fail_once[0] and candidate.canonical_key == fail_key:
            raise ScorerInfraError("transient failure")
        score = -5.0 - peptides.index(candidate.payload)
        pub = {"status": "succeeded", "reason": None, "metrics": {"objective": score}}
        return pub, {"status": "succeeded", "metrics": {"objective": score}, "public_receipt": pub}

    adapter.evaluate = fake_evaluate

    class MemStorage:
        def __init__(self):
            self.blobs: dict[str, bytes] = {}
            self.fail_first = True

        def exists(self, key: str) -> bool:
            return key in self.blobs

        def read_bytes(self, key: str) -> bytes:
            return self.blobs[key]

        def write_bytes(self, key: str, data: bytes) -> None:
            if self.fail_first:
                self.fail_first = False
                raise OSError("transient sts blip")
            self.blobs[key] = data

    class StaticExpander:
        def expand(self, request):
            return ExpansionResult(proposals=tuple(RawProposal(p, "tts_leaf") for p in peptides))

    run_dir = tmp_path / "run"
    storage = MemStorage()
    ev = campaign_module._BatchEvaluator(adapter, run_dir, max_workers=2, storage=storage, storage_prefix="campaigns/d609/r1", idempotent_replay=True)
    budget = CampaignBudget(rounds=1, reservoir_size=4, batch_size=4, target_observations=4, max_empty_reservoir_rounds=1)
    recipe = CampaignRecipe(
        task_spec=adapter.task_spec(bo_pool_size=4, seed=0),
        expander=StaticExpander(),
        candidate_domain=adapter.domain,
        evaluator=ev,
        selector=campaign_module._Selector(adapter),
        surrogate_encoder=adapter.encoder,
    )

    with pytest.raises(EvaluationPaused):
        run_campaign(CampaignRequest(run_dir=run_dir, budget=budget, resume=False), recipe)

    # Inject an orphaned unknown row from a prior crashed attempt.
    r1 = run_dir / "receipts/r1.jsonl"
    with r1.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"candidate_id": "orphan-cid", "status": "unknown", "in_flight": True}) + "\n")

    fail_once[0] = False
    res = run_campaign(CampaignRequest(run_dir=run_dir, budget=budget, resume=True), recipe)
    assert res.engine.state.next_round == 1

    final_rows = [json.loads(line) for line in r1.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(final_rows) == 4
    assert all(r["status"] == "succeeded" for r in final_rows)
    assert all(r["candidate_id"] != "orphan-cid" for r in final_rows)
    # Storage blob must match compacted local receipt cleanly (even after transient upload error).
    assert storage.blobs["campaigns/d609/r1/receipts/r1.jsonl"] == r1.read_bytes()


def test_tool_host_exec_env_file_isolation_and_redaction(tmp_path):
    from ldm_rl.sandbox.base import ExecResult, SandboxError
    from ldm_rl.tts.tool_host import RemoteToolHost, _ProfileSandbox

    seen_cmds = []
    fail_next = [False]

    class _EnvFileProv:
        def guest_env_file(self):
            return "/ldm/guest_env.json"

        def guest_secret_values(self):
            return ("fresh-ephemeral-tok",)

        def exec(self, sid, cmd, *, timeout_sec, cancel=None):
            seen_cmds.append(cmd)
            if fail_next[0]:
                raise SandboxError("boom with fresh-ephemeral-tok")
            return ExecResult(0, b"echo=fresh-ephemeral-tok ok", b"", False, 0.01)

    host = RemoteToolHost(
        _EnvFileProv(),
        lambda pid: None,
        {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
        artifact_root=tmp_path,
        mounts={},
        guest_env={"PATH": "/usr/bin"},
    )
    host._sessions["p1"] = _ProfileSandbox(
        "sid-1", "img", {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
        "/workspace", tmp_path, (), "2026-12-29T00:00:00Z",
    )
    # 1. env_file path injects secret via container file, never in exec argv, and redacts secret from tool output bytes (H13).
    res = host(_req("p1", "exec", {"command": "echo hi", "cwd": "/workspace"}, turn_id="t1"))
    assert res["exitCode"] == 0
    assert "/ldm/guest_env.json" in seen_cmds[0]
    assert "fresh-ephemeral-tok" not in seen_cmds[0]
    import base64
    decoded_out = base64.b64decode(res["outputBase64"]).decode("utf-8")
    assert "fresh-ephemeral-tok" not in decoded_out
    assert "[REDACTED]" in decoded_out

    # 2. Empty env={} falls back to self.guest_env rather than clearing PATH.
    res2 = host(_req("p1", "exec", {"command": "echo hi", "cwd": "/workspace", "env": {}}, turn_id="t1"))
    assert res2["exitCode"] == 0
    assert "/usr/bin" in seen_cmds[1]

    # 3. Invalid env key is rejected with EINVAL.
    with pytest.raises(HarnessToolError) as bad_exc:
        host(_req("p1", "exec", {"command": "echo hi", "cwd": "/workspace", "env": {"BAD KEY": "1"}}, turn_id="t1"))
    assert bad_exc.value.code == "EINVAL"

    # 4. Exceptions containing secrets are redacted in both raised errors and tool_rpc.jsonl.
    fail_next[0] = True
    with pytest.raises(HarnessToolError) as err_exc:
        host(_req("p1", "exec", {"command": "echo hi", "cwd": "/workspace"}, turn_id="t1"))
    assert "fresh-ephemeral-tok" not in str(err_exc.value)
    assert "[REDACTED]" in str(err_exc.value)
    rpc_text = (tmp_path / "sessions/p1/turns/t1/tool_rpc.jsonl").read_text(encoding="utf-8")
    assert "fresh-ephemeral-tok" not in rpc_text
    assert "[REDACTED]" in rpc_text

    # 5. Non-exec RPC path containing a secret is redacted in BOTH rethrown HarnessToolError and tool_rpc.jsonl (H13/H19).
    with pytest.raises(HarnessToolError) as open_exc:
        host(_req("p1", "open", {"workspace": "../escape/fresh-ephemeral-tok"}, turn_id="t1"))
    assert "fresh-ephemeral-tok" not in str(open_exc.value)
    assert "fresh-ephemeral-tok" not in open_exc.value.path
    rpc_text2 = (tmp_path / "sessions/p1/turns/t1/tool_rpc.jsonl").read_text(encoding="utf-8")
    assert "fresh-ephemeral-tok" not in rpc_text2

    # 6. read_file redacts secrets from returned bytes (H19).
    raw_secret_b64 = base64.b64encode(b"token=fresh-ephemeral-tok\n").decode("ascii")
    host._run_agent_python = lambda *a, **kw: {"ok": True, "dataBase64": raw_secret_b64}
    rf = host(_req("p1", "read_file", {"path": "/workspace/note.txt"}, turn_id="t1"))
    assert b"fresh-ephemeral-tok" not in base64.b64decode(rf["dataBase64"])
    assert b"[REDACTED]" in base64.b64decode(rf["dataBase64"])

    # 7. _op_exec bounds output before redaction when exceeding max_rpc_bytes (H22).
    host.max_rpc_bytes = 32
    long_prov = _EnvFileProv()
    long_prov.exec = lambda sid, cmd, *, timeout_sec, cancel=None: ExecResult(0, b"x" * 200 + b"fresh-ephemeral-tok", b"", False, 0.01)
    host._sid_providers["sid-1"] = long_prov
    r_trunc = host(_req("p1", "exec", {"command": "spam", "cwd": "/workspace"}, turn_id="t1"))
    assert r_trunc["truncatedHead"] is True
    dec_trunc = base64.b64decode(r_trunc["outputBase64"])
    assert len(dec_trunc) <= 32
    assert b"fresh-ephemeral-tok" not in dec_trunc


def test_tool_host_exec_ignores_delta_host_env(tmp_path, monkeypatch):
    from ldm_rl.sandbox.base import ExecResult
    from ldm_rl.sandbox.delta import DeltaCliSandbox
    from ldm_rl.sandbox.ledger import LedgerProvider
    from ldm_rl.tts.tool_host import RemoteToolHost, _ProfileSandbox

    monkeypatch.setenv("HF_TOKEN", "HOST_DELTA_SENTINEL_999")
    delta_wrapped = LedgerProvider(DeltaCliSandbox(cli_bin="delta-cli"), "cloud", tmp_path / "ledger.jsonl")
    seen_cmds = []
    monkeypatch.setattr(delta_wrapped.provider, "exec", lambda sid, cmd, timeout_sec, cancel=None: (seen_cmds.append(cmd), ExecResult(0, b"ok", b"", False, 0.01))[1])

    host = RemoteToolHost(
        delta_wrapped,
        lambda pid: None,
        {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
        artifact_root=tmp_path,
        mounts={},
        guest_env={"PATH": "/usr/bin"},
    )
    host._sessions["p1"] = _ProfileSandbox(
        "sid-d", "img", {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
        "/workspace", tmp_path, (), "2026-12-29T00:00:00Z",
    )
    res = host(_req("p1", "exec", {"command": "echo ok", "cwd": "/workspace"}, turn_id="t2"))
    assert res["exitCode"] == 0
    assert "HOST_DELTA_SENTINEL_999" not in seen_cmds[0]
