"""End-to-end tests for TTS route B (ProcessTransport, RemoteToolHost, resume, fault handling, and DockerSandbox)."""

from __future__ import annotations

import json
import multiprocessing
import os
import shutil
import signal
import socket
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from ldm_tts.contracts.evaluation import EvaluationPaused
from ldm_tts.harness.protocol import HarnessInfraError

from ldm_rl.cases.config import load_case
from ldm_rl.cases.scorer import ScorerInfraError
from ldm_rl.gateway.client import resolve_gateway_url
from ldm_rl.index import SqliteIndex
from ldm_rl.profile import PROFILE_DIR, load_profile
from ldm_rl.providers.config import ModelSpec, ProviderConfig
from ldm_rl.sandbox.base import SandboxCreateError, SandboxTransferError
from ldm_rl.sandbox.config import Execution
from ldm_rl.sandbox.fake import FakeSandboxProvider
from ldm_rl.sandbox.ledger import LedgerProvider, reap
from ldm_rl.storage import LocalStorage
from ldm_rl.tts import campaign as campaign_module
from ldm_rl.tts import transport as transport_module
from ldm_rl.tts.campaign import run_tts_campaign
from ldm_rl.tts.export_tts_tree import export_tts_tree
from ldm_rl.tts.leaf import classify_leaf

REPO_ROOT = Path(__file__).resolve().parents[2]
HARNESS_DIR = REPO_ROOT / "harnesses" / "pi"

CANDIDATE_TEMPLATE = {
    "model_weights": [1, 1, 1],
    "model_share": 1.0,
    "memory": 1,
    "penetration": 1,
    "surface_share": 0,
    "mix": 1,
    "wind_power": 1,
    "strat": 1,
    "mix_depth": 1,
    "weather": 0,
}


class SharedRootFakeSandbox(FakeSandboxProvider):
    """FakeSandboxProvider backed by a caller-supplied root directory for cross-process reap tests."""

    def __init__(self, root_dir: Path, *, platform_uid: str | None = "u99"):
        super().__init__(platform_uid=platform_uid)
        self._temp.cleanup()
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self._bin_dir = self.root / "_bin"
        self._install_shims()

    def kill(self, sandbox_id: str) -> None:
        if sandbox_id not in self.sandboxes:
            candidate = self.root / sandbox_id
            if candidate.exists():
                self.sandboxes[sandbox_id] = candidate
        super().kill(sandbox_id)

    def close(self) -> None:
        for sid in list(self.sandboxes):
            self.kill(sid)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_port(port: int, host: str = "127.0.0.1") -> None:
    for _ in range(100):
        try:
            with socket.create_connection((host, port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.1)
    raise AssertionError(f"server on {host}:{port} did not start")


def _ensure_sidecar_dist() -> Path:
    dist_main = HARNESS_DIR / "dist" / "main.js"
    if dist_main.is_file():
        return HARNESS_DIR
    if not (HARNESS_DIR / "node_modules").is_dir():
        pytest.skip("harnesses/pi/node_modules not installed; run npm ci in harnesses/pi first")
    result = subprocess.run(["npm", "run", "build"], cwd=HARNESS_DIR, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not dist_main.is_file():
        pytest.fail(f"failed to build harnesses/pi: {result.stderr or result.stdout}")
    return HARNESS_DIR


def _remote_fake_upstream(port: int, fault: str, recovery):
    import asyncio

    from aiohttp import web

    from ldm_rl.testing.fake_model import _events, _response

    async def handle(request):
        body = await request.json()
        messages = body["input"]
        latest_user = max(i for i, item in enumerate(messages) if item.get("role") == "user")
        after = messages[latest_user + 1:]
        called_names = [item.get("name") for item in after if item.get("type") == "function_call"]
        main = any(tool.get("name") == "submit_research" for tool in body["tools"])
        user_text = json.dumps(messages[latest_user])
        challenge = not main and "Role: challenge." in user_text

        if challenge and fault == "interrupt" and not recovery.value:
            while not recovery.value:
                await asyncio.sleep(0.1)
            turn = {"text": "Interrupted."}
        elif main:
            raw_user = messages[latest_user].get("content", "")
            if isinstance(raw_user, list):
                raw_user = "".join(part.get("text", "") for part in raw_user if isinstance(part, dict))
            try:
                round_idx = json.loads(raw_user)["round_index"]
            except Exception:
                round_idx = 0
            if "submit_research" in called_names:
                turn = {"text": "Done."}
            elif "write" not in called_names:
                turn = {
                    "function_calls": [
                        {"name": "write", "arguments": {"path": "main_note.txt", "content": f"main-round-{round_idx + 1}\n"}},
                    ]
                }
            else:
                turn = {
                    "function_calls": [
                        {"name": "submit_research", "arguments": {"brief": f"Brief for round {round_idx + 1}."}},
                    ]
                }
        else:
            role = next(
                (i for i, name in enumerate(("main", "competitive_alternative", "reconsider", "challenge"))
                 if f"Role: {name}." in user_text),
                0,
            )
            round_idx = 1 if "Round 1 of 2" in user_text else 0
            cand = {**CANDIDATE_TEMPLATE, "model_share": 1.0 + round_idx * 0.5 + role * 0.05}
            if "submit_candidates" in called_names:
                turn = {"text": "Done."}
            elif "write" not in called_names:
                turn = {
                    "function_calls": [
                        {"name": "read", "arguments": {"path": "main_note.txt"}},
                        {"name": "write", "arguments": {"path": "candidate.json", "content": json.dumps(cand)}},
                        {
                            "name": "bash",
                            "arguments": {
                                "command": "if (echo no > /workspace/inputs/denied) 2>/dev/null; then echo WRITABLE; else echo READONLY_OK; fi"
                            },
                        },
                    ]
                }
            else:
                turn = {
                    "function_calls": [
                        {"name": "submit_candidates", "arguments": {"candidates": ["candidate.json"]}},
                    ]
                }

        result = _response(turn, body.get("model", "fake"))
        stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await stream.prepare(request)
        for event in _events(result):
            await stream.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())
        await stream.write(b"data: [DONE]\n\n")
        await stream.write_eof()
        return stream

    app = web.Application()
    app.router.add_post("/v1/responses", handle)
    web.run_app(app, host="127.0.0.1", port=port, print=None, access_log=None)


def _gateway_proc(
    providers,
    root: Path,
    port: int,
    *,
    advertised_url: str,
    access_token_file: str | None = None,
    listen_host: str = "127.0.0.1",
):
    from aiohttp import web

    from ldm_rl.gateway.server import create_app

    app = create_app(providers, root, root / "gateway", advertised_url, access_token_file=access_token_file)
    web.run_app(app, host=listen_host, port=port, print=None, access_log=None)


def _make_fake_scorer(score_value: float = 0.5, *, fail_on_call: int | None = None):
    state = {"calls": []}

    class _FakeScorer:
        name = "sandbox"

        def descriptor(self, image: str) -> dict[str, str]:
            return {"runner": "sandbox", "image": image}

        def run(self, image, mounts, command, seconds, env):
            state["calls"].append(command)
            if fail_on_call is not None and len(state["calls"]) == fail_on_call:
                raise ScorerInfraError("injected scorer infra failure")
            for local_path, remote_path, readonly in mounts:
                if not readonly and remote_path == "/results":
                    out = Path(local_path)
                    out.mkdir(parents=True, exist_ok=True)
                    (out / "report.json").write_text(
                        json.dumps({"status": "succeeded", "metrics": {"objective": score_value}}),
                        encoding="utf-8",
                    )
            return 0

    return _FakeScorer(), state


def _ledger_unpaired(ledger_path: Path) -> set[str]:
    if not ledger_path.is_file():
        return set()
    live: set[str] = set()
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["event"] == "create":
            live.add(row["sandbox_id"])
        elif row["event"] == "kill":
            live.discard(row["sandbox_id"])
    return live


def _build_remote_case(rounds: int = 2, k: int = 1):
    case = load_case(Path("src/ldm_rl/cases/dev_d085/case.yaml"))
    return replace(
        case,
        candidate={**case.candidate, "submit_max": 2},
        bo={**case.bo, "selector": {**case.bo["selector"], "k": k}},
        campaign={**case.campaign, "rounds": rounds},
    )


def _build_remote_providers(upstream_port: int):
    model = ModelSpec("fake", 262144, 32768, "high", "plaintext", {"tools": True}, {"reasoning": True, "input": ["text"]})
    provider = ProviderConfig(
        "fake",
        "openai-responses",
        f"http://127.0.0.1:{upstream_port}/v1",
        "none",
        None,
        {},
        {"max": 0, "base_delay_sec": 0.01, "max_delay_sec": 1},
        "max_output_tokens",
        {"fake": model},
    )
    return {"fake": provider}


def _read_request_tool_outputs(turn_dir: Path) -> list[str]:
    outputs = []
    for req_file in sorted((turn_dir / "provider").glob("*.request.bin")):
        payload = json.loads(req_file.read_bytes())
        for item in payload.get("input", []):
            if isinstance(item, dict) and item.get("type") == "function_call_output":
                outputs.append(str(item.get("output", "")))
    return outputs


def test_process_transport_two_round_fake_campaign(tmp_path, monkeypatch):
    harness_dir = _ensure_sidecar_dist()
    root = tmp_path / "data"
    root.mkdir()
    up_port, gw_port = _free_port(), _free_port()
    providers = _build_remote_providers(up_port)
    token_file = tmp_path / "gw.token"
    token_file.write_text("tok-secret-42\n", encoding="utf-8")
    # Advertised URL uses a distinct host/port while local_url points to 127.0.0.1:<gw_port>.
    advertised = f"http://tunnel.example:{gw_port}"
    local_url = f"http://127.0.0.1:{gw_port}"

    recovery = multiprocessing.Value("b", False)
    upstream = multiprocessing.Process(target=_remote_fake_upstream, args=(up_port, "", recovery))
    gateway = multiprocessing.Process(
        target=_gateway_proc,
        args=(providers, root, gw_port),
        kwargs={"advertised_url": advertised, "access_token_file": str(token_file)},
    )
    upstream.start()
    gateway.start()
    try:
        _wait_port(up_port)
        _wait_port(gw_port)

        ledger_path = root / "sandbox/ledger.jsonl"
        fake_sb = SharedRootFakeSandbox(tmp_path / "sb_root", platform_uid="u77")
        tracked = LedgerProvider(fake_sb, "fake", ledger_path, owner="test")
        scorer, _ = _make_fake_scorer(0.42)
        monkeypatch.setattr(campaign_module, "build_provider", lambda name, deploy: tracked)
        monkeypatch.setattr(campaign_module, "build_scorer_runner", lambda execution, deploy: scorer)
        profile = load_profile()
        profile["limits"]["wall_time_sec"] = 120
        profile["nudge"]["max"] = 0
        monkeypatch.setattr(campaign_module, "load_profile", lambda: profile)

        deploy = {
            "data_root": str(root),
            "gateway": {
                "url": local_url,
                "local_url": local_url,
                "access_token_file": str(token_file),
            },
            "sandbox": {
                "providers": {"fake": {"type": "docker"}},
                "profiles": {"cpu": {"provider": "fake", "cpu": 2, "memory": "4Gi"}},
                "layout": {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
                "ledger": str(ledger_path),
            },
            "tts": {
                "sidecar": {"transport": "process", "harness_dir": str(harness_dir), "node": "node"},
                "tool_backend": "remote",
            },
        }
        case = _build_remote_case(rounds=2, k=1)
        run_dir = root / "campaigns" / case.case_id / "remote2r"
        ctx = SimpleNamespace(
            data_root=root,
            providers=providers,
            gateway_url=resolve_gateway_url(deploy),
            deploy=deploy,
            storage=LocalStorage(root),
            index=SqliteIndex(root / "index/ldmrl.sqlite"),
            execution=Execution(tts_sidecar="process", tts_tools="remote", profile="cpu"),
        )

        result = run_tts_campaign(case, "fake/fake", run_dir, ctx)
        assert result.engine.state.next_round == 2

        meta = json.loads((run_dir / "run.json").read_text())
        assert meta["state"] == "completed"
        assert meta["tool_backend"] == "remote"
        assert meta["sidecar_image"] is None
        assert meta["sidecar"]["transport"] == "process"
        assert meta["sandbox"]["provider"] == "fake"
        assert meta["sandbox"]["profile"] == "cpu"
        assert (run_dir / "sandbox_env.json").is_file()

        # Round 1 fork-source workspace contains main's file, empty inputs/, and zero platform dirs.
        fork_ws_1 = run_dir / "harness/branches/round_0001/fork-source/workspace"
        assert (fork_ws_1 / "main_note.txt").read_text() == "main-round-1\n"
        assert (fork_ws_1 / "inputs").is_dir() and list((fork_ws_1 / "inputs").iterdir()) == []
        assert not (fork_ws_1 / "delta_logs").exists()
        assert not (fork_ws_1 / "u77").exists()

        # Round 2 leaves observed parent's main_note.txt AND /workspace/inputs was read-only.
        r2_branch = run_dir / "harness/branches/round_0002"
        r2_leaves = json.loads((r2_branch / "leaves.json").read_text())["leaves"]
        assert len(r2_leaves) == 4 and all(leaf["status"] == "ok" for leaf in r2_leaves)
        for leaf in r2_leaves:
            turn_dir = r2_branch / "sessions" / leaf["profile_id"] / "turns" / leaf["turn_id"]
            outputs = _read_request_tool_outputs(turn_dir)
            joined = "\n".join(outputs)
            assert "main-round-" in joined
            assert "READONLY_OK" in joined and "WRITABLE" not in joined
            assert (turn_dir / "tool_rpc.jsonl").is_file()
            tb = json.loads((turn_dir / "tool_backend.json").read_text())
            assert tb["synced"] is True and tb["reseeded"] is False

        # Export 4 tables and verify every leaf traces back to main_0001.
        out = root / "tts_export" / case.case_id / "remote2r"
        export_tts_tree(run_dir, out, ctx=ctx)
        nodes = [json.loads(line) for line in (out / "nodes.jsonl").read_text().splitlines()]
        leaves = [json.loads(line) for line in (out / "leaves.jsonl").read_text().splitlines()]
        rounds_rows = [json.loads(line) for line in (out / "rounds.jsonl").read_text().splitlines()]
        calls_rows = [json.loads(line) for line in (out / "calls.jsonl").read_text().splitlines()]
        assert len(leaves) == 8 and len(rounds_rows) == 2 and calls_rows
        by_id = {n["node_id"]: n for n in nodes}
        for leaf in leaves:
            cur = by_id[leaf["leaf_id"]]
            while cur["parent_node_id"] is not None:
                cur = by_id[cur["parent_node_id"]]
            assert cur["node_id"] == "main_0001"

        # Ledger has zero unkilled sandboxes.
        assert _ledger_unpaired(ledger_path) == set()
        assert fake_sb.sandboxes == {}
    finally:
        upstream.terminate()
        gateway.terminate()
        upstream.join(timeout=10)
        gateway.join(timeout=10)


def _interrupt_worker(case, run_dir: Path, root: Path, deploy: dict, providers: dict, sb_root: Path):
    ledger_path = Path(deploy["sandbox"]["ledger"])
    fake_sb = SharedRootFakeSandbox(sb_root, platform_uid="u77")
    tracked = LedgerProvider(fake_sb, "fake", ledger_path, owner="worker")
    scorer, _ = _make_fake_scorer(0.5)
    campaign_module.build_provider = lambda name, d: tracked
    campaign_module.build_scorer_runner = lambda execution, d: scorer
    profile = load_profile()
    profile["limits"]["wall_time_sec"] = 120
    profile["nudge"]["max"] = 0
    campaign_module.load_profile = lambda: profile
    ctx = SimpleNamespace(
        data_root=root,
        providers=providers,
        gateway_url=deploy["gateway"]["url"],
        deploy=deploy,
        storage=LocalStorage(root),
        index=SqliteIndex(root / "index/ldmrl.sqlite"),
        execution=Execution(tts_sidecar="process", tts_tools="remote", profile="cpu"),
    )
    run_tts_campaign(case, "fake/fake", run_dir, ctx)


def test_process_transport_interrupt_reap_and_resume(tmp_path, monkeypatch):
    harness_dir = _ensure_sidecar_dist()
    root = tmp_path / "data"
    root.mkdir()
    sb_root = tmp_path / "sb_root"
    up_port, gw_port = _free_port(), _free_port()
    providers = _build_remote_providers(up_port)
    gw_url = f"http://127.0.0.1:{gw_port}"

    recovery = multiprocessing.Value("b", False)
    upstream = multiprocessing.Process(target=_remote_fake_upstream, args=(up_port, "interrupt", recovery))
    gateway = multiprocessing.Process(target=_gateway_proc, args=(providers, root, gw_port), kwargs={"advertised_url": gw_url})
    upstream.start()
    gateway.start()
    try:
        _wait_port(up_port)
        _wait_port(gw_port)

        ledger_path = root / "sandbox/ledger.jsonl"
        deploy = {
            "data_root": str(root),
            "gateway": {"url": gw_url, "local_url": gw_url},
            "sandbox": {
                "providers": {"fake": {"type": "docker"}},
                "profiles": {"cpu": {"provider": "fake", "cpu": 2, "memory": "4Gi"}},
                "layout": {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
                "ledger": str(ledger_path),
            },
            "tts": {
                "sidecar": {"transport": "process", "harness_dir": str(harness_dir), "node": "node"},
                "tool_backend": "remote",
            },
        }
        case = _build_remote_case(rounds=1, k=1)
        run_dir = root / "campaigns" / case.case_id / "interrupt"

        worker = multiprocessing.Process(
            target=_interrupt_worker,
            args=(case, run_dir, root, deploy, providers, sb_root),
        )
        worker.start()
        branch = run_dir / "harness/branches/round_0001"
        expected_committed = ("research_01", "research_02", "research_03")
        deadline = time.monotonic() + 90
        committed = []
        all_released = False
        challenge_opened = False
        while time.monotonic() < deadline:
            committed = [
                branch / "turns" / f"round_0001_{profile}" / "turn_committed.json"
                for profile in expected_committed
                if (branch / "turns" / f"round_0001_{profile}" / "turn_committed.json").is_file()
            ]
            all_released = len(committed) == len(expected_committed) and all(
                (branch / "sessions" / profile / "turns" / f"round_0001_{profile}" / "tool_rpc.jsonl").is_file()
                and '"release"'
                in (
                    branch / "sessions" / profile / "turns" / f"round_0001_{profile}" / "tool_rpc.jsonl"
                ).read_text(encoding="utf-8")
                for profile in expected_committed
            )
            chal_rpc = branch / "sessions/research_04/turns/round_0001_research_04/tool_rpc.jsonl"
            challenge_opened = chal_rpc.is_file() and '"open"' in chal_rpc.read_text(encoding="utf-8")
            if all_released and challenge_opened:
                break
            if worker.exitcode is not None:
                break
            time.sleep(0.2)
        if not (all_released and challenge_opened and worker.is_alive()):
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=10)
            pytest.fail(
                "expected all non-challenge leaves committed+released and challenge leaf open before kill "
                f"(committed={committed}, all_released={all_released}, opened={challenge_opened})"
            )

        committed_rpc_counts = {}
        for path in committed:
            payload = json.loads(path.read_text())
            rpc_file = branch / "sessions" / payload["profileId"] / "turns" / payload["turnId"] / "tool_rpc.jsonl"
            committed_rpc_counts[rpc_file] = len(rpc_file.read_text().splitlines())

        os.kill(worker.pid, signal.SIGKILL)
        worker.join(timeout=10)
        assert worker.exitcode == -signal.SIGKILL

        # Reap orphaned sandboxes recorded by the killed worker.
        reaper_sb = SharedRootFakeSandbox(sb_root, platform_uid="u77")
        reaped = reap(ledger_path, {"fake": reaper_sb})
        assert reaped
        assert _ledger_unpaired(ledger_path) == set()

        # Resume in-process after releasing challenge leaf.
        recovery.value = True
        tracked = LedgerProvider(reaper_sb, "fake", ledger_path, owner="resume")
        scorer, _ = _make_fake_scorer(0.5)
        monkeypatch.setattr(campaign_module, "build_provider", lambda name, d: tracked)
        monkeypatch.setattr(campaign_module, "build_scorer_runner", lambda execution, d: scorer)
        profile = load_profile()
        profile["limits"]["wall_time_sec"] = 120
        profile["nudge"]["max"] = 0
        monkeypatch.setattr(campaign_module, "load_profile", lambda: profile)
        ctx = SimpleNamespace(
            data_root=root,
            providers=providers,
            gateway_url=gw_url,
            deploy=deploy,
            storage=LocalStorage(root),
            index=SqliteIndex(root / "index/ldmrl.sqlite"),
            execution=Execution(tts_sidecar="process", tts_tools="remote", profile="cpu"),
        )
        result = run_tts_campaign(case, "fake/fake", run_dir, ctx, resume=True)
        assert result.engine.state.next_round == 1

        # Committed leaves performed 0 new RPCs on resume.
        for rpc_file, count_before in committed_rpc_counts.items():
            assert len(rpc_file.read_text().splitlines()) == count_before

        # Interrupted uncommitted leaf (research_04) was reseeded.
        chal_tb = json.loads((branch / "sessions/research_04/turns/round_0001_research_04/tool_backend.json").read_text())
        assert chal_tb["reseeded"] is True
        assert chal_tb["synced"] is True
        assert _ledger_unpaired(ledger_path) == set()
    finally:
        upstream.terminate()
        gateway.terminate()
        upstream.join(timeout=10)
        gateway.join(timeout=10)


def test_process_transport_resume_different_code_snapshot_and_restore(tmp_path, monkeypatch):
    """HIGH 4: resume from a new code snapshot directory and S3-style restore to fixed mount root."""
    harness_src = _ensure_sidecar_dist()
    root = tmp_path / "mount_root"
    root.mkdir()
    up_port, gw_port = _free_port(), _free_port()
    providers = _build_remote_providers(up_port)
    local_url = f"http://127.0.0.1:{gw_port}"

    # Create two distinct code snapshot directories (snap_a and snap_b) with identical built dist/.
    snap_a = tmp_path / "code_snap_a"
    snap_b = tmp_path / "code_snap_b"
    for snap in (snap_a, snap_b):
        shutil.copytree(PROFILE_DIR, snap / "profile")
        h_dst = snap / "harnesses/pi"
        h_dst.mkdir(parents=True)
        shutil.copytree(harness_src / "dist", h_dst / "dist")
        shutil.copyfile(harness_src / "package.json", h_dst / "package.json")
        shutil.copyfile(harness_src / "package-lock.json", h_dst / "package-lock.json")
        shutil.copyfile(harness_src / "policy_runner.py", h_dst / "policy_runner.py")
        os.symlink(harness_src / "node_modules", h_dst / "node_modules")

    recovery = multiprocessing.Value("b", False)
    upstream = multiprocessing.Process(target=_remote_fake_upstream, args=(up_port, "", recovery))
    # First gateway advertises port 21111 while listening on gw_port.
    gateway1 = multiprocessing.Process(
        target=_gateway_proc,
        args=(providers, root, gw_port),
        kwargs={"advertised_url": "http://tunnel-1.example:21111"},
    )
    upstream.start()
    gateway1.start()
    try:
        _wait_port(up_port)
        _wait_port(gw_port)

        fake_sb = SharedRootFakeSandbox(tmp_path / "sb_root", platform_uid="u77")
        scorer, _ = _make_fake_scorer(0.5)
        monkeypatch.setattr(campaign_module, "build_provider", lambda name, d: fake_sb)
        monkeypatch.setattr(campaign_module, "build_scorer_runner", lambda execution, d: scorer)
        profile = load_profile()
        profile["limits"]["wall_time_sec"] = 120
        profile["nudge"]["max"] = 0
        monkeypatch.setattr(campaign_module, "load_profile", lambda: profile)
        monkeypatch.setattr(transport_module, "PROFILE_DIR", snap_a / "profile")

        case_r1 = _build_remote_case(rounds=1, k=1)
        run_dir = root / "campaigns" / case_r1.case_id / "mig"
        deploy_a = {
            "data_root": str(root),
            "gateway": {"url": local_url, "local_url": local_url},
            "sandbox": {
                "providers": {"fake": {"type": "docker"}},
                "profiles": {"cpu": {"provider": "fake", "cpu": 2, "memory": "4Gi"}},
                "layout": {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
            },
            "tts": {
                "sidecar": {"transport": "process", "harness_dir": str(snap_a / "harnesses/pi"), "node": "node"},
                "tool_backend": "remote",
            },
        }
        ctx_a = SimpleNamespace(
            data_root=root,
            providers=providers,
            gateway_url=local_url,
            deploy=deploy_a,
            storage=LocalStorage(root),
            index=SqliteIndex(root / "index/ldmrl.sqlite"),
            execution=Execution(tts_sidecar="process", tts_tools="remote", profile="cpu"),
        )
        res1 = run_tts_campaign(case_r1, "fake/fake", run_dir, ctx_a)
        assert res1.engine.state.next_round == 1

        main_manifest_1 = json.loads((run_dir / "harness/main/manifest.json").read_text())
        session_id_1 = main_manifest_1["profiles"][0]["sessionId"]

        # Simulate S3 backup & restore to the same fixed mount root, plus new advertised tunnel port.
        gateway1.terminate()
        gateway1.join(timeout=10)
        backup = tmp_path / "s3_backup"
        shutil.copytree(run_dir, backup)
        shutil.rmtree(run_dir)
        shutil.copytree(backup, run_dir)

        gateway2 = multiprocessing.Process(
            target=_gateway_proc,
            args=(providers, root, gw_port),
            kwargs={"advertised_url": "http://tunnel-2.example:29999"},
        )
        gateway2.start()
        try:
            _wait_port(gw_port)
            monkeypatch.setattr(transport_module, "PROFILE_DIR", snap_b / "profile")
            case_r2 = _build_remote_case(rounds=2, k=1)
            deploy_b = {
                **deploy_a,
                "tts": {
                    "sidecar": {"transport": "process", "harness_dir": str(snap_b / "harnesses/pi"), "node": "node"},
                    "tool_backend": "remote",
                },
            }
            ctx_b = SimpleNamespace(
                data_root=root,
                providers=providers,
                gateway_url=local_url,
                deploy=deploy_b,
                storage=LocalStorage(root),
                index=SqliteIndex(root / "index/ldmrl.sqlite"),
                execution=Execution(tts_sidecar="process", tts_tools="remote", profile="cpu"),
            )
            res2 = run_tts_campaign(case_r2, "fake/fake", run_dir, ctx_b, resume=True)
            assert res2.engine.state.next_round == 2

            # Verify pinInitialization passed, sessionId remained continuous, and Round 2 inherited Round 1 history.
            main_manifest_2 = json.loads((run_dir / "harness/main/manifest.json").read_text())
            assert main_manifest_2["profiles"][0]["sessionId"] == session_id_1
            r2_main_req = sorted(
                (run_dir / "harness/main/sessions/main_research/turns/main_round_0002/provider").glob("*.request.bin")
            )[0]
            r2_payload = json.loads(r2_main_req.read_bytes())
            assert "Brief for round 1." in json.dumps(r2_payload["input"])
        finally:
            gateway2.terminate()
            gateway2.join(timeout=10)
    finally:
        upstream.terminate()
        upstream.join(timeout=10)
        if gateway1.is_alive():
            gateway1.terminate()
            gateway1.join(timeout=10)


def test_sandbox_create_failure_single_leaf_infra_failure(tmp_path, monkeypatch):
    harness_dir = _ensure_sidecar_dist()
    root = tmp_path / "data"
    root.mkdir()
    up_port, gw_port = _free_port(), _free_port()
    providers = _build_remote_providers(up_port)
    gw_url = f"http://127.0.0.1:{gw_port}"

    recovery = multiprocessing.Value("b", False)
    upstream = multiprocessing.Process(target=_remote_fake_upstream, args=(up_port, "", recovery))
    gateway = multiprocessing.Process(target=_gateway_proc, args=(providers, root, gw_port), kwargs={"advertised_url": gw_url})
    upstream.start()
    gateway.start()
    try:
        _wait_port(up_port)
        _wait_port(gw_port)

        ledger_path = root / "sandbox/ledger.jsonl"
        fake_sb = SharedRootFakeSandbox(tmp_path / "sb_root", platform_uid="u77")

        def fail_leaf_4(spec):
            if "research_04" in spec.key:
                raise SandboxCreateError("injected create failure for research_04", retryable=False)
            return None

        fake_sb.on_create = fail_leaf_4
        tracked = LedgerProvider(fake_sb, "fake", ledger_path, owner="test")
        scorer, _ = _make_fake_scorer(0.5)
        monkeypatch.setattr(campaign_module, "build_provider", lambda name, d: tracked)
        monkeypatch.setattr(campaign_module, "build_scorer_runner", lambda execution, d: scorer)
        profile = load_profile()
        profile["limits"]["wall_time_sec"] = 120
        profile["nudge"]["max"] = 0
        monkeypatch.setattr(campaign_module, "load_profile", lambda: profile)

        deploy = {
            "data_root": str(root),
            "gateway": {"url": gw_url, "local_url": gw_url},
            "sandbox": {
                "providers": {"fake": {"type": "docker"}},
                "profiles": {"cpu": {"provider": "fake", "cpu": 2, "memory": "4Gi"}},
                "layout": {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
                "ledger": str(ledger_path),
            },
            "tts": {
                "sidecar": {"transport": "process", "harness_dir": str(harness_dir), "node": "node"},
                "tool_backend": "remote",
            },
        }
        case = _build_remote_case(rounds=1, k=1)
        run_dir = root / "campaigns" / case.case_id / "create_fail"
        ctx = SimpleNamespace(
            data_root=root,
            providers=providers,
            gateway_url=gw_url,
            deploy=deploy,
            storage=LocalStorage(root),
            index=SqliteIndex(root / "index/ldmrl.sqlite"),
            execution=Execution(tts_sidecar="process", tts_tools="remote", profile="cpu"),
        )
        with pytest.raises(HarnessInfraError):
            run_tts_campaign(case, "fake/fake", run_dir, ctx)

        branch = run_dir / "harness/branches/round_0001"
        # Uncommitted infra failure must NOT finalize leaves.json; committed sibling leaves are preserved.
        assert not (branch / "leaves.json").exists()
        sibling_rpc_counts = {}
        for i in range(1, 4):
            pid = f"research_{i:02d}"
            tid = f"round_0001_{pid}"
            assert (branch / "turns" / tid / "turn_committed.json").is_file()
            assert classify_leaf(branch, pid, tid, None).status == "ok"
            rpc_file = branch / "sessions" / pid / "turns" / tid / "tool_rpc.jsonl"
            sibling_rpc_counts[rpc_file] = len(rpc_file.read_text(encoding="utf-8").splitlines())
        leaf4_res = classify_leaf(branch, "research_04", "round_0001_research_04", None)
        assert (leaf4_res.status, leaf4_res.failure) == ("infra_failure", "env_error")
        assert _ledger_unpaired(ledger_path) == set()

        # Clear the transient create fault and resume: committed siblings replay with 0 new RPCs,
        # and only research_04 runs to complete the round cleanly.
        fake_sb.on_create = None
        result = run_tts_campaign(case, "fake/fake", run_dir, ctx, resume=True)
        assert result.engine.state.next_round == 1

        for rpc_file, count_before in sibling_rpc_counts.items():
            assert len(rpc_file.read_text(encoding="utf-8").splitlines()) == count_before

        leaves = json.loads((branch / "leaves.json").read_text())["leaves"]
        assert len(leaves) == 4
        assert all(leaf["status"] == "ok" for leaf in leaves)
        assert _ledger_unpaired(ledger_path) == set()
        assert fake_sb.sandboxes == {}
    finally:
        upstream.terminate()
        gateway.terminate()
        upstream.join(timeout=10)
        gateway.join(timeout=10)


def test_campaign_scorer_infra_error_sets_paused_evaluation_and_resumes(tmp_path, monkeypatch):
    harness_dir = _ensure_sidecar_dist()
    root = tmp_path / "data"
    root.mkdir()
    up_port, gw_port = _free_port(), _free_port()
    providers = _build_remote_providers(up_port)
    gw_url = f"http://127.0.0.1:{gw_port}"

    recovery = multiprocessing.Value("b", False)
    upstream = multiprocessing.Process(target=_remote_fake_upstream, args=(up_port, "", recovery))
    gateway = multiprocessing.Process(target=_gateway_proc, args=(providers, root, gw_port), kwargs={"advertised_url": gw_url})
    upstream.start()
    gateway.start()
    try:
        _wait_port(up_port)
        _wait_port(gw_port)

        fake_sb = SharedRootFakeSandbox(tmp_path / "sb_root", platform_uid="u77")
        scorer, scorer_state = _make_fake_scorer(0.5, fail_on_call=2)
        monkeypatch.setattr(campaign_module, "build_provider", lambda name, d: fake_sb)
        monkeypatch.setattr(campaign_module, "build_scorer_runner", lambda execution, d: scorer)
        profile = load_profile()
        profile["limits"]["wall_time_sec"] = 120
        profile["nudge"]["max"] = 0
        monkeypatch.setattr(campaign_module, "load_profile", lambda: profile)

        deploy = {
            "data_root": str(root),
            "gateway": {"url": gw_url, "local_url": gw_url},
            "sandbox": {
                "providers": {"fake": {"type": "docker"}},
                "profiles": {"cpu": {"provider": "fake", "cpu": 2, "memory": "4Gi"}},
                "layout": {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
            },
            "tts": {
                "sidecar": {"transport": "process", "harness_dir": str(harness_dir), "node": "node"},
                "tool_backend": "remote",
            },
        }
        case = _build_remote_case(rounds=1, k=2)
        run_dir = root / "campaigns" / case.case_id / "pause_eval"
        ctx = SimpleNamespace(
            data_root=root,
            providers=providers,
            gateway_url=gw_url,
            deploy=deploy,
            storage=LocalStorage(root),
            index=SqliteIndex(root / "index/ldmrl.sqlite"),
            execution=Execution(tts_sidecar="process", tts_tools="remote", profile="cpu"),
        )

        with pytest.raises(EvaluationPaused):
            run_tts_campaign(case, "fake/fake", run_dir, ctx)

        meta = json.loads((run_dir / "run.json").read_text())
        assert meta["state"] == "paused_evaluation"
        assert len((run_dir / "receipts/r1.jsonl").read_text().splitlines()) == 1

        # Resume completes only the missing candidate without double-scoring or burning budget.
        result = run_tts_campaign(case, "fake/fake", run_dir, ctx, resume=True)
        assert result.engine.state.next_round == 1
        assert len(result.engine.state.observations) == 2
        assert len(scorer_state["calls"]) == 3
        assert len((run_dir / "receipts/r1.jsonl").read_text().splitlines()) == 2
        assert json.loads((run_dir / "run.json").read_text())["state"] == "completed"
        budget_data = json.loads((run_dir / "budget.json").read_text())
        assert budget_data["counters"]["external_evaluations"] == 2
    finally:
        upstream.terminate()
        gateway.terminate()
        upstream.join(timeout=10)
        gateway.join(timeout=10)


def _ldmsb_containers() -> set[str]:
    proc = subprocess.run(
        ["docker", "ps", "-aq", "--filter", "name=^ldmsb-"],
        capture_output=True,
        text=True,
        check=True,
    )
    return {line.strip() for line in proc.stdout.splitlines() if line.strip()}


@pytest.mark.skipif(
    os.environ.get("LDM_TTS_DOCKER_REMOTE") != "1",
    reason="set LDM_TTS_DOCKER_REMOTE=1 on H20 for real DockerSandbox TTS remote regression",
)
@pytest.mark.parametrize("sidecar_mode", ["process", "docker"])
def test_scenario_x_tts_remote_docker_sandbox(tmp_path, monkeypatch, sidecar_mode):
    """H20 real DockerSandbox regression (Scenario X TTS half) with zero leaked containers."""
    if sidecar_mode == "docker" and not os.environ.get("LDM_TTS_SIDECAR_IMAGE"):
        pytest.skip("LDM_TTS_SIDECAR_IMAGE not set for DockerTransport remote regression")
    harness_dir = _ensure_sidecar_dist() if sidecar_mode == "process" else HARNESS_DIR

    root = tmp_path / "data"
    root.mkdir()
    up_port, gw_port = _free_port(), _free_port()
    providers = _build_remote_providers(up_port)
    gw_url = f"http://127.0.0.1:{gw_port}"

    before_containers = _ldmsb_containers()
    recovery = multiprocessing.Value("b", False)
    upstream = multiprocessing.Process(target=_remote_fake_upstream, args=(up_port, "", recovery))
    gateway = multiprocessing.Process(target=_gateway_proc, args=(providers, root, gw_port), kwargs={"advertised_url": gw_url})
    upstream.start()
    gateway.start()
    try:
        _wait_port(up_port)
        _wait_port(gw_port)

        # Use real DockerSandbox (permissions/ldmagent) + real CaseAdapter (or mocked scorer if scorer image absent).
        scorer, _ = _make_fake_scorer(0.33)
        if os.environ.get("LDM_TTS_REAL_SCORER") != "1":
            monkeypatch.setattr(campaign_module, "build_scorer_runner", lambda execution, d: scorer)
        profile = load_profile()
        profile["limits"]["wall_time_sec"] = 180
        profile["nudge"]["max"] = 0
        monkeypatch.setattr(campaign_module, "load_profile", lambda: profile)

        ledger_path = root / "sandbox/ledger.jsonl"
        tts_cfg: dict = {"tool_backend": "remote"}
        if sidecar_mode == "process":
            tts_cfg["sidecar"] = {"transport": "process", "harness_dir": str(harness_dir), "node": "node"}
        else:
            tts_cfg["sidecar"] = {"transport": "docker", "image": os.environ["LDM_TTS_SIDECAR_IMAGE"]}

        deploy = {
            "data_root": str(root),
            "gateway": {"url": gw_url, "local_url": gw_url},
            "sandbox": {
                "providers": {"docker": {"type": "docker"}},
                "profiles": {"docker-perm": {"provider": "docker", "cpu": 2, "memory": "4Gi"}},
                "layout": {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
                "ledger": str(ledger_path),
            },
            "tts": tts_cfg,
        }
        case = _build_remote_case(rounds=2, k=1)
        run_dir = root / "campaigns" / case.case_id / f"docker_remote_{sidecar_mode}"
        ctx = SimpleNamespace(
            data_root=root,
            providers=providers,
            gateway_url=gw_url,
            deploy=deploy,
            storage=LocalStorage(root),
            index=SqliteIndex(root / "index/ldmrl.sqlite"),
            execution=Execution(tts_sidecar=sidecar_mode, tts_tools="remote", profile="docker-perm"),
        )
        result = run_tts_campaign(case, "fake/fake", run_dir, ctx)
        assert result.engine.state.next_round == 2

        meta = json.loads((run_dir / "run.json").read_text())
        assert meta["state"] == "completed"
        assert meta["tool_backend"] == "remote"
        assert meta["sidecar"]["transport"] == sidecar_mode
        assert meta["sandbox"]["image"] == case.images["agent"]

        out = root / "tts_export" / case.case_id / f"docker_remote_{sidecar_mode}"
        export_tts_tree(run_dir, out, ctx=ctx)
        leaves = [json.loads(line) for line in (out / "leaves.jsonl").read_text().splitlines()]
        assert len(leaves) == 8 and all(leaf["status"] == "ok" for leaf in leaves)

        # Verify /workspace/inputs was genuinely read-only in real Docker container.
        r2_branch = run_dir / "harness/branches/round_0002"
        for leaf in json.loads((r2_branch / "leaves.json").read_text())["leaves"]:
            turn_dir = r2_branch / "sessions" / leaf["profile_id"] / "turns" / leaf["turn_id"]
            joined = "\n".join(_read_request_tool_outputs(turn_dir))
            assert "READONLY_OK" in joined and "WRITABLE" not in joined

        # Zero leaked containers and clean ledger.
        assert _ledger_unpaired(ledger_path) == set()
        assert _ldmsb_containers() == before_containers
        sidecars = subprocess.check_output(
            ["docker", "ps", "-aq", "--filter", f"label=ldm.science.run={run_dir.resolve()}"],
            text=True,
        ).split()
        assert sidecars == []
    finally:
        upstream.terminate()
        gateway.terminate()
        upstream.join(timeout=10)
        gateway.join(timeout=10)


def test_process_transport_resume_symlink_migration_and_profile_yaml_change(tmp_path, monkeypatch):
    """HIGH 5: resume across symlink physical target migration and mutated profile.yaml in new code snapshot."""
    import yaml

    harness_src = _ensure_sidecar_dist()
    vol_a = tmp_path / "vol_a"
    vol_b = tmp_path / "vol_b"
    vol_a.mkdir()
    fixed_mount = tmp_path / "fixed_mount"
    os.symlink(vol_a, fixed_mount)

    up_port, gw_port = _free_port(), _free_port()
    providers = _build_remote_providers(up_port)
    local_url = f"http://127.0.0.1:{gw_port}"

    snap_a = tmp_path / "snap_a"
    snap_b = tmp_path / "snap_b"
    for snap in (snap_a, snap_b):
        shutil.copytree(PROFILE_DIR, snap / "profile")
        h_dst = snap / "harnesses/pi"
        h_dst.mkdir(parents=True)
        shutil.copytree(harness_src / "dist", h_dst / "dist")
        shutil.copyfile(harness_src / "package.json", h_dst / "package.json")
        shutil.copyfile(harness_src / "package-lock.json", h_dst / "package-lock.json")
        shutil.copyfile(harness_src / "policy_runner.py", h_dst / "policy_runner.py")
        os.symlink(harness_src / "node_modules", h_dst / "node_modules")

    # Mutate snap_b's profile.yaml, runtime.md, and settings.json so any accidental live reload would fail pinInitialization.
    prof_b = yaml.safe_load((snap_b / "profile/profile.yaml").read_text(encoding="utf-8"))
    orig_nudge = prof_b["nudge"]["max"]
    prof_b["nudge"]["max"] = orig_nudge + 5
    prof_b["limits"]["wall_time_sec"] = 999
    (snap_b / "profile/profile.yaml").write_text(yaml.safe_dump(prof_b), encoding="utf-8")
    (snap_b / "profile/runtime.md").write_text("DRIFTED RUNTIME INSTRUCTIONS\n", encoding="utf-8")
    (snap_b / "profile/settings.json").write_text(
        json.dumps({"compaction": {"enabled": True, "reserveTokens": 99999, "keepRecentTokens": 11111}}),
        encoding="utf-8",
    )

    recovery = multiprocessing.Value("b", False)
    upstream = multiprocessing.Process(target=_remote_fake_upstream, args=(up_port, "", recovery))
    gateway1 = multiprocessing.Process(
        target=_gateway_proc,
        args=(providers, fixed_mount, gw_port),
        kwargs={"advertised_url": local_url},
    )
    upstream.start()
    gateway1.start()
    try:
        _wait_port(up_port)
        _wait_port(gw_port)

        fake_sb = SharedRootFakeSandbox(tmp_path / "sb_root", platform_uid="u77")
        scorer, _ = _make_fake_scorer(0.5)
        monkeypatch.setattr(campaign_module, "build_provider", lambda name, d: fake_sb)
        monkeypatch.setattr(campaign_module, "build_scorer_runner", lambda execution, d: scorer)
        monkeypatch.setattr(transport_module, "PROFILE_DIR", snap_a / "profile")

        case_r1 = _build_remote_case(rounds=1, k=1)
        run_dir = fixed_mount / "campaigns" / case_r1.case_id / "sym_mig"
        deploy_a = {
            "data_root": str(fixed_mount),
            "gateway": {"url": local_url, "local_url": local_url},
            "sandbox": {
                "providers": {"fake": {"type": "docker"}},
                "profiles": {"cpu": {"provider": "fake", "cpu": 2, "memory": "4Gi"}},
                "layout": {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
            },
            "tts": {
                "sidecar": {"transport": "process", "harness_dir": str(snap_a / "harnesses/pi"), "node": "node"},
                "tool_backend": "remote",
            },
        }
        ctx_a = SimpleNamespace(
            data_root=fixed_mount,
            providers=providers,
            gateway_url=local_url,
            deploy=deploy_a,
            storage=LocalStorage(fixed_mount),
            index=SqliteIndex(fixed_mount / "index/ldmrl.sqlite"),
            execution=Execution(tts_sidecar="process", tts_tools="remote", profile="cpu"),
        )
        res1 = run_tts_campaign(case_r1, "fake/fake", run_dir, ctx_a)
        assert res1.engine.state.next_round == 1

        manifest_1 = json.loads((run_dir / "harness/main/manifest.json").read_text())
        session_id_1 = manifest_1["profiles"][0]["sessionId"]
        session_file_1 = run_dir / "harness/main" / manifest_1["profiles"][0]["session"]
        header_1 = json.loads(session_file_1.read_text().splitlines()[0])
        assert str(fixed_mount) in header_1["cwd"] and str(vol_a) not in header_1["cwd"]

        # Stop gateway, migrate underlying physical storage vol_a -> vol_b, delete vol_a, repoint fixed_mount -> vol_b.
        gateway1.terminate()
        gateway1.join(timeout=10)
        shutil.copytree(vol_a, vol_b)
        shutil.rmtree(vol_a)
        fixed_mount.unlink()
        os.symlink(vol_b, fixed_mount)

        gateway2 = multiprocessing.Process(
            target=_gateway_proc,
            args=(providers, fixed_mount, gw_port),
            kwargs={"advertised_url": local_url},
        )
        gateway2.start()
        try:
            _wait_port(gw_port)
            # Resume using snap_b (whose profile.yaml / runtime.md / settings.json have been modified!).
            monkeypatch.setattr(transport_module, "PROFILE_DIR", snap_b / "profile")
            monkeypatch.setattr(campaign_module, "load_profile", lambda: prof_b)
            case_r2 = _build_remote_case(rounds=2, k=1)
            deploy_b = {
                **deploy_a,
                "tts": {
                    "sidecar": {"transport": "process", "harness_dir": str(snap_b / "harnesses/pi"), "node": "node"},
                    "tool_backend": "remote",
                },
            }
            ctx_b = SimpleNamespace(
                data_root=fixed_mount,
                providers=providers,
                gateway_url=local_url,
                deploy=deploy_b,
                storage=LocalStorage(fixed_mount),
                index=SqliteIndex(fixed_mount / "index/ldmrl.sqlite"),
                execution=Execution(tts_sidecar="process", tts_tools="remote", profile="cpu"),
            )
            res2 = run_tts_campaign(case_r2, "fake/fake", run_dir, ctx_b, resume=True)
            assert res2.engine.state.next_round == 2

            manifest_2 = json.loads((run_dir / "harness/main/manifest.json").read_text())
            assert manifest_2["profiles"][0]["sessionId"] == session_id_1
            assert manifest_2["initializationSha256"] == manifest_1["initializationSha256"]
            run_meta = json.loads((run_dir / "run.json").read_text())
            assert run_meta["alignment"]["maxContinuations"] == orig_nudge
            assert "DRIFTED RUNTIME INSTRUCTIONS" not in run_meta["alignment"]["appendSystemPrompt"]
            r2_main_req = sorted(
                (run_dir / "harness/main/sessions/main_research/turns/main_round_0002/provider").glob("*.request.bin")
            )[0]
            assert "Brief for round 1." in json.dumps(json.loads(r2_main_req.read_bytes())["input"])
        finally:
            gateway2.terminate()
            gateway2.join(timeout=10)
    finally:
        upstream.terminate()
        upstream.join(timeout=10)
        if gateway1.is_alive():
            gateway1.terminate()
            gateway1.join(timeout=10)


@pytest.mark.parametrize(
    ("provider_type", "expected_layout"),
    [
        (
            "delta_cli",
            {"user": "ldmagent", "readonly": "permissions", "egress": "open", "hide_platform_dirs": False},
        ),
        (
            "docker",
            {"user": "root", "readonly": "bind_mount", "egress": "open", "hide_platform_dirs": False},
        ),
    ],
)
def test_process_transport_resume_omitted_layout_passes_pin_initialization(
    tmp_path, monkeypatch, provider_type, expected_layout
):
    """Omitted sandbox.layout produces identical remoteEnvironment.layout across first probe and cached resume."""
    harness_dir = _ensure_sidecar_dist()
    root = tmp_path / "data"
    root.mkdir()
    up_port, gw_port = _free_port(), _free_port()
    providers = _build_remote_providers(up_port)
    gw_url = f"http://127.0.0.1:{gw_port}"

    recovery = multiprocessing.Value("b", False)
    upstream = multiprocessing.Process(target=_remote_fake_upstream, args=(up_port, "", recovery))
    gateway = multiprocessing.Process(
        target=_gateway_proc,
        args=(providers, root, gw_port),
        kwargs={"advertised_url": gw_url},
    )
    upstream.start()
    gateway.start()
    try:
        _wait_port(up_port)
        _wait_port(gw_port)

        fake_sb = SharedRootFakeSandbox(tmp_path / "sb_root", platform_uid="u77")
        scorer, _ = _make_fake_scorer(0.5)
        monkeypatch.setattr(campaign_module, "build_provider", lambda name, d: fake_sb)
        monkeypatch.setattr(campaign_module, "build_scorer_runner", lambda execution, d: scorer)
        profile = load_profile()
        profile["limits"]["wall_time_sec"] = 120
        profile["nudge"]["max"] = 0
        monkeypatch.setattr(campaign_module, "load_profile", lambda: profile)

        # Intentionally omit sandbox.layout so resolve_layout supplies provider defaults.
        deploy = {
            "data_root": str(root),
            "gateway": {"url": gw_url, "local_url": gw_url},
            "sandbox": {
                "providers": {"p": {"type": provider_type}},
                "profiles": {"cpu": {"provider": "p", "cpu": 2, "memory": "4Gi"}},
            },
            "tts": {
                "sidecar": {"transport": "process", "harness_dir": str(harness_dir), "node": "node"},
                "tool_backend": "remote",
            },
        }
        run_dir = root / "campaigns" / "dev_d085" / f"omitted_{provider_type}"
        ctx = SimpleNamespace(
            data_root=root,
            providers=providers,
            gateway_url=gw_url,
            deploy=deploy,
            storage=LocalStorage(root),
            index=SqliteIndex(root / "index/ldmrl.sqlite"),
            execution=Execution(tts_sidecar="process", tts_tools="remote", profile="cpu"),
        )

        # Round 1: initial probe writes sandbox_env.json and pins initializationSha256 in manifest.json.
        res1 = run_tts_campaign(_build_remote_case(rounds=1, k=1), "fake/fake", run_dir, ctx)
        assert res1.engine.state.next_round == 1
        assert (run_dir / "sandbox_env.json").is_file()
        manifest_1 = json.loads((run_dir / "harness/main/manifest.json").read_text(encoding="utf-8"))
        assert manifest_1["remoteEnvironment"]["layout"] == expected_layout

        # Round 2 resume: hits sandbox_env.json cache without a second probe; real harnesses/pi pinInitialization passes.
        creates_before_r2 = len(fake_sb.created_specs)
        res2 = run_tts_campaign(_build_remote_case(rounds=2, k=1), "fake/fake", run_dir, ctx, resume=True)
        assert res2.engine.state.next_round == 2
        manifest_2 = json.loads((run_dir / "harness/main/manifest.json").read_text(encoding="utf-8"))
        assert manifest_2["remoteEnvironment"]["layout"] == expected_layout
        assert manifest_2["initializationSha256"] == manifest_1["initializationSha256"]
        assert not any(spec.key.startswith("tts-probe-") for spec in fake_sb.created_specs[creates_before_r2:])
        assert fake_sb.sandboxes == {}
    finally:
        upstream.terminate()
        gateway.terminate()
        upstream.join(timeout=10)
        gateway.join(timeout=10)


def test_process_transport_sync_failure_preserves_sandbox_and_recovers_without_extra_model_calls(
    tmp_path, monkeypatch
):
    """Real harnesses/pi 0.5.0 recovery: pre-commit sync failure preserves SID, restart skips open, resyncs + releases."""
    harness_dir = _ensure_sidecar_dist()
    root = tmp_path / "data"
    root.mkdir()
    up_port, gw_port = _free_port(), _free_port()
    providers = _build_remote_providers(up_port)
    gw_url = f"http://127.0.0.1:{gw_port}"

    recovery = multiprocessing.Value("b", False)
    upstream = multiprocessing.Process(target=_remote_fake_upstream, args=(up_port, "", recovery))
    gateway = multiprocessing.Process(
        target=_gateway_proc,
        args=(providers, root, gw_port),
        kwargs={"advertised_url": gw_url},
    )
    upstream.start()
    gateway.start()
    try:
        _wait_port(up_port)
        _wait_port(gw_port)

        ledger_path = root / "sandbox/ledger.jsonl"
        fake_sb = SharedRootFakeSandbox(tmp_path / "sb_root", platform_uid="u77")
        leaf4_sids: list[str] = []
        fail_leaf4_sync = [True]
        orig_create = fake_sb.create
        orig_read = fake_sb.read

        def tracking_create(spec):
            sid = orig_create(spec)
            if "research_04" in spec.key:
                leaf4_sids.append(sid)
            return sid

        def flaky_sync_read(sid, remote_path, target):
            if fail_leaf4_sync[0] and sid in leaf4_sids and remote_path.startswith("/ldm/transfer/"):
                raise SandboxTransferError("injected transient sync transfer failure")
            return orig_read(sid, remote_path, target)

        fake_sb.create = tracking_create
        fake_sb.read = flaky_sync_read

        tracked = LedgerProvider(fake_sb, "fake", ledger_path, owner="test")
        scorer, _ = _make_fake_scorer(0.5)
        monkeypatch.setattr(campaign_module, "build_provider", lambda name, d: tracked)
        monkeypatch.setattr(campaign_module, "build_scorer_runner", lambda execution, d: scorer)
        profile = load_profile()
        profile["limits"]["wall_time_sec"] = 120
        profile["nudge"]["max"] = 0
        monkeypatch.setattr(campaign_module, "load_profile", lambda: profile)

        deploy = {
            "data_root": str(root),
            "gateway": {"url": gw_url, "local_url": gw_url},
            "sandbox": {
                "providers": {"fake": {"type": "delta_cli"}},
                "profiles": {"cpu": {"provider": "fake", "cpu": 2, "memory": "4Gi"}},
                "ledger": str(ledger_path),
            },
            "tts": {
                "sidecar": {"transport": "process", "harness_dir": str(harness_dir), "node": "node"},
                "tool_backend": "remote",
            },
        }
        case = _build_remote_case(rounds=1, k=1)
        run_dir = root / "campaigns" / case.case_id / "sync_recover"
        ctx = SimpleNamespace(
            data_root=root,
            providers=providers,
            gateway_url=gw_url,
            deploy=deploy,
            storage=LocalStorage(root),
            index=SqliteIndex(root / "index/ldmrl.sqlite"),
            execution=Execution(tts_sidecar="process", tts_tools="remote", profile="cpu"),
        )

        # 1. First run: research_04 submits (writing submission.json) then fails sync -> HarnessInfraError.
        with pytest.raises(HarnessInfraError):
            run_tts_campaign(case, "fake/fake", run_dir, ctx)

        branch = run_dir / "harness/branches/round_0001"
        assert not (branch / "leaves.json").exists()
        assert len(leaf4_sids) == 1
        leaf4_sid = leaf4_sids[0]

        # Sibling leaves 1-3 already committed and released their sandboxes.
        sibling_rpc_counts = {}
        for i in range(1, 4):
            pid = f"research_{i:02d}"
            tid = f"round_0001_{pid}"
            commit_data = json.loads((branch / "turns" / tid / "turn_committed.json").read_text(encoding="utf-8"))
            assert commit_data["submissionStatus"] == "accepted"
            rpc_file = branch / "sessions" / pid / "turns" / tid / "tool_rpc.jsonl"
            sibling_rpc_counts[rpc_file] = len(rpc_file.read_text(encoding="utf-8").splitlines())

        # Leaf 4 saved submission.json, recorded synced=False with leaf4_sid, and close() preserved leaf4_sid!
        leaf4_turn = branch / "sessions/research_04/turns/round_0001_research_04"
        assert (leaf4_turn / "submission.json").is_file()
        assert not (branch / "turns/round_0001_research_04/turn_committed.json").exists()
        tb_before = json.loads((leaf4_turn / "tool_backend.json").read_text(encoding="utf-8"))
        assert tb_before["synced"] is False
        assert (tb_before.get("sandboxId") or tb_before.get("sandbox_id")) == leaf4_sid
        assert list(fake_sb.sandboxes) == [leaf4_sid]
        assert _ledger_unpaired(ledger_path) == {leaf4_sid}

        expected_candidate_bytes = (fake_sb.sandboxes[leaf4_sid] / "workspace" / "candidate.json").read_bytes()
        gw_calls_before = len((run_dir / "gateway/index.jsonl").read_text(encoding="utf-8").splitlines())
        leaf4_provider_before = len((leaf4_turn / "provider_index.jsonl").read_text(encoding="utf-8").splitlines())

        # 2. Clear sync fault and resume: sidecar skips open, calls sync(resumeSandboxId) + release, 0 extra model calls!
        fail_leaf4_sync[0] = False
        result = run_tts_campaign(case, "fake/fake", run_dir, ctx, resume=True)
        assert result.engine.state.next_round == 1

        # All 4 leaves ok, candidate bytes match byte-for-byte, zero extra model calls, final sandbox destroyed.
        leaves = json.loads((branch / "leaves.json").read_text(encoding="utf-8"))["leaves"]
        assert len(leaves) == 4 and all(leaf["status"] == "ok" for leaf in leaves)
        leaf4_commit = json.loads(
            (branch / "turns/round_0001_research_04/turn_committed.json").read_text(encoding="utf-8")
        )
        assert leaf4_commit["submissionStatus"] == "accepted"
        assert leaf4_commit["replayed"] is True
        snapshot_bytes = (branch / leaf4_commit["submittedArtifacts"][0]["snapshotPath"]).read_bytes()
        synced_ws_bytes = (branch / "sessions/research_04/workspace/candidate.json").read_bytes()
        assert snapshot_bytes == expected_candidate_bytes
        assert synced_ws_bytes == expected_candidate_bytes

        gw_calls_after = len((run_dir / "gateway/index.jsonl").read_text(encoding="utf-8").splitlines())
        leaf4_provider_after = len((leaf4_turn / "provider_index.jsonl").read_text(encoding="utf-8").splitlines())
        assert gw_calls_after == gw_calls_before
        assert leaf4_provider_after == leaf4_provider_before
        assert len(leaf4_sids) == 1  # no second sandbox opened for research_04

        leaf4_rpcs = [json.loads(line) for line in (leaf4_turn / "tool_rpc.jsonl").read_text(encoding="utf-8").splitlines()]
        open_ops = [r for r in leaf4_rpcs if r["op"] == "open"]
        sync_ops = [r for r in leaf4_rpcs if r["op"] == "sync"]
        release_ops = [r for r in leaf4_rpcs if r["op"] == "release"]
        assert len(open_ops) == 1
        assert len(sync_ops) == 2
        assert sync_ops[0]["error"] is not None and sync_ops[0]["sandbox_id"] == leaf4_sid
        assert sync_ops[1]["error"] is None and sync_ops[1]["sandbox_id"] == leaf4_sid
        assert len(release_ops) == 1 and release_ops[0]["error"] is None and release_ops[0]["sandbox_id"] == leaf4_sid

        for rpc_file, count_before in sibling_rpc_counts.items():
            assert len(rpc_file.read_text(encoding="utf-8").splitlines()) == count_before

        assert fake_sb.sandboxes == {}
        assert _ledger_unpaired(ledger_path) == set()
    finally:
        upstream.terminate()
        gateway.terminate()
        upstream.join(timeout=10)
        gateway.join(timeout=10)


def _sync_fail_exit_worker(
    case,
    run_dir: Path,
    root: Path,
    deploy: dict,
    providers: dict,
    sb_root: Path,
    result_queue,
):
    ledger_path = Path(deploy["sandbox"]["ledger"])
    fake_sb = SharedRootFakeSandbox(sb_root, platform_uid="u77")
    leaf4_sids: list[str] = []
    orig_create = fake_sb.create
    orig_read = fake_sb.read

    def tracking_create(spec):
        sid = orig_create(spec)
        if "research_04" in spec.key:
            leaf4_sids.append(sid)
        return sid

    def fail_leaf4_sync(sid, remote_path, target):
        if sid in leaf4_sids and remote_path.startswith("/ldm/transfer/"):
            raise SandboxTransferError("injected cross-process sync failure")
        return orig_read(sid, remote_path, target)

    fake_sb.create = tracking_create
    fake_sb.read = fail_leaf4_sync

    tracked = LedgerProvider(fake_sb, "fake", ledger_path, owner="proc1")
    scorer, _ = _make_fake_scorer(0.5)
    campaign_module.build_provider = lambda name, d: tracked
    campaign_module.build_scorer_runner = lambda execution, d: scorer
    profile = load_profile()
    profile["limits"]["wall_time_sec"] = 120
    profile["nudge"]["max"] = 0
    campaign_module.load_profile = lambda: profile
    ctx = SimpleNamespace(
        data_root=root,
        providers=providers,
        gateway_url=deploy["gateway"]["url"],
        deploy=deploy,
        storage=LocalStorage(root),
        index=SqliteIndex(root / "index/ldmrl.sqlite"),
        execution=Execution(tts_sidecar="process", tts_tools="remote", profile="cpu"),
    )
    try:
        run_tts_campaign(case, "fake/fake", run_dir, ctx)
    except HarnessInfraError:
        result_queue.put({"raised": True, "leaf4_sids": list(leaf4_sids)})
        return
    result_queue.put({"raised": False, "leaf4_sids": list(leaf4_sids)})


def test_process_transport_cross_process_exit_preserves_sid_and_resync_releases_with_ledger_kill(
    tmp_path, monkeypatch
):
    """HIGH 1 + MEDIUM 1: normal Python process exit preserves pending-sync SID; fresh LedgerProvider records kill."""
    harness_dir = _ensure_sidecar_dist()
    root = tmp_path / "data"
    root.mkdir()
    sb_root = tmp_path / "sb_root"
    up_port, gw_port = _free_port(), _free_port()
    providers = _build_remote_providers(up_port)
    gw_url = f"http://127.0.0.1:{gw_port}"

    recovery = multiprocessing.Value("b", False)
    upstream = multiprocessing.Process(target=_remote_fake_upstream, args=(up_port, "", recovery))
    gateway = multiprocessing.Process(
        target=_gateway_proc,
        args=(providers, root, gw_port),
        kwargs={"advertised_url": gw_url},
    )
    upstream.start()
    gateway.start()
    try:
        _wait_port(up_port)
        _wait_port(gw_port)

        ledger_path = root / "sandbox/ledger.jsonl"
        deploy = {
            "data_root": str(root),
            "gateway": {"url": gw_url, "local_url": gw_url},
            "sandbox": {
                "providers": {"fake": {"type": "delta_cli"}},
                "profiles": {"cpu": {"provider": "fake", "cpu": 2, "memory": "4Gi"}},
                "ledger": str(ledger_path),
            },
            "tts": {
                "sidecar": {"transport": "process", "harness_dir": str(harness_dir), "node": "node"},
                "tool_backend": "remote",
            },
        }
        case = _build_remote_case(rounds=1, k=1)
        run_dir = root / "campaigns" / case.case_id / "cross_proc_sync"
        result_queue = multiprocessing.Queue()
        worker = multiprocessing.Process(
            target=_sync_fail_exit_worker,
            args=(case, run_dir, root, deploy, providers, sb_root, result_queue),
        )
        worker.start()
        worker.join(timeout=120)
        assert worker.exitcode == 0
        outcome = result_queue.get(timeout=5)
        assert outcome["raised"] is True
        assert len(outcome["leaf4_sids"]) == 1
        leaf4_sid = outcome["leaf4_sids"][0]

        # After normal Python exit (including atexit cleanup), leaf4_sid MUST still exist on disk and in ledger!
        branch = run_dir / "harness/branches/round_0001"
        leaf4_turn = branch / "sessions/research_04/turns/round_0001_research_04"
        assert (leaf4_turn / "submission.json").is_file()
        assert json.loads((leaf4_turn / "tool_backend.json").read_text(encoding="utf-8"))["synced"] is False
        assert (sb_root / leaf4_sid / "workspace" / "candidate.json").is_file()
        expected_bytes = (sb_root / leaf4_sid / "workspace" / "candidate.json").read_bytes()
        assert _ledger_unpaired(ledger_path) == {leaf4_sid}
        gw_calls_before = len((run_dir / "gateway/index.jsonl").read_text(encoding="utf-8").splitlines())

        # Fresh process/provider + fresh LedgerProvider (empty .keys) resumes via sync(resumeSandboxId) + release.
        resume_sb = SharedRootFakeSandbox(sb_root, platform_uid="u77")
        resume_sb.sandboxes[leaf4_sid] = sb_root / leaf4_sid
        tracked2 = LedgerProvider(resume_sb, "fake", ledger_path, owner="proc2")
        assert leaf4_sid not in tracked2.keys
        scorer, _ = _make_fake_scorer(0.5)
        monkeypatch.setattr(campaign_module, "build_provider", lambda name, d: tracked2)
        monkeypatch.setattr(campaign_module, "build_scorer_runner", lambda execution, d: scorer)
        profile = load_profile()
        profile["limits"]["wall_time_sec"] = 120
        profile["nudge"]["max"] = 0
        monkeypatch.setattr(campaign_module, "load_profile", lambda: profile)

        ctx = SimpleNamespace(
            data_root=root,
            providers=providers,
            gateway_url=gw_url,
            deploy=deploy,
            storage=LocalStorage(root),
            index=SqliteIndex(root / "index/ldmrl.sqlite"),
            execution=Execution(tts_sidecar="process", tts_tools="remote", profile="cpu"),
        )
        result = run_tts_campaign(case, "fake/fake", run_dir, ctx, resume=True)
        assert result.engine.state.next_round == 1

        leaf4_commit = json.loads(
            (branch / "turns/round_0001_research_04/turn_committed.json").read_text(encoding="utf-8")
        )
        assert (branch / leaf4_commit["submittedArtifacts"][0]["snapshotPath"]).read_bytes() == expected_bytes
        assert (branch / "sessions/research_04/workspace/candidate.json").read_bytes() == expected_bytes
        gw_calls_after = len((run_dir / "gateway/index.jsonl").read_text(encoding="utf-8").splitlines())
        assert gw_calls_after == gw_calls_before

        # Sandbox is destroyed AND fresh LedgerProvider appended "kill" so reap sees 0 uncollected sandboxes.
        assert not (sb_root / leaf4_sid).exists()
        assert _ledger_unpaired(ledger_path) == set()
        assert reap(ledger_path, {"fake": resume_sb}) == []
    finally:
        upstream.terminate()
        gateway.terminate()
        upstream.join(timeout=10)
        gateway.join(timeout=10)


def test_process_transport_branch_sidecar_crash_before_ready_does_not_complete_round_and_resumes(
    tmp_path, monkeypatch
):
    """HIGH 2: branch sidecar exiting before ready raises HarnessInfraError, never completes round, and resumes cleanly."""
    harness_dir = _ensure_sidecar_dist()
    root = tmp_path / "data"
    root.mkdir()
    up_port, gw_port = _free_port(), _free_port()
    providers = _build_remote_providers(up_port)
    gw_url = f"http://127.0.0.1:{gw_port}"

    crash_script = tmp_path / "crash_sidecar.js"
    crash_script.write_text("process.exit(1);\n", encoding="utf-8")

    recovery = multiprocessing.Value("b", False)
    upstream = multiprocessing.Process(target=_remote_fake_upstream, args=(up_port, "", recovery))
    gateway = multiprocessing.Process(
        target=_gateway_proc,
        args=(providers, root, gw_port),
        kwargs={"advertised_url": gw_url},
    )
    upstream.start()
    gateway.start()
    try:
        _wait_port(up_port)
        _wait_port(gw_port)

        fake_sb = SharedRootFakeSandbox(tmp_path / "sb_root", platform_uid="u77")
        scorer, _ = _make_fake_scorer(0.5)
        monkeypatch.setattr(campaign_module, "build_provider", lambda name, d: fake_sb)
        monkeypatch.setattr(campaign_module, "build_scorer_runner", lambda execution, d: scorer)
        profile = load_profile()
        profile["limits"]["wall_time_sec"] = 120
        profile["nudge"]["max"] = 0
        monkeypatch.setattr(campaign_module, "load_profile", lambda: profile)

        # Crash only the branch pool sidecar (not main_research) on first run.
        crash_branches = [True]
        orig_command = transport_module.ProcessTransport.command

        def flaky_branch_command(self, artifact_root, *, inputs, agents_file):
            cmd = orig_command(self, artifact_root, inputs=inputs, agents_file=agents_file)
            if crash_branches[0] and "branches" in str(artifact_root):
                return [self.node, str(crash_script)]
            return cmd

        monkeypatch.setattr(transport_module.ProcessTransport, "command", flaky_branch_command)

        deploy = {
            "data_root": str(root),
            "gateway": {"url": gw_url, "local_url": gw_url},
            "sandbox": {
                "providers": {"fake": {"type": "delta_cli"}},
                "profiles": {"cpu": {"provider": "fake", "cpu": 2, "memory": "4Gi"}},
            },
            "tts": {
                "sidecar": {"transport": "process", "harness_dir": str(harness_dir), "node": "node"},
                "tool_backend": "remote",
            },
        }
        case = _build_remote_case(rounds=1, k=1)
        run_dir = root / "campaigns" / case.case_id / "branch_crash"
        ctx = SimpleNamespace(
            data_root=root,
            providers=providers,
            gateway_url=gw_url,
            deploy=deploy,
            storage=LocalStorage(root),
            index=SqliteIndex(root / "index/ldmrl.sqlite"),
            execution=Execution(tts_sidecar="process", tts_tools="remote", profile="cpu"),
        )

        with pytest.raises(HarnessInfraError):
            run_tts_campaign(case, "fake/fake", run_dir, ctx)

        meta_after_crash = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        assert meta_after_crash["state"] != "completed"
        assert meta_after_crash["next_round"] == 0
        branch = run_dir / "harness/branches/round_0001"
        assert not (branch / "leaves.json").exists()

        # Restore healthy branch sidecar and resume: main replays, branch runs, round completes with 1 observation.
        crash_branches[0] = False
        result = run_tts_campaign(case, "fake/fake", run_dir, ctx, resume=True)
        assert result.engine.state.next_round == 1
        assert len(result.engine.state.observations) == 1
        leaves = json.loads((branch / "leaves.json").read_text(encoding="utf-8"))["leaves"]
        assert len(leaves) == 4 and all(leaf["status"] == "ok" for leaf in leaves)
        assert json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["state"] == "completed"
        assert fake_sb.sandboxes == {}
    finally:
        upstream.terminate()
        gateway.terminate()
        upstream.join(timeout=10)
        gateway.join(timeout=10)
