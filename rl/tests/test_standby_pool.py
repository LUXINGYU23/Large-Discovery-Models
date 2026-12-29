"""Unit and integration tests for StandbySandboxPool, SandboxEpisodeRunner, RemoteToolHost, and TeacherPi."""
from __future__ import annotations

import base64
import json
import math
import os
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from ldm_tts.harness.protocol import HarnessToolRequest
from ldm_tts.harness.research_runtime import research_contract

from ldm_rl._util import read_jsonl
from ldm_rl.episode import runners as runners_module
from ldm_rl.episode.runners import SandboxEpisodeRunner
from ldm_rl.episode.spec import EpisodeSpec, ModelEndpoint
from ldm_rl.profile import PROFILE_DIR, load_profile
from ldm_rl.providers.config import ModelSpec, ProviderConfig
from ldm_rl.sandbox.base import ExecResult, SandboxSpec
from ldm_rl.sandbox.config import Execution
from ldm_rl.sandbox.fake import FakeSandboxProvider
from ldm_rl.sandbox.ledger import LedgerProvider
from ldm_rl.sandbox.standby_pool import StandbySandboxPool, standby_key
from ldm_rl.tts import runtime as runtime_module
from ldm_rl.tts.tool_host import RemoteToolHost
from ldm_rl.tts.transport import ProcessTransport


class _FakeClock:
    def __init__(self, start: float = 1000.0):
        self._lock = threading.Lock()
        self._now = float(start)

    def __call__(self) -> float:
        with self._lock:
            return self._now

    def advance(self, seconds: float) -> float:
        with self._lock:
            self._now += float(seconds)
            return self._now


class _TrackingFakeSandbox(FakeSandboxProvider):
    """Thread-safe FakeSandboxProvider recording specs, creates, and kills."""

    def __init__(self, *, create_hook=None):
        super().__init__()
        self._lock = threading.Lock()
        self.created_specs: list[SandboxSpec] = []
        self.created_sids: list[str] = []
        self.create_hook = create_hook

    def create(self, spec: SandboxSpec) -> str:
        if self.create_hook is not None:
            self.create_hook(spec)
        with self._lock:
            self.created_specs.append(spec)
            sid = super().create(spec)
            self.created_sids.append(sid)
            return sid

    def kill(self, sandbox_id: str) -> None:
        with self._lock:
            super().kill(sandbox_id)


def _wait_until(pred, *, timeout: float = 5.0, interval: float = 0.01) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return
        time.sleep(interval)
    assert pred(), "condition not satisfied before timeout"


def _ledger_pairs(ledger_path: Path) -> tuple[list[str], list[str]]:
    rows = read_jsonl(ledger_path)
    created = [r["sandbox_id"] for r in rows if r["event"] == "create"]
    killed = [r["sandbox_id"] for r in rows if r["event"] == "kill"]
    return created, killed


def _spec(image: str = "agent:v1", *, cpu: int = 4, memory: str = "8Gi", max_life_min: int = 40, **kw) -> SandboxSpec:
    return SandboxSpec(image, cpu, memory, max_life_min=max_life_min, **kw)


def test_prefetch_hit_zero_sync_wait_lifetime_slack_and_exact_key(tmp_path):
    clock = _FakeClock(1000.0)
    ledger = tmp_path / "ledger.jsonl"
    sync_blocked = False

    def hook(spec: SandboxSpec):
        if sync_blocked:
            raise AssertionError(f"unexpected synchronous create for {spec}")

    backend = _TrackingFakeSandbox(create_hook=hook)
    providers_made: list[LedgerProvider] = []

    def factory():
        p = LedgerProvider(backend, "delta", ledger, owner="test")
        providers_made.append(p)
        return p

    pool = StandbySandboxPool(
        target_standby=2,
        standby_ttl_sec=120.0,
        life_margin_min=5,
        reaper_interval_sec=60.0,
        clock=clock,
        register_atexit=False,
    )
    try:
        req = _spec("agent:v1", max_life_min=40)
        pool.set_demand(req, "delta", 2, provider_factory=factory)
        _wait_until(lambda: pool.stats()["ready"] == 2 and pool.stats()["inflight"] == 0)

        # Verify lifetime slack: 40 + ceil(120/60) + 5 == 47
        expected_life = 40 + math.ceil(120.0 / 60.0) + 5
        assert expected_life == 47
        assert [s.max_life_min for s in backend.created_specs] == [47, 47]

        # Age 119s (< 120s TTL); remaining life = 47*60 - 119 = 2701s >= 40*60 = 2400s
        clock.advance(119.0)
        sync_blocked = True
        sid1, prov1 = pool.claim("delta", factory, req)
        sid2, prov2 = pool.claim("delta", factory, req)
        assert sid1 != sid2
        assert sid1 in prov1.keys and sid2 in prov2.keys
        assert pool.stats()["hits"] == 2
        assert pool.stats()["misses"] == 0
        assert pool.stats()["ready"] == 0

        # Different key (different cpu) must NOT reuse standbys of original key
        sync_blocked = False
        pool.set_demand(req, "delta", 1, provider_factory=factory)
        _wait_until(lambda: pool.stats()["ready"] == 1)
        other_req = _spec("agent:v1", cpu=8, max_life_min=40)
        assert standby_key("delta", other_req) != standby_key("delta", req)
        sid3, prov3 = pool.claim("delta", factory, other_req, remaining_after=0)
        assert sid3 not in (sid1, sid2)
        assert pool.stats()["misses"] == 1
        assert pool.stats()["ready"] == 1  # original key standby untouched

        prov1.kill(sid1)
        prov2.kill(sid2)
        prov3.kill(sid3)
    finally:
        pool.close()

    created, killed = _ledger_pairs(ledger)
    assert sorted(created) == sorted(killed)
    assert backend.sandboxes == {}


def test_expired_and_insufficient_life_standbys_are_killed_and_fallback_sync(tmp_path):
    clock = _FakeClock(5000.0)
    ledger = tmp_path / "ledger.jsonl"
    backend = _TrackingFakeSandbox()
    factory = lambda: LedgerProvider(backend, "delta", ledger, owner="ttl-test")

    pool = StandbySandboxPool(
        target_standby=2,
        standby_ttl_sec=120.0,
        life_margin_min=5,
        reaper_interval_sec=60.0,
        clock=clock,
        register_atexit=False,
    )
    try:
        req = _spec("agent:v1", max_life_min=40)
        pool.set_demand(req, "delta", 1, provider_factory=factory)
        _wait_until(lambda: pool.stats()["ready"] == 1)
        stale_sid = backend.created_sids[0]

        # Advance to exact TTL boundary -> discarded & killed via creating LedgerProvider
        clock.advance(120.0)
        sid_fresh, prov_fresh = pool.claim("delta", factory, req, remaining_after=0)
        assert sid_fresh != stale_sid
        assert stale_sid in backend.killed
        assert pool.stats()["expired"] == 1
        assert pool.stats()["misses"] == 1
        prov_fresh.kill(sid_fresh)

        # Now pre-warm with max_life_min=20 (standby life=27), then claim requesting max_life_min=60
        short_req = _spec("agent:v1", max_life_min=20)
        pool.set_demand(short_req, "delta", 1, provider_factory=factory)
        _wait_until(lambda: pool.stats()["ready"] == 1)
        short_sid = backend.created_sids[-1]

        long_req = _spec("agent:v1", max_life_min=60)
        sid_long, prov_long = pool.claim("delta", factory, long_req, remaining_after=0)
        assert sid_long != short_sid
        assert short_sid in backend.killed
        assert backend.created_specs[-1].max_life_min == 60
        prov_long.kill(sid_long)
    finally:
        pool.close()

    created, killed = _ledger_pairs(ledger)
    assert sorted(created) == sorted(killed)
    assert backend.sandboxes == {}


def test_background_reaper_kills_expired_unclaimed_standbys(tmp_path):
    clock = _FakeClock(2000.0)
    ledger = tmp_path / "ledger.jsonl"
    backend = _TrackingFakeSandbox()
    factory = lambda: LedgerProvider(backend, "delta", ledger, owner="reaper")

    pool = StandbySandboxPool(
        target_standby=2,
        standby_ttl_sec=60.0,
        reaper_interval_sec=0.02,
        clock=clock,
        register_atexit=False,
    )
    try:
        pool.set_demand(_spec("agent:v1"), "delta", 2, provider_factory=factory)
        _wait_until(lambda: pool.stats()["ready"] == 2 and pool.stats()["inflight"] == 0)

        clock.advance(61.0)
        _wait_until(lambda: pool.stats()["ready"] == 0 and pool.stats()["expired"] == 2 and len(backend.killed) == 2)
        assert pool.stats()["expired"] == 2
        assert backend.sandboxes == {}
    finally:
        pool.close()

    created, killed = _ledger_pairs(ledger)
    assert len(created) == 2 and sorted(created) == sorted(killed)


def test_demand_bounded_prefetch_counts_inflight_and_never_overshoots(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    started = threading.Barrier(2, timeout=5.0)
    gate = threading.Event()
    create_count = 0
    count_lock = threading.Lock()

    def hook(spec: SandboxSpec):
        nonlocal create_count
        with count_lock:
            create_count += 1
        try:
            started.wait()
        except threading.BrokenBarrierError:
            pass
        assert gate.wait(timeout=5.0)

    backend = _TrackingFakeSandbox(create_hook=hook)
    factory = lambda: LedgerProvider(backend, "delta", ledger, owner="demand")

    pool = StandbySandboxPool(
        target_standby=3,
        standby_ttl_sec=120.0,
        reaper_interval_sec=60.0,
        register_atexit=False,
    )
    try:
        req = _spec("agent:v1")
        # Demand is 2 (< target_standby=3) -> at most 2 inflight creates
        pool.set_demand(req, "delta", 2, provider_factory=factory)
        _wait_until(lambda: pool.stats()["inflight"] == 2)

        # Repeating set_demand while inflight must NOT launch extra creates
        pool.set_demand(req, "delta", 2, provider_factory=factory)
        time.sleep(0.05)
        assert pool.stats()["inflight"] == 2
        assert create_count == 2

        # Release both in-flight creates
        gate.set()
        _wait_until(lambda: pool.stats()["ready"] == 2 and pool.stats()["inflight"] == 0)

        # Claim 1 -> remaining becomes 1; ready is already 1 -> 0 new creates
        sid1, prov1 = pool.claim("delta", factory, req)
        time.sleep(0.05)
        assert pool.stats()["ready"] == 1
        assert pool.stats()["inflight"] == 0
        assert create_count == 2

        # Claim 2 -> remaining becomes 0; ready is 0 -> 0 new creates
        sid2, prov2 = pool.claim("delta", factory, req)
        time.sleep(0.05)
        assert pool.stats()["ready"] == 0
        assert pool.stats()["inflight"] == 0
        assert create_count == 2

        prov1.kill(sid1)
        prov2.kill(sid2)
    finally:
        pool.close()

    created, killed = _ledger_pairs(ledger)
    assert len(created) == 2 and sorted(created) == sorted(killed)
    assert backend.sandboxes == {}


def test_concurrent_claims_await_inflight_and_respect_single_use(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    gate = threading.Event()
    inflight_started = threading.Event()

    def hook(spec: SandboxSpec):
        if spec.key.startswith("standby-"):
            inflight_started.set()
            assert gate.wait(timeout=5.0)

    backend = _TrackingFakeSandbox(create_hook=hook)
    factory = lambda: LedgerProvider(backend, "delta", ledger, owner="concurrent")

    pool = StandbySandboxPool(
        target_standby=2,
        standby_ttl_sec=120.0,
        reaper_interval_sec=60.0,
        register_atexit=False,
    )
    try:
        req = _spec("agent:v1")
        pool.set_demand(req, "delta", 4, provider_factory=factory)
        assert inflight_started.wait(timeout=5.0)

        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(pool.claim, "delta", factory, req) for _ in range(4)]
            time.sleep(0.05)
            gate.set()
            claimed = [f.result(timeout=5.0) for f in futs]

        sids = [sid for sid, _ in claimed]
        assert len(set(sids)) == 4  # strictly single-use, no duplicate sid
        assert len(backend.created_sids) == 4  # 2 bg + 2 sync, zero overshoot
        assert pool.stats()["ready"] == 0
        assert pool.stats()["inflight"] == 0

        for sid, prov in claimed:
            prov.kill(sid)
    finally:
        pool.close()

    created, killed = _ledger_pairs(ledger)
    assert len(created) == 4 and sorted(created) == sorted(killed)
    assert backend.sandboxes == {}


def test_close_joins_inflight_creates_and_kills_all_unclaimed_zero_leak(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    entered = threading.Barrier(2, timeout=5.0)
    gate = threading.Event()
    both_entered = threading.Event()

    def hook(spec: SandboxSpec):
        if entered.wait() == 0:
            both_entered.set()
        assert gate.wait(timeout=5.0)

    backend = _TrackingFakeSandbox(create_hook=hook)
    factory = lambda: LedgerProvider(backend, "delta", ledger, owner="shutdown")

    pool = StandbySandboxPool(
        target_standby=2,
        standby_ttl_sec=120.0,
        reaper_interval_sec=60.0,
        register_atexit=False,
    )
    req = _spec("agent:v1")
    pool.set_demand(req, "delta", 2, provider_factory=factory)
    assert both_entered.wait(timeout=5.0)

    close_done = threading.Event()

    def do_close():
        pool.close()
        close_done.set()

    closer = threading.Thread(target=do_close)
    closer.start()

    # close() must NOT return while background creates are still blocked
    time.sleep(0.08)
    assert not close_done.is_set()

    gate.set()
    closer.join(timeout=5.0)
    assert close_done.is_set()

    # Every sandbox created while closing must be killed via its LedgerProvider
    assert len(backend.created_sids) == 2
    assert len(backend.killed) == 2
    assert backend.sandboxes == {}
    created, killed = _ledger_pairs(ledger)
    assert len(created) == 2 and sorted(created) == sorted(killed)

    # Idempotent close() and rejected prefetch after close()
    pool.close()
    pool.set_demand(req, "delta", 2, provider_factory=factory)
    time.sleep(0.05)
    assert len(backend.created_sids) == 2


class _EpisodeFakeSandbox(_TrackingFakeSandbox):
    """Minimal FakeSandboxProvider for SandboxEpisodeRunner integration tests."""

    def __init__(self, tmp_path: Path):
        super().__init__()
        self.bin_dir = tmp_path / f"ep-bin-{id(self)}"
        self.bin_dir.mkdir(parents=True, exist_ok=True)
        for tool in ("chown", "mount", "useradd"):
            p = self.bin_dir / tool
            p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            p.chmod(0o755)
        su = self.bin_dir / "su"
        su.write_text(
            '#!/bin/sh\nwhile [ "$#" -gt 0 ]; do\n'
            '  case "$1" in -c) shift; exec /bin/bash -c "$1" ;; *) shift ;; esac\ndone\n',
            encoding="utf-8",
        )
        su.chmod(0o755)
        pi = self.bin_dir / "pi"
        pi.write_text(
            '#!/bin/sh\n'
            'if [ "$1" = "--version" ]; then echo "0.85.1"; exit 0; fi\n'
            'mkdir -p /logs/agent/submission/files\n'
            'printf \'{"x":1}\' > /logs/agent/submission/files/0.json\n'
            'printf \'[{"ordinal":0,"relative_path":"c.json","file":"files/0.json","size_bytes":7}]\' '
            '> /logs/agent/submission/submission.json\n'
            'exit 0\n',
            encoding="utf-8",
        )
        pi.chmod(0o755)

    def _remap(self, sid: str, command: str) -> str:
        root = self._path(sid, "/")
        command = re.sub(
            r"(?<![\w])/(workspace|ldm|opt|logs)(?=/|[\s\'\";]|$)",
            lambda m: str(root / m.group(1)),
            command,
        )
        return re.sub(
            r"(?<![\w])/tmp/harbor-pi-agent(?=/|[\s\'\";]|$)",
            str(root / "tmp/harbor-pi-agent"),
            command,
        )

    def exec(self, sandbox_id: str, command: str, *, timeout_sec: float, cancel=None) -> ExecResult:
        root = self._path(sandbox_id, "/")
        remapped = self._remap(sandbox_id, command)
        start = time.monotonic()
        env = {**os.environ, "PATH": f"{self.bin_dir}:{os.environ.get('PATH', '')}"}
        proc = subprocess.run(remapped, shell=True, cwd=root, capture_output=True, timeout=timeout_sec, env=env)
        return ExecResult(proc.returncode, proc.stdout, proc.stderr, False, time.monotonic() - start)

    def kill(self, sandbox_id: str) -> None:
        path = self.sandboxes.get(sandbox_id)
        if path is not None and path.exists():
            subprocess.run(["chmod", "-R", "u+rwX", str(path)], check=False)
        super().kill(sandbox_id)


def _make_snapshot(root: Path) -> Path:
    snap = root / "snapshots/dev_d085/smoke/r0"
    (snap / "visible").mkdir(parents=True, exist_ok=True)
    (snap / "private").mkdir(parents=True, exist_ok=True)
    (snap / "meta.json").write_text(json.dumps({"case_id": "dev_d085", "source_run": "smoke", "round": 0}))
    (snap / "visible/task.md").write_text("Propose a candidate JSON.\n")
    (snap / "visible/state.json").write_text(
        json.dumps({"round": 0, "rounds_total": 5, "remaining_evaluations": 10, "direction": "minimize", "metric": "objective"})
    )
    (snap / "visible/history.json").write_text('{"observations": []}')
    return snap


def test_sandbox_episode_runner_single_use_standby_and_ledger_transfer(tmp_path, monkeypatch):
    backend = _EpisodeFakeSandbox(tmp_path)
    ledger = tmp_path / "ep-ledger.jsonl"
    monkeypatch.setattr(
        runners_module,
        "build_provider",
        lambda name, deploy: LedgerProvider(backend, name, ledger, owner="ep-runner"),
    )

    data_root = tmp_path / "data"
    snap = _make_snapshot(data_root)
    deploy = {
        "data_root": str(data_root),
        "sandbox": {
            "default_profile": "agent",
            "layout": {"user": "ldmagent", "readonly": "permissions", "egress": "open", "hide_platform_dirs": False},
            "providers": {"delta": {"type": "docker"}},
            "profiles": {"agent": {"provider": "delta", "cpu": 4, "memory": "8Gi", "max_life_min": 40}},
            "images": {"delta": {"logical-agent:v1": "mapped-agent:v1"}},
        },
    }
    model = ModelSpec("fake-model", 131072, 32768, "high", "plaintext", {}, {"reasoning": True, "input": ["text"]})
    provider = ProviderConfig("test", "openai-responses", "http://127.0.0.1:9999/v1", "none", None, {}, {}, "max_output_tokens", {"fake-model": model})
    case = SimpleNamespace(case_id="dev_d085", version="1", images={"agent": "logical-agent:v1"}, candidate={"submit_max": 2, "suffixes": [".json"], "max_bytes": 8192})
    ep_spec = EpisodeSpec(
        "run1",
        "dev_d085/smoke/r0",
        ModelEndpoint("test", "fake-model", "http://127.0.0.1:9999/v1", "k"),
        0,
        group_id="g1",
        path_idx=0,
        attempt=0,
    )

    pool = StandbySandboxPool(target_standby=2, standby_ttl_sec=120.0, reaper_interval_sec=60.0, register_atexit=False)
    try:
        # Pre-warm 2 sandboxes matching the exact spec SandboxEpisodeRunner builds
        expected_spec = SandboxSpec.from_profile(deploy["sandbox"]["profiles"]["agent"], "mapped-agent:v1", min_life_min=(1800 + 600) / 60)
        pool.set_demand(
            expected_spec,
            "delta",
            2,
            provider_factory=lambda: runners_module.build_provider("delta", deploy),
        )
        _wait_until(lambda: pool.stats()["ready"] == 2 and pool.stats()["inflight"] == 0)
        prewarmed_sids = list(backend.created_sids)

        ctx = SimpleNamespace(
            data_root=data_root,
            deploy=deploy,
            execution=Execution(episode="sandbox", profile="agent"),
            standby_pool=pool,
        )
        runner = SandboxEpisodeRunner()
        ex1 = runner.run(
            out=tmp_path / "out1", snapshot=snap, case=case, profile=PROFILE_DIR, spec=ep_spec,
            provider=provider, model=model, base_url="http://127.0.0.1:9999/v1", gateway_host="127.0.0.1", ctx=ctx,
        )
        ex2 = runner.run(
            out=tmp_path / "out2", snapshot=snap, case=case, profile=PROFILE_DIR, spec=ep_spec,
            provider=provider, model=model, base_url="http://127.0.0.1:9999/v1", gateway_host="127.0.0.1", ctx=ctx,
        )

        assert ex1.finished and ex1.exception_type is None
        assert ex2.finished and ex2.exception_type is None
        sid1, sid2 = ex1.environment["sandbox_id"], ex2.environment["sandbox_id"]
        assert sid1 != sid2
        assert {sid1, sid2} == set(prewarmed_sids)
        assert pool.stats()["hits"] == 2
        assert pool.stats()["misses"] == 0
        assert backend.sandboxes == {}
    finally:
        pool.close()

    created, killed = _ledger_pairs(ledger)
    assert len(created) == 2 and sorted(created) == sorted(killed)


class _TtsFakeSandbox(_TrackingFakeSandbox):
    """FakeSandboxProvider supporting RemoteToolHost ops (permissions, /tmp, exec)."""

    def __init__(self, tmp_path: Path):
        super().__init__()
        self.bin_dir = tmp_path / f"tts-bin-{id(self)}"
        self.bin_dir.mkdir(parents=True, exist_ok=True)
        for tool in ("chown", "mount", "useradd"):
            p = self.bin_dir / tool
            p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            p.chmod(0o755)
        su = self.bin_dir / "su"
        su.write_text(
            '#!/bin/sh\nwhile [ "$#" -gt 0 ]; do\n'
            '  case "$1" in -c) shift; exec /bin/bash -c "$1" ;; *) shift ;; esac\ndone\n',
            encoding="utf-8",
        )
        su.chmod(0o755)

    def create(self, spec: SandboxSpec) -> str:
        sid = super().create(spec)
        (self.sandboxes[sid] / "tmp").mkdir(exist_ok=True)
        return sid

    def exec(self, sandbox_id: str, command: str, *, timeout_sec: float, cancel=None) -> ExecResult:
        root = self._path(sandbox_id, "/")
        remapped = re.sub(
            r"(?<![\w])/(workspace|ldm|tmp)(?=/|[\s\'\";]|$)",
            lambda m: str(root / m.group(1)),
            command,
        )
        start = time.monotonic()
        env = {**os.environ, "PATH": f"{self.bin_dir}:{os.environ.get('PATH', '')}"}
        proc = subprocess.run(remapped, shell=True, cwd=root, capture_output=True, timeout=timeout_sec, env=env)
        return ExecResult(proc.returncode, proc.stdout, proc.stderr, False, time.monotonic() - start)

    def kill(self, sandbox_id: str) -> None:
        path = self.sandboxes.get(sandbox_id)
        if path is not None and path.exists():
            subprocess.run(["chmod", "-R", "u+rwX", str(path)], check=False)
        super().kill(sandbox_id)


def _tool_req(profile_id: str, op: str, args: dict, *, turn_id: str | None = "turn_01") -> HarnessToolRequest:
    return HarnessToolRequest(profile_id=profile_id, turn_id=turn_id, op=op, args=args, cancelled=threading.Event())


def test_remote_tool_host_open_reopen_resume_reseed_and_close_with_standby_pool(tmp_path):
    backend = _TtsFakeSandbox(tmp_path)
    ledger = tmp_path / "tts-ledger.jsonl"
    artifact_root = tmp_path / "artifacts"
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "state.json").write_text('{"round": 0}', encoding="utf-8")

    for pid in ("research_01", "research_02"):
        ws = artifact_root / "sessions" / pid / "workspace"
        (ws / ".ldm-resources").mkdir(parents=True, exist_ok=True)
        (ws / ".ldm-resources" / "AGENTS.md").write_text("agents", encoding="utf-8")
        (ws / "inputs").mkdir(parents=True, exist_ok=True)

    base_spec = _spec("agent:v1", max_life_min=40)
    pool = StandbySandboxPool(target_standby=2, standby_ttl_sec=120.0, reaper_interval_sec=60.0, register_atexit=False)
    try:
        # Pre-warm 2 sandboxes via distinct LedgerProvider instances
        pool.set_demand(
            base_spec,
            "delta",
            2,
            provider_factory=lambda: LedgerProvider(backend, "delta", ledger, owner="bg-prewarm"),
        )
        _wait_until(lambda: pool.stats()["ready"] == 2 and pool.stats()["inflight"] == 0)
        prewarmed = list(backend.created_sids)

        host_prov = LedgerProvider(backend, "delta", ledger, owner="host")
        host = RemoteToolHost(
            host_prov,
            lambda pid: _spec("agent:v1", max_life_min=40, key=f"tts-{pid}"),
            {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
            artifact_root=artifact_root,
            mounts={"/workspace/inputs": inputs},
            standby_pool=pool,
            standby_provider_name="delta",
        )

        # First open for research_01 claims pre-warmed sandbox #1
        opened1 = host(_tool_req("research_01", "open", {"workspace": "sessions/research_01/workspace"}))
        sid1 = opened1["sandbox_id"]
        assert sid1 in prewarmed
        assert opened1["reseeded"] is False

        # Reopen for research_01 retains exact same session and does NOT claim a second sandbox
        reopened1 = host(_tool_req("research_01", "open", {"workspace": "sessions/research_01/workspace"}))
        assert reopened1["sandbox_id"] == sid1
        assert reopened1["reseeded"] is False
        assert pool.stats()["hits"] == 1

        # Write a file via RemoteToolHost and sync back to host_ws
        host(_tool_req("research_01", "write_file", {
            "path": "/workspace/note.txt",
            "dataBase64": base64.b64encode(b"saved-before-restart").decode("ascii"),
        }))
        host(_tool_req("research_01", "sync", {}))
        assert (artifact_root / "sessions/research_01/workspace/note.txt").read_text() == "saved-before-restart"

        # Second profile claims distinct pre-warmed sandbox #2 (strict single-use)
        opened2 = host(_tool_req("research_02", "open", {"workspace": "sessions/research_02/workspace"}))
        sid2 = opened2["sandbox_id"]
        assert sid2 in prewarmed and sid2 != sid1
        assert pool.stats()["hits"] == 2

        # Close host -> kills both sid1 and sid2 via their creating bg LedgerProviders
        host.close()
        assert sid1 in backend.killed and sid2 in backend.killed
        assert backend.sandboxes == {}

        # Simulate resume: prior turn input.json + tool_rpc.jsonl already exist
        turn_dir = artifact_root / "sessions/research_01/turns/turn_01"
        turn_dir.mkdir(parents=True, exist_ok=True)
        (turn_dir / "input.json").write_text("{}", encoding="utf-8")

        # Pre-warm 1 more standby for resume
        pool.set_demand(
            base_spec,
            "delta",
            1,
            provider_factory=lambda: LedgerProvider(backend, "delta", ledger, owner="bg-resume"),
        )
        _wait_until(lambda: pool.stats()["ready"] == 1)

        host2 = RemoteToolHost(
            LedgerProvider(backend, "delta", ledger, owner="host2"),
            lambda pid: _spec("agent:v1", max_life_min=40, key=f"tts-resume-{pid}"),
            {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
            artifact_root=artifact_root,
            mounts={"/workspace/inputs": inputs},
            standby_pool=pool,
            standby_provider_name="delta",
        )
        resumed = host2(_tool_req("research_01", "open", {"workspace": "sessions/research_01/workspace"}))
        sid3 = resumed["sandbox_id"]
        assert sid3 not in (sid1, sid2)
        assert resumed["reseeded"] is True

        # Verify workspace was reseeded with note.txt from host_ws
        read_res = host2(_tool_req("research_01", "read_file", {"path": "/workspace/note.txt"}))
        assert base64.b64decode(read_res["dataBase64"]) == b"saved-before-restart"
        host2.close()
        assert sid3 in backend.killed
        assert backend.sandboxes == {}
    finally:
        pool.close()

    created, killed = _ledger_pairs(ledger)
    assert len(created) == 3 and sorted(created) == sorted(killed)


def test_teacher_pi_passes_standby_pool_to_remote_tool_host(tmp_path):
    backend = _TtsFakeSandbox(tmp_path)
    ledger = tmp_path / "teacher-ledger.jsonl"
    sb_prov = LedgerProvider(backend, "delta", ledger, owner="teacher")
    pool = StandbySandboxPool(target_standby=1, standby_ttl_sec=120.0, reaper_interval_sec=60.0, register_atexit=False)
    try:
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        (run_dir / "sandbox_env.json").write_text(json.dumps({"PATH": "/usr/bin"}), encoding="utf-8")
        inputs = tmp_path / "inputs"
        inputs.mkdir()

        profile = load_profile()
        profile.pop("model", None)
        case = SimpleNamespace(case_id="dev_d085", campaign={"leaves": 2}, images={"agent": "agent:v1"})
        endpoint = SimpleNamespace(base_url="http://127.0.0.1:12345/v1", model="fake", api_key="tok")
        transport = ProcessTransport(run_dir, harness_dir=tmp_path)
        teacher = runtime_module.TeacherPi(
            case,
            profile,
            endpoint,
            run_dir,
            provider=SimpleNamespace(api="openai-responses"),
            model=ModelSpec("fake", 131072, 32768, "high", "plaintext", {}, {}),
            transport=transport,
            tool_backend="remote",
            sandbox_provider=sb_prov,
            sandbox_profile={"provider": "delta", "cpu": 4, "memory": "8Gi", "max_life_min": 40},
            sandbox_provider_name="delta",
            sandbox_profile_name="agent",
            standby_pool=pool,
        )
        profiles = teacher.profiles(ids=("research_01",))
        managed = teacher.client(tmp_path / "pool", inputs, profiles, research_contract())
        assert managed._tool_host.standby_pool is pool
        assert managed._tool_host.standby_provider_name == "delta"
        assert managed._tool_host._remaining_opens == 1
        managed._tool_host.close()
    finally:
        pool.close()


def test_undeclared_demand_defaults_to_zero_prefetch_no_wasted_standby(tmp_path):
    """MEDIUM: a single-episode / single-leaf run with no remaining demand must not create an unused standby."""
    backend = _TtsFakeSandbox(tmp_path)
    ledger = tmp_path / "zero-waste-ledger.jsonl"
    sb_prov = LedgerProvider(backend, "delta", ledger, owner="test")
    pool = StandbySandboxPool(target_standby=2, standby_ttl_sec=120.0, reaper_interval_sec=60.0, register_atexit=False)
    try:
        spec = SandboxSpec(image="agent:v1", cpu=2, memory="4Gi", max_life_min=30)
        sid, prov = pool.claim("delta", lambda: sb_prov, spec)
        time.sleep(0.1)
        assert pool.stats()["ready"] == 0
        assert pool.stats()["inflight"] == 0
        prov.kill(sid)
    finally:
        pool.close()
    created, killed = _ledger_pairs(ledger)
    assert len(created) == 1 and created == killed


def test_standby_setup_failure_recovers_once_on_fresh_sandbox_for_tool_host(tmp_path):
    """If a standby-claimed sandbox dies before TaskLayout.apply, RemoteToolHost kills it and recovers once on a fresh sandbox."""
    from ldm_rl.sandbox.base import SandboxGone

    class _FlakyStandbyBackend(_TtsFakeSandbox):
        def __init__(self, root: Path):
            super().__init__(root)
            self.fail_sid: str | None = None

        def exec(self, sandbox_id, command, *, timeout_sec, cancel=None):
            if sandbox_id == self.fail_sid:
                raise SandboxGone(f"standby {sandbox_id} expired before setup")
            return super().exec(sandbox_id, command, timeout_sec=timeout_sec, cancel=cancel)

    backend = _FlakyStandbyBackend(tmp_path / "sb")
    ledger = tmp_path / "recover-ledger.jsonl"
    sb_prov = LedgerProvider(backend, "delta", ledger, owner="test")
    pool = StandbySandboxPool(target_standby=1, standby_ttl_sec=120.0, reaper_interval_sec=60.0, register_atexit=False)
    try:
        spec = SandboxSpec(image="agent:v1", cpu=2, memory="4Gi", max_life_min=30)
        pool.set_demand(spec, "delta", 1, provider_factory=lambda: sb_prov)
        _wait_until(lambda: pool.stats()["ready"] == 1)
        # Mark the prefetched standby sandbox as dead right before open().
        dead_sid = backend.created_sids[0]
        backend.fail_sid = dead_sid

        artifact_root = tmp_path / "artifacts"
        ws = artifact_root / "ws"
        ws.mkdir(parents=True)
        inputs = tmp_path / "inputs"
        inputs.mkdir()
        host = RemoteToolHost(
            sb_prov,
            lambda pid: spec,
            {"user": "root", "readonly": "bind_mount", "egress": "open"},
            artifact_root=artifact_root,
            mounts={"/workspace/inputs": inputs},
            standby_pool=pool,
            standby_provider_name="delta",
            expected_opens=1,
        )
        try:
            res = host(_tool_req("leaf_01", "open", {"workspace": "ws"}))
            assert res["sandbox_id"] != dead_sid
            assert dead_sid in backend.killed
        finally:
            host.close()
    finally:
        pool.close()
    assert backend.sandboxes == {}
    created, killed = _ledger_pairs(ledger)
    assert len(created) == 2 and sorted(created) == sorted(killed)


def test_standby_pool_invalidates_stale_entry_on_env_fingerprint_rotation():
    killed = []
    created = []
    current_fp = ["fp-token-a"]

    class _FpProv:
        def __init__(self, fp):
            self._fp = fp
        def guest_env_fingerprint(self):
            return self._fp
        def create(self, spec):
            sid = f"sid-{len(created) + 1}-{self._fp}"
            created.append(sid)
            return sid
        def kill(self, sid):
            killed.append(sid)

    pool = StandbySandboxPool(target_standby=1, standby_ttl_sec=120.0, reaper_interval_sec=60.0, register_atexit=False)
    try:
        spec = SandboxSpec("img:v2", 2, "4Gi", max_life_min=30)
        pool.set_demand(spec, "docker", 2, provider_factory=lambda: _FpProv(current_fp[0]))
        _wait_until(lambda: pool.stats()["ready"] == 1)
        assert created == ["sid-1-fp-token-a"]

        # Rotate token -> fingerprint changes; claim must kill stale standby and create fresh one.
        current_fp[0] = "fp-token-b"
        sid, prov = pool.claim("docker", lambda: _FpProv(current_fp[0]), spec, remaining_after=0)
        assert sid == "sid-2-fp-token-b"
        assert prov.guest_env_fingerprint() == "fp-token-b"
        assert "sid-1-fp-token-a" in killed

        # M7 race check: candidate inserted while pool appears empty still triggers fingerprint probe on claim.
        stale_entry = pool._ready
        with pool._lock:
            from ldm_rl.sandbox.standby_pool import _StandbyEntry
            stale_entry.setdefault(standby_key("docker", spec), __import__("collections").deque()).append(
                _StandbyEntry("sid-racy-old", _FpProv("fp-token-a"), time.monotonic(), time.monotonic(), 30, "fp-token-a")
            )
        sid2, prov2 = pool.claim("docker", lambda: _FpProv("fp-token-b"), spec, remaining_after=0)
        assert sid2 != "sid-racy-old"
        assert "sid-racy-old" in killed
        assert prov2.guest_env_fingerprint() == "fp-token-b"
    finally:
        pool.close()
