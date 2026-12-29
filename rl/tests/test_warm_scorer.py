"""Unit and real DockerSandbox integration tests for WarmScorerPool and WarmServiceScorerRunner."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import ldm_rl.cases.scorer as scorer_module
from ldm_rl import cli
from ldm_rl.cases.scorer import (
    SandboxScorerRunner,
    ScorerInfraError,
    build_scorer_runner,
)
from ldm_rl.cases.warm_scorer import (
    WarmScorerPool,
    WarmServiceScorerRunner,
    _DaemonHttpClient,
    _PostSendError,
    _PreSendError,
)
from ldm_rl.index import Task
from ldm_rl.sandbox import scorer_daemon
from ldm_rl.sandbox.base import ExecResult, SandboxError, SandboxSpec, SandboxUnknownState
from ldm_rl.sandbox.config import Execution
from ldm_rl.sandbox.docker import DockerSandbox
from ldm_rl.sandbox.ledger import LedgerProvider
from ldm_rl.sandbox.standby_pool import StandbySandboxPool
from ldm_rl.scheduler import LocalDockerBackend, RunContext, runtime
from ldm_rl.tts import campaign as campaign_module


class _FakeClock:
    def __init__(self, start: float = 10_000.0) -> None:
        self._lock = threading.Lock()
        self._now = float(start)

    def __call__(self) -> float:
        with self._lock:
            return self._now

    def advance(self, seconds: float) -> float:
        with self._lock:
            self._now += float(seconds)
            return self._now


def _wait_until(pred, *, timeout: float = 5.0, interval: float = 0.01) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return
        time.sleep(interval)
    assert pred(), "condition not met before timeout"


def _ledger_pairs(ledger_path: Path) -> tuple[list[str], list[str]]:
    rows = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    created = [r["sandbox_id"] for r in rows if r["event"] == "create"]
    killed = [r["sandbox_id"] for r in rows if r["event"] == "kill"]
    return created, killed


class _InProcessDaemonSandbox:
    """Thread-safe fake SandboxProvider backed by real in-process scorer_daemon servers."""

    def __init__(
        self,
        root: Path,
        *,
        capabilities: dict | None = None,
        fail_expose: bool = False,
        fail_bootstrap: bool = False,
        ephemeral_delay_sec: float = 0.0,
        on_ephemeral_exec=None,
    ) -> None:
        self.root = root
        self.capabilities = capabilities
        self.fail_expose = fail_expose
        self.fail_bootstrap = fail_bootstrap
        self.ephemeral_delay_sec = ephemeral_delay_sec
        self.on_ephemeral_exec = on_ephemeral_exec

        self._lock = threading.Lock()
        self._counter = 0
        self.created_specs: list[SandboxSpec] = []
        self.created_sids: list[str] = []
        self.live_sids: set[str] = set()
        self.killed_sids: list[str] = []
        self.peak_live = 0
        self.ephemeral_execs: list[tuple[str, str]] = []
        self._secrets: dict[str, bytes] = {}
        self._servers: dict[str, tuple[object, threading.Thread, str]] = {}
        self._tmp_watches: dict[str, Path] = {}
        self._files: dict[tuple[str, str], bytes] = {}

    def create(self, spec: SandboxSpec) -> str:
        with self._lock:
            self._counter += 1
            sid = f"sb-{self._counter}"
            self.created_specs.append(spec)
            self.created_sids.append(sid)
            self.live_sids.add(sid)
            self.peak_live = max(self.peak_live, len(self.live_sids))
            base = self.root / sid
            (base / "jobs").mkdir(parents=True, exist_ok=True)
            watch = base / "watch"
            watch.mkdir(parents=True, exist_ok=True)
            self._tmp_watches[sid] = watch
            return sid

    def write(self, sandbox_id: str, path: str, source: Path) -> None:
        data = Path(source).read_bytes()
        with self._lock:
            self._files[(sandbox_id, path)] = data
            if path == "/ldm/daemon.secret":
                self._secrets[sandbox_id] = data.strip()

    def exec(self, sandbox_id: str, command: str, *, timeout_sec: float, cancel=None) -> ExecResult:
        if "/ldm/scorer_daemon.py" in command:
            if self.fail_bootstrap:
                return ExecResult(1, b"", b"bootstrap failed", False, 0.01)
            with self._lock:
                secret = self._secrets[sandbox_id]
                base = self.root / sandbox_id
                watch = self._tmp_watches[sandbox_id]
            server = scorer_daemon.create_server(
                "127.0.0.1",
                0,
                secret,
                job_root=str(base / "jobs"),
                tmp_watch_dir=str(watch),
            )
            if self.capabilities is not None:
                server.manager._capabilities = dict(self.capabilities)
            port = server.server_address[1]
            url = f"http://127.0.0.1:{port}"
            t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
            t.start()
            with self._lock:
                self._servers[sandbox_id] = (server, t, url)
            return ExecResult(0, b"", b"", False, 0.01)

        if command.startswith("mkdir -p "):
            return ExecResult(0, b"", b"", False, 0.0)
        if "df -Pm /dev/shm" in command or ".ldm-exec-probe-" in command:
            return ExecResult(0, b"", b"", False, 0.0)

        with self._lock:
            self.ephemeral_execs.append((sandbox_id, command))
        if self.ephemeral_delay_sec > 0:
            time.sleep(self.ephemeral_delay_sec)
        if self.on_ephemeral_exec is not None:
            return self.on_ephemeral_exec(sandbox_id, command, timeout_sec)
        return ExecResult(0, b"", b"", False, 0.01)

    def expose(self, sandbox_id: str, port: int) -> str:
        if self.fail_expose:
            raise SandboxError("expose disabled")
        with self._lock:
            return self._servers[sandbox_id][2]

    def stop_server_only(self, sandbox_id: str) -> None:
        with self._lock:
            entry = self._servers.pop(sandbox_id, None)
        if entry is not None:
            server, thread, _ = entry
            server.shutdown()
            server.server_close()
            thread.join(timeout=5.0)

    def kill(self, sandbox_id: str) -> None:
        self.stop_server_only(sandbox_id)
        with self._lock:
            self.live_sids.discard(sandbox_id)
            self.killed_sids.append(sandbox_id)


def _deploy_cfg(ledger: Path, *, max_total: int = 4, **pool_overrides) -> dict:
    return {
        "sandbox": {
            "ledger": str(ledger),
            "scorer_profile": "scorer",
            "providers": {"p": {"type": "docker"}},
            "profiles": {"scorer": {"provider": "p", "cpu": 2, "memory": "4Gi", "max_life_min": 60}},
            "images": {"p": {"logical-scorer:v1": "mapped-scorer:v1"}},
            "scorer_pool": {
                "mode": "warm_http",
                "max_total_sandboxes": max_total,
                "idle_ttl_sec": 180.0,
                "max_jobs_per_sandbox": 300,
                "life_margin_sec": 180.0,
                "ephemeral_memory_threshold_gb": 20.0,
                **pool_overrides,
            },
        }
    }


def _make_d609_grader(tmp_path: Path) -> Path:
    grader = tmp_path / "grade_d609.py"
    grader.write_text(
        "import json, os, sys\n"
        "cand = json.loads(open(sys.argv[1], 'r', encoding='utf-8').read())\n"
        "report = {\n"
        "    'status': 'succeeded',\n"
        "    'metrics': {'objective': -4.5},\n"
        "    'details': {\n"
        "        'peptide': cand['peptide_11'],\n"
        "        'dG_mdm2_kcal': -11.25,\n"
        "        'dG_mdmx_kcal': -4.5,\n"
        "        'omp': os.environ.get('OMP_NUM_THREADS'),\n"
        "    },\n"
        "}\n"
        "open(sys.argv[2], 'w', encoding='utf-8').write(json.dumps(report))\n",
        encoding="utf-8",
    )
    return grader


def _pick_docker_python_image() -> str | None:
    if shutil.which("docker") is None:
        return None
    if subprocess.run(["docker", "info"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode != 0:
        return None
    preferred = [
        "ldmrl-dev-agent:d085",
        "ldmrl-db87-agent:v1",
        "ldmrl-scorer-pysci-core:v1",
        "ldmrl-d609-scorer:v1",
        "ldmrl-controller:v4",
    ]
    for image in preferred:
        if subprocess.run(["docker", "image", "inspect", image], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
            return image
    listed = subprocess.run(
        ["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    for line in listed.stdout.decode(errors="replace").splitlines():
        img = line.strip()
        if not img or "<none>" in img:
            continue
        chk = subprocess.run(
            ["docker", "run", "--rm", "--entrypoint", "python3", img, "--version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if chk.returncode == 0:
            return img
    return None


def test_capability_preflight_warm_and_ephemeral_reject_before_grading(tmp_path):
    # 1. Warm worker lacking /dev/shm or tmp_exec rejects BEFORE POST /v1/jobs.
    ledger = tmp_path / "ledger.jsonl"
    backend = _InProcessDaemonSandbox(tmp_path / "sb", capabilities={"shm_mb": 64, "tmp_exec": False})
    deploy = _deploy_cfg(ledger)
    calls: list[str] = []

    grader = tmp_path / "should_not_run.py"
    grader.write_text(
        f"open({str(tmp_path / 'ran.txt')!r}, 'a').write('1\\n')\n",
        encoding="utf-8",
    )

    pool = WarmScorerPool(
        deploy,
        provider_factory=lambda name, cfg: LedgerProvider(backend, name, ledger, owner="preflight"),
        register_atexit=False,
    )
    try:
        runner = WarmServiceScorerRunner(pool, deploy["sandbox"]["profiles"]["scorer"], "p", deploy)
        cand = tmp_path / "cand.json"
        cand.write_text('{"x": 1}', encoding="utf-8")
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        mounts = [(cand, "/input/candidate.json", True), (out_dir, "/output", False)]
        cmd = [sys.executable, str(grader), "/input/candidate.json", "/output/report.json"]

        with pytest.raises(ScorerInfraError, match="/dev/shm") as exc_shm:
            runner.run("logical-scorer:v1", mounts, cmd, 30.0, {}, resources={"shm_mb": 1024})
        assert exc_shm.value.ambiguous is False
        assert exc_shm.value.sandbox_id == "sb-1"

        with pytest.raises(ScorerInfraError, match="not executable") as exc_tmp:
            runner.run("logical-scorer:v1", mounts, cmd, 30.0, {}, resources={"tmpfs_exec": True})
        assert exc_tmp.value.ambiguous is False
        # Worker stayed healthy and reused for the second check without creating a 2nd sandbox.
        assert len(backend.created_sids) == 1
        assert not (tmp_path / "ran.txt").exists()
    finally:
        pool.close()

    created, killed = _ledger_pairs(ledger)
    assert created == ["sb-1"] and killed == ["sb-1"]

    # 2. Ephemeral SandboxScorerRunner capability preflight rejects BEFORE grader exec without retrying.
    class _PreflightFailProvider:
        def __init__(self) -> None:
            self.created = 0
            self.killed: list[str] = []
            self.execs: list[str] = []

        def create(self, spec):
            self.created += 1
            return f"eph-{self.created}"

        def exec(self, sid, command, *, timeout_sec):
            self.execs.append(command)
            if "df -Pm /dev/shm" in command:
                return ExecResult(42, b"", b"insufficient /dev/shm: 64 MiB < 1024 MiB\n", False, 0.01)
            calls.append(command)
            return ExecResult(0, b"", b"", False, 0.01)

        def write(self, sid, remote, local):
            pass

        def kill(self, sid):
            self.killed.append(sid)

    eph_prov = _PreflightFailProvider()
    eph_runner = SandboxScorerRunner(eph_prov, {"cpu": 2, "memory": "4Gi"}, "p", deploy, max_retries=2)
    with pytest.raises(ScorerInfraError, match="insufficient /dev/shm") as exc_eph:
        eph_runner.run("logical-scorer:v1", [], ["python3", "grade.py"], 30.0, {}, resources={"shm_mb": 1024})
    assert exc_eph.value.ambiguous is False
    assert eph_prov.created == 1  # No futile retry on capability mismatch
    assert eph_prov.killed == ["eph-1"]
    assert calls == []


def test_heavy_memory_ephemeral_fallback_respects_global_cap_and_bootstrap_fallback(tmp_path, monkeypatch):
    ledger = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(scorer_module, "put_tree", lambda *a: None)
    monkeypatch.setattr(scorer_module, "get_tree", lambda *a: None)

    # 1. Global cap max_total_sandboxes=2 shared across 1 warm sandbox + heavy-memory (24 GB) ephemeral jobs.
    backend = _InProcessDaemonSandbox(tmp_path / "sb_cap", ephemeral_delay_sec=0.08)
    deploy = _deploy_cfg(ledger, max_total=2, ephemeral_memory_threshold_gb=20.0)
    grader = _make_d609_grader(tmp_path)
    pool = WarmScorerPool(
        deploy,
        provider_factory=lambda name, cfg: LedgerProvider(backend, name, ledger, owner="cap"),
        register_atexit=False,
    )
    try:
        runner = WarmServiceScorerRunner(pool, deploy["sandbox"]["profiles"]["scorer"], "p", deploy)
        cand = tmp_path / "cand.json"
        cand.write_text(json.dumps({"peptide_11": "ACDEFGHIKLM"}), encoding="utf-8")

        def run_warm(i: int):
            out = tmp_path / f"warm_out_{i}"
            out.mkdir()
            rc = runner.run(
                "logical-scorer:v1",
                [(cand, "/input/candidate.json", True), (out, "/output", False)],
                [sys.executable, str(grader), "/input/candidate.json", "/output/report.json"],
                30.0,
                {"OMP_NUM_THREADS": "1"},
                resources={"threads": 2, "memory_gb": 8},
            )
            assert rc == 0

        def run_heavy(i: int):
            out = tmp_path / f"heavy_out_{i}"
            out.mkdir()
            rc = runner.run(
                "logical-scorer:v1",
                [(cand, "/input/candidate.json", True), (out, "/output", False)],
                [sys.executable, str(grader), "/input/candidate.json", "/output/report.json"],
                30.0,
                {"OMP_NUM_THREADS": "1"},
                resources={"threads": 2, "memory_gb": 24},
            )
            assert rc == 0

        # Warm up 1 worker, then fan out 4 heavy-memory ephemeral jobs + 1 warm job concurrently.
        run_warm(0)
        with ThreadPoolExecutor(max_workers=5) as ex:
            futs = [ex.submit(run_heavy, i) for i in range(4)] + [ex.submit(run_warm, 1)]
            for fut in futs:
                fut.result(timeout=15.0)

        assert backend.peak_live <= 2
        assert len(backend.ephemeral_execs) == 4
        assert pool.stats()["ephemeral_fallbacks"] == 4
    finally:
        pool.close()

    created, killed = _ledger_pairs(ledger)
    assert sorted(created) == sorted(killed)
    assert backend.live_sids == set()

    # 2. Pre-dispatch expose/bootstrap failure immediately kills failed sandbox via LedgerProvider and falls back.
    ledger2 = tmp_path / "ledger2.jsonl"
    backend2 = _InProcessDaemonSandbox(tmp_path / "sb_boot", fail_expose=True)
    deploy2 = _deploy_cfg(ledger2, max_total=2)
    pool2 = WarmScorerPool(
        deploy2,
        provider_factory=lambda name, cfg: LedgerProvider(backend2, name, ledger2, owner="boot"),
        register_atexit=False,
    )
    try:
        runner2 = WarmServiceScorerRunner(pool2, deploy2["sandbox"]["profiles"]["scorer"], "p", deploy2)
        out = tmp_path / "boot_out"
        out.mkdir()
        rc = runner2.run(
            "logical-scorer:v1",
            [(cand, "/input/candidate.json", True), (out, "/output", False)],
            [sys.executable, str(grader), "/input/candidate.json", "/output/report.json"],
            30.0,
            {},
        )
        assert rc == 0
        assert pool2.stats()["ephemeral_fallbacks"] == 1
        assert len(backend2.created_sids) == 2  # 1 failed warm bootstrap + 1 ephemeral fallback
    finally:
        pool2.close()

    created2, killed2 = _ledger_pairs(ledger2)
    assert len(created2) == 2 and sorted(created2) == sorted(killed2)
    assert backend2.live_sids == set()


def test_lost_post_reply_then_worker_death_never_double_scores(tmp_path):
    """POST reply lost followed by worker death: grader runs EXACTLY ONCE, raises ScorerInfraError(ambiguous=True)."""
    ledger = tmp_path / "ledger.jsonl"
    backend = _InProcessDaemonSandbox(tmp_path / "sb_lost")
    deploy = _deploy_cfg(ledger, max_total=2)
    invocations = tmp_path / "invocations.log"
    grader = tmp_path / "count_grader.py"
    grader.write_text(
        "import json, sys\n"
        f"with open({str(invocations)!r}, 'a', encoding='utf-8') as f:\n"
        "    f.write('run\\n')\n"
        "open(sys.argv[2], 'w', encoding='utf-8').write(json.dumps({'status': 'succeeded', 'metrics': {'objective': 1.0}}))\n",
        encoding="utf-8",
    )

    class _DropReplyAndKillClient(_DaemonHttpClient):
        def request(self, method, path, payload=None, *, raw_body=None, timeout=30.0):
            if method == "POST" and path == "/v1/jobs":
                # Forward to real daemon so the job actually executes once, then simulate lost reply + worker death!
                st, _ = super().request(method, path, payload=payload, raw_body=raw_body, timeout=timeout)
                assert st == 202
                _wait_until(lambda: invocations.exists() and len(invocations.read_text().splitlines()) == 1)
                backend.stop_server_only(backend.created_sids[-1])
                self.close()
                raise _PostSendError("simulated reply lost after daemon accept")
            return super().request(method, path, payload=payload, raw_body=raw_body, timeout=timeout)

    pool = WarmScorerPool(
        deploy,
        provider_factory=lambda name, cfg: LedgerProvider(backend, name, ledger, owner="lost-post"),
        client_factory=_DropReplyAndKillClient,
        register_atexit=False,
    )
    try:
        runner = WarmServiceScorerRunner(pool, deploy["sandbox"]["profiles"]["scorer"], "p", deploy, max_retries=2)
        cand = tmp_path / "cand.json"
        cand.write_text('{"x": 1}', encoding="utf-8")
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        with pytest.raises(ScorerInfraError) as exc_info:
            runner.run(
                "logical-scorer:v1",
                [(cand, "/input/candidate.json", True), (out_dir, "/output", False)],
                [sys.executable, str(grader), "/input/candidate.json", "/output/report.json"],
                30.0,
                {},
            )
        assert exc_info.value.ambiguous is True
        assert exc_info.value.sandbox_id == "sb-1"
        assert exc_info.value.job_id is not None
        # Grader ran EXACTLY ONCE and NO fresh replacement sandbox was ever created!
        assert invocations.read_text(encoding="utf-8").splitlines() == ["run"]
        assert backend.created_sids == ["sb-1"]
        assert backend.killed_sids == ["sb-1"]
        assert backend.live_sids == set()
    finally:
        pool.close()

    created, killed = _ledger_pairs(ledger)
    assert created == ["sb-1"] and killed == ["sb-1"]


def test_lost_post_reply_recovers_from_same_sandbox_without_double_scoring(tmp_path):
    """If POST reply is lost while the same sandbox stays alive, poll recovers original receipt with 1 invocation."""
    ledger = tmp_path / "ledger.jsonl"
    backend = _InProcessDaemonSandbox(tmp_path / "sb_recover")
    deploy = _deploy_cfg(ledger, max_total=2)
    invocations = tmp_path / "invocations.log"
    grader = tmp_path / "count_grader.py"
    grader.write_text(
        "import json, sys\n"
        f"with open({str(invocations)!r}, 'a', encoding='utf-8') as f:\n"
        "    f.write('run\\n')\n"
        "open(sys.argv[2], 'w', encoding='utf-8').write(json.dumps({'status': 'succeeded', 'metrics': {'objective': 7.25}}))\n",
        encoding="utf-8",
    )

    dropped_once = [False]

    class _DropReplyKeepAliveClient(_DaemonHttpClient):
        def request(self, method, path, payload=None, *, raw_body=None, timeout=30.0):
            if method == "POST" and path == "/v1/jobs" and not dropped_once[0]:
                dropped_once[0] = True
                st, _ = super().request(method, path, payload=payload, raw_body=raw_body, timeout=timeout)
                assert st == 202
                self.close()
                raise _PostSendError("simulated transient reply drop")
            return super().request(method, path, payload=payload, raw_body=raw_body, timeout=timeout)

    pool = WarmScorerPool(
        deploy,
        provider_factory=lambda name, cfg: LedgerProvider(backend, name, ledger, owner="recover"),
        client_factory=_DropReplyKeepAliveClient,
        register_atexit=False,
    )
    try:
        runner = WarmServiceScorerRunner(pool, deploy["sandbox"]["profiles"]["scorer"], "p", deploy)
        cand = tmp_path / "cand.json"
        cand.write_text('{"x": 1}', encoding="utf-8")
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        rc = runner.run(
            "logical-scorer:v1",
            [(cand, "/input/candidate.json", True), (out_dir, "/output", False)],
            [sys.executable, str(grader), "/input/candidate.json", "/output/report.json"],
            30.0,
            {},
        )
        assert rc == 0
        assert json.loads((out_dir / "report.json").read_text(encoding="utf-8"))["metrics"]["objective"] == 7.25
        assert invocations.read_text(encoding="utf-8").splitlines() == ["run"]
        assert backend.created_sids == ["sb-1"]
    finally:
        pool.close()

    created, killed = _ledger_pairs(ledger)
    assert created == ["sb-1"] and killed == ["sb-1"]


def test_ephemeral_post_exec_transfer_and_unknown_state_never_retry(tmp_path, monkeypatch):
    """SandboxScorerRunner must never re-run grader after exec started (get_tree failure or SandboxUnknownState)."""
    exec_calls = [0]

    class _PostExecFailProvider:
        def __init__(self, *, unknown_on_exec: bool = False) -> None:
            self.unknown_on_exec = unknown_on_exec
            self.created = 0
            self.killed: list[str] = []

        def create(self, spec):
            self.created += 1
            return f"s-{self.created}"

        def exec(self, sid, command, *, timeout_sec):
            if command.startswith("mkdir -p "):
                return ExecResult(0, b"", b"", False, 0.0)
            exec_calls[0] += 1
            if self.unknown_on_exec:
                raise SandboxUnknownState("network drop mid-exec")
            return ExecResult(0, b"", b"", False, 0.01)

        def write(self, sid, remote, local):
            pass

        def kill(self, sid):
            self.killed.append(sid)

    out_dir = tmp_path / "out"
    out_dir.mkdir()

    # Case 1: get_tree raises OSError after exec succeeded -> ambiguous=True, NO retry!
    monkeypatch.setattr(scorer_module, "get_tree", lambda *a: (_ for _ in ()).throw(OSError("tar read lost")))
    prov1 = _PostExecFailProvider()
    r1 = SandboxScorerRunner(prov1, {"cpu": 2, "memory": "4Gi"}, "p", {}, max_retries=2)
    with pytest.raises(ScorerInfraError, match="tar read lost") as exc1:
        r1.run("img", [(out_dir, "/output", False)], ["python3", "grade.py"], 30.0, {})
    assert exc1.value.ambiguous is True
    assert exc1.value.sandbox_id == "s-1"
    assert exec_calls[0] == 1
    assert prov1.created == 1 and prov1.killed == ["s-1"]

    # Case 2: SandboxUnknownState during exec -> ambiguous=True, NO retry!
    exec_calls[0] = 0
    prov2 = _PostExecFailProvider(unknown_on_exec=True)
    r2 = SandboxScorerRunner(prov2, {"cpu": 2, "memory": "4Gi"}, "p", {}, max_retries=2)
    with pytest.raises(ScorerInfraError, match="network drop mid-exec") as exc2:
        r2.run("img", [(out_dir, "/output", False)], ["python3", "grade.py"], 30.0, {})
    assert exc2.value.ambiguous is True
    assert exc2.value.sandbox_id == "s-1"
    assert exec_calls[0] == 1
    assert prov2.created == 1 and prov2.killed == ["s-1"]


@pytest.mark.parametrize("failure_mode", ["429", "pre_send"])
def test_confirmed_pre_execution_rejection_retries_on_fresh_worker(tmp_path, failure_mode):
    """429 busy/draining or before-send connection refused destroys old worker and succeeds on a fresh worker."""
    ledger = tmp_path / "ledger.jsonl"
    backend = _InProcessDaemonSandbox(tmp_path / "sb_retry")
    deploy = _deploy_cfg(ledger, max_total=2)
    grader = _make_d609_grader(tmp_path)

    client_idx = [0]

    class _FailFirstWorkerClient(_DaemonHttpClient):
        def __init__(self, base_url: str, secret: str) -> None:
            super().__init__(base_url, secret)
            client_idx[0] += 1
            self._idx = client_idx[0]

        def request(self, method, path, payload=None, *, raw_body=None, timeout=30.0):
            if self._idx == 1 and method == "POST" and path == "/v1/jobs":
                if failure_mode == "429":
                    return 429, {"error": "busy_or_draining"}
                raise _PreSendError("connection refused before send")
            return super().request(method, path, payload=payload, raw_body=raw_body, timeout=timeout)

    pool = WarmScorerPool(
        deploy,
        provider_factory=lambda name, cfg: LedgerProvider(backend, name, ledger, owner="pre-retry"),
        client_factory=_FailFirstWorkerClient,
        register_atexit=False,
    )
    try:
        runner = WarmServiceScorerRunner(pool, deploy["sandbox"]["profiles"]["scorer"], "p", deploy, max_retries=2)
        cand = tmp_path / "cand.json"
        cand.write_text(json.dumps({"peptide_11": "ACDEFGHIKLM"}), encoding="utf-8")
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        rc = runner.run(
            "logical-scorer:v1",
            [(cand, "/input/candidate.json", True), (out_dir, "/output", False)],
            [sys.executable, str(grader), "/input/candidate.json", "/output/report.json"],
            30.0,
            {"OMP_NUM_THREADS": "1"},
        )
        assert rc == 0
        assert backend.created_sids == ["sb-1", "sb-2"]
        assert "sb-1" in backend.killed_sids
        assert "sb-2" in backend.live_sids
    finally:
        pool.close()

    created, killed = _ledger_pairs(ledger)
    assert sorted(created) == ["sb-1", "sb-2"] and sorted(killed) == ["sb-1", "sb-2"]


def test_timeout_dirty_eviction_max_jobs_life_guard_and_idle_ttl_reaper(tmp_path):
    """Timeout+dirty destroys worker, max_jobs/life_guard rotate workers, idle TTL reaper cleans up via LedgerProvider."""
    clock = _FakeClock(50_000.0)
    ledger = tmp_path / "ledger.jsonl"
    backend = _InProcessDaemonSandbox(tmp_path / "sb_life")
    deploy = _deploy_cfg(
        ledger,
        max_total=2,
        idle_ttl_sec=60.0,
        max_jobs_per_sandbox=2,
        life_margin_sec=180.0,
        reaper_interval_sec=0.02,
    )
    grader = _make_d609_grader(tmp_path)
    cand = tmp_path / "cand.json"
    cand.write_text(json.dumps({"peptide_11": "ACDEFGHIKLM"}), encoding="utf-8")

    pool = WarmScorerPool(
        deploy,
        provider_factory=lambda name, cfg: LedgerProvider(backend, name, ledger, owner="life"),
        clock=clock,
        register_atexit=False,
    )
    try:
        runner = WarmServiceScorerRunner(pool, deploy["sandbox"]["profiles"]["scorer"], "p", deploy)

        # 1. Timeout leaving leftover in /tmp watch dir -> dirty=True -> TimeoutError + immediate kill of sb-1.
        out1 = tmp_path / "out1"
        out1.mkdir()
        dirty_script = tmp_path / "dirty_hang.py"
        dirty_script.write_text(
            "import os, sys, time\n"
            f"watch = {str(tmp_path / 'sb_life' / 'sb-1' / 'watch')!r}\n"
            "open(os.path.join(watch, 'leftover-tmp'), 'w').write('x')\n"
            "time.sleep(30)\n",
            encoding="utf-8",
        )
        with pytest.raises(TimeoutError, match="scorer timed out"):
            runner.run(
                "logical-scorer:v1",
                [(cand, "/input/candidate.json", True), (out1, "/output", False)],
                [sys.executable, str(dirty_script), "/input/candidate.json", "/output/report.json"],
                0.4,
                {},
            )
        assert backend.created_sids == ["sb-1"]
        assert backend.killed_sids == ["sb-1"]
        assert pool.stats()["evicted_dirty"] == 1

        # 2. Next two normal jobs run on sb-2, hitting max_jobs_per_sandbox=2 -> sb-2 killed immediately after 2nd job.
        for idx in (2, 3):
            out = tmp_path / f"out{idx}"
            out.mkdir()
            rc = runner.run(
                "logical-scorer:v1",
                [(cand, "/input/candidate.json", True), (out, "/output", False)],
                [sys.executable, str(grader), "/input/candidate.json", "/output/report.json"],
                30.0,
                {},
            )
            assert rc == 0
        assert backend.created_sids == ["sb-1", "sb-2"]
        assert backend.killed_sids == ["sb-1", "sb-2"]
        assert pool.stats()["evicted_max_jobs"] == 1

        # 3. Job 4 creates sb-3; advance clock past idle_ttl_sec -> background reaper kills sb-3.
        out4 = tmp_path / "out4"
        out4.mkdir()
        assert runner.run(
            "logical-scorer:v1",
            [(cand, "/input/candidate.json", True), (out4, "/output", False)],
            [sys.executable, str(grader), "/input/candidate.json", "/output/report.json"],
            30.0,
            {},
        ) == 0
        assert backend.created_sids == ["sb-1", "sb-2", "sb-3"]
        assert "sb-3" in backend.live_sids

        clock.advance(61.0)
        _wait_until(lambda: "sb-3" in backend.killed_sids and pool.stats()["idle"] == 0)
        assert pool.stats()["evicted_idle"] == 1

        # 4. Job 5 creates sb-4 (60 min life); advance clock by 58 min so remaining_life (120s) < timeout (30s) + margin (180s).
        out5 = tmp_path / "out5"
        out5.mkdir()
        assert runner.run(
            "logical-scorer:v1",
            [(cand, "/input/candidate.json", True), (out5, "/output", False)],
            [sys.executable, str(grader), "/input/candidate.json", "/output/report.json"],
            30.0,
            {},
        ) == 0
        assert backend.created_sids[-1] == "sb-4"
        # Reset idle timestamp check by advancing less than idle_ttl? No, set born_at earlier so life expires first.
        with pool._lock:
            w4 = next(iter(pool._idle.values()))[0]
            w4.born_at = clock() - (58 * 60.0)
        out6 = tmp_path / "out6"
        out6.mkdir()
        assert runner.run(
            "logical-scorer:v1",
            [(cand, "/input/candidate.json", True), (out6, "/output", False)],
            [sys.executable, str(grader), "/input/candidate.json", "/output/report.json"],
            30.0,
            {},
        ) == 0
        assert "sb-4" in backend.killed_sids
        assert backend.created_sids[-1] == "sb-5"
        assert pool.stats()["evicted_life"] >= 1
    finally:
        pool.close()

    created, killed = _ledger_pairs(ledger)
    assert len(created) == 5 and sorted(created) == sorted(killed)
    assert backend.live_sids == set()


def test_context_lifecycle_open_deployment_cli_finally_backend_and_tts_wiring(tmp_path, monkeypatch):
    """Verify open_deployment lazy pools, replace(ctx) preservation, backend/tts wiring, and cli.py finally cleanup."""
    providers_path = tmp_path / "providers.yaml"
    providers_path.write_text(
        yaml.safe_dump({
            "providers": {
                "p": {
                    "api": "openai-responses",
                    "base_url": "http://127.0.0.1:9999/v1",
                    "auth": {"scheme": "none"},
                    "models": {
                        "m": {
                            "context_window": 128000,
                            "max_output_tokens": 4096,
                            "thinking": "low",
                            "reasoning_visibility": "plaintext",
                            "capabilities": {},
                            "pi": {},
                        }
                    },
                }
            }
        }),
        encoding="utf-8",
    )
    deploy_path = tmp_path / "deploy.yaml"
    deploy_cfg = {
        "data_root": str(tmp_path / "data"),
        "providers": str(providers_path),
        "storage": {"backend": "local"},
        "database": {"url": f"sqlite:///{tmp_path / 'index.sqlite'}"},
        "gateway": {"url": "http://127.0.0.1:8900"},
        "scheduler": {"slots": {"episode": 2, "campaign": 1, "scorer": 8}},
        "sandbox": {
            "scorer_profile": "scorer",
            "providers": {"p": {"type": "docker"}},
            "profiles": {"scorer": {"provider": "p", "cpu": 2, "memory": "4Gi"}},
            "scorer_pool": {"mode": "warm_http", "max_total_sandboxes": 3},
            "standby_pool": {"enabled": True, "target_standby": 2, "standby_ttl_sec": 90},
        },
    }
    deploy_path.write_text(yaml.safe_dump(deploy_cfg), encoding="utf-8")

    # 1. open_deployment lazily constructs both pools with zero sandboxes created and preserves across replace().
    ctx, _ = runtime.open_deployment(deploy_path)
    try:
        assert isinstance(ctx.warm_scorer_pool, WarmScorerPool)
        assert isinstance(ctx.standby_pool, StandbySandboxPool)
        assert ctx.warm_scorer_pool.max_total_sandboxes == 3
        assert ctx.warm_scorer_pool.stats()["live_total"] == 0
        assert ctx.standby_pool.target_standby == 2
        assert ctx.standby_pool.stats()["created"] == 0

        copied = replace(ctx, execution=Execution(episode="sandbox", scorer="sandbox", profile="scorer"))
        assert copied.warm_scorer_pool is ctx.warm_scorer_pool
        assert copied.standby_pool is ctx.standby_pool

        # build_scorer_runner returns WarmServiceScorerRunner reusing ctx.warm_scorer_pool.
        runner = build_scorer_runner(copied.execution, copied.deploy, warm_pool=copied.warm_scorer_pool)
        assert isinstance(runner, WarmServiceScorerRunner)
        assert runner.pool is ctx.warm_scorer_pool
        assert runner.descriptor("img") == {"runner": "warm_http", "image": "img"}
    finally:
        ctx.warm_scorer_pool.close()
        ctx.standby_pool.close()

    # Default mode without scorer_pool/standby_pool uses warm_http + demand-driven standby_pool (default_prefetch=0).
    default_deploy = {
        "scheduler": {"slots": {"episode": 2, "campaign": 1, "scorer": 6}},
        "sandbox": {
            "scorer_profile": "scorer",
            "providers": {"p": {"type": "docker"}},
            "profiles": {"scorer": {"provider": "p", "cpu": 2, "memory": "4Gi"}},
        },
    }
    default_runner = build_scorer_runner(Execution(scorer="sandbox"), default_deploy)
    try:
        assert isinstance(default_runner, WarmServiceScorerRunner)
        assert default_runner.pool.max_total_sandboxes == 6
    finally:
        default_runner.pool.close()

    # Explicit opt-out restores ephemeral SandboxScorerRunner and disables standby_pool.
    eph_deploy = {
        **default_deploy,
        "sandbox": {
            **default_deploy["sandbox"],
            "scorer_pool": {"mode": "ephemeral"},
            "standby_pool": {"enabled": False},
        },
    }
    assert isinstance(build_scorer_runner(Execution(scorer="sandbox"), eph_deploy), SandboxScorerRunner)
    optout_path = tmp_path / "deploy_optout.yaml"
    optout_path.write_text(
        yaml.safe_dump({**deploy_cfg, "sandbox": {**deploy_cfg["sandbox"], "scorer_pool": {"mode": "ephemeral"}, "standby_pool": {"enabled": False}}}),
        encoding="utf-8",
    )
    opt_ctx, _ = runtime.open_deployment(optout_path)
    assert opt_ctx.warm_scorer_pool is None
    assert opt_ctx.standby_pool is None

    # 2. LocalDockerBackend close task passes warm_pool and caps scorer_parallel to max_total_sandboxes.
    seen_close: dict = {}
    seen_builder: dict = {}
    fake_pool = SimpleNamespace(max_total_sandboxes=3, close=lambda: None)

    def fake_build(execution, deploy, *, warm_pool=None):
        seen_builder["warm_pool"] = warm_pool
        return SimpleNamespace(descriptor=lambda img: {"runner": "warm_http", "image": img})

    def fake_close(args, case, adapter):
        seen_close["scorer_parallel"] = args.scorer_parallel
        return {"status": "complete", "C_t": [], "X_t": []}

    monkeypatch.setattr("ldm_rl.cases.config.load_case", lambda *a, **kw: object())
    monkeypatch.setattr("ldm_rl.cases.adapter.CaseAdapter", lambda case, scorer: scorer)
    monkeypatch.setattr("ldm_rl.cases.scorer.build_scorer_runner", fake_build)
    monkeypatch.setattr(cli, "close", fake_close)

    backend = LocalDockerBackend({"close": 2})
    task = Task(
        "close:run/snap/g0",
        "close",
        "run",
        None,
        {"case": "c.yaml", "snapshot": "snap", "group_id": "g0", "reward_types": [], "scorer_parallel": 8},
    )
    res = backend.run(
        task,
        RunContext(
            tmp_path,
            None,
            None,
            {},
            "http://gw",
            {"scheduler": {"slots": {"close": 2, "scorer": 6}}},
            warm_scorer_pool=fake_pool,
        ),
    )
    assert res.state == "done"
    assert seen_builder["warm_pool"] is fake_pool
    assert seen_close["scorer_parallel"] == 3  # min(req=8, slots.scorer=6, warm_pool.max_total_sandboxes=3)

    # 3. cli.main() closes both warm_scorer_pool and standby_pool in finally (both normal exit and error).
    closed_calls: list[str] = []

    class _Closable:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def close(self) -> None:
            closed_calls.append(self.tag)

    fake_ctx = SimpleNamespace(
        data_root=tmp_path / "data",
        deploy=deploy_cfg,
        index=SimpleNamespace(query=lambda table: []),
        storage=None,
        providers={},
        warm_scorer_pool=_Closable("warm"),
        standby_pool=_Closable("standby"),
    )
    monkeypatch.setattr(runtime, "open_deployment", lambda path: (fake_ctx, None))
    assert cli.main(["index", "export", "--deploy", str(deploy_path), "--table", "groups"]) == 0
    assert closed_calls == ["warm", "standby"]

    # Also closes when command raises an exception.
    closed_calls.clear()
    monkeypatch.setattr(cli, "pipeline", lambda args: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        cli.main([
            "pipeline",
            "--deploy", str(deploy_path),
            "--cases", str(tmp_path / "case.yaml"),
            "--sampling", "sequential",
            "--teacher", "p/m",
            "--student", "p/m",
            "--reward", "measured",
        ])
    assert closed_calls == ["warm", "standby"]

    # 4. run_tts_campaign passes warm_pool to build_scorer_runner and standby_pool to TeacherPi.
    tts_seen: dict = {}
    tts_warm = SimpleNamespace(max_total_sandboxes=2)
    tts_standby = object()
    monkeypatch.setattr(campaign_module, "build_scorer_runner", lambda ex, dep, *, warm_pool=None: tts_seen.setdefault("warm_pool", warm_pool) or SimpleNamespace())
    monkeypatch.setattr(campaign_module, "CaseAdapter", lambda case, scorer: SimpleNamespace(task_spec=lambda **kw: None, domain=None, encoder=None))
    monkeypatch.setattr(campaign_module, "_gateway", lambda url, method, path, body=None: {"base_url": "http://127.0.0.1:8900/r"})
    monkeypatch.setattr(campaign_module, "ProcessTransport", lambda *a, **kw: SimpleNamespace(identity=lambda: "proc", resources=lambda: tmp_path))
    monkeypatch.setattr(campaign_module, "load_profile", lambda: {"version": "v1"})

    def fake_teacher_pi(*args, **kwargs):
        tts_seen["standby_pool"] = kwargs.get("standby_pool")
        rt = SimpleNamespace(guest=None, sidecar_resources={}, alignment={}, remote_environment=None)
        return nullcontext(rt)

    def fake_run_campaign(req, recipe):
        tts_seen["eval_workers"] = recipe.evaluator.max_workers
        return SimpleNamespace(engine=SimpleNamespace(state=SimpleNamespace(next_round=1)))

    monkeypatch.setattr(campaign_module, "TeacherPi", fake_teacher_pi)
    monkeypatch.setattr(campaign_module, "run_campaign", fake_run_campaign)
    monkeypatch.setattr(campaign_module, "TeacherTreeExpander", lambda *a, **kw: None)

    case_stub = SimpleNamespace(
        case_id="c1",
        version="1",
        campaign={"rounds": 1, "leaves": 1},
        candidate={"submit_max": 2},
        bo={"selector": {"k": 1, "pool_size": 4}},
        images={"task_image": "t"},
    )
    model_stub = SimpleNamespace(id="m", max_output_tokens=1024, reasoning_visibility="full", thinking="low", context_window=32768)
    prov_stub = SimpleNamespace(id="p", api="openai-responses", base_url="http://127.0.0.1:9999/v1")
    monkeypatch.setattr(campaign_module, "resolve", lambda provs, ref: (prov_stub, model_stub))

    tts_ctx = SimpleNamespace(
        data_root=tmp_path / "data",
        deploy={"scheduler": {"slots": {"scorer": 6}}, "tts": {"sidecar": {"transport": "process"}, "tool_backend": "gondolin"}},
        execution=Execution(scorer="sandbox", tts_sidecar="process", tts_tools="gondolin"),
        providers={},
        gateway_url="http://127.0.0.1:8900",
        storage=SimpleNamespace(put_tree=lambda *a, **kw: None, exists=lambda *a: False),
        index=SimpleNamespace(upsert=lambda *a, **kw: None),
        warm_scorer_pool=tts_warm,
        standby_pool=tts_standby,
    )
    campaign_module.run_tts_campaign(case_stub, "p/m", tmp_path / "data/campaigns/c1/run1", tts_ctx)
    assert tts_seen["warm_pool"] is tts_warm
    assert tts_seen["standby_pool"] is tts_standby
    assert tts_seen["eval_workers"] == 2


def test_real_docker_sandbox_reuses_warm_sid_d609_details_and_d085_ephemeral(tmp_path, monkeypatch):
    """Real DockerSandbox (H20) integration: 2 consecutive DB87/D609 jobs reuse identical sandbox_id; dev_d085 takes ephemeral."""
    image = _pick_docker_python_image()
    if image is None:
        pytest.skip("no local Docker daemon or python3 image available")

    # Verify proxy env vars do NOT interfere with direct HTTP/1.1 Keep-Alive traffic to the daemon.
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")

    ledger = tmp_path / "docker-ledger.jsonl"
    deploy = {
        "sandbox": {
            "ledger": str(ledger),
            "scorer_profile": "docker-scorer",
            "providers": {"docker": {"type": "docker"}},
            "profiles": {"docker-scorer": {"provider": "docker", "cpu": 2, "memory": "2Gi", "max_life_min": 30}},
            "images": {"docker": {"logical-scorer": image}},
            "scorer_pool": {
                "mode": "warm_http",
                "max_total_sandboxes": 2,
                "idle_ttl_sec": 120.0,
                "bootstrap_timeout_sec": 20.0,
            },
        }
    }

    created_sids: list[str] = []

    class _TrackingDockerSandbox(DockerSandbox):
        def create(self, spec):
            sid = super().create(spec)
            created_sids.append(sid)
            return sid

    pool = WarmScorerPool(
        deploy,
        provider_factory=lambda name, cfg: LedgerProvider(_TrackingDockerSandbox(network="bridge"), name, ledger, owner="docker-it"),
        register_atexit=False,
    )
    try:
        runner = build_scorer_runner(
            Execution(scorer="sandbox", profile="docker-scorer"),
            deploy,
            warm_pool=pool,
        )
        assert isinstance(runner, WarmServiceScorerRunner)

        # Inline D609/DB87-style Python grader writing raw report.json with private details and container hostname/pid.
        grader_code = (
            "import json, os, socket, sys\n"
            "cand = json.loads(open(sys.argv[1], 'r', encoding='utf-8').read())\n"
            "report = {\n"
            "    'status': 'succeeded',\n"
            "    'metrics': {'objective': -3.75},\n"
            "    'details': {\n"
            "        'peptide': cand['peptide_11'],\n"
            "        'dG_mdm2_kcal': -12.1,\n"
            "        'dG_mdmx_kcal': -3.75,\n"
            "        'hostname': socket.gethostname(),\n"
            "        'uid': os.getuid(),\n"
            "        'omp': os.environ.get('OMP_NUM_THREADS'),\n"
            "    },\n"
            "}\n"
            "open(sys.argv[2], 'w', encoding='utf-8').write(json.dumps(report) + '\\n')\n"
        )

        # Consecutive Job 1 (D609 style, resources=None) and Job 2 (DB87 style, resources with same shape)
        # MUST reuse the exact same warm sandbox_id!
        cand1 = tmp_path / "cand1.json"
        cand1.write_text(json.dumps({"peptide_11": "ACDEFGHIKLM"}), encoding="utf-8")
        out1 = tmp_path / "out1"
        out1.mkdir()
        rc1 = runner.run(
            "logical-scorer",
            [(cand1, "/input/candidate.json", True), (out1, "/output", False)],
            ["python3", "-c", grader_code, "/input/candidate.json", "/output/report.json"],
            30.0,
            {"OMP_NUM_THREADS": "1"},
            resources=None,
        )
        assert rc1 == 0
        rep1 = json.loads((out1 / "report.json").read_text(encoding="utf-8"))
        assert rep1["details"]["peptide"] == "ACDEFGHIKLM"
        assert rep1["details"]["dG_mdm2_kcal"] == -12.1
        assert rep1["details"]["omp"] == "1"
        assert len(created_sids) == 1
        warm_sid = created_sids[0]

        cand2 = tmp_path / "cand2.json"
        cand2.write_text(json.dumps({"peptide_11": "MLKIHGFEDCA"}), encoding="utf-8")
        out2 = tmp_path / "out2"
        out2.mkdir()
        rc2 = runner.run(
            "logical-scorer",
            [(cand2, "/input/candidate.json", True), (out2, "/output", False)],
            ["python3", "-c", grader_code, "/input/candidate.json", "/output/report.json"],
            30.0,
            {"OMP_NUM_THREADS": "2"},
            resources={"threads": 2, "memory_gb": 2},
        )
        assert rc2 == 0
        rep2 = json.loads((out2 / "report.json").read_text(encoding="utf-8"))
        assert rep2["details"]["peptide"] == "MLKIHGFEDCA"
        assert rep2["details"]["omp"] == "2"
        # Exact same warm sandbox_id AND container hostname reused!
        assert created_sids == [warm_sid]
        assert rep1["details"]["hostname"] == rep2["details"]["hostname"]
        assert pool.stats()["warm_hits"] == 1
        assert pool.stats()["bootstrapped"] == 1

        # Real Docker /dev/shm preflight rejects unrealistic shm_mb BEFORE grading (ambiguous=False).
        out_shm = tmp_path / "out_shm"
        out_shm.mkdir()
        with pytest.raises(ScorerInfraError, match="/dev/shm") as exc_shm:
            runner.run(
                "logical-scorer",
                [(cand1, "/input/candidate.json", True), (out_shm, "/output", False)],
                ["python3", "-c", grader_code, "/input/candidate.json", "/output/report.json"],
                30.0,
                {},
                resources={"threads": 2, "memory_gb": 2, "shm_mb": 999999},
            )
        assert exc_shm.value.ambiguous is False
        assert not (out_shm / "report.json").exists()

        # Legacy dev_d085 embedded shell path MUST automatically route to ephemeral!
        out_d085 = tmp_path / "out_d085"
        out_d085.mkdir()
        rc3 = runner.run(
            "logical-scorer",
            [(cand1, "/input/candidate.json", True), (out_d085, "/results", False)],
            [
                "sh",
                "-c",
                "python3 -c \"import json; d=json.load(open('/input/candidate.json')); "
                "open('/results/report.json','w').write(json.dumps({'status':'succeeded','p':d['peptide_11']}))\"",
            ],
            30.0,
            {},
        )
        assert rc3 == 0
        assert json.loads((out_d085 / "report.json").read_text(encoding="utf-8")) == {
            "status": "succeeded",
            "p": "ACDEFGHIKLM",
        }
        assert pool.stats()["ephemeral_fallbacks"] == 1
        assert len(created_sids) == 2 and created_sids[1] != warm_sid
    finally:
        pool.close()

    # Verify paired create/kill in ledger and ZERO surviving Docker containers!
    created, killed = _ledger_pairs(ledger)
    assert len(created) == 2 and sorted(created) == sorted(killed)
    for sid in created_sids:
        chk = subprocess.run(
            ["docker", "ps", "-q", "--no-trunc", "--filter", f"id={sid}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        assert not chk.stdout.strip(), f"container {sid} leaked after pool.close()"


def test_release_worker_destroying_blocks_until_kill_confirmed(tmp_path):
    """HIGH #1b: recycling a worker must keep its slot occupied until kill() completes."""
    kill_entered = threading.Event()
    allow_kill_finish = threading.Event()
    live_now = 0
    peak_live = 0
    live_lock = threading.Lock()

    class SlowKillProvider(_InProcessDaemonSandbox):
        def create(self, spec):
            nonlocal live_now, peak_live
            sid = super().create(spec)
            with live_lock:
                live_now += 1
                peak_live = max(peak_live, live_now)
            return sid

        def kill(self, sid):
            nonlocal live_now
            kill_entered.set()
            allow_kill_finish.wait(timeout=5.0)
            super().kill(sid)
            with live_lock:
                live_now -= 1

    deploy = _deploy_cfg(tmp_path / "ledger.jsonl", max_total=1)
    prov = SlowKillProvider(tmp_path)
    pool = WarmScorerPool(deploy, provider_factory=lambda n, d: prov, register_atexit=False)
    try:
        spec = SandboxSpec(image="img:v1", cpu=2, memory="4Gi", max_life_min=30)
        key = ("img:v1", 2, "4Gi", 0, None, None)
        w1 = pool.acquire_worker("delta", key, spec, min_remaining_sec=60.0)
        t_rel = threading.Thread(target=lambda: pool.release_worker(w1, destroy=True, reason="evicted_dirty"))
        t_rel.start()
        assert kill_entered.wait(timeout=3.0)

        w2_holder: list = []
        t_acq = threading.Thread(target=lambda: w2_holder.append(pool.acquire_worker("delta", key, spec, min_remaining_sec=60.0)))
        t_acq.start()
        time.sleep(0.15)
        # While w1 is still being killed, w2 MUST NOT have created a second sandbox.
        assert len(w2_holder) == 0
        assert peak_live == 1

        allow_kill_finish.set()
        t_rel.join(timeout=5.0)
        t_acq.join(timeout=5.0)
        assert len(w2_holder) == 1
        assert peak_live == 1
        pool.release_worker(w2_holder[0], destroy=False)
    finally:
        allow_kill_finish.set()
        pool.close()


def test_tunnel_stall_across_deadline_raises_ambiguous_infra_not_timeout(tmp_path):
    """HIGH #4: transport stall across controller deadline must raise ScorerInfraError(ambiguous=True), not TimeoutError."""
    from ldm_rl.cases.warm_scorer import _PostSendError, _WarmWorker

    deploy = _deploy_cfg(tmp_path / "ledger.jsonl", max_total=1, poll_wait_sec=0.05)
    prov = _InProcessDaemonSandbox(tmp_path)
    pool = WarmScorerPool(deploy, provider_factory=lambda n, d: prov, register_atexit=False)
    runner = WarmServiceScorerRunner(pool, deploy["sandbox"]["profiles"]["scorer"], "delta", deploy)

    class StalledClient:
        def __init__(self, mode: str):
            self.mode = mode
            self.calls = []

        def request(self, method, path, *, payload=None, raw_body=None, timeout=30.0):
            self.calls.append((method, path))
            if path == "/v1/jobs/poll" and self.mode == "stall":
                raise _PostSendError("tunnel stalled")
            if path.endswith("/cancel") and self.mode == "stall":
                raise _PostSendError("cancel tunnel stalled")
            if path.endswith("/cancel") and self.mode == "already_done":
                return 200, {"job_id": "j1", "cancelled": False, "state": "done"}
            if path == "/v1/jobs/poll" and self.mode == "already_done":
                return 200, {"jobs": {"j1": {"state": "done", "exit_code": 0, "timed_out": False, "output_files": {}}}}
            raise AssertionError(f"unexpected call: {method} {path}")

        def close(self):
            pass

    try:
        # Advance clock past deadline immediately after 1st transport error.
        w_stall = _WarmWorker("sid-1", "delta", ("img", 1, "1Gi", 0, None, None), prov, "http://x", "sec", StalledClient("stall"), 0.0, 0.0, 60)
        with pytest.raises(ScorerInfraError) as exc_info:
            runner._poll_until_terminal(w_stall, "j1", timeout_sec=-61.0)
        assert exc_info.value.ambiguous is True
        assert w_stall.dirty is True

        # If cancel sees job already finished cleanly, recover result instead of TimeoutError.
        w_done = _WarmWorker("sid-2", "delta", ("img", 1, "1Gi", 0, None, None), prov, "http://x", "sec", StalledClient("already_done"), 0.0, 0.0, 60)
        rec = runner._poll_until_terminal(w_done, "j1", timeout_sec=-61.0)
        assert rec["state"] == "done" and rec["exit_code"] == 0
    finally:
        pool.close()


def test_reap_idle_holds_cap_while_killing_expired_workers(tmp_path):
    """Sol R2 HIGH #1: reap_idle must keep expired workers in _destroying until kills complete."""
    kill_entered = threading.Event()
    allow_kill = threading.Event()
    live = 0
    peak = 0
    lk = threading.Lock()

    class SlowReapProvider(_InProcessDaemonSandbox):
        def create(self, spec):
            nonlocal live, peak
            sid = super().create(spec)
            with lk:
                live += 1
                peak = max(peak, live)
            return sid

        def kill(self, sid):
            nonlocal live
            kill_entered.set()
            allow_kill.wait(timeout=5.0)
            super().kill(sid)
            with lk:
                live -= 1

    clock = _FakeClock(1000.0)
    deploy = _deploy_cfg(tmp_path / "ledger.jsonl", max_total=1, idle_ttl_sec=10.0)
    prov = SlowReapProvider(tmp_path)
    pool = WarmScorerPool(deploy, provider_factory=lambda n, d: prov, clock=clock, register_atexit=False)
    try:
        spec = SandboxSpec(image="img:v1", cpu=2, memory="4Gi", max_life_min=30)
        key = ("img:v1", 2, "4Gi", 0, None, None)
        w1 = pool.acquire_worker("delta", key, spec, min_remaining_sec=60.0)
        pool.release_worker(w1, destroy=False)
        clock.advance(20.0)

        t_reap = threading.Thread(target=pool.reap_idle)
        t_reap.start()
        assert kill_entered.wait(timeout=3.0)

        w2_box: list = []
        t_acq = threading.Thread(target=lambda: w2_box.append(pool.acquire_worker("delta", key, spec, min_remaining_sec=60.0)))
        t_acq.start()
        time.sleep(0.15)
        assert len(w2_box) == 0
        assert peak == 1

        allow_kill.set()
        t_reap.join(timeout=5.0)
        t_acq.join(timeout=5.0)
        assert len(w2_box) == 1
        assert peak == 1
        pool.release_worker(w2_box[0], destroy=False)
    finally:
        allow_kill.set()
        pool.close()


def test_post_send_drop_retries_only_with_matching_boot_id_and_poll_survives_5_blips(tmp_path, monkeypatch):
    """Concurrency resilience: same boot_id + not_found proves never-received (safe retry); changed boot_id stays ambiguous; poll tolerates 5 blips."""
    from ldm_rl.cases.warm_scorer import _PostSendError, _WarmWorker

    monkeypatch.setattr("ldm_rl.cases.warm_scorer.time.sleep", lambda _: None)
    ledger = tmp_path / "boot-ledger.jsonl"
    deploy = _deploy_cfg(ledger, max_total=2)
    profile = deploy["sandbox"]["profiles"]["scorer"]
    grader = tmp_path / "boot_grader.py"
    grader.write_text(
        "import json, pathlib, sys\n"
        "pathlib.Path(sys.argv[2]).write_text(json.dumps({'status': 'succeeded', 'metrics': {'objective': 1.0}}))\n",
        encoding="utf-8",
    )

    # 1. POST /v1/jobs drops with _PostSendError before reaching daemon; poll with SAME boot_id confirms not_found -> retries cleanly and succeeds!
    class _RetryOnceClient:
        def __init__(self, base_url, secret):
            self.real = _DaemonHttpClient(base_url, secret)
            self.dropped_once = False
            self.post_calls = 0

        def request(self, method, path, payload=None, *, raw_body=None, timeout=30.0):
            if method == "POST" and path == "/v1/jobs":
                self.post_calls += 1
                if not self.dropped_once:
                    self.dropped_once = True
                    raise _PostSendError("stale keep-alive RemoteDisconnected")
            return self.real.request(method, path, payload, raw_body=raw_body, timeout=timeout)

        def close(self):
            self.real.close()

    backend = _InProcessDaemonSandbox(tmp_path / "sb_boot_ok")
    clients: list[_RetryOnceClient] = []

    def _mk_client(url, sec):
        c = _RetryOnceClient(url, sec)
        clients.append(c)
        return c

    pool = WarmScorerPool(deploy, provider_factory=lambda n, d: backend, client_factory=_mk_client, register_atexit=False)
    try:
        runner = WarmServiceScorerRunner(pool, profile, "delta", deploy, max_retries=2)
        cand = tmp_path / "cand_ok.json"
        cand.write_text('{"x": 1}\n', encoding="utf-8")
        out_dir = tmp_path / "out_ok"
        out_dir.mkdir()
        rc = runner.run(
            "logical-scorer",
            [(cand, "/input/candidate.json", True), (out_dir, "/output", False)],
            [sys.executable, str(grader), "/input/candidate.json", "/output/report.json"],
            30.0,
            {},
        )
        assert rc == 0
        assert clients[0].post_calls == 2
        assert len(backend.created_sids) == 1  # Same healthy warm sandbox reused!
    finally:
        pool.close()

    # 2. If boot_id CHANGED (daemon restarted) and poll returns not_found, NEVER replay -> ambiguous=True!
    class _RestartedClient:
        def request(self, method, path, payload=None, *, raw_body=None, timeout=30.0):
            if method == "GET" and path == "/v1/health":
                return 200, {"ok": True, "boot_id": "boot-old", "capabilities": {"shm_mb": 64, "tmp_exec": True}}
            if method == "POST" and path == "/v1/jobs":
                raise _PostSendError("connection reset after send")
            if method == "POST" and path == "/v1/jobs/poll":
                jid = payload["job_ids"][0]
                return 200, {"boot_id": "boot-new-after-crash", "jobs": {jid: {"state": "not_found"}}}
            raise AssertionError(f"unexpected {method} {path}")

        def close(self):
            pass

    backend2 = _InProcessDaemonSandbox(tmp_path / "sb_boot_diff")
    pool2 = WarmScorerPool(
        deploy,
        provider_factory=lambda n, d: backend2,
        client_factory=lambda u, s: _RestartedClient(),
        register_atexit=False,
    )
    try:
        runner2 = WarmServiceScorerRunner(pool2, profile, "delta", deploy, max_retries=2)
        cand2 = tmp_path / "cand_diff.json"
        cand2.write_text('{"x": 2}\n', encoding="utf-8")
        out2 = tmp_path / "out_diff"
        out2.mkdir()
        with pytest.raises(ScorerInfraError) as exc_info:
            runner2.run(
                "logical-scorer",
                [(cand2, "/input/candidate.json", True), (out2, "/output", False)],
                [sys.executable, str(grader), "/input/candidate.json", "/output/report.json"],
                30.0,
                {},
            )
        assert exc_info.value.ambiguous is True
        assert len(backend2.created_sids) == 1  # Refused to replay!
    finally:
        pool2.close()

    # 3. _poll_until_terminal survives 5 consecutive transient transport/503 blips and returns done on 6th attempt.
    class _FlakyPollClient:
        def __init__(self):
            self.n = 0

        def request(self, method, path, payload=None, *, raw_body=None, timeout=30.0):
            assert path == "/v1/jobs/poll"
            self.n += 1
            if self.n <= 3:
                raise _PostSendError(f"blip {self.n}")
            if self.n <= 5:
                return 503, {"error": "tunnel busy"}
            return 200, {"boot_id": "b1", "jobs": {"j-flaky": {"state": "done", "exit_code": 0, "timed_out": False, "output_files": {}}}}

        def close(self):
            pass

    pool3 = WarmScorerPool(deploy, provider_factory=lambda n, d: backend, register_atexit=False)
    try:
        runner3 = WarmServiceScorerRunner(pool3, profile, "delta", deploy)
        w = _WarmWorker("delta", ("img", 1, "1Gi", 0, None, None), "sid-f", backend, "http://x", "sec", _FlakyPollClient(), 0.0, 0.0, 60, boot_id="b1")
        job = runner3._poll_until_terminal(w, "j-flaky", timeout_sec=60.0)
        assert job["state"] == "done" and job["exit_code"] == 0
    finally:
        pool3.close()


def test_long_timeout_bootstrap_retries_warm_instead_of_ephemeral_fallback(tmp_path, monkeypatch):
    """P0-1: when seconds > fallback_ephemeral_max_timeout_sec, retry warm bootstrap instead of ephemeral fallback."""
    from ldm_rl.cases import warm_scorer as ws

    delay_calls = []
    monkeypatch.setattr(ws, "_bootstrap_retry_delay", lambda attempt: delay_calls.append(attempt) or 0.0)

    cand = tmp_path / "cand.json"
    cand.write_text('{"x": 1}\n', encoding="utf-8")
    grader = tmp_path / "grader.py"
    grader.write_text("import sys; sys.exit(0)\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()

    ledger = tmp_path / "ledger.jsonl"
    deploy = _deploy_cfg(ledger, max_total=2)
    profile = deploy["sandbox"]["profiles"]["scorer"]
    backend = _InProcessDaemonSandbox(tmp_path / "sb_long")
    pool = WarmScorerPool(deploy, provider_factory=lambda n, d: backend, register_atexit=False)
    try:
        runner = WarmServiceScorerRunner(pool, profile, "p", deploy, max_retries=2)
        ephemeral_calls = []
        monkeypatch.setattr(runner, "_run_ephemeral", lambda *a, **kw: ephemeral_calls.append(1) or 0)

        # Always fail warm bootstrap -> must retry max_retries times and NEVER fall back to ephemeral when seconds > 120.
        orig_acquire = pool.acquire_worker
        acquire_calls = [0]

        def fail_acquire(*a, **kw):
            acquire_calls[0] += 1
            raise ws._WarmBootstrapError("empty sandbox_id", fallback_ephemeral=True)

        monkeypatch.setattr(pool, "acquire_worker", fail_acquire)
        with pytest.raises(ScorerInfraError, match="ephemeral fallback disabled") as exc_info:
            runner.run(
                "logical-scorer:v1",
                [(cand, "/input/candidate.json", True), (out, "/output", False)],
                [sys.executable, str(grader), "/input/candidate.json", "/output/report.json"],
                180.0,
                {},
            )
        assert exc_info.value.ambiguous is False
        assert acquire_calls[0] == 3
        assert delay_calls == [0, 1]
        assert ephemeral_calls == []

        # Short timeout (<= 120s) still falls back to ephemeral immediately.
        acquire_calls[0] = 0
        delay_calls.clear()
        rc = runner.run(
            "logical-scorer:v1",
            [(cand, "/input/candidate.json", True), (out, "/output", False)],
            [sys.executable, str(grader), "/input/candidate.json", "/output/report.json"],
            30.0,
            {},
        )
        assert rc == 0
        assert acquire_calls[0] == 1
        assert ephemeral_calls == [1]
        assert delay_calls == []

        # Succeeding on attempt 2 recovers cleanly on warm without ephemeral fallback.
        monkeypatch.setattr(
            pool,
            "acquire_worker",
            lambda *a, **kw: (_ for _ in ()).throw(ws._WarmBootstrapError("blip", fallback_ephemeral=True))
            if (acquire_calls.__setitem__(0, acquire_calls[0] + 1) or acquire_calls[0] == 1)
            else orig_acquire(*a, **kw),
        )
        acquire_calls[0] = 0
        ephemeral_calls.clear()
        delay_calls.clear()
        rc2 = runner.run(
            "logical-scorer:v1",
            [(cand, "/input/candidate.json", True), (out, "/output", False)],
            [sys.executable, str(grader), "/input/candidate.json", "/output/report.json"],
            180.0,
            {},
        )
        assert rc2 == 0
        assert acquire_calls[0] == 2
        assert delay_calls == [0]
        assert ephemeral_calls == []
    finally:
        pool.close()


def test_warm_scorer_skips_create_for_offline_docker_and_loads_no_env(tmp_path, monkeypatch):
    from ldm_rl.cases.warm_scorer import _WarmBootstrapError
    from ldm_rl.sandbox.docker import DockerSandbox

    calls = []
    monkeypatch.setattr(DockerSandbox, "create", lambda self, spec: (calls.append(spec), "never")[1])
    missing_tok = tmp_path / "missing.token"
    deploy = {
        "sandbox": {
            "scorer_profile": "docker-scorer",
            "providers": {
                "docker": {
                    "type": "docker",
                    "env_from_file": {"BIO_TOOL_GATEWAY_TOKEN": str(missing_tok)},
                }
            },
            "profiles": {"docker-scorer": {"provider": "docker", "cpu": 2, "memory": "2Gi"}},
        }
    }
    pool = WarmScorerPool(deploy, register_atexit=False)
    try:
        spec = SandboxSpec("img", 2, "2Gi", key="k1")
        with pytest.raises(_WarmBootstrapError) as exc_info:
            pool._bootstrap_worker("docker", ("img", 2, "2Gi", 0, None, None), spec)
        assert exc_info.value.fallback_ephemeral is True
        assert exc_info.value.immediate_fallback is True
        assert "network='none'" in str(exc_info.value)
        assert calls == []

        # Even with seconds > fallback_ephemeral_max_timeout_sec (180 > 120), offline Docker falls back immediately with 0 creates and 0 sleeps.
        eph_calls = []
        runner = WarmServiceScorerRunner(pool, {"provider": "docker", "cpu": 2, "memory": "2Gi"}, "docker", deploy)
        monkeypatch.setattr(runner, "_run_ephemeral", lambda *a, **kw: eph_calls.append(1) or 0)
        cand = tmp_path / "c.json"
        cand.write_text("{}\n", encoding="utf-8")
        out = tmp_path / "o"
        out.mkdir()
        rc = runner.run("img", [(cand, "/in/c.json", True), (out, "/out", False)], ["python3", "/g.py", "/in/c.json", "/out/r.json"], 180.0, {})
        assert rc == 0 and eph_calls == [1] and calls == []
    finally:
        pool.close()
