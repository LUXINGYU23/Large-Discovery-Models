"""Concurrency resilience and fault-isolation tests for normalize, scheduler, and SQLite index."""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from ldm_rl.index import SqliteIndex, SqliteQueue, Task
from ldm_rl.normalize import classify_call, normalize_responses
from ldm_rl.normalize import replay as replay_mod
from ldm_rl.scheduler.backend import TaskResult
from ldm_rl.scheduler.loop import Scheduler


def _valid_openai_sse(path):
    events = [
        {"type": "response.output_item.added", "output_index": 0,
         "item": {"id": "msg_1", "type": "message", "role": "assistant", "status": "in_progress", "content": []}},
        {"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": "ok"},
        {"type": "response.output_item.done", "output_index": 0,
         "item": {"id": "msg_1", "type": "message", "role": "assistant", "status": "completed",
                  "content": [{"type": "output_text", "text": "ok"}]}},
        {"type": "response.completed",
         "response": {"id": "resp_1", "status": "completed", "model": "fake",
                      "output": [{"id": "msg_1", "type": "message", "role": "assistant", "status": "completed",
                                  "content": [{"type": "output_text", "text": "ok"}]}],
                      "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}}},
    ]
    path.write_text("".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events), encoding="utf-8")


def test_normalize_isolates_corrupt_and_missing_items_within_batch(tmp_path):
    good = tmp_path / "good.sse"
    _valid_openai_sse(good)
    bad_gz = tmp_path / "bad.gz"
    bad_gz.write_bytes(b"\x1f\x8b\x08\x00corrupt-gzip-bytes")
    missing = tmp_path / "missing.sse"

    out = normalize_responses([
        {"id": "good", "api": "openai-responses", "model": "fake", "context_window": 32000,
         "status": 200, "content_type": "text/event-stream", "response_path": str(good)},
        {"id": "bad_gz", "api": "openai-responses", "model": "fake", "context_window": 32000,
         "status": 200, "content_type": "text/event-stream", "response_path": str(bad_gz)},
        {"id": "missing", "api": "openai-responses", "model": "fake", "context_window": 32000,
         "status": 200, "content_type": "text/event-stream", "response_path": str(missing)},
    ])

    assert out["good"]["message"]["stopReason"] == "stop"
    assert classify_call({"outcome": "ok"}, out["good"]["message"], out["good"]["overflow"]) == "completed"
    for item in ("bad_gz", "missing"):
        assert out[item]["message"] is None
        assert classify_call({"outcome": "ok"}, out[item]["message"], out[item]["overflow"],
                             replay_error=out[item]["replay_error"]) == "replay_error"

    # Worker must remain alive and healthy for subsequent calls.
    out2 = normalize_responses([
        {"id": "after", "api": "openai-responses", "model": "fake", "context_window": 32000,
         "status": 200, "content_type": "text/event-stream", "response_path": str(good)},
    ])
    assert out2["after"]["message"]["stopReason"] == "stop"


def test_normalize_timeout_kills_hung_worker_and_recovers(tmp_path, monkeypatch):
    good = tmp_path / "good.sse"
    _valid_openai_sse(good)
    hang_script = tmp_path / "hang.mjs"
    hang_script.write_text(
        'import readline from "node:readline";\n'
        'for await (const _ of readline.createInterface({ input: process.stdin })) { await new Promise(() => {}); }\n',
        encoding="utf-8",
    )

    real_script = replay_mod._SCRIPT
    replay_mod._close_worker(force=True)
    monkeypatch.setattr(replay_mod, "_SCRIPT", hang_script)
    with pytest.raises(TimeoutError):
        normalize_responses([{"id": "h", "response_path": str(good)}], timeout_sec=0.2)
    assert replay_mod._WORKER is None

    monkeypatch.setattr(replay_mod, "_SCRIPT", real_script)
    recovered = normalize_responses([
        {"id": "ok", "api": "openai-responses", "model": "fake", "context_window": 32000,
         "status": 200, "content_type": "text/event-stream", "response_path": str(good)},
    ])
    assert recovered["ok"]["message"]["stopReason"] == "stop"


def test_normalize_concurrent_threads_and_stale_worker_recovery(tmp_path):
    good = tmp_path / "good.sse"
    _valid_openai_sse(good)
    # Prime worker, then kill it externally to verify transparent 1-shot retry.
    normalize_responses([{"id": "prime", "api": "openai-responses", "model": "fake", "context_window": 32000,
                          "status": 200, "content_type": "text/event-stream", "response_path": str(good)}])
    assert replay_mod._WORKER is not None
    replay_mod._WORKER[1].kill()
    replay_mod._WORKER[1].wait()

    def call(i):
        res = normalize_responses([
            {"id": i, "api": "openai-responses", "model": "fake", "context_window": 32000,
             "status": 200, "content_type": "text/event-stream", "response_path": str(good)},
        ])
        return res[i]["message"]["stopReason"]

    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(call, range(24)))
    assert results == ["stop"] * 24


def test_scheduler_survives_transient_gateway_status_errors(tmp_path):
    queue = SqliteQueue(tmp_path / "index.sqlite")
    queue.put([
        Task(f"episode:r/s/g/p{i}-a0", "episode", "r", "p", {"spec": {"attempt": 0}})
        for i in range(4)
    ])

    class Backend:
        slots = lambda self: {"episode": 4, "campaign": 0, "close": 0}
        run = lambda self, task, ctx: TaskResult(task.task_id, "done", {"status": "ok", "failure": None})

    calls = {"n": 0}

    def flaky_gateway():
        calls["n"] += 1
        if calls["n"] <= 3:
            raise ConnectionError("gateway temporarily unavailable")
        return {"providers": {"p": {}}}

    ctx = SimpleNamespace(
        data_root=tmp_path,
        providers={"p": SimpleNamespace(limits={"max_inflight": 4})},
        deploy={"scheduler": {"duty_cycle": 1, "lease_sec": 30, "heartbeat_sec": 5, "retry_backoff_sec": 0, "poll_sec": 0.02}},
    )
    Scheduler(queue, Backend(), ctx, flaky_gateway, worker_id="w1").run("r")
    assert calls["n"] >= 4
    assert all(t.state == "done" for t in queue.list("r"))


def test_scheduler_isolates_single_lost_lease_without_aborting_siblings(tmp_path):
    queue = SqliteQueue(tmp_path / "index.sqlite")
    queue.put([
        Task(f"episode:r/s/g/p{i}-a0", "episode", "r", "p", {"spec": {"attempt": 0}})
        for i in range(4)
    ])
    started = threading.Event()
    release_t0 = threading.Event()
    stolen = {"done": False}

    class Backend:
        slots = lambda self: {"episode": 4, "campaign": 0, "close": 0}

        def run(self, task, ctx):
            if task.task_id.endswith("p0-a0"):
                started.set()
                release_t0.wait(timeout=5)
                return TaskResult(task.task_id, "done", {"status": "ok", "failure": None})
            started.wait(timeout=5)
            time.sleep(0.08)
            return TaskResult(task.task_id, "done", {"status": "ok", "failure": None})

    orig_hb = queue.heartbeat

    def hijack_once(task_id, worker_id, lease_sec):
        if task_id.endswith("p0-a0") and not stolen["done"]:
            stolen["done"] = True
            # Simulate another worker taking over and completing p0-a0 after lease loss.
            with queue.index.connect() as conn:
                conn.execute("UPDATE tasks SET state='done', lease_owner=NULL, lease_until=NULL, result='{\"status\":\"ok\"}' WHERE task_id=?", (task_id,))
            release_t0.set()
            return False
        return orig_hb(task_id, worker_id, lease_sec)

    queue.heartbeat = hijack_once
    ctx = SimpleNamespace(
        data_root=tmp_path,
        providers={"p": SimpleNamespace(limits={"max_inflight": 4})},
        deploy={"scheduler": {"duty_cycle": 1, "lease_sec": 30, "heartbeat_sec": 0.03, "retry_backoff_sec": 0, "poll_sec": 0.01}},
    )
    Scheduler(queue, Backend(), ctx, lambda: {"providers": {"p": {}}}, worker_id="w1").run("r")
    assert stolen["done"] is True
    assert all(t.state == "done" for t in queue.list("r"))


def test_sqlite_index_high_concurrency_closes_connections_cleanly(tmp_path):
    idx = SqliteIndex(tmp_path / "concurrent.sqlite")

    def worker(w):
        for i in range(25):
            idx.upsert("snapshots", [{"snapshot_id": f"c/r/{w}-{i}", "case_id": "c", "round": i, "gp_available": 1, "remaining_evaluations": 10}])
            rows = idx.query("snapshots", {"snapshot_id": f"c/r/{w}-{i}"})
            assert len(rows) == 1

    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(worker, range(12)))
    assert len(idx.query("snapshots")) == 300


def test_accepted_episode_with_corrupt_capture_is_infra_failure(tmp_path):
    from ldm_rl.episode.status import classify
    proxy = tmp_path / "raw/proxy"
    proxy.mkdir(parents=True)
    (proxy / "1.response.bin").write_bytes(b"\x1f\x8b\x08\x00corrupt")
    (proxy / "index.jsonl").write_text(json.dumps({"seq": 1, "api": "openai-responses", "model": "fake", "status": 200, "outcome": "ok"}) + "\n")
    submission = tmp_path / "raw/agent/submission"
    submission.mkdir(parents=True)
    (submission / "submission.json").write_text("[]")
    assert classify(tmp_path) == ("infra_failure", "normalize_error")
    assert classify(tmp_path, call_results={1: "replay_error"}) == ("infra_failure", "normalize_error")
    assert classify(tmp_path, call_results={1: "provider_error"}) == ("ok", None)


def test_normalize_timeout_includes_blocked_input(tmp_path, monkeypatch):
    script = tmp_path / "wedged.mjs"
    script.write_text("setInterval(() => {}, 1000);\n")
    replay_mod._close_worker(force=True)
    monkeypatch.setattr(replay_mod, "_SCRIPT", script)
    start = time.monotonic()
    with pytest.raises(TimeoutError):
        normalize_responses([{"id": "x", "data": "x" * 600000}], timeout_sec=0.2)
    assert time.monotonic() - start < 2


def test_upsert_preserves_order_for_different_columns(tmp_path):
    idx = SqliteIndex(tmp_path / "index.sqlite")
    idx.upsert("rewards", [{"episode_id": "e", "type": "t", "value": 1},
                           {"episode_id": "e", "type": "t", "value": 2, "seed": 42},
                           {"episode_id": "e", "type": "t", "value": 3}])
    assert idx.query("rewards")[0]["value"] == 3


def test_deep_tree_linear_aggregation():
    from ldm_rl.tts.tree_weights import call_weights, share_counts
    n = 2000
    nodes = [{"node_id": f"n{i}", "parent_node_id": f"n{i-1}" if i else None} for i in range(n)]
    nodes += [{"node_id": f"s{i}", "parent_node_id": f"n{i}"} for i in range(n)]
    calls = [{"node_id": f"n{i}", "call_id": f"c{i}"} for i in range(n)]
    leaves = [f"s{i}" for i in range(n)]
    weights = {f"s{i}": float(i) for i in range(n)}
    start = time.monotonic()
    counts, averages = share_counts(nodes, calls, leaves), call_weights(nodes, calls, leaves, weights)
    assert time.monotonic() - start < 3
    for i in range(n):
        assert counts[f"c{i}"] == n - i
        assert averages[f"c{i}"] == pytest.approx((i + n - 1) / 2)


def test_expired_execution_is_excluded_and_cannot_finish_replacement(tmp_path):
    queue = SqliteQueue(tmp_path / "index.sqlite")
    queue.put([Task("episode:r/one", "episode", "r", "p", {})])
    started, release, cancelled = threading.Event(), threading.Event(), threading.Event()
    calls = []

    class Backend:
        slots = lambda self: {"episode": 2, "campaign": 0, "close": 0}

        def run(self, task, ctx):
            calls.append(task.lease_owner)
            started.set()
            release.wait(timeout=5)
            return TaskResult(task.task_id, "done", {"status": "old"})

        def cancel(self, task_id):
            cancelled.set()

    ctx = SimpleNamespace(data_root=tmp_path, providers={"p": SimpleNamespace(limits={"max_inflight": 2})},
                          deploy={"scheduler": {"duty_cycle": 1, "lease_sec": 0.12, "heartbeat_sec": 0.3,
                                                "retry_backoff_sec": 0, "poll_sec": 0.01}})
    scheduler = Scheduler(queue, Backend(), ctx, lambda: {"providers": {"p": {}}}, worker_id="w")
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(scheduler.run, "r")
        try:
            assert started.wait(2)
            time.sleep(0.18)
            assert len(calls) == 1
            replacement = queue.lease("replacement", {"episode": 1}, {"p": 1}, 5)[0]
            assert replacement.lease_owner != calls[0]
            assert cancelled.wait(2)
            release.set()
            time.sleep(0.15)
            current = queue.list("r")[0]
            assert current.state == "leased" and current.lease_owner == "replacement"
            assert len(calls) == 1
            queue.finish(replacement.task_id, "replacement", "done", {"status": "replacement"})
            future.result(timeout=3)
            assert queue.list("r")[0].result == {"status": "replacement"}
        finally:
            release.set()


def test_episode_lock_prevents_concurrent_replacement(tmp_path, monkeypatch):
    import importlib
    module = importlib.import_module("ldm_rl.episode.run_episode")
    out = tmp_path / "episode"
    out.mkdir()
    (out / "live").write_text("active")
    started, release = threading.Event(), threading.Event()
    monkeypatch.setattr(module, "episode_dir", lambda root, spec: out)

    def held(*args):
        started.set()
        release.wait(timeout=5)
        return "done"

    monkeypatch.setattr(module, "_run_episode_locked", held)
    ctx = SimpleNamespace(data_root=tmp_path)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(module.run_episode, None, None, None, ctx)
        try:
            assert started.wait(2)
            with pytest.raises(RuntimeError, match="episode already running"):
                module.run_episode(None, None, None, ctx)
            assert (out / "live").read_text() == "active"
            assert not list(tmp_path.glob("episode.interrupted-*"))
        finally:
            release.set()
        assert future.result(timeout=2) == "done"


def test_corrupt_capture_with_submission_does_not_block_healthy_sibling(tmp_path):
    from ldm_rl.cli import _episodes
    from ldm_rl.episode.status import classify

    run_id, snap_id, group_id = "r1", "c/s", "g0"
    group_dir = tmp_path / "episodes" / run_id / snap_id / group_id

    # Path 0: non-empty submission on disk, but corrupt HTTP 200 gzip -> normalize_error (empty admission).
    p0 = group_dir / "p0-a0"
    (p0 / "raw/proxy").mkdir(parents=True)
    (p0 / "raw/agent/submission/files").mkdir(parents=True)
    (p0 / "raw/proxy/1.response.bin").write_bytes(b"\x1f\x8b\x08\x00corrupt-gzip")
    (p0 / "raw/proxy/index.jsonl").write_text(json.dumps({
        "seq": 1, "api": "openai-responses", "model": "fake", "status": 200, "outcome": "ok",
    }) + "\n")
    (p0 / "raw/agent/submission/files/0.json").write_text('{"x": 1}')
    (p0 / "raw/agent/submission/submission.json").write_text(json.dumps([{"relative_path": "0.json", "file": "files/0.json"}]))
    assert classify(p0, context_window=32000) == ("infra_failure", "normalize_error")
    (p0 / "spec.json").write_text(json.dumps({"path_idx": 0, "attempt": 0, "rollout_id": "ro0"}))
    (p0 / "record.json").write_text(json.dumps({
        "episode_id": f"episodes/{run_id}/{snap_id}/{group_id}/p0-a0",
        "status": "infra_failure", "failure": "normalize_error", "submission": None, "admission": [],
    }))

    # Path 1: healthy sibling with one admitted candidate.
    p1 = group_dir / "p1-a0"
    (p1 / "raw/agent/submission/files").mkdir(parents=True)
    (p1 / "raw/agent/submission/files/0.json").write_text('{"x": 2}')
    (p1 / "raw/agent/submission/submission.json").write_text(json.dumps([{"relative_path": "0.json", "file": "files/0.json"}]))
    (p1 / "spec.json").write_text(json.dumps({"path_idx": 1, "attempt": 0, "rollout_id": "ro1"}))
    (p1 / "record.json").write_text(json.dumps({
        "episode_id": f"episodes/{run_id}/{snap_id}/{group_id}/p1-a0",
        "status": "ok", "failure": None, "submission": ["0.json"],
        "admission": [{"canonical_id": "cid1", "reason": None}],
    }))

    import numpy as np
    adapter = SimpleNamespace(encode=lambda paths: np.asarray([[1.0]]))
    episodes, files, ready = _episodes(tmp_path, run_id, snap_id, group_id, adapter, m=2)
    assert ready is True
    assert len(episodes) == 2
    assert episodes[0]["features_by_canonical_id"] == {}
    assert episodes[1]["features_by_canonical_id"] == {"cid1": [1.0]}
    assert "cid1" in files


def test_rebuild_calls_refuses_to_overwrite_on_replay_error(tmp_path, monkeypatch):
    from ldm_rl import cli as cli_mod
    from ldm_rl.providers.config import ModelSpec, ProviderConfig

    ep = tmp_path / "episodes/r1/c/s/g/p0-a0"
    (ep / "raw/proxy").mkdir(parents=True)
    _valid_openai_sse(ep / "raw/proxy/1.response.bin")
    (ep / "raw/proxy/1.request.json").write_text(json.dumps({"input": [{"role": "user", "content": "hi"}]}))
    (ep / "raw/proxy/2.response.bin").write_bytes(b"\x1f\x8b\x08\x00corrupt-gzip")
    (ep / "raw/proxy/2.request.json").write_text(json.dumps({"input": [{"role": "user", "content": "next"}]}))
    (ep / "raw/proxy/index.jsonl").write_text(
        json.dumps({"seq": 1, "status": 200, "outcome": "ok", "t_start": "2026-01-01T00:00:00+00:00", "t_end": "2026-01-01T00:00:01+00:00"}) + "\n"
        + json.dumps({"seq": 2, "status": 200, "outcome": "ok", "t_start": "2026-01-01T00:00:02+00:00", "t_end": "2026-01-01T00:00:03+00:00"}) + "\n"
    )
    original_calls = '{"call_id":"ep:1"}\n{"call_id":"ep:2"}\n'
    (ep / "calls.jsonl").write_text(original_calls)
    (ep / "spec.json").write_text(json.dumps({"endpoint": {"provider": "test", "model": "fake"}, "rollout_id": "ro0"}))
    (ep / "record.json").write_text(json.dumps({"episode_id": "episodes/r1/c/s/g/p0-a0", "status": "ok"}))

    model = ModelSpec("fake", 32000, 128, "high", "plaintext", {}, {})
    provider = ProviderConfig("test", "openai-responses", "http://u/v1", "none", None, {}, {}, "max_output_tokens", {"fake": model})
    uploads = []
    ctx = SimpleNamespace(
        data_root=tmp_path,
        providers={"test": provider},
        storage=SimpleNamespace(put_tree=lambda *a, **kw: uploads.append((a, kw))),
    )
    monkeypatch.setattr("ldm_rl.scheduler.runtime.open_deployment", lambda deploy: (ctx, None))
    with pytest.raises(RuntimeError, match="replay_error"):
        cli_mod.main(["rebuild-calls", "--deploy", "unused", str(ep)])
    assert (ep / "calls.jsonl").read_text() == original_calls
    assert not uploads


def test_missing_capture_fails_gate_and_remote_proxy_is_pulled_from_storage(tmp_path, monkeypatch):
    import importlib

    from ldm_rl.episode.spec import EpisodeSpec, ModelEndpoint, episode_dir
    from ldm_rl.episode.status import classify
    from ldm_rl.providers.config import ModelSpec, ProviderConfig
    from ldm_rl.storage import LocalStorage

    # 1. Missing capture index with valid submission must NOT pass as ok.
    ep = tmp_path / "missing_cap"
    (ep / "raw/agent/submission/files").mkdir(parents=True)
    (ep / "raw/agent/submission/files/0.json").write_text("{}")
    (ep / "raw/agent/submission/submission.json").write_text(json.dumps([{"file": "files/0.json"}]))
    assert classify(ep) == ("infra_failure", "missing_capture")

    # 2. Remote gateway upload to shared storage is pulled into worker proxy dir before classification.
    run_mod = importlib.import_module("ldm_rl.episode.run_episode")
    worker_root, gw_root, storage_root = tmp_path / "worker", tmp_path / "gw", tmp_path / "shared_store"
    storage = LocalStorage(storage_root)
    model = ModelSpec("fake", 32000, 128, "off", "plaintext", {}, {})
    provider = ProviderConfig("test", "openai-responses", "http://u/v1", "none", None, {}, {}, "max_output_tokens", {"fake": model})
    profile = tmp_path / "profile"
    profile.mkdir()
    (profile / "profile.yaml").write_text('version: "v1"\n')
    (worker_root / "snapshots/case/s/r0/visible").mkdir(parents=True)
    (worker_root / "snapshots/case/s/r0/visible/history.json").write_text('{"observations": []}')
    spec = EpisodeSpec("run", "case/s/r0", ModelEndpoint("test", "fake", "http://gw"), 0, "g", 0)
    out = episode_dir(worker_root, spec)
    proxy_prefix = (out / "raw/proxy").relative_to(worker_root).as_posix()

    def fake_close(*args):
        gw_proxy = gw_root / proxy_prefix
        gw_proxy.mkdir(parents=True, exist_ok=True)
        _valid_openai_sse(gw_proxy / "1.response.bin")
        (gw_proxy / "1.request.json").write_text(json.dumps({"input": "hi"}))
        (gw_proxy / "index.jsonl").write_text(json.dumps({
            "seq": 1, "api": "openai-responses", "model": "fake", "status": 200, "outcome": "ok",
            "t_start": "2026-01-01T00:00:00+00:00", "t_end": "2026-01-01T00:00:01+00:00",
        }) + "\n")
        storage.put_tree(proxy_prefix, gw_proxy)
        return {"calls": 1, "attempts": 1, "queue_wait_sec": 0.0}

    class FakeRunner:
        def run(self, *, out, **kwargs):
            sub = out / "raw/agent/submission"
            (sub / "files").mkdir(parents=True)
            (sub / "files/0.json").write_text("{}")
            (sub / "submission.json").write_text(json.dumps([{"relative_path": "0.json", "file": "files/0.json"}]))
            return SimpleNamespace(wall_sec=0.1, pi_version="0.85.1", runner="fake", environment={}, failure_detail=None)

    from ldm_rl.cases.adapter import CaseAdapter
    monkeypatch.setattr(run_mod, "_register", lambda *a: ("r1", "http://gw/r/r1", "gw"))
    monkeypatch.setattr(run_mod, "_close", fake_close)
    monkeypatch.setattr(run_mod, "build_episode_runner", lambda *a: FakeRunner())
    monkeypatch.setattr(CaseAdapter, "__init__", lambda self, case: None)
    monkeypatch.setattr(CaseAdapter, "admit", lambda *a: [{"canonical_id": "c1", "reason": None}])
    ctx = SimpleNamespace(data_root=worker_root, providers={"test": provider}, deploy={},
                          storage=storage, index=SimpleNamespace(upsert=lambda *a: None))
    rec = run_mod.run_episode(spec, SimpleNamespace(version="1", case_id="case"), profile, ctx)
    assert rec.status == "ok" and rec.usage["calls"] == 1


def test_episode_busy_releases_instead_of_failing_and_gateway_fences_active_route(tmp_path):
    import asyncio

    from aiohttp.test_utils import TestClient, TestServer

    from ldm_rl.gateway.server import create_app
    from ldm_rl.providers.config import ModelSpec, ProviderConfig

    # 1. Scheduler releases an episode returning status="pending" (e.g. EpisodeBusyError) instead of failing.
    queue = SqliteQueue(tmp_path / "index.sqlite")
    queue.put([Task("episode:r/p0-a0", "episode", "r", "p", {})])
    attempts = {"n": 0}

    class BusyOnceBackend:
        slots = lambda self: {"episode": 1, "campaign": 0, "close": 0}

        def run(self, task, ctx):
            attempts["n"] += 1
            if attempts["n"] == 1:
                return TaskResult(task.task_id, "done", {"status": "pending", "failure": "episode_busy"})
            return TaskResult(task.task_id, "done", {"status": "ok", "failure": None})

    ctx = SimpleNamespace(data_root=tmp_path, providers={"p": SimpleNamespace(limits={"max_inflight": 1})},
                          deploy={"scheduler": {"duty_cycle": 1, "lease_sec": 10, "heartbeat_sec": 5,
                                                "retry_backoff_sec": 0, "poll_sec": 0.01}})
    Scheduler(queue, BusyOnceBackend(), ctx, lambda: {"providers": {"p": {}}}, worker_id="wb").run("r")
    assert attempts["n"] == 2
    assert queue.list("r")[0].state == "done" and queue.list("r")[0].result["status"] == "ok"

    # 2. Gateway blocks a second worker from opening a duplicate episode route while the first route is fresh.
    async def check_gateway():
        model = ModelSpec("fake", 32000, 128, "off", "plaintext", {}, {})
        provider = ProviderConfig("test", "openai-responses", "http://u/v1", "none", None, {}, {}, "max_output_tokens", {"fake": model})
        app = create_app({"test": provider}, tmp_path / "gw_data", tmp_path / "gw_state", "http://gw")
        async with TestClient(TestServer(app)) as client:
            base = {"provider": "test", "model": "fake", "record_prefix": "episodes/r/p0/raw/proxy", "record": "full",
                    "lease_sec": 30.0, "tags": {"run_id": "r", "kind": "episode", "task_id": "episode:r/p0"}}
            r1 = await client.post("/_routes", json={**base, "route": "ep-a"})
            assert r1.status == 201
            r2 = await client.post("/_routes", json={**base, "route": "ep-b"})
            assert r2.status == 409
            d1 = await client.delete("/_routes/ep-a")
            assert d1.status == 200
            r3 = await client.post("/_routes", json={**base, "route": "ep-b"})
            assert r3.status == 201

    asyncio.run(check_gateway())


def test_qei_exact_duplicate_feature_fixed_draw_parity():
    import numpy as np

    from ldm_rl.reward.qei import qei

    # Duplicate rows in a 2x2 all-ones covariance with draw [1, 0] must preserve exact eigh value (0.0).
    val = qei([0.0, 0.0], [[1.0, 1.0], [1.0, 1.0]], incumbent=0.0, z=np.array([[1.0, 0.0]]))
    assert val == pytest.approx(0.0, abs=1e-12)
    # Correlated distinct features with draw [1, 0] preserve exact eigh value (0.5).
    val_corr = qei([0.0, 0.0], [[1.0, 0.5], [0.5, 1.0]], incumbent=0.0, z=np.array([[1.0, 0.0]]))
    assert val_corr == pytest.approx(0.5, abs=1e-12)


def test_r2_capture_loss_rebuild_and_no_submission_status(tmp_path, monkeypatch):
    from ldm_rl import cli as cli_mod
    from ldm_rl.episode.status import classify
    from ldm_rl.providers.config import ModelSpec, ProviderConfig

    # 1. No submission + finished runner + 1/2 captured calls -> infra_failure/missing_capture (not policy_failure).
    ep_ns = tmp_path / "no_sub"
    (ep_ns / "raw/proxy").mkdir(parents=True)
    (ep_ns / "raw/exec.json").write_text(json.dumps({"exception_type": None, "finished": True}))
    _valid_openai_sse(ep_ns / "raw/proxy/1.response.bin")
    (ep_ns / "raw/proxy/index.jsonl").write_text(json.dumps({
        "seq": 1, "api": "openai-responses", "model": "fake", "status": 200, "outcome": "ok",
    }) + "\n")
    assert classify(ep_ns, context_window=32000, expected_calls=2) == ("infra_failure", "missing_capture")

    # 2. rebuild-calls refuses to overwrite a 2-call record when index.jsonl has only 1 row.
    ep = tmp_path / "episodes/r1/c/s/g/p0-a0"
    (ep / "raw/proxy").mkdir(parents=True)
    _valid_openai_sse(ep / "raw/proxy/1.response.bin")
    (ep / "raw/proxy/1.request.json").write_text(json.dumps({"input": [{"role": "user", "content": "hi"}]}))
    (ep / "raw/proxy/index.jsonl").write_text(json.dumps({
        "seq": 1, "status": 200, "outcome": "ok",
        "t_start": "2026-01-01T00:00:00+00:00", "t_end": "2026-01-01T00:00:01+00:00",
    }) + "\n")
    original = '{"call_id":"ep:1"}\n{"call_id":"ep:2"}\n'
    (ep / "calls.jsonl").write_text(original)
    (ep / "spec.json").write_text(json.dumps({"endpoint": {"provider": "test", "model": "fake"}, "rollout_id": "ro0"}))
    (ep / "record.json").write_text(json.dumps({"episode_id": "episodes/r1/c/s/g/p0-a0", "status": "ok", "usage": {"calls": 2}}))

    model = ModelSpec("fake", 32000, 128, "high", "plaintext", {}, {})
    provider = ProviderConfig("test", "openai-responses", "http://u/v1", "none", None, {}, {}, "max_output_tokens", {"fake": model})
    uploads = []
    ctx = SimpleNamespace(data_root=tmp_path, providers={"test": provider},
                          storage=SimpleNamespace(put_tree=lambda *a, **kw: uploads.append(a)))
    monkeypatch.setattr("ldm_rl.scheduler.runtime.open_deployment", lambda deploy: (ctx, None))
    with pytest.raises(RuntimeError, match="expected 2 proxy entries"):
        cli_mod.main(["rebuild-calls", "--deploy", "unused", str(ep)])
    assert (ep / "calls.jsonl").read_text() == original
    assert not uploads


def test_r2_cancel_during_replay_blocks_publish_and_is_nonblocking(tmp_path, monkeypatch):
    import importlib

    from ldm_rl.episode.run_episode import _CANCEL_TOKEN, EpisodeCancelledError, EpisodeCancelToken
    from ldm_rl.episode.spec import EpisodeSpec, ModelEndpoint, episode_dir
    from ldm_rl.providers.config import ModelSpec, ProviderConfig

    # 1. EpisodeCancelToken.cancel() returns immediately even if a hook blocks.
    tok_nb = EpisodeCancelToken()
    started, unblock = threading.Event(), threading.Event()

    def slow_hook():
        started.set()
        unblock.wait(timeout=5)

    tok_nb.add_hook(slow_hook)
    t0 = time.monotonic()
    tok_nb.cancel()
    assert time.monotonic() - t0 < 0.2
    assert started.wait(2)
    unblock.set()

    # 2. Cancelling during normalization prevents writing record.json or publishing to storage.
    run_mod = importlib.import_module("ldm_rl.episode.run_episode")
    model = ModelSpec("fake", 32000, 128, "off", "plaintext", {}, {})
    provider = ProviderConfig("test", "openai-responses", "http://u/v1", "none", None, {}, {}, "max_output_tokens", {"fake": model})
    profile = tmp_path / "profile"
    profile.mkdir()
    (profile / "profile.yaml").write_text('version: "v1"\n')
    (tmp_path / "snapshots/case/s/r0/visible").mkdir(parents=True)
    (tmp_path / "snapshots/case/s/r0/visible/history.json").write_text('{"observations": []}')
    spec = EpisodeSpec("run", "case/s/r0", ModelEndpoint("test", "fake", "http://gw"), 0, "g", 0)
    out = episode_dir(tmp_path, spec)
    token = EpisodeCancelToken()
    published = []

    class FakeRunner:
        def run(self, *, out, **kwargs):
            sub = out / "raw/agent/submission"
            (sub / "files").mkdir(parents=True)
            (sub / "files/0.json").write_text("{}")
            (sub / "submission.json").write_text(json.dumps([{"relative_path": "0.json", "file": "files/0.json"}]))
            proxy = out / "raw/proxy"
            (proxy / "1.request.json").write_text(json.dumps({"input": [{"role": "user", "content": "hi"}]}))
            _valid_openai_sse(proxy / "1.response.bin")
            (proxy / "index.jsonl").write_text(json.dumps({
                "seq": 1, "status": 200, "outcome": "ok",
                "t_start": "2026-01-01T00:00:00+00:00", "t_end": "2026-01-01T00:00:01+00:00",
            }) + "\n")
            return SimpleNamespace(wall_sec=0.1, pi_version="0.85.1", runner="fake", environment={}, failure_detail=None)

    def cancel_during_normalize(items):
        token.cancel()
        return {1: {"message": {"stopReason": "stop", "model": "fake", "content": [], "usage": {"input": 1, "output": 1, "totalTokens": 2}}, "overflow": False}}

    from ldm_rl.cases.adapter import CaseAdapter
    monkeypatch.setattr(run_mod, "_register", lambda *a: ("r1", "http://gw/r/r1", "gw"))
    monkeypatch.setattr(run_mod, "_close", lambda *a: {"calls": 1})
    monkeypatch.setattr(run_mod, "_gw_req", lambda *a, **kw: {})
    monkeypatch.setattr(run_mod, "build_episode_runner", lambda *a: FakeRunner())
    monkeypatch.setattr(run_mod, "normalize_responses", cancel_during_normalize)
    monkeypatch.setattr(CaseAdapter, "__init__", lambda self, case: None)
    monkeypatch.setattr(CaseAdapter, "admit", lambda *a: [{"canonical_id": "c1", "reason": None}])
    ctx = SimpleNamespace(data_root=tmp_path, providers={"test": provider}, deploy={},
                          storage=SimpleNamespace(put_tree=lambda *a, **kw: published.append(a)),
                          index=SimpleNamespace(upsert=lambda *a: published.append(a)))
    reset = _CANCEL_TOKEN.set(token)
    try:
        with pytest.raises(EpisodeCancelledError):
            run_mod.run_episode(spec, SimpleNamespace(version="1", case_id="case"), profile, ctx)
    finally:
        _CANCEL_TOKEN.reset(reset)
    assert not (out / "record.json").exists()
    assert not published


def test_r2_gateway_reset_prefix_force_delete_and_campaign_fencing(tmp_path):
    import asyncio

    from aiohttp.test_utils import TestClient, TestServer

    from ldm_rl.gateway.server import create_app
    from ldm_rl.providers.config import ModelSpec, ProviderConfig

    async def check():
        model = ModelSpec("fake", 32000, 128, "off", "plaintext", {}, {})
        provider = ProviderConfig("test", "openai-responses", "http://u/v1", "none", None, {}, {}, "max_output_tokens", {"fake": model})
        gw_data = tmp_path / "gw_data"
        app = create_app({"test": provider}, gw_data, tmp_path / "gw_state", "http://gw")
        async with TestClient(TestServer(app)) as client:
            # 1. reset_prefix archives stale proxy files so replacement starts fresh at seq=1.
            prefix = "episodes/r/p0/raw/proxy"
            stale = gw_data / prefix
            stale.mkdir(parents=True)
            (stale / "1.response.bin").write_bytes(b"from-worker-A")
            (stale / "index.jsonl").write_text('{"seq": 1}\n')
            r = await client.post("/_routes", json={
                "route": "ep-b", "provider": "test", "model": "fake", "record_prefix": prefix,
                "record": "full", "reset_prefix": True,
                "tags": {"run_id": "r", "kind": "episode", "task_id": "episode:r/p0"},
            })
            assert r.status == 201
            assert not (stale / "index.jsonl").exists()
            assert (stale.parent / "proxy.interrupted-1/index.jsonl").is_file()
            assert app["gateway"].routes["ep-b"].next_seq == 1

            # 2. force=1 DELETE returns immediately even while inflight > 0.
            app["gateway"].routes["ep-b"].done.clear()
            app["gateway"].routes["ep-b"].inflight = 1
            fd = await client.delete("/_routes/ep-b?force=1")
            assert fd.status == 200
            assert "ep-b" not in app["gateway"].routes

            # 3. Campaign route with different lease_id gets 409 while active/fresh.
            camp = {"route": "campaign-c1-r1", "provider": "test", "model": "fake",
                    "record_prefix": "campaigns/c1/r1/gateway", "record": "index", "lease_sec": 30.0,
                    "tags": {"run_id": "r1", "kind": "campaign", "task_id": "c1", "lease_id": "a"}}
            c1 = await client.post("/_routes", json=camp)
            assert c1.status == 201
            c2 = await client.post("/_routes", json={**camp, "tags": {**camp["tags"], "lease_id": "b"}})
            assert c2.status == 409

    asyncio.run(check())


def test_r2_google_tool_results_matches_trailing_turn_and_distributed_close_pulls_episodes(tmp_path, monkeypatch):
    from ldm_rl.scheduler.backend import LocalDockerBackend, RunContext
    from ldm_rl.storage import LocalStorage
    from ldm_rl.tools.calls import build_call_row

    # 1. Google Gemini ID-less successive `read` calls match the trailing turn's functionResponse, not Turn 1's.
    req = tmp_path / "req.json"
    req.write_text(json.dumps({"contents": [{"role": "user", "parts": [{"text": "go"}]}]}))
    nxt = tmp_path / "nxt.json"
    nxt.write_text(json.dumps({
        "contents": [
            {"role": "user", "parts": [{"text": "go"}]},
            {"role": "model", "parts": [{"functionCall": {"name": "read", "args": {"p": "a"}}}]},
            {"role": "user", "parts": [{"functionResponse": {"name": "read", "response": {"output": "FIRST"}}}]},
            {"role": "model", "parts": [{"functionCall": {"name": "read", "args": {"p": "b"}}}]},
            {"role": "user", "parts": [{"functionResponse": {"name": "read", "response": {"output": "SECOND"}}}]},
        ],
    }))
    row = build_call_row(
        call_id="c2", node_id="n", seq=2, request_path=req, response_path=req, next_request_path=nxt,
        api="google-generative-ai", provider="google", model="gemini", reasoning_visibility="plaintext",
        normalized={"message": {
            "stopReason": "toolUse", "model": "gemini", "usage": {},
            "content": [{"type": "toolCall", "id": "synthetic-2", "name": "read", "arguments": {"p": "b"}}],
        }},
    )
    assert row["tool_results"] == [{"call_id": "synthetic-2", "output": {"output": "SECOND"}}]
    assert row["tool_results_missing"] is False

    # 2. Close worker with empty local episode cache pulls published episodes from shared storage.
    store_root, worker_root = tmp_path / "store", tmp_path / "worker"
    storage = LocalStorage(store_root)
    ep_src = tmp_path / "src_ep"
    ep_src.mkdir()
    (ep_src / "record.json").write_text(json.dumps({"status": "ok"}))
    (ep_src / "spec.json").write_text(json.dumps({"path_idx": 0, "attempt": 0}))
    storage.put_tree("episodes/r1/c/s/g0/p0-a0", ep_src)
    snap_src = tmp_path / "src_snap"
    snap_src.mkdir()
    (snap_src / "meta.json").write_text(json.dumps({"case_id": "c"}))
    storage.put_tree("snapshots/c/s", snap_src)

    seen_record = {}
    monkeypatch.setattr("ldm_rl.cases.config.load_case", lambda *a, **kw: SimpleNamespace(case_id="c"))
    monkeypatch.setattr("ldm_rl.cases.adapter.CaseAdapter", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr("ldm_rl.cases.scorer.build_scorer_runner", lambda *a, **kw: SimpleNamespace())

    def fake_close(args, case, adapter):
        seen_record["exists"] = (worker_root / "episodes/r1/c/s/g0/p0-a0/record.json").is_file()
        return {"status": "complete"}

    monkeypatch.setattr("ldm_rl.cli.close", fake_close)
    monkeypatch.setattr("ldm_rl.cli.reward", lambda *a, **kw: None)
    backend = LocalDockerBackend({"scorer": 1})
    ctx = RunContext(worker_root, storage, None, {}, "http://gw", {"scheduler": {}}, backend.execution)
    task = Task("close:r1/c/s/g0", "close", "r1", None, {"case": "c", "snapshot": "c/s", "group_id": "g0", "reward_types": []})
    res = backend.run(task, ctx)
    assert res.state == "done" and seen_record["exists"] is True


def test_r2_tts_campaign_sync_pulls_remote_gateway_and_survives_replay_error(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from pathlib import Path

    from ldm_rl.cases.config import load_case
    from ldm_rl.index import SqliteIndex
    from ldm_rl.providers.config import ModelSpec, ProviderConfig
    from ldm_rl.storage import LocalStorage
    from ldm_rl.tts import campaign as module

    case = load_case(Path("src/ldm_rl/cases/dev_d085/case.yaml"))
    worker_root, gw_root, store_root = tmp_path / "worker", tmp_path / "gw", tmp_path / "store"
    storage = LocalStorage(store_root)
    run_dir = worker_root / "campaigns" / case.case_id / "run1"
    model = ModelSpec("model", 10000, 1234, "high", "plaintext", {}, {})
    provider = ProviderConfig("fake", "openai-responses", "https://example.test/v1", "none", None,
                              {}, {"max": 0}, "max_output_tokens", {model.id: model})
    ctx = SimpleNamespace(
        data_root=worker_root, providers={"fake": provider}, gateway_url="http://gateway:8000",
        deploy={"tts": {"sidecar_image": "image", "guest_dir": "guest", "guest_cache": "cache"}},
        storage=storage, index=SqliteIndex(worker_root / "index/db.sqlite"),
    )
    monkeypatch.setattr(module.subprocess, "check_output", lambda *a, **kw: "sha256:image\n")

    def fake_gw(url, method, path, body=None):
        if method == "POST":
            return {"base_url": "http://gateway:8000/r/campaign-dev_d085-run1"}
        # Remote gateway uploads gateway/index.jsonl into shared storage on route DELETE.
        gw_dir = gw_root / f"campaigns/{case.case_id}/run1/gateway"
        gw_dir.mkdir(parents=True, exist_ok=True)
        (gw_dir / "index.jsonl").write_text(json.dumps({
            "seq": 1, "client_request_id": "req-1", "status": 200, "outcome": "ok",
        }) + "\n")
        storage.put_tree(f"campaigns/{case.case_id}/run1/gateway", gw_dir)
        return {"calls": 1, "attempts": 1, "queue_wait_sec": 0.0}

    monkeypatch.setattr(module, "_gateway", fake_gw)
    runtime = SimpleNamespace(sidecar_resources={}, alignment={}, guest=SimpleNamespace(image_ref="guest"))
    monkeypatch.setattr(module, "TeacherPi", lambda *a, **kw: nullcontext(runtime))
    monkeypatch.setattr(module, "TeacherTreeExpander", lambda *a: None)

    def fake_run_campaign(request, recipe):
        h = run_dir / "harness"
        h.mkdir(parents=True, exist_ok=True)
        (h / "bad.bin").write_bytes(b"\x1f\x8b\x08\x00corrupt-gzip")
        (h / "provider_index.jsonl").write_text(json.dumps({
            "type": "provider_exchange", "requestId": "req-1", "response": {"artifact": "bad.bin"},
        }) + "\n")
        (run_dir / "checkpoint.json").write_text(json.dumps({"state": {"next_round": case.campaign["rounds"]}}))
        return SimpleNamespace(engine=SimpleNamespace(state=SimpleNamespace(next_round=case.campaign["rounds"])))

    monkeypatch.setattr(module, "run_campaign", fake_run_campaign)
    module.run_tts_campaign(case, "fake/model", run_dir, ctx)
    row = ctx.index.query("campaigns")[0]
    assert row["state"] == "completed" and row["calls"] == 1
    assert read_json_file(run_dir / "run.json")["replay_errors"] == ["req-1"]


def read_json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_r2b_revoked_route_does_not_mix_close_pulls_group_resumed_campaign_and_export_corrupt(tmp_path, monkeypatch):
    import asyncio
    from contextlib import nullcontext
    from pathlib import Path

    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    from ldm_rl.cases.config import load_case
    from ldm_rl.gateway.server import create_app
    from ldm_rl.index import SqliteIndex
    from ldm_rl.providers.config import ModelSpec, ProviderConfig
    from ldm_rl.scheduler.backend import LocalDockerBackend, RunContext
    from ldm_rl.storage import LocalStorage
    from ldm_rl.tts import campaign as camp_mod
    from ldm_rl.tts.export_tts_tree import export_tts_tree

    # 1. Force-deleted live handler A never appends into replacement B's index.jsonl; unique campaign routes block cancelled A.
    async def check_gateway_isolation():
        release_a = asyncio.Event()
        entered_a = asyncio.Event()
        async def upstream_handler(req):
            if req.headers.get("x-worker") == "A":
                entered_a.set()
                await release_a.wait()
                return web.Response(text="BODY-A", status=200)
            return web.Response(text="BODY-B", status=200)
        up_app = web.Application()
        up_app.router.add_post("/v1/responses", upstream_handler)
        async with TestServer(up_app) as up_srv:
            model = ModelSpec("fake", 32000, 128, "off", "plaintext", {}, {})
            provider = ProviderConfig("test", "openai-responses", f"http://{up_srv.host}:{up_srv.port}/v1", "none", None, {}, {}, "max_output_tokens", {"fake": model})
            gw_data = tmp_path / "gw_mix"
            gw_app = create_app({"test": provider}, gw_data, tmp_path / "gw_mix_state", "http://gw")
            async with TestClient(TestServer(gw_app)) as client:
                prefix = "episodes/r/p0/raw/proxy"
                r_a = await client.post("/_routes", json={
                    "route": "ep-a", "provider": "test", "model": "fake", "record_prefix": prefix,
                    "record": "full", "reset_prefix": True,
                    "tags": {"run_id": "r", "kind": "episode", "task_id": "episode:r/p0"},
                })
                assert r_a.status == 201
                req_a = asyncio.create_task(client.post("/r/ep-a/responses", data=b"{}", headers={"x-worker": "A"}))
                await asyncio.wait_for(entered_a.wait(), timeout=2)
                fd = await client.delete("/_routes/ep-a?force=1")
                assert fd.status == 200
                r_b = await client.post("/_routes", json={
                    "route": "ep-b", "provider": "test", "model": "fake", "record_prefix": prefix,
                    "record": "full", "reset_prefix": True,
                    "tags": {"run_id": "r", "kind": "episode", "task_id": "episode:r/p0"},
                })
                assert r_b.status == 201
                resp_b = await client.post("/r/ep-b/responses", data=b"{}", headers={"x-worker": "B"})
                assert resp_b.status == 200 and await resp_b.text() == "BODY-B"
                release_a.set()
                resp_a = await req_a
                assert resp_a.status == 404
                rows = [json.loads(line) for line in (gw_data / prefix / "index.jsonl").read_text().splitlines() if line.strip()]
                assert len(rows) == 1 and rows[0]["seq"] == 1
                assert (gw_data / prefix / "1.response.bin").read_bytes() == b"BODY-B"

                # Stable campaign route URL preserves resume digest while lease_token fences both requests and late DELETEs.
                ca = await client.post("/_routes", json={
                    "route": "campaign-c1-r1", "provider": "test", "model": "fake",
                    "record_prefix": "campaigns/c1/r1/gateway", "record": "index", "lease_sec": 30.0,
                    "lease_token": "tok-a",
                    "tags": {"run_id": "r1", "kind": "campaign", "task_id": "c1", "lease_id": "tok-a"},
                })
                assert ca.status == 201
                # Simulate A's idle lease expiring while A is paused in scoring -> B takes over the same route.
                gw_app["gateway"].routes["campaign-c1-r1"].last_activity -= 60.0
                cb = await client.post("/_routes", json={
                    "route": "campaign-c1-r1", "provider": "test", "model": "fake",
                    "record_prefix": "campaigns/c1/r1/gateway", "record": "index", "lease_sec": 30.0,
                    "lease_token": "tok-b",
                    "tags": {"run_id": "r1", "kind": "campaign", "task_id": "c1", "lease_id": "tok-b"},
                })
                assert cb.status == 201
                # Late A cleanup (both forced and normal DELETE) and late A requests must NOT touch B's active route.
                assert (await client.delete("/_routes/campaign-c1-r1?lease_token=tok-a&force=1")).status == 403
                assert (await client.delete("/_routes/campaign-c1-r1?lease_token=tok-a")).status == 403
                assert (await client.post("/r/campaign-c1-r1/responses", data=b"{}", headers={"Authorization": "Bearer tok-a"})).status == 403
                ok_b = await client.post("/r/campaign-c1-r1/responses", data=b"{}", headers={"Authorization": "Bearer tok-b"})
                assert ok_b.status == 200 and await ok_b.text() == "BODY-B"
                assert (await client.delete("/_routes/campaign-c1-r1?lease_token=tok-b")).status == 200

    asyncio.run(check_gateway_isolation())

    # 2. Close worker pulls published groups/.../close.json so retries reuse completed measurements.
    store_root, worker_root = tmp_path / "c_store", tmp_path / "c_worker"
    storage = LocalStorage(store_root)
    grp_src = tmp_path / "src_grp"
    grp_src.mkdir()
    (grp_src / "close.json").write_text(json.dumps({"status": "pending", "measured": {"cid1": 1.5}}))
    storage.put_tree("groups/r1/c/s/g0", grp_src)
    seen = {}
    monkeypatch.setattr("ldm_rl.cases.config.load_case", lambda *a, **kw: SimpleNamespace(case_id="c"))
    monkeypatch.setattr("ldm_rl.cases.adapter.CaseAdapter", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr("ldm_rl.cases.scorer.build_scorer_runner", lambda *a, **kw: SimpleNamespace())
    def fake_close(args, case, adapter):
        seen["close_json"] = (worker_root / "groups/r1/c/s/g0/close.json").is_file()
        return {"status": "complete"}
    monkeypatch.setattr("ldm_rl.cli.close", fake_close)
    monkeypatch.setattr("ldm_rl.cli.reward", lambda *a, **kw: None)
    backend = LocalDockerBackend({"scorer": 1})
    ctx = RunContext(worker_root, storage, None, {}, "http://gw", {"scheduler": {}}, backend.execution)
    res = backend.run(Task("close:r1/c/s/g0", "close", "r1", None, {"case": "c", "snapshot": "c/s", "group_id": "g0", "reward_types": []}), ctx)
    assert res.state == "done" and seen["close_json"] is True

    # 3. Resumed campaign pulls updated remote gateway index even when local stale index exists.
    case = load_case(Path("src/ldm_rl/cases/dev_d085/case.yaml"))
    w2, gw2, s2 = tmp_path / "w2", tmp_path / "gw2", tmp_path / "s2"
    st2 = LocalStorage(s2)
    rdir = w2 / "campaigns" / case.case_id / "run2"
    (rdir / "gateway").mkdir(parents=True)
    (rdir / "gateway/index.jsonl").write_text(json.dumps({"seq": 1, "client_request_id": "r1", "status": 200}) + "\n")
    (rdir / "run.json").write_text(json.dumps({"case_id": case.case_id, "state": "paused_evaluation"}))
    model = ModelSpec("model", 10000, 1234, "high", "plaintext", {}, {})
    provider = ProviderConfig("fake", "openai-responses", "https://example.test/v1", "none", None, {}, {"max": 0}, "max_output_tokens", {model.id: model})
    ctx2 = SimpleNamespace(data_root=w2, providers={"fake": provider}, gateway_url="http://gw:8000",
                           deploy={"tts": {"sidecar_image": "img", "guest_dir": "g", "guest_cache": "c"}},
                           storage=st2, index=SqliteIndex(w2 / "index/db.sqlite"))
    monkeypatch.setattr(camp_mod.subprocess, "check_output", lambda *a, **kw: "sha256:img\n")
    def fake_gw2(url, method, path, body=None):
        if method == "POST":
            return {"base_url": f"http://gw:8000/r/{body['route']}"}
        gd = gw2 / f"campaigns/{case.case_id}/run2/gateway"
        gd.mkdir(parents=True, exist_ok=True)
        (gd / "index.jsonl").write_text(
            json.dumps({"seq": 1, "client_request_id": "r1", "status": 200}) + "\n"
            + json.dumps({"seq": 2, "client_request_id": "r2", "status": 200}) + "\n"
        )
        st2.put_tree(f"campaigns/{case.case_id}/run2/gateway", gd)
        return {"calls": 2}
    monkeypatch.setattr(camp_mod, "_gateway", fake_gw2)
    rt2 = SimpleNamespace(sidecar_resources={}, alignment={}, guest=SimpleNamespace(image_ref="g"))
    monkeypatch.setattr(camp_mod, "TeacherPi", lambda *a, **kw: nullcontext(rt2))
    monkeypatch.setattr(camp_mod, "TeacherTreeExpander", lambda *a: None)
    def fake_rc2(request, recipe):
        (rdir / "checkpoint.json").write_text(json.dumps({"state": {"next_round": case.campaign["rounds"]}}))
        return SimpleNamespace(engine=SimpleNamespace(state=SimpleNamespace(next_round=case.campaign["rounds"])))
    monkeypatch.setattr(camp_mod, "run_campaign", fake_rc2)
    camp_mod.run_tts_campaign(case, "fake/model", rdir, ctx2, resume=True)
    assert ctx2.index.query("campaigns")[0]["calls"] == 2

    # 4. export_tts_tree flags a leaf with corrupt HTTP 200 capture as normalize_error instead of crashing with AttributeError.
    tr = tmp_path / "exp/campaigns/c1/run1"
    (tr / "gateway").mkdir(parents=True)
    (tr / "gateway/index.jsonl").write_text(json.dumps({"seq": 1, "client_request_id": "t1-provider-1", "status": 200}) + "\n")
    (tr / "run.json").write_text(json.dumps({"case_id": "c1", "case_version": "1", "profile_version": "1", "api": "openai-responses", "provider": "fake", "model": "fake", "reasoning_visibility": "plaintext", "context_window": 32000, "selector": {}}))
    (tr / "events.jsonl").write_text("")
    (tr / "gp").mkdir()
    (tr / "gp/r0.json").write_text(json.dumps({"available": False}))
    (tr / "inputs/r0").mkdir(parents=True)
    (tr / "receipts").mkdir()
    (tr / "receipts/r1.jsonl").write_text("")
    m_turn = tr / "harness/main/turns/main_round_0001"
    m_turn.mkdir(parents=True)
    (m_turn / "turn_committed.json").write_text(json.dumps({"replayed": False}))
    (tr / "harness/main/sessions/main_research/turns/main_round_0001").mkdir(parents=True)
    br = tr / "harness/branches/round_0000"
    (br / "fork-source").mkdir(parents=True)
    (br / "fork-sources/p0").mkdir(parents=True)
    l_turn = br / "sessions/p0/turns/t1"
    l_turn.mkdir(parents=True)
    (l_turn / "req.json").write_text(json.dumps({"input": [{"role": "user", "content": "hi"}]}))
    (l_turn / "bad.bin").write_bytes(b"\x1f\x8b\x08\x00corrupt-gzip")
    (l_turn / "provider_index.jsonl").write_text(json.dumps({
        "type": "provider_exchange", "requestId": "t1-provider-1",
        "request": {"artifact": "req.json"}, "response": {"artifact": "bad.bin", "status": 200},
    }) + "\n")
    (br / "fork-plan.json").write_text(json.dumps({
        "incumbent": None, "main_nodes": [{"node_id": "m0", "parent_id": None}],
        "assignments": [{"profile_id": "p0", "parent_id": "m0"}],
    }))
    (br / "leaves.json").write_text(json.dumps({
        "round": 0, "main_node_id": "m0", "history_cursor": 0,
        "leaves": [{"leaf_id": "l0", "profile_id": "p0", "turn_id": "t1", "role": "leaf",
                    "node_selection_rule": "r", "status": "ok", "failure": None, "resumed": False,
                    "admission": [], "submission": []}],
    }))
    out_exp = tmp_path / "exp/tts_export"
    export_tts_tree(tr, out_exp, data_root=tmp_path / "exp")
    leaf_rows = [json.loads(line) for line in (out_exp / "leaves.jsonl").read_text().splitlines() if line.strip()]
    assert leaf_rows[0]["status"] == "infra_failure" and leaf_rows[0]["failure"] == "normalize_error"
