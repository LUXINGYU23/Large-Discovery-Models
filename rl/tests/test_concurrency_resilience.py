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
    assert out["bad_gz"]["message"]["stopReason"] == "error"
    assert classify_call({"outcome": "ok"}, out["bad_gz"]["message"], out["bad_gz"]["overflow"]) == "provider_error"
    assert out["missing"]["message"]["stopReason"] == "error"
    assert classify_call({"outcome": "ok"}, out["missing"]["message"], out["missing"]["overflow"]) == "provider_error"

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
