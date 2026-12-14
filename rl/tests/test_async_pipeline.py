import copy
import io
import json
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from ldm_rl import cli
from ldm_rl.cases.adapter import CaseAdapter
from ldm_rl.cases.config import load_case
from ldm_rl.cases.scorer import ScorerInfraError
from ldm_rl.index import SqliteIndex, SqliteQueue, Task, rebuild_index
from ldm_rl.profile import PROFILE_DIR
from ldm_rl.providers.config import ModelSpec, ProviderConfig
from ldm_rl.reward.measured import check_conservation, close_group, reward_measured
from ldm_rl.scheduler import (
    CompositeBackend,
    LocalDockerBackend,
    RunContext,
    build_backend,
    runtime,
)
from ldm_rl.scheduler.backend import TASK_KINDS
from ldm_rl.scheduler.loop import Scheduler
from ldm_rl.storage import LocalStorage, S3Storage

ROOT = Path(__file__).resolve().parents[1]


def _ep(name: str, *candidates: str, status: str = "ok") -> dict:
    return {
        "episode_id": name,
        "rollout_id": f"rollout-{name}",
        "status": status,
        "admission": [{"canonical_id": c, "reason": None} for c in candidates],
    }


def _snap(tmp_path: Path, **kwargs) -> dict:
    return {
        "data_root": tmp_path,
        "run_id": "run",
        "snapshot_id": "case/run/r1",
        "group_id": "g0",
        "selector_config": {"name": "test", "k": 4},
        **kwargs,
    }


def test_close_group_parallel_drain_incremental_sync_and_resume(tmp_path):
    """Parallel close_group drains siblings on ScorerInfraError, syncs plain close.json, and resumes in parallel."""
    cands = ["c0", "c1", "c2", "c3"]
    episodes = [
        _ep("e0", "c0", "c0", "c1"),
        _ep("e1", "c1", "c2", "c3"),
    ]
    updates: list[dict] = []

    def on_update(current):
        updates.append({
            "status": current.status,
            "receipts": copy.deepcopy(current.receipts),
            "Y_t": dict(current.Y_t),
        })

    lock = threading.Lock()
    active = [0]
    peak = [0]
    calls: list[str] = []
    started_both = threading.Barrier(2, timeout=5.0)

    def eval_first(cid: str) -> dict:
        with lock:
            calls.append(cid)
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        try:
            started_both.wait()
            if cid == "c0":
                raise ScorerInfraError("pre-exec 429 busy")
            time.sleep(0.03)
            return {"status": "succeeded", "utility": 4.0}
        finally:
            with lock:
                active[0] -= 1

    with pytest.raises(ScorerInfraError, match="pre-exec 429 busy"):
        close_group(
            _snap(tmp_path),
            episodes,
            select=lambda pool: pool,
            evaluate=eval_first,
            k=4,
            remaining=4,
            max_workers=2,
            on_update=on_update,
        )

    # First persisted snapshot must initialize all candidates to not_started.
    assert updates[0]["receipts"] == {c: {"status": "not_started"} for c in cands}
    # Dispatched concurrently with max_workers=2; c1 completed & drained while c2, c3 stayed not_started.
    assert peak[0] == 2
    saved = json.loads((tmp_path / "groups/run/case/run/r1/g0/close.json").read_text())
    assert saved["status"] == "pending"
    assert saved["receipts"]["c0"]["status"] == "infra_error"
    assert saved["receipts"]["c1"] == {"status": "succeeded", "utility": 4.0}
    assert saved["receipts"]["c2"] == {"status": "not_started"}
    assert saved["receipts"]["c3"] == {"status": "not_started"}
    assert saved["Y_t"] == {"c1": 4.0}
    assert updates[-1]["Y_t"] == {"c1": 4.0}

    # Resume with max_workers=3: retries only c0, c2, c3 in parallel without re-evaluating c1.
    resume_calls: list[str] = []
    resume_active = [0]
    resume_peak = [0]
    resume_barrier = threading.Barrier(3, timeout=5.0)

    def eval_resume(cid: str) -> dict:
        with lock:
            resume_calls.append(cid)
            resume_active[0] += 1
            resume_peak[0] = max(resume_peak[0], resume_active[0])
        try:
            resume_barrier.wait()
            return {"status": "succeeded", "utility": float(cands.index(cid) + 2)}
        finally:
            with lock:
                resume_active[0] -= 1

    closed = close_group(
        _snap(tmp_path),
        episodes,
        select=lambda _: pytest.fail("must not re-run selector on resume"),
        evaluate=eval_resume,
        k=4,
        remaining=0,
        max_workers=3,
        on_update=on_update,
    )
    assert set(resume_calls) == {"c0", "c2", "c3"}
    assert "c1" not in resume_calls
    assert resume_peak[0] == 3
    assert closed.status == "complete"
    assert closed.Y_t == {"c0": 2.0, "c1": 4.0, "c2": 4.0, "c3": 5.0}

    # Duplicate positions (c0 appears twice in e0, c1 appears in e0 and e1) must conserve total improvement.
    rewards = reward_measured(episodes, closed, utility="improvement_over_incumbent", incumbent=1.0)
    check_conservation(rewards, closed)
    # Improvements: c0->1, c1->3, c2->3, c3->4 => total 11.0.
    # e0 gets c0 (2/2 * 1) + c1 (1/2 * 3) = 2.5; e1 gets c1 (1/2 * 3) + c2 (3) + c3 (4) = 8.5.
    assert [r.value for r in rewards] == pytest.approx([2.5, 8.5])


def test_close_group_ambiguous_stays_unknown_and_backend_fails_fast(tmp_path, monkeypatch):
    """Ambiguous ScorerInfraError preserves status='unknown', never replays, and fails close task cleanly."""
    episodes = [_ep("e0", "a", "b")]
    calls: list[str] = []

    def evaluate(cid: str) -> dict:
        calls.append(cid)
        if cid == "a":
            err = ScorerInfraError("POST reply lost after worker accept")
            err.ambiguous = True
            err.sandbox_id = "sb-1"
            err.job_id = "job-1"
            raise err
        return {"status": "succeeded", "utility": 3.0}

    with pytest.raises(ScorerInfraError, match="POST reply lost"):
        close_group(
            _snap(tmp_path),
            episodes,
            select=lambda pool: pool,
            evaluate=evaluate,
            k=2,
            remaining=2,
            max_workers=2,
        )

    path = tmp_path / "groups/run/case/run/r1/g0/close.json"
    state = json.loads(path.read_text())
    assert state["status"] == "pending"
    assert state["receipts"]["a"]["status"] == "unknown"
    assert state["receipts"]["a"]["sandbox_id"] == "sb-1"
    assert state["receipts"]["a"]["job_id"] == "job-1"
    assert state["receipts"]["b"] == {"status": "succeeded", "utility": 3.0}

    # Re-entering close_group must NEVER re-score 'a'.
    resumed = close_group(
        _snap(tmp_path),
        episodes,
        select=lambda _: pytest.fail("must not re-select"),
        evaluate=lambda cid: pytest.fail(f"must not re-evaluate {cid}"),
        k=2,
        remaining=0,
        max_workers=2,
    )
    assert resumed.status == "pending"
    assert calls.count("a") == 1 and calls.count("b") == 1

    # Running close task through Scheduler + LocalDockerBackend must fail explicitly (never infinite pending loop).
    close_attempts = [0]
    monkeypatch.setattr("ldm_rl.cases.config.load_case", lambda *a, **kw: object())
    monkeypatch.setattr("ldm_rl.cases.adapter.CaseAdapter", lambda case, scorer: scorer)
    monkeypatch.setattr("ldm_rl.cases.scorer.build_scorer_runner", lambda *a: object())

    def fake_cli_close(args, case, adapter):
        close_attempts[0] += 1
        return {
            "status": "pending",
            "C_t": ["a", "b"],
            "X_t": ["a", "b"],
            "receipt_statuses": {"a": "unknown", "b": "succeeded"},
        }

    monkeypatch.setattr(cli, "close", fake_cli_close)
    queue = SqliteQueue(tmp_path / "queue.sqlite")
    task = Task("close:run/case/run/r1/g0", "close", "run", None, {"case": "c.yaml", "snapshot": "case/run/r1", "group_id": "g0", "reward_types": []})
    queue.put([task])
    deploy = {"scheduler": {"slots": {"close": 1}, "duty_cycle": 1, "lease_sec": 30, "heartbeat_sec": 5, "retry_backoff_sec": 0}}
    ctx = RunContext(tmp_path, LocalStorage(tmp_path), queue.index, {}, "http://gw", deploy)
    Scheduler(queue, LocalDockerBackend({"close": 1}), ctx, lambda: {"providers": {}}).run("run")
    done_task = queue.list("run")[0]
    assert close_attempts[0] == 1
    assert done_task.state == "failed"
    assert "unknown" in done_task.result["error"]


def test_close_group_empty_selection_and_terminal_restart_auto_completes(tmp_path):
    """Empty X_t completes immediately; pending close.json with all terminal or empty X_t completes on restart."""
    seen_updates = []
    empty_close = close_group(
        _snap(tmp_path, group_id="empty_init"),
        [_ep("e0", status="policy_failure")],
        select=lambda pool: [],
        evaluate=lambda _: pytest.fail("must not evaluate empty selection"),
        k=2,
        remaining=2,
        on_update=lambda c: seen_updates.append(c.status),
    )
    assert empty_close.status == "complete"
    assert empty_close.X_t == []
    assert seen_updates == ["complete"]

    # Crash between last terminal receipt and setting status="complete".
    path = tmp_path / "groups/run/case/run/r1/terminal_pending/close.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        "run_id": "run",
        "snapshot_id": "case/run/r1",
        "group_id": "terminal_pending",
        "C_t": ["x", "y"],
        "X_t": ["x", "y"],
        "selector_config": {},
        "receipts": {"x": {"status": "succeeded", "utility": 2.0}, "y": {"status": "failed"}},
        "Y_t": {"x": 2.0},
        "status": "pending",
    }))
    restarted = close_group(
        _snap(tmp_path, group_id="terminal_pending"),
        [],
        select=lambda _: pytest.fail("must not re-select"),
        evaluate=lambda _: pytest.fail("must not re-evaluate"),
        k=2,
        remaining=0,
    )
    assert restarted.status == "complete"
    assert json.loads(path.read_text())["status"] == "complete"

    # Pending close.json with empty X_t auto-completes on restart.
    empty_path = tmp_path / "groups/run/case/run/r1/empty_pending/close.json"
    empty_path.parent.mkdir(parents=True)
    empty_path.write_text(json.dumps({
        "run_id": "run",
        "snapshot_id": "case/run/r1",
        "group_id": "empty_pending",
        "C_t": [],
        "X_t": [],
        "selector_config": {},
        "receipts": {},
        "Y_t": {},
        "status": "pending",
    }))
    restarted_empty = close_group(
        _snap(tmp_path, group_id="empty_pending"),
        [],
        select=lambda _: pytest.fail("must not re-select"),
        evaluate=lambda _: pytest.fail("must not re-evaluate"),
        k=2,
        remaining=0,
    )
    assert restarted_empty.status == "complete"


def test_cli_close_parallel_resume_syncs_plain_close_and_backend_caps_parallel(tmp_path, monkeypatch):
    """cli.close resumes in parallel with plain close.json sync; LocalDockerBackend honors bounded scorer_parallel."""
    folder = tmp_path / "snapshots/case/r0"
    (folder / "visible").mkdir(parents=True)
    (folder / "private").mkdir()
    (folder / "visible/history.json").write_text('{"observations": []}')
    (folder / "visible/state.json").write_text('{"round": 0, "remaining_evaluations": 4}')
    (folder / "private/gp.json").write_text("{}")

    cands = ["a", "b", "c"]
    files = {}
    for cid in cands:
        files[cid] = tmp_path / f"{cid}.json"
        files[cid].write_text("{}")
    episodes = [{"episode_id": "e0", "rollout_id": "r0", "status": "ok",
                 "admission": [{"canonical_id": c, "reason": None} for c in cands]}]
    monkeypatch.setattr(cli, "_episodes", lambda *a: (episodes, files, True))

    # Pre-seed close.json with 'a' succeeded and 'b','c' retryable (infra_error + not_started).
    gdir = tmp_path / "groups/run/case/r0/g0"
    gdir.mkdir(parents=True)
    (gdir / "group.json").write_text(json.dumps({"m": 1, "failure_reward": 0.0}))
    (gdir / "close.json").write_text(json.dumps({
        "run_id": "run", "snapshot_id": "case/r0", "group_id": "g0",
        "C_t": cands, "X_t": cands, "selector_config": {"k": 3},
        "receipts": {
            "a": {"status": "succeeded", "utility": 1.0},
            "b": {"status": "infra_error", "error": "transient"},
            "c": {"status": "not_started"},
        },
        "Y_t": {"a": 1.0}, "status": "pending",
    }))

    plain_writes = []
    base_storage = LocalStorage(tmp_path / "store")

    class RecordingStorage:
        def write_bytes(self, key, data):
            plain_writes.append(key)
            base_storage.write_bytes(key, data)

        def put_tree(self, prefix, local_dir, plain=()):
            base_storage.put_tree(prefix, local_dir, plain=plain)

    index = SqliteIndex(tmp_path / "index/db.sqlite")
    ctx = SimpleNamespace(data_root=tmp_path, storage=RecordingStorage(), index=index)
    lock = threading.Lock()
    active = [0]
    peak = [0]
    barrier = threading.Barrier(2, timeout=5.0)

    class Adapter:
        scorer = SimpleNamespace(descriptor=lambda img: {"runner": "test", "image": img})

        def select(self, *a, **kw):
            pytest.fail("must not re-select on resume")

        def evaluate(self, path):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            try:
                barrier.wait()
                return {"status": "succeeded", "metrics": {"score": 2.0}}, {}
            finally:
                with lock:
                    active[0] -= 1

    case = SimpleNamespace(bo={"selector": {"k": 3}}, images={"scorer": "img"}, direction="maximize", metric="score")
    args = SimpleNamespace(data_root=tmp_path, run_id="run", snapshot="case/r0", group_id="g0",
                           m=1, failure_reward=0.0, scorer_parallel=3, ctx=ctx)
    res = cli.close(args, case, Adapter())
    assert res["status"] == "complete"
    assert peak[0] == 2  # Resumed 'b' and 'c' in parallel!
    assert "groups/run/case/r0/g0/close.json" in plain_writes

    # Verify LocalDockerBackend separates logical slots.close from physical slots.scorer cap.
    seen_parallel = []
    monkeypatch.setattr("ldm_rl.cases.config.load_case", lambda *a, **kw: object())
    monkeypatch.setattr("ldm_rl.cases.adapter.CaseAdapter", lambda case, scorer: None)
    monkeypatch.setattr("ldm_rl.cases.scorer.build_scorer_runner", lambda *a: None)
    monkeypatch.setattr(cli, "close", lambda a, *rest: seen_parallel.append(a.scorer_parallel) or {"status": "complete"})
    monkeypatch.setattr(cli, "reward", lambda *a: None)
    backend = LocalDockerBackend({"close": 4, "scorer": 2})
    assert backend.slots() == {"episode": 0, "campaign": 0, "close": 4, "advance": 2}
    task = Task("close:run/s/g", "close", "run", None, {"case": "c.yaml", "scorer_parallel": 4, "reward_types": []})
    backend.run(task, RunContext(tmp_path, None, None, {}, "", {"scheduler": {"slots": {"close": 4, "scorer": 2}}}))
    assert seen_parallel == [2]


def test_s3_get_tree_plain_overlay_newer_and_missing_archive(tmp_path):
    """S3Storage.get_tree overlays newer plain close.json over older _tree.tar.zst and tolerates missing archive."""
    pytest.importorskip("zstandard")

    class FakeS3Client:
        def __init__(self, *, include_mtime: bool = True):
            self.objects: dict[str, tuple[bytes, datetime | None]] = {}
            self.now = datetime(2026, 12, 14, 1, 0, 0, tzinfo=UTC)
            self.include_mtime = include_mtime

        def put_object(self, Bucket, Key, Body):
            self.now += timedelta(seconds=5)
            self.objects[Key] = (Body, self.now if self.include_mtime else None)

        def get_object(self, Bucket, Key):
            if Key not in self.objects:
                raise KeyError(Key)
            data, lm = self.objects[Key]
            resp = {"Body": io.BytesIO(data)}
            if lm is not None:
                resp["LastModified"] = lm
            return resp

        def get_paginator(self, name):
            return self

        def paginate(self, Bucket, Prefix):
            contents = []
            for key, (_, lm) in sorted(self.objects.items()):
                if key.startswith(Prefix):
                    item = {"Key": key}
                    if lm is not None:
                        item["LastModified"] = lm
                    contents.append(item)
            return [{"Contents": contents}]

    # Case A: newer plain close.json overwrites older _tree.tar.zst; nested child keys are not pulled.
    client = FakeS3Client(include_mtime=True)
    store = S3Storage("https://oss.invalid", "bucket", prefix="pfx", client=client)
    src = tmp_path / "src"
    (src / "sub").mkdir(parents=True)
    (src / "close.json").write_text('{"status": "pending", "Y_t": {}}')
    (src / "sub/keep.txt").write_text("from-archive")
    store.put_tree("groups/run/s/g", src, plain=("close.json",))
    # Simulate incremental plain close.json sync AFTER put_tree.
    store.write_bytes("groups/run/s/g/close.json", b'{"status": "complete", "Y_t": {"x": 3.0}}')
    # Nested unrelated key under same prefix must NOT be overlaid as a top-level file.
    store.write_bytes("groups/run/s/g/nested/extra.json", b'{"nested": true}')

    dest = tmp_path / "dest_a"
    store.get_tree("groups/run/s/g", dest)
    assert json.loads((dest / "close.json").read_text()) == {"status": "complete", "Y_t": {"x": 3.0}}
    assert (dest / "sub/keep.txt").read_text() == "from-archive"
    assert not (dest / "nested/extra.json").exists()

    # Case B: older plain close.json does NOT overwrite newer _tree.tar.zst.
    (src / "close.json").write_text('{"status": "complete", "Y_t": {"x": 9.0}}')
    old_plain_ts = client.now - timedelta(seconds=100)
    store.put_tree("groups/run/s/g2", src, plain=())
    client.objects["pfx/groups/run/s/g2/close.json"] = (b'{"status": "stale"}', old_plain_ts)
    dest_b = tmp_path / "dest_b"
    store.get_tree("groups/run/s/g2", dest_b)
    assert json.loads((dest_b / "close.json").read_text()) == {"status": "complete", "Y_t": {"x": 9.0}}

    # Case C: missing _tree.tar.zst with plain close.json present succeeds cleanly.
    store.write_bytes("groups/run/s/g_plain_only/close.json", b'{"status": "pending"}')
    dest_c = tmp_path / "dest_c"
    store.get_tree("groups/run/s/g_plain_only", dest_c)
    assert json.loads((dest_c / "close.json").read_text()) == {"status": "pending"}

    # Case D: fake client without LastModified gracefully overlays plain close.json.
    client_no_lm = FakeS3Client(include_mtime=False)
    store_no_lm = S3Storage("https://oss.invalid", "bucket", prefix="pfx", client=client_no_lm)
    (src / "close.json").write_text('{"v": 1}')
    store_no_lm.put_tree("groups/run/s/g_nolm", src, plain=("close.json",))
    store_no_lm.write_bytes("groups/run/s/g_nolm/close.json", b'{"v": 2}')
    dest_d = tmp_path / "dest_d"
    store_no_lm.get_tree("groups/run/s/g_nolm", dest_d)
    assert json.loads((dest_d / "close.json").read_text()) == {"v": 2}

    # Case E: completely missing prefix still raises.
    with pytest.raises(KeyError):
        store.get_tree("groups/run/s/nonexistent", tmp_path / "dest_e")


def test_composite_backend_default_advance_routing_and_slots():
    """CompositeBackend defaults 'advance' routing to the close backend (or first backend) with non-zero slots."""
    assert "advance" in TASK_KINDS
    deploy = {
        "scheduler": {
            "slots": {"episode": 4, "campaign": 1, "close": 2, "advance": 3},
            "backend": {
                "type": "composite",
                "backends": {
                    "ep_b": {"type": "local_docker", "slots": {"episode": 4}},
                    "ctrl_b": {"type": "local_docker", "slots": {"close": 2, "advance": 3}},
                },
                "by_kind": {"episode": "ep_b", "close": "ctrl_b"},
            },
        }
    }
    comp = build_backend(deploy)
    assert isinstance(comp, CompositeBackend)
    assert comp.by_kind["advance"] is comp.by_kind["close"]
    assert comp.slots() == {"episode": 4, "campaign": 0, "close": 2, "advance": 3}

    # Without close in by_kind, advance falls back to first configured backend.
    deploy_no_close = {
        "scheduler": {
            "slots": {"episode": 2},
            "backend": {
                "type": "composite",
                "backends": {"ep_b": {"type": "local_docker", "slots": {"episode": 2}}},
                "by_kind": {"episode": "ep_b"},
            },
        }
    }
    comp2 = build_backend(deploy_no_close)
    assert comp2.by_kind["advance"] is comp2.by_kind["episode"]
    assert comp2.slots()["advance"] == 2


def test_tts_evaluator_ambiguous_stops_without_replay(tmp_path, monkeypatch):
    """TTS _Evaluator drains completed siblings, marks ambiguous candidates unknown, and never silently replays."""
    from ldm_tts.contracts.evaluation import EvaluationPaused

    from ldm_rl.tts import campaign as campaign_mod

    case = load_case(ROOT / "src/ldm_rl/cases/dev_d085/case.yaml")
    adapter = CaseAdapter(case)
    c1 = adapter._candidate(json.dumps({
        "model_weights": [1, 1, 1], "model_share": 1.0, "memory": 1, "penetration": 1,
        "surface_share": 0, "mix": 1, "wind_power": 1, "strat": 1, "mix_depth": 1, "weather": 0,
    }))
    c2 = adapter._candidate(json.dumps({
        "model_weights": [1, 2, 1], "model_share": 1.0, "memory": 1, "penetration": 1,
        "surface_share": 0, "mix": 1, "wind_power": 1, "strat": 1, "mix_depth": 1, "weather": 0,
    }))
    run_dir = tmp_path / "tts_run"
    run_dir.mkdir(parents=True)
    (run_dir / "budget.json").write_text(json.dumps({"metadata": {"engine_active_selection": {"round_idx": 0}}}))

    eval_calls = []

    def fake_eval(cand):
        eval_calls.append(cand.canonical_key)
        if cand.canonical_key == c2.canonical_key:
            err = ScorerInfraError("worker died after POST")
            err.ambiguous = True
            raise err
        pub = {"status": "succeeded", "reason": None, "metrics": {"objective": 1.5}}
        return pub, {"status": "succeeded", "metrics": {"objective": 1.5}, "public_receipt": pub}

    adapter.evaluate = fake_eval
    ev = campaign_mod._Evaluator(adapter, run_dir, max_workers=2)
    with pytest.raises(EvaluationPaused, match="ambiguous") as exc_info:
        ev.evaluate_batch([c1, c2])
    assert getattr(exc_info.value, "ambiguous", False) is True

    # Completed sibling c1 was drained and saved; c2 recorded as unknown.
    rows = {r["candidate_id"]: r for r in cli._lines(run_dir / "receipts/r1.jsonl")}
    assert rows[c1.canonical_key]["status"] == "succeeded"
    assert rows[c2.canonical_key]["status"] == "unknown"

    # Re-evaluating c2 must raise ambiguous EvaluationPaused without calling adapter.evaluate again.
    with pytest.raises(EvaluationPaused, match="ambiguous"):
        ev.evaluate(c2)
    assert eval_calls.count(c2.canonical_key) == 1

    # LocalDockerBackend fails campaign task immediately on ambiguous EvaluationPaused (no retry loop).
    monkeypatch.setattr("ldm_rl.cases.config.load_case", lambda *a, **kw: SimpleNamespace(case_id="dev_d085", campaign={"rounds": 1}))

    def raise_ambig(*a, **kw):
        err = EvaluationPaused("ambiguous scorer failure")
        err.ambiguous = True
        raise err

    monkeypatch.setattr("ldm_rl.tts.campaign.run_tts_campaign", raise_ambig)
    backend = LocalDockerBackend({"campaign": 1})
    ctx = RunContext(tmp_path, LocalStorage(tmp_path), None, {}, "", {"scheduler": {"campaign_infra_retries": 3}})
    task = Task("campaign:c/r", "campaign", "run", "p", {"case": "c.yaml", "run_dir": str(run_dir), "teacher": "p/m"})
    res = backend.run(task, ctx)
    assert res.state == "failed"
    assert "ambiguous" in res.result["error"]


def _make_two_cases(tmp_path: Path) -> tuple[Path, Path]:
    paths = []
    for cid in ("fast_case", "slow_case"):
        dst = tmp_path / "cases" / cid
        (dst / "public").mkdir(parents=True)
        (dst / "public/task.md").write_text(f"# {cid}\n", encoding="utf-8")
        cfg = {
            "case_id": cid,
            "version": "1",
            "backend": "discovery_bench",
            "metric": "objective",
            "direction": "minimize",
            "candidate": {"format": "json", "suffixes": [".json"], "max_bytes": 8192, "submit_max": 4},
            "images": {"scorer": "fake-scorer:v1", "agent": "fake-agent:v1"},
            "scorer": {"argv": ["python3", "/opt/bench/grade.py", "{candidate}", "{report}"], "timeout_sec": 60, "threads": 1, "memory_gb": 4},
            "bo": {
                "encoder": {"name": "ContinuousVectorEncoder", "version": f"test-{cid}-v1",
                            "params": {"mode": "flat_list", "key": "x", "length": 3}},
                "gp": {"kernel": "matern52", "feature_scale_floor": 0.2, "min_fit": 2},
                "selector": {"name": "ucb_topk", "beta": 1.0, "pool_size": 16, "k": 2, "seed": 0},
            },
            "reward": {"utility": "improvement_over_incumbent"},
            "public": {"instruction": "public/task.md", "files": [], "metric_keys": ["objective"],
                       "failure_reasons": ["invalid_candidate", "scorer_failed", "timeout"]},
            "campaign": {"rounds": 5, "leaves": 2},
        }
        (dst / "case.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        paths.append(dst / "case.yaml")
    return paths[0], paths[1]


def test_fast_slow_two_case_sequential_async_advance_and_crash_restart(tmp_path, monkeypatch):
    """Fast case advances round 1->2 without waiting for slow case; warmup is not counted; restart after child snapshot recovers cleanly."""
    fast_case_path, slow_case_path = _make_two_cases(tmp_path)
    fast_case = load_case(fast_case_path, m=2)
    slow_case = load_case(slow_case_path, m=2)
    case_map = {fast_case.case_id: fast_case, slow_case.case_id: slow_case}

    model = ModelSpec("m", 32000, 1024, "off", "none", {}, {})
    provider = ProviderConfig("p", "openai-completions", "http://127.0.0.1:9/v1", "session", None, {"max_inflight": 8}, {}, None, {"m": model})

    class FakeScorer:
        name = "fake"
        supports_resources = True

        def descriptor(self, image: str) -> dict[str, str]:
            return {"runner": "fake", "image": image}

        def run(self, image, mounts, command, seconds, env, *, resources=None):
            in_path = next(src for src, target, ro in mounts if ro and target.endswith("candidate.json"))
            out_dir = next(src for src, target, ro in mounts if not ro)
            cand = json.loads(Path(in_path).read_text(encoding="utf-8"))
            xs = cand["x"]
            score = float(xs[0]) + 0.2 * float(xs[1]) + 0.05 * float(xs[2])
            (Path(out_dir) / "report.json").write_text(
                json.dumps({"status": "succeeded", "metrics": {"objective": score}}),
                encoding="utf-8",
            )
            return 0

    fake_scorer = FakeScorer()
    monkeypatch.setattr("ldm_rl.cases.scorer.build_scorer_runner", lambda *a, **kw: fake_scorer)
    monkeypatch.setattr(cli, "build_scorer_runner", lambda *a, **kw: fake_scorer)

    def write_fake_episode(spec, case, profile, ctx):
        from dataclasses import asdict

        from ldm_rl.episode.spec import EpisodeRecord, episode_dir

        out = episode_dir(ctx.data_root, spec)
        ep_id = out.relative_to(ctx.data_root).as_posix()
        if (out / "record.json").is_file():
            rec = json.loads((out / "record.json").read_text(encoding="utf-8"))
            return EpisodeRecord(**{**rec, "calls": Path(rec["calls"])})
        adapter = CaseAdapter(case)
        snap_round = int(spec.snapshot.rsplit("/r", 1)[1])
        sub_dir = out / "raw/agent/submission"
        sub_dir.mkdir(parents=True, exist_ok=True)
        c_payload = {
            "x": [
                round(0.2 + 0.3 * snap_round + 0.1 * spec.path_idx + (0.05 if case.case_id == "slow_case" else 0.0), 4),
                float(1 + spec.path_idx + 2 * snap_round),
                float(snap_round + 1),
            ]
        }
        cand_file = sub_dir / "c0.json"
        cand_file.write_text(json.dumps(c_payload), encoding="utf-8")
        (sub_dir / "submission.json").write_text(json.dumps([{"file": "c0.json"}]), encoding="utf-8")
        canonical_id = adapter._candidate(cand_file).canonical_key
        (out / "spec.json").write_text(json.dumps(asdict(spec)), encoding="utf-8")
        record = EpisodeRecord(
            episode_id=ep_id,
            status="ok",
            failure=None,
            submission=["c0.json"],
            admission=[{"canonical_id": canonical_id, "reason": None}],
            calls=out / "calls.jsonl",
            usage={},
            versions={},
        )
        (out / "calls.jsonl").write_text("", encoding="utf-8")
        (out / "record.json").write_text(json.dumps({**asdict(record), "calls": str(record.calls)}), encoding="utf-8")
        ctx.storage.put_tree(ep_id, out, plain=("spec.json", "record.json", "calls.jsonl"))
        ctx.index.upsert("episodes", [{"episode_id": ep_id, "run_id": spec.run_id, "case_id": case.case_id,
                                       "snapshot_id": spec.snapshot, "group_id": spec.group_id,
                                       "path_idx": spec.path_idx, "attempt": spec.attempt,
                                       "rollout_id": spec.rollout_id, "status": "ok", "failure": None}])
        return record

    # --- Part A: Fast/slow straggler-free 2-round sequential run + batched warmup + off-heartbeat advance ---
    store_a = LocalStorage(tmp_path / "store_a")
    data_a = tmp_path / "data_a"
    index_a = SqliteIndex(data_a / "index/db.sqlite")
    queue_a = SqliteQueue(index_a)
    deploy_a = {
        "scheduler": {
            "slots": {"episode": 6, "campaign": 0, "close": 4, "scorer": 4, "advance": 2},
            "duty_cycle": 1.0,
            "lease_sec": 30,
            "heartbeat_sec": 5,
            "retry_backoff_sec": 0,
            "poll_sec": 0.01,
        }
    }
    ctx_a = RunContext(data_a, store_a, index_a, {"p": provider}, "http://127.0.0.1:9", deploy_a)

    warmup_seen = []
    warmup_barrier = threading.Barrier(2, timeout=5.0)
    slow_r1_release = threading.Event()
    fast_r2_started_before_slow_r1_done = [False]
    scheduler_thread_id = [threading.get_ident()]
    advance_threads: list[int] = []

    orig_next_snapshot = cli.next_snapshot

    def tracked_next_snapshot(args, case, adapter):
        if getattr(args, "group_id", None) != "warmup":
            advance_threads.append(threading.get_ident())
        return orig_next_snapshot(args, case, adapter)

    monkeypatch.setattr(cli, "next_snapshot", tracked_next_snapshot)

    def run_ep_part_a(spec, case, profile, ctx):
        if spec.group_id == "warmup" and spec.path_idx == 0:
            warmup_seen.append(case.case_id)
            warmup_barrier.wait()
        if case.case_id == "slow_case" and spec.group_id == "g0" and spec.snapshot.endswith("/r1") and spec.path_idx == 1:
            assert slow_r1_release.wait(timeout=10.0), "fast_case r2 did not start while slow_case r1 was blocked!"
        if case.case_id == "fast_case" and spec.group_id == "g0" and spec.snapshot.endswith("/r2"):
            fast_r2_started_before_slow_r1_done[0] = True
            slow_r1_release.set()
        return write_fake_episode(spec, case, profile, ctx)

    monkeypatch.setattr("ldm_rl.episode.run_episode.run_episode", run_ep_part_a)
    monkeypatch.setattr(runtime, "scheduler", lambda c, q: Scheduler(q, build_backend(c.deploy), c, lambda: {"providers": {"p": {}}}))

    args_a = SimpleNamespace(
        ctx=ctx_a, queue=queue_a, data_root=data_a,
        cases=[fast_case_path, slow_case_path], sampling="sequential",
        teacher="p/m", student="p/m", student_rounds=2, reward="all",
        gpus="", from_stage="sample", through_stage="reward", train_cmd=None,
        run_id="seqA", group_id="g0", m=2, seed=7, n_mc=32, scorer_parallel=2,
        profile=PROFILE_DIR, failure_reward=0.0, capture_store_path=None,
    )
    assert cli.pipeline(args_a) == 0

    # Both cases' warmups ran concurrently in a single batched queue run.
    assert set(warmup_seen) == {"fast_case", "slow_case"}
    # Fast case advanced into round 2 while slow case was still blocked in round 1!
    assert fast_r2_started_before_slow_r1_done[0] is True
    # Advance (GP fit + next_snapshot) executed strictly off the scheduler heartbeat thread!
    assert len(advance_threads) == 2
    assert all(tid != scheduler_thread_id[0] for tid in advance_threads)
    # Warmup never counted toward student_rounds: exactly r1 and r2 for both cases, no r3!
    for cid in ("fast_case", "slow_case"):
        assert (data_a / f"groups/seqA/{cid}/seqA--warmup/r1/g0/close.json").is_file()
        assert (data_a / f"groups/seqA/{cid}/seqA--g0/r2/g0/close.json").is_file()
        assert not (data_a / f"snapshots/{cid}/seqA--g0/r3/meta.json").exists()
        for snap in (f"{cid}/seqA--warmup/r1", f"{cid}/seqA--g0/r2"):
            gdir = data_a / "groups/seqA" / snap / "g0"
            assert json.loads((gdir / "close.json").read_text())["status"] == "complete"
            rows = cli._lines(gdir / "rewards.jsonl")
            assert {r["type"] for r in rows} == {"qei_single", "qei_marginal", "measured_attribution"}
            assert all(r["status"] != "pending" for r in rows)

    # --- Part B: Crash between child snapshot publish and child group.json creation, then OSS restart ---
    store_b = LocalStorage(tmp_path / "store_b")
    data_b1 = tmp_path / "data_b1"
    index_b1 = SqliteIndex(data_b1 / "index/db.sqlite")
    queue_b1 = SqliteQueue(index_b1)
    ctx_b1 = RunContext(data_b1, store_b, index_b1, {"p": provider}, "http://127.0.0.1:9", deploy_a)

    # Run 1 round first to complete warmup + r1 cleanly for both cases.
    monkeypatch.setattr("ldm_rl.episode.run_episode.run_episode", write_fake_episode)
    monkeypatch.setattr(cli, "next_snapshot", orig_next_snapshot)
    args_b1 = SimpleNamespace(**{**vars(args_a), "ctx": ctx_b1, "queue": queue_b1, "data_root": data_b1, "run_id": "seqB", "student_rounds": 1})
    assert cli.pipeline(args_b1) == 0

    # Simulate crash #1 (fast_case): child snapshot r2 is ALREADY published to storage,
    # but child group.json has NOT been created yet!
    r2_fast = cli.next_snapshot(
        SimpleNamespace(data_root=data_b1, run_id="seqB", group_id="g0", from_snapshot="fast_case/seqB--warmup/r1", ctx=ctx_b1),
        fast_case,
        CaseAdapter(fast_case),
    )
    assert r2_fast["snapshot_id"] == "fast_case/seqB--g0/r2"
    assert store_b.exists("snapshots/fast_case/seqB--g0/r2/meta.json")
    assert not store_b.exists("groups/seqB/fast_case/seqB--g0/r2/g0/group.json")

    # Simulate crash #2 (slow_case): child snapshot r2 AND child group.json AND 1 of 2 episodes exist!
    r2_slow = cli.next_snapshot(
        SimpleNamespace(data_root=data_b1, run_id="seqB", group_id="g0", from_snapshot="slow_case/seqB--warmup/r1", ctx=ctx_b1),
        slow_case,
        CaseAdapter(slow_case),
    )
    from ldm_rl.scheduler.planning import save_group
    slow_r2_tasks = save_group(
        ctx_b1, queue_b1, case_path=slow_case_path, case=slow_case, run_id="seqB",
        snapshot=r2_slow["snapshot_id"], group_id="g0", model_ref="p/m", m=2, seed=7,
        profile=PROFILE_DIR, failure_reward=0.0, reward_types=["qei_single", "qei_marginal", "measured"],
        n_mc=32, scorer_parallel=2,
    )
    saved_slow_rollout_ids = [t.payload["spec"]["rollout_id"] for t in slow_r2_tasks]
    assert all(saved_slow_rollout_ids)
    # Complete only p0-a0 of slow_case r2 before "crash".
    from ldm_rl.episode.spec import EpisodeSpec, ModelEndpoint
    p0_payload = slow_r2_tasks[0].payload["spec"]
    write_fake_episode(EpisodeSpec(**{**p0_payload, "endpoint": ModelEndpoint(**p0_payload["endpoint"])}), slow_case, PROFILE_DIR, ctx_b1)

    # Restart on a completely fresh data_root & SQLite DB rebuilt solely from storage!
    data_b2 = tmp_path / "data_b2"
    index_b2 = SqliteIndex(data_b2 / "index/db.sqlite")
    queue_b2 = SqliteQueue(index_b2)
    ctx_b2 = RunContext(data_b2, store_b, index_b2, {"p": provider}, "http://127.0.0.1:9", deploy_a)
    rebuild_index(store_b, index_b2, "seqB")
    cli.rebuild_tasks(ctx_b2, queue_b2, "seqB")

    executed_after_restart: list[str] = []

    def tracked_restart_ep(spec, case, profile, ctx):
        executed_after_restart.append(f"{spec.snapshot}/p{spec.path_idx}")
        return write_fake_episode(spec, case, profile, ctx)

    monkeypatch.setattr("ldm_rl.episode.run_episode.run_episode", tracked_restart_ep)
    train_env_snapshots = []

    def fake_train(cmd, *, shell, env, check):
        train_env_snapshots.append(json.loads(env["LDM_RL_SNAPSHOTS"]))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(cli.subprocess, "run", fake_train)

    args_b2 = SimpleNamespace(
        **{**vars(args_a), "ctx": ctx_b2, "queue": queue_b2, "data_root": data_b2,
           "run_id": "seqB", "student_rounds": 2, "through_stage": "train", "train_cmd": "echo ok"}
    )
    assert cli.pipeline(args_b2) == 0

    # Fast case generated exactly 1 child group (r2/g0) with matching lineage; slow case reused exact rollout_ids
    # and did NOT re-execute already-completed slow_case/seqB--g0/r2/p0!
    assert "slow_case/seqB--g0/r2/p0" not in executed_after_restart
    assert "slow_case/seqB--g0/r2/p1" in executed_after_restart
    assert "fast_case/seqB--g0/r2/p0" in executed_after_restart
    assert "fast_case/seqB--g0/r2/p1" in executed_after_restart

    fast_child_groups = [k for k in store_b.list("groups/seqB/fast_case/seqB--g0/") if k.endswith("/group.json")]
    assert fast_child_groups == ["groups/seqB/fast_case/seqB--g0/r2/g0/group.json"]
    fast_r2_meta = json.loads(store_b.read_bytes("snapshots/fast_case/seqB--g0/r2/meta.json"))
    assert fast_r2_meta["parent_snapshot_id"] == "fast_case/seqB--warmup/r1"

    slow_r2_plan = json.loads(store_b.read_bytes("groups/seqB/slow_case/seqB--g0/r2/g0/group.json"))
    restarted_slow_rollout_ids = [t["payload"]["spec"]["rollout_id"] for t in slow_r2_plan["tasks"]]
    assert restarted_slow_rollout_ids == saved_slow_rollout_ids

    # Complete all_snaps passed to train stage (excluding warmup r0).
    assert train_env_snapshots == [{
        "fast_case": ["fast_case/seqB--warmup/r1", "fast_case/seqB--g0/r2"],
        "slow_case": ["slow_case/seqB--warmup/r1", "slow_case/seqB--g0/r2"],
    }]

    # Bit-exact reward parity with the uninterrupted run (Part A) on every case and round!
    for cid in ("fast_case", "slow_case"):
        for r_suffix in ("--warmup/r1", "--g0/r2"):
            rows_a = cli._lines(data_a / f"groups/seqA/{cid}/seqA{r_suffix}/g0/rewards.jsonl")
            rows_b = cli._lines(data_b2 / f"groups/seqB/{cid}/seqB{r_suffix}/g0/rewards.jsonl")
            key = lambda r: (r["episode_id"].rsplit("/", 1)[-1], r["type"])
            vals_a = [(key(r), r["status"], r["value"]) for r in sorted(rows_a, key=key)]
            vals_b = [(key(r), r["status"], r["value"]) for r in sorted(rows_b, key=key)]
            assert vals_a == vals_b
            assert len(vals_b) == 6  # 2 episodes x 3 reward types
            # Check conservation explicitly on restarted measured rewards.
            from ldm_rl.reward.measured import GroupClose
            from ldm_rl.reward.types import Reward
            snap_b = f"{cid}/seqB{r_suffix}"
            c_doc = json.loads((data_b2 / "groups/seqB" / snap_b / "g0/close.json").read_text())
            close_obj = GroupClose(**c_doc)
            inc = json.loads((data_b2 / "snapshots" / snap_b / "private/incumbent.json").read_text())["I_t"]
            eps_b, _, ready_b = cli._episodes(data_b2, "seqB", snap_b, "g0", CaseAdapter(case_map[cid]), 2)
            assert ready_b
            meas = reward_measured(eps_b, close_obj, utility=case_map[cid].reward["utility"], incumbent=inc)
            check_conservation(meas, close_obj)
            assert all(isinstance(r, Reward) for r in meas)


def test_ephemeral_backend_respects_global_scorer_semaphore(tmp_path):
    """HIGH #1a: concurrent close tasks in ephemeral mode must stay within slots.scorer."""
    import threading

    from ldm_rl.cases.scorer import SandboxScorerRunner
    from ldm_rl.sandbox.base import ExecResult
    from ldm_rl.scheduler.backend import LocalDockerBackend

    backend = LocalDockerBackend({"scorer": 2, "close": 4})
    active = 0
    peak = 0
    lock = threading.Lock()

    class CountingProvider:
        def create(self, spec):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            time.sleep(0.05)
            return "sid"

        def exec(self, sid, cmd, *, timeout_sec, cancel=None):
            return ExecResult(0, b"", b"", False, 0.01)

        def write(self, sid, path, src):
            pass

        def kill(self, sid):
            nonlocal active
            with lock:
                active -= 1

    runner = SandboxScorerRunner(
        CountingProvider(),
        {"provider": "p", "cpu": 1, "memory": "1Gi"},
        "p",
        {},
        slot_semaphore=backend._scorer_sem,
    )
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(runner.run, "img:v1", [], ["true"], 10, {}) for _ in range(6)]
        assert [f.result() for f in futs] == [0] * 6
    assert peak <= 2


def test_close_group_defer_dispatch_keeps_not_started_and_records_sid(tmp_path):
    """HIGH #2: with defer_dispatch_mark=True, queued candidate stays not_started until notify_scorer_dispatch fires."""
    from ldm_rl.cases.scorer import notify_scorer_dispatch
    from ldm_rl.reward.measured import close_group

    snap = {
        "data_root": tmp_path,
        "run_id": "r1",
        "snapshot_id": "c/r1/r0",
        "group_id": "g0",
        "selector_config": {"k": 1},
        "failure_reward": 0.0,
    }
    eps = [{"status": "ok", "admission": [{"canonical_id": "c0", "reason": None}]}]
    close_path = tmp_path / "groups/r1/c/r1/r0/g0/close.json"
    observed = {}

    def evaluate(cid):
        # Before notify_scorer_dispatch (e.g. while waiting on pool slot), close.json MUST still say not_started!
        observed["before"] = json.loads(close_path.read_text())["receipts"][cid]
        notify_scorer_dispatch({"sandbox_id": "sb-99", "job_id": "job-42"})
        observed["during"] = json.loads(close_path.read_text())["receipts"][cid]
        return {"status": "succeeded", "utility": 1.25}

    res = close_group(snap, eps, select=lambda pool: ["c0"], evaluate=evaluate, k=1, remaining=2, defer_dispatch_mark=True)
    assert res.status == "complete"
    assert observed["before"] == {"status": "not_started"}
    assert observed["during"] == {"status": "unknown", "sandbox_id": "sb-99", "job_id": "job-42"}


def test_tts_evaluator_persists_inflight_unknown_before_dispatch(tmp_path):
    """HIGH #3: interrupted accepted TTS score leaves durable unknown marker preventing double scoring on resume."""
    from ldm_tts.contracts import Candidate
    from ldm_tts.contracts.evaluation import EvaluationPaused

    from ldm_rl.cases.scorer import notify_scorer_dispatch
    from ldm_rl.tts.campaign import _Evaluator

    run_dir = tmp_path / "camp"
    run_dir.mkdir()
    (run_dir / "budget.json").write_text(json.dumps({"metadata": {"engine_active_selection": {"round_idx": 0}}}))
    calls = 0

    class CrashAfterDispatchAdapter:
        case = SimpleNamespace(public={"metric_keys": ["objective"]})

        def evaluate(self, cand):
            nonlocal calls
            calls += 1
            notify_scorer_dispatch({"sandbox_id": "sb-tts-1", "job_id": "job-tts-1"})
            raise KeyboardInterrupt("simulated controller kill mid-score")

    ev = _Evaluator(CrashAfterDispatchAdapter(), run_dir, max_workers=1)
    cand = Candidate("c0", "{}", "k0")
    with pytest.raises(KeyboardInterrupt):
        ev._evaluate_one(cand, 0)
    assert calls == 1

    # Resume sees durable unknown marker and refuses silent replay!
    with pytest.raises(EvaluationPaused) as exc_info:
        ev._evaluate_one(cand, 0)
    assert getattr(exc_info.value, "ambiguous", False) is True
    assert calls == 1


def test_reward_only_resume_does_not_lease_queued_advance_or_episode(tmp_path):
    """HIGH #5: allow_advance=False and allow_episode=False prevent leasing queued advance/episode tasks."""
    from ldm_rl.index import SqliteIndex, SqliteQueue, Task
    from ldm_rl.scheduler.backend import TaskResult
    from ldm_rl.scheduler.loop import Scheduler

    idx = SqliteIndex(f"sqlite:///{tmp_path / 'idx.db'}")
    q = SqliteQueue(idx)
    q.put([
        Task("close:r/s/g0", "close", "r", None, {}),
        Task("advance:r/s/g0", "advance", "r", None, {}),
        Task("episode:r/s2/g0/p0-a0", "episode", "r", "p", {}),
    ])
    ran = []

    class FakeBackend:
        def slots(self):
            return {"episode": 2, "campaign": 1, "close": 2, "advance": 2}

        def run(self, task, ctx):
            ran.append(task.task_id)
            return TaskResult(task.task_id, "done", {"status": "complete"})

    ctx = SimpleNamespace(
        data_root=tmp_path,
        deploy={"scheduler": {"duty_cycle": 1.0, "lease_sec": 30, "heartbeat_sec": 5, "retry_backoff_sec": 0, "poll_sec": 0.01}},
        providers={"p": SimpleNamespace(limits={"max_inflight": 4})},
    )
    sched = Scheduler(q, FakeBackend(), ctx, lambda: {"providers": {"p": {}}})
    sched.run("r", allow_close=True, allow_advance=False, allow_episode=False)
    assert ran == ["close:r/s/g0"]
    states = {t.task_id: t.state for t in q.list("r")}
    assert states == {"close:r/s/g0": "done", "advance:r/s/g0": "pending", "episode:r/s2/g0/p0-a0": "pending"}


def test_dispatch_hook_storage_error_becomes_retryable_infra_not_grader_failed(tmp_path):
    """Sol R2 HIGH #2: OSS PUT failure during pre-dispatch hook must raise ScorerInfraError(ambiguous=False), never failed verdict."""
    from ldm_rl.cases.scorer import ScorerInfraError, notify_scorer_dispatch, scorer_dispatch_hook

    def failing_oss_put(info):
        raise RuntimeError("STS ExpiredToken on PUT close.json")

    with pytest.raises(ScorerInfraError, match="failed to persist pre-dispatch marker") as exc_info:
        with scorer_dispatch_hook(failing_oss_put):
            notify_scorer_dispatch({"sandbox_id": "sb-1", "job_id": "j-1"})
    assert exc_info.value.ambiguous is False
    assert exc_info.value.sandbox_id == "sb-1"
    assert exc_info.value.job_id == "j-1"


def test_tts_evaluator_oss_only_recovery_prevents_double_score(tmp_path):
    """Sol R2 HIGH #3: replacement controller restoring from storage sees persisted unknown marker and refuses replay."""
    from ldm_tts.contracts import Candidate
    from ldm_tts.contracts.evaluation import EvaluationPaused

    from ldm_rl.cases.scorer import notify_scorer_dispatch
    from ldm_rl.storage import LocalStorage
    from ldm_rl.tts.campaign import _Evaluator

    store = LocalStorage(tmp_path / "oss")
    run1 = tmp_path / "ctrl1/camp"
    run1.mkdir(parents=True)
    (run1 / "budget.json").write_text(json.dumps({"metadata": {"engine_active_selection": {"round_idx": 0}}}))
    calls = 0

    class CrashAdapter:
        case = SimpleNamespace(public={"metric_keys": ["objective"]})

        def evaluate(self, cand):
            nonlocal calls
            calls += 1
            notify_scorer_dispatch({"sandbox_id": "sb-oss-1", "job_id": "j-oss-1"})
            raise KeyboardInterrupt("controller died mid-score")

    ev1 = _Evaluator(CrashAdapter(), run1, max_workers=1, storage=store, storage_prefix="campaigns/d609/r1")
    cand = Candidate("c0", "{}", "k0")
    with pytest.raises(KeyboardInterrupt):
        ev1._evaluate_one(cand, 0)
    assert calls == 1
    assert store.exists("campaigns/d609/r1/receipts/r1.jsonl")

    # Fresh replacement controller with EMPTY local receipts dir restores marker from OSS and refuses replay!
    run2 = tmp_path / "ctrl2/camp"
    run2.mkdir(parents=True)
    (run2 / "budget.json").write_text(json.dumps({"metadata": {"engine_active_selection": {"round_idx": 0}}}))
    ev2 = _Evaluator(CrashAdapter(), run2, max_workers=1, storage=store, storage_prefix="campaigns/d609/r1")
    with pytest.raises(EvaluationPaused) as exc_info:
        ev2._evaluate_one(cand, 0)
    assert getattr(exc_info.value, "ambiguous", False) is True
    assert calls == 1
