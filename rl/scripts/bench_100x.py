#!/usr/bin/env python3
"""Reproducible micro- & macro-benchmark suite for ldm_rl hot paths."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np
from ldm_tts.contracts import Candidate
from ldm_tts.optimization.records import BOObservation, SurrogateVector

from ldm_rl.cases.gp import AdditiveGPSurrogate, ModularGPSelector, ModularGPSurrogate
from ldm_rl.index.database import SqliteIndex
from ldm_rl.index.queue import SqliteQueue, Task
from ldm_rl.index.rebuild import rebuild_index
from ldm_rl.normalize.replay import normalize_responses
from ldm_rl.reward.rewards import reward_marginal
from ldm_rl.storage.local import LocalStorage
from ldm_rl.tts.tree_weights import call_weights


def run_benchmarks() -> dict[str, float]:
    rng = np.random.default_rng(42)
    out: dict[str, float] = {}

    # 1. ModularGPSurrogate ARD fit (N=60, D=25)
    n, d = 60, 25
    x = rng.normal(size=(n, d))
    y = np.sin(x[:, 0]) + 0.5 * x[:, 1]
    obs = [
        BOObservation(f"c{i}", (float(y[i]),), SurrogateVector(tuple(x[i]), "v1", f"c{i}", {"representable": True}))
        for i in range(n)
    ]
    t0 = time.perf_counter()
    gp_ard = ModularGPSurrogate(obs, kernel_kind="ard_matern52", continuous_dims=range(d), feature_version="v1")
    out["ard_gp_fit_ms"] = round((time.perf_counter() - t0) * 1000, 3)

    # 2. AdditiveGPSurrogate D609-like fit (N=80, cat=11, cont=225)
    n2, c2, r2 = 80, 11, 225
    x2 = np.hstack([rng.integers(0, 20, size=(n2, c2)).astype(float), rng.normal(size=(n2, r2))])
    y2 = rng.normal(size=n2)
    obs2 = [
        BOObservation(f"p{i}", (float(y2[i]),), SurrogateVector(tuple(x2[i]), "v1", f"p{i}", {"representable": True}))
        for i in range(n2)
    ]
    t0 = time.perf_counter()
    AdditiveGPSurrogate(obs2, categorical_dims=range(c2), continuous_dims=range(c2, c2 + r2), feature_version="v1")
    out["additive_gp_fit_ms"] = round((time.perf_counter() - t0) * 1000, 3)

    # 3. ModularGPSurrogate predict_record x 256
    xq = rng.normal(size=(256, d))
    t0 = time.perf_counter()
    for i in range(256):
        gp_ard.predict_record(f"q{i}", xq[i])
    out["predict_record_256_ms"] = round((time.perf_counter() - t0) * 1000, 3)

    # 4. ModularGPSelector.select (ei_kb, P=128, k=32)
    sel = ModularGPSelector(
        objective_name="score", direction="maximize", kernel_kind="ard_matern52",
        continuous_dims=range(d), feature_version="v1", pool_size=128, name="ei_kb",
    )
    sel.gp = gp_ard
    sel.history = obs
    cands = [Candidate(f"q{i}", "{}", f"q{i}", source="s") for i in range(128)]
    reps = {f"q{i}": SurrogateVector(tuple(xq[i]), "v1", f"q{i}", {"representable": True}) for i in range(128)}
    t0 = time.perf_counter()
    sel.select(cands, reps, count=32, round_idx=0)
    out["selector_ei_kb_ms"] = round((time.perf_counter() - t0) * 1000, 3)

    # 5. reward_marginal (m=64 paths, P=260, n_mc=2048)
    m = 64
    snap = {"snapshot_id": "s0", "gp": {"available": True, **gp_ard.snapshot_fields()}, "incumbent": {"I_t": 0.5}}
    shared_ids = [f"sh{j}" for j in range(4)]
    shared_feats = {sid: rng.normal(size=d).tolist() for sid in shared_ids}
    eps = []
    for i in range(m):
        uids = [f"u{i}_{j}" for j in range(4)]
        feats = {**shared_feats, **{u: rng.normal(size=d).tolist() for u in uids}}
        eps.append({
            "episode_id": f"e{i}", "rollout_id": f"r{i}", "status": "ok",
            "admission": [{"canonical_id": cid, "reason": None} for cid in uids + shared_ids[:2]],
            "features_by_canonical_id": feats,
        })
    t0 = time.perf_counter()
    reward_marginal(snap, eps, n_mc=2048, seed=0)
    out["reward_marginal_64x260_ms"] = round((time.perf_counter() - t0) * 1000, 3)

    # 6. tree_weights (500 leaves, depth 8)
    nodes = [{"node_id": "n0", "parent_node_id": None}]
    calls = [{"call_id": "c0_0", "node_id": "n0", "seq": 0}]
    nid, leaves = 1, []
    for _ in range(500):
        parent = "n0"
        for _ in range(8):
            cur = f"n{nid}"
            nid += 1
            nodes.append({"node_id": cur, "parent_node_id": parent})
            for s in range(2):
                calls.append({"call_id": f"c{cur}_{s}", "node_id": cur, "seq": s})
            parent = cur
        leaves.append(parent)
    omega = {leaf: float(i) for i, leaf in enumerate(leaves)}
    t0 = time.perf_counter()
    call_weights(nodes, calls, leaves, omega)
    out["tree_weights_500_leaves_ms"] = round((time.perf_counter() - t0) * 1000, 3)

    # 7. normalize_responses (10 consecutive calls)
    fixture = Path(__file__).resolve().parents[1] / "tests/fixtures/wire/openai-responses/01-text.bin"
    items = [{
        "id": "call_0", "response_path": str(fixture), "status": 200,
        "content_type": "text/event-stream", "api": "openai-responses",
        "model": "gpt-4o", "context_window": 128000,
    }]
    # Warm-up excluded only if desired; we measure all 10 calls directly from cold or warm.
    t0 = time.perf_counter()
    for _ in range(10):
        normalize_responses(items)
    out["normalize_10_calls_cold_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    t0 = time.perf_counter()
    for _ in range(10):
        normalize_responses(items)
    out["normalize_10_calls_warm_ms"] = round((time.perf_counter() - t0) * 1000, 3)

    # 8. rebuild_index (300 episodes + 900 rewards) + queue.put (300 tasks)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for i in range(300):
            ep_dir = root / f"episodes/r1/c/s/g/p{i}-a0"
            ep_dir.mkdir(parents=True)
            (ep_dir / "record.json").write_text(json.dumps({
                "episode_id": f"episodes/r1/c/s/g/p{i}-a0", "status": "ok", "failure": None,
            }))
            (ep_dir / "spec.json").write_text(json.dumps({
                "endpoint": {"provider": "p", "model": "m"}, "path_idx": i, "attempt": 0,
            }))
        g_dir = root / "groups/r1/c/s/g"
        g_dir.mkdir(parents=True)
        (g_dir / "group.json").write_text(json.dumps({"m": 300, "failure_reward": 0.0}))
        (g_dir / "rewards.jsonl").write_text("".join(
            json.dumps({
                "episode_id": f"episodes/r1/c/s/g/p{i}-a0", "snapshot_id": "c/s", "group_id": "g",
                "type": k, "value": 0.1, "status": "ok",
            }) + "\n"
            for i in range(300) for k in ("qei_single", "qei_marginal", "measured_attribution")
        ))
        idx = SqliteIndex(root / "idx.db")
        t0 = time.perf_counter()
        rebuild_index(LocalStorage(root), idx, "r1")
        out["rebuild_index_1200_rows_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        q = SqliteQueue(idx)
        tasks = [Task(f"episode:r1/c/s/g/p{i}-a0", "episode", "r1", "p", {"i": i}) for i in range(300)]
        t0 = time.perf_counter()
        q.put(tasks)
        out["queue_put_300_tasks_ms"] = round((time.perf_counter() - t0) * 1000, 3)

    return out


if __name__ == "__main__":
    print(json.dumps(run_benchmarks(), indent=2))
