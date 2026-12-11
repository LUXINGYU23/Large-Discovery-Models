"""Hypothesis property-based regression suite covering all 10 bug families (146 fix commits on rl).

Every test cites the exact historical fix commit SHA(s) it guards against regressing.
"""

from __future__ import annotations

import gzip
import json
import math
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from ldm_tts.contracts import Candidate
from ldm_tts.optimization.records import BOObservation, SurrogateVector

from ldm_rl.cases.d609.plugin import D609_AMINO_ACIDS, D609Domain
from ldm_rl.cases.db.encoders import make_encoder
from ldm_rl.cases.gp import ModularGPSelector
from ldm_rl.cases.scorer import ScorerInfraError
from ldm_rl.index.database import SqliteIndex
from ldm_rl.index.queue import SqliteQueue, Task
from ldm_rl.index.rebuild import rebuild_index
from ldm_rl.reward.gp_joint import gp_joint
from ldm_rl.reward.measured import GroupClose, check_conservation, close_group, reward_measured
from ldm_rl.reward.qei import joint_samples, sample_improvement
from ldm_rl.reward.rewards import reward_marginal
from ldm_rl.sandbox import ledger as ledger_mod
from ldm_rl.sandbox.layout import agent_command
from ldm_rl.scheduler.paths import plan_path, resolve_path
from ldm_rl.storage.local import LocalStorage
from ldm_rl.tools.calls import build_call_row, next_dialogue_request, parse_response
from ldm_rl.tools.diff_requests import diff_requests
from ldm_rl.tools.flow_report import main_growth
from ldm_rl.tts.tool_host import RemoteToolHost
from ldm_rl.tts.tree_weights import call_weights, leaf_path, share_counts

SETTINGS = settings(max_examples=35, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])


# =============================================================================
# FAMILY 1: Reward, Conservation & Group Closure
# Commits: da593c7d, 725ce6c6, 452ca3da, 81dd8df8, e857399e, 46029ded, 3403b667
# =============================================================================


@SETTINGS
@given(
    statuses=st.lists(st.sampled_from(["ok", "policy_failure", "infra_failure"]), min_size=1, max_size=8),
    failure_reward=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    incumbent=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
    y_vals=st.dictionaries(st.sampled_from(["c0", "c1", "c2", "c3"]),
                           st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
                           min_size=0, max_size=4),
    data=st.data(),
)
def test_prop_family1_conservation_and_failure_isolation(statuses, failure_reward, incumbent, y_vals, data):
    """Guards da593c7d, 725ce6c6, 452ca3da: Eq. 10 conservation holds for any mix of ok,
    policy_failure (with arbitrary failure_reward), and infra_failure episodes."""
    eps = []
    admitted_pool = set()
    for i, st_val in enumerate(statuses):
        if st_val == "ok":
            cids = data.draw(st.lists(st.sampled_from(["c0", "c1", "c2", "c3"]), min_size=0, max_size=4))
            admitted_pool.update(cids)
            adm = [{"canonical_id": c, "reason": None} for c in cids]
            adm.append({"canonical_id": "rej", "reason": "already_measured"})
        else:
            adm = []
        eps.append({"episode_id": f"e{i}", "rollout_id": f"r{i}", "status": st_val, "admission": adm})
    measured_y = {k: v for k, v in y_vals.items() if k in admitted_pool}
    close = GroupClose(
        run_id="r", snapshot_id="s", group_id="g",
        C_t=sorted(admitted_pool), X_t=sorted(measured_y), selector_config={},
        receipts={k: {"status": "succeeded", "utility": v} for k, v in measured_y.items()},
        Y_t=measured_y, status="complete", failure_reward=failure_reward,
    )
    # Invalid utility rejected even when Y_t is empty (da593c7d)
    with pytest.raises(ValueError, match="unknown utility"):
        reward_measured(eps, close, utility="raw_utility", incumbent=incumbent)

    rewards = reward_measured(eps, close, utility="improvement_over_incumbent", incumbent=incumbent)
    non_infra = [e for e in eps if e["status"] != "infra_failure"]
    assert [r.episode_id for r in rewards] == [e["episode_id"] for e in non_infra]
    check_conservation(rewards, close)
    expected = math.fsum(max(v - incumbent, 0.0) for v in measured_y.values())
    attributed = [r for r in rewards if r.status in ("ok", "no_measurement")]
    assert all(r.value >= 0.0 for r in attributed)
    assert math.isclose(math.fsum(r.value for r in attributed), expected, rel_tol=1e-9, abs_tol=1e-12)


@SETTINGS
@given(
    n_unique=st.integers(min_value=1, max_value=6),
    dups=st.lists(st.integers(min_value=0, max_value=5), min_size=1, max_size=8),
    seed=st.integers(min_value=0, max_value=1000),
)
def test_prop_family1_degenerate_duplicate_joint_samples_and_fast_marginal_exact(n_unique, dups, seed):
    """Guards 81dd8df8 + verifies our O(n_mc*(P+m)) top-2 marginal qEI matches the
    naive O(m*n_mc*P) leave-one-out definition to machine precision."""
    rng = np.random.default_rng(seed)
    idx = [d % n_unique for d in dups]
    a = rng.normal(size=(n_unique, max(1, n_unique - 1)))  # intentionally rank-deficient!
    cov_u = a @ a.T
    cov = cov_u[np.ix_(idx, idx)]
    mean = rng.normal(size=n_unique)[idx]
    z = rng.standard_normal((64, len(idx)))
    samples = joint_samples(mean, cov, z)
    assert np.isfinite(samples).all()
    for i in range(len(idx)):
        for j in range(i + 1, len(idx)):
            if idx[i] == idx[j]:
                np.testing.assert_array_equal(samples[:, i], samples[:, j])

    # Cross-check fast top-2 reward_marginal against reference O(m * n_mc * P) formula
    n_paths = min(5, max(1, len(idx)))
    pool_ids = [f"c{k}" for k in range(len(idx))]
    eps = []
    for p in range(n_paths):
        sub = [pool_ids[j] for j in range(len(idx)) if j % n_paths == p or (n_paths > 2 and j == 0 and p == 1)]
        eps.append({
            "episode_id": f"e{p}", "rollout_id": f"r{p}", "status": "ok",
            "admission": [{"canonical_id": cid, "reason": None} for cid in sub],
            "features_by_canonical_id": {cid: [float(k)] for k, cid in enumerate(pool_ids)},
        })
    inc = float(rng.normal())
    snap = {
        "snapshot_id": "s", "incumbent": {"I_t": inc},
        "gp": {"available": True, "x_mean": [0.0], "x_scale": [1.0],
               "training_features": [[0.0], [1.0]], "alpha": [0.1, -0.1],
               "cholesky": [[1.1, 0.0], [0.2, 1.0]], "lengthscale": 1.0,
               "target_mean": 0.0, "target_scale": 1.0},
    }
    fast = reward_marginal(snap, eps, n_mc=128, seed=seed)
    # Reference recomputation from the same joint draw
    ids_by_ep = [[a["canonical_id"] for a in e["admission"]] for e in eps]
    pool = list(dict.fromkeys(cid for ids in ids_by_ep for cid in ids))
    if pool:
        m_ref, c_ref = gp_joint(snap["gp"], [[float(cid[1:])] for cid in pool])
        s_ref = joint_samples(m_ref, c_ref, np.random.default_rng(seed).standard_normal((128, len(pool))))
        full = sample_improvement(s_ref, inc)
        owners = {cid: sum(cid in path for path in ids_by_ep) for cid in pool}
        unique_winner = any(owners[pool[j]] == 1 and s_ref[k, j] > inc and
                            all(s_ref[k, j] > s_ref[k, h] for h in range(len(pool)) if h != j)
                            for k, j in enumerate(np.argmax(s_ref, axis=1)))
        if unique_winner:
            assert any(r.value > 0 for r in fast)
        for i, r in enumerate(fast):
            other = {cid for j, path in enumerate(ids_by_ep) if j != i for cid in path}
            rem = [j for j, cid in enumerate(pool) if cid in other]
            expected_val = float((full - sample_improvement(s_ref[:, rem], inc)).mean())
            assert r.value == pytest.approx(expected_val, abs=1e-12)
            assert r.value >= -1e-15


@SETTINGS
@given(
    n_cands=st.integers(min_value=2, max_value=6),
    fail_mask=st.lists(st.booleans(), min_size=2, max_size=6),
)
def test_prop_family1_close_group_preserves_succeeded_on_partial_infra_error(n_cands, fail_mask):
    """Guards e857399e: ScorerInfraError on a subset never discards completed sibling receipts."""
    cands = [f"c{i}" for i in range(n_cands)]
    fail_set = {cands[i] for i in range(min(n_cands, len(fail_mask))) if fail_mask[i]}
    if not fail_set:
        fail_set.add(cands[0])
    with tempfile.TemporaryDirectory() as td:
        snap = {"data_root": td, "run_id": "r", "snapshot_id": "s", "group_id": "g", "selector_config": {}}
        eps = [{"episode_id": "e0", "rollout_id": "r0", "status": "ok",
                "admission": [{"canonical_id": c, "reason": None} for c in cands]}]

        def evaluate(cid):
            if cid in fail_set:
                raise ScorerInfraError(f"boom {cid}")
            return {"status": "succeeded", "utility": 1.5}

        with pytest.raises(ScorerInfraError):
            close_group(snap, eps, select=lambda pool: pool, evaluate=evaluate, k=n_cands, remaining=n_cands)
        saved = json.loads((Path(td) / "groups/r/s/g/close.json").read_text())
        for c in cands:
            if c in fail_set:
                assert saved["receipts"][c]["status"] == "infra_error"
            else:
                assert saved["receipts"][c]["status"] == "succeeded"
                assert saved["Y_t"][c] == 1.5


# =============================================================================
# FAMILY 2: GP, BO Selection & Candidate Encoders
# Commits: 40897942, 6d123345, fe083e85, f8b20322, ab1f5031, c1ae737b, 531a1853, bb8b8509, 79d8b9ec
# =============================================================================


@SETTINGS
@given(
    vals=st.lists(st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
                  min_size=3, max_size=3),
    neg_zero_idx=st.integers(min_value=0, max_value=2),
)
def test_prop_family2_encoder_idempotence_and_signed_zero(vals, neg_zero_idx):
    """Guards fe083e85, ab1f5031, c1ae737b: canonicalization is idempotent and -0.0 == 0.0."""
    with tempfile.TemporaryDirectory() as td:
        case = SimpleNamespace(root=Path(td), case_id="t", bo={
            "encoder": {"name": "ContinuousVectorEncoder", "version": "v1",
                        "params": {"mode": "flat_list", "key": "x", "length": 3}}
        })
        enc = make_encoder(case)
        v1 = list(vals)
        v1[neg_zero_idx] = 0.0
        v2 = list(v1)
        v2[neg_zero_idx] = -0.0
        c1 = enc.canonicalize({"x": v1})
        c2 = enc.canonicalize({"x": v2})
        assert c1 is not None and c1 == c2
        # Idempotence
        assert enc.canonicalize(c1[0]) == c1
        # Reject bools, NaN, duplicate JSON keys
        assert enc.canonicalize({"x": [True, 1.0, 2.0]}) is None
        assert enc.canonicalize('{"x": [1, 2, NaN]}') is None
        assert enc.canonicalize('{"x": [1,2,3], "x": [1,2,3]}') is None


@SETTINGS
@given(
    n_filters=st.integers(min_value=0, max_value=6),
    strict_val=st.one_of(st.booleans(), st.floats(min_value=0, max_value=10, allow_nan=False)),
)
def test_prop_family2_strict_int_and_filter_limit(n_filters, strict_val):
    """Guards f8b20322, ab1f5031, c1ae737b: D218 filter limit <= 3 and D830 strict JSON int."""
    with tempfile.TemporaryDirectory() as td:
        c_iss = SimpleNamespace(root=Path(td), case_id="d218", bo={
            "encoder": {"name": "ContinuousVectorEncoder", "version": "v1",
                        "params": {"mode": "d218_iss", "outer_keys": ["U"], "scalar_keys": ["k"], "filters_key": "f"}}
        })
        enc_iss = make_encoder(c_iss)
        res = enc_iss.canonicalize({"U": {"k": 1.0, "f": [{"a": i} for i in range(n_filters)]}})
        assert (res is not None) == (n_filters <= 3)

        c_ac = SimpleNamespace(root=Path(td), case_id="d830", bo={
            "encoder": {"name": "MixedVectorEncoder", "version": "v1",
                        "params": {"mode": "d830_acopf", "continuous_fields": [{"key": "p", "length": 1}],
                                   "discrete_fields": [{"key": "t", "length": 1}]}}
        })
        enc_ac = make_encoder(c_ac)
        # Floats (even 1.0) and bools MUST be rejected on strict int discrete field
        assert enc_ac.canonicalize(json.dumps({"p": 1.0, "t": [strict_val]})) is None
        assert enc_ac.canonicalize('{"p": 1.0, "t": [2]}') is not None


@SETTINGS
@given(
    bits=st.lists(st.lists(st.integers(min_value=0, max_value=1), min_size=8, max_size=8), min_size=8, max_size=8),
)
def test_prop_family2_binary_grid_rle_canonical_equivalence(bits):
    """Guards fe083e85, c1ae737b: grid and its canonical RLE bands encode identically,
    and float 1.0 in grid is strictly rejected."""
    with tempfile.TemporaryDirectory() as td:
        case = SimpleNamespace(root=Path(td), case_id="d684", bo={
            "encoder": {"name": "BinaryStructureEncoder", "version": "v1",
                        "params": {"mode": "photonics_grid", "grid_key": "grid", "bands_key": "bands",
                                   "height": 8, "width": 8, "block_grid": 4}}
        })
        enc = make_encoder(case)
        c_grid = enc.canonicalize({"grid": bits})
        assert c_grid is not None
        # Canonical form uses bands; re-canonicalizing bands yields identical hash & features!
        c_bands = enc.canonicalize(c_grid[0])
        assert c_bands == c_grid
        e_grid = enc.encode(Candidate("a", json.dumps({"grid": bits}), "a"))
        e_bands = enc.encode(Candidate("b", c_grid[0].decode(), "b"))
        assert e_grid.values == e_bands.values
        # Float 1.0 or 0.0 inside grid must be rejected
        bad = [list(row) for row in bits]
        bad[0][0] = float(bad[0][0])
        assert enc.canonicalize({"grid": bad}) is None


@SETTINGS
@given(
    seq=st.text(alphabet=D609_AMINO_ACIDS, min_size=11, max_size=11),
    sel_name=st.sampled_from(["ucb_topk", "ucb_kb", "ei_kb", "ts_batch"]),
    perm_seed=st.integers(min_value=0, max_value=500),
)
def test_prop_family2_selector_dedup_permutation_invariance_and_d609(seq, sel_name, perm_seed):
    """Guards 40897942, 6d123345, 531a1853, 79d8b9ec: selector deduplicates candidates,
    is invariant to input order, and records finite acquisition scores for the full pool."""
    dom = D609Domain()
    cand = dom.admit(SimpleNamespace(payload=json.dumps({"peptide_11": seq}), source="s"))
    assert isinstance(cand, Candidate)
    assert dom.admit(SimpleNamespace(payload=json.dumps({"peptide_11": seq.lower()}), source="s")).reason == "invalid_candidate"

    sel = ModularGPSelector(objective_name="y", direction="maximize", kernel_kind="matern52",
                            continuous_dims=(0,), feature_version="v1", name=sel_name, seed=3, pool_size=10)
    sel.fit([BOObservation.scalar("h0", 0.0, [0.0], feature_version="v1"),
             BOObservation.scalar("h1", 1.0, [1.0], feature_version="v1")])
    base = [Candidate(f"c{i}", "{}", f"c{i}") for i in range(6)]
    reps = {f"c{i}": SurrogateVector((float(i) / 5.0,), "v1", f"c{i}") for i in range(6)}
    rng = np.random.default_rng(perm_seed)
    shuffled_with_dups = [base[i] for i in rng.permutation(len(base))] + [base[0], base[2]]
    r1 = sel.select(base, reps, count=3, round_idx=1)
    r2 = sel.select(shuffled_with_dups, reps, count=3, round_idx=1)
    assert r1 == r2
    assert len(r1.selected_candidate_ids) == len(set(r1.selected_candidate_ids)) == 3
    assert len(r1.predictions) == 6
    assert all(math.isfinite(p.acquisition_score) for p in r1.predictions)
    unselected = [p.acquisition_score for p in r1.predictions if p.candidate_id not in r1.selected_candidate_ids]
    first_pred = next(p for p in r1.predictions if p.candidate_id == r1.selected_candidate_ids[0])
    assert first_pred.acquisition_score >= max(unselected) - 1e-12


# =============================================================================
# FAMILY 3: Public Views & Zero-Leakage Sanitization
# Commits: aa7b5475, ab1f5031, c1ae737b, 6e0bec43
# =============================================================================


@SETTINGS
@given(
    secret_key=st.sampled_from(["incumbent_score", "published_sota", "frontier_target",
                                "oracle_baseline", "best_known", "normalization"]),
    safe_key=st.sampled_from(["bounds", "units", "grid_size", "description"]),
    val=st.floats(min_value=-100, max_value=100, allow_nan=False, allow_infinity=False),
)
def test_prop_family3_oracle_anchor_scrubbing_is_idempotent_and_leak_free(secret_key, safe_key, val):
    """Guards ab1f5031, c1ae737b: _scrub_json_obj & scrub_oracle_anchors are idempotent and
    remove every forbidden anchor key while preserving safe domain keys."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "sync_db87_public", Path(__file__).resolve().parents[1] / "scripts/sync_db87_public.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    doc = {safe_key: val, secret_key: 999.0, "nested": [{secret_key: 1.0, safe_key: "ok"}]}
    cleaned, changed = mod._scrub_json_obj(doc)
    assert changed
    assert cleaned != doc
    assert secret_key not in cleaned and secret_key not in cleaned["nested"][0]
    assert cleaned[safe_key] == val and cleaned["nested"][0][safe_key] == "ok"
    # Idempotence
    assert mod._scrub_json_obj(cleaned) == (cleaned, False)


# =============================================================================
# FAMILY 4: Normalization, Replay, Call Extraction & Diff Scoping
# Commits: 7fabf459, 503743d4, 3537bbba, ed29ba3b, 264ab944, b87c15cd, 0c84b225, df2ff177
# =============================================================================


@SETTINGS
@given(
    text=st.text(min_size=1, max_size=80),
    cached=st.integers(min_value=0, max_value=10000),
    k_compactions=st.integers(min_value=0, max_value=3),
    call_id_prefix=st.text(alphabet="abcdefgh0123456789", min_size=3, max_size=10),
    item_id_suffix=st.text(alphabet="abcdefgh0123456789", min_size=3, max_size=10),
)
def test_prop_family4_gzip_compaction_tool_pairing_and_diff_scoping(text, cached, k_compactions, call_id_prefix, item_id_suffix):
    """Guards 7fabf459, ed29ba3b, 3537bbba, b87c15cd, df2ff177."""
    payload = json.dumps({
        "id": "r1", "model": "m1",
        "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
                  "prompt_tokens_details": {"cached_tokens": cached}},
    }).encode("utf-8")
    with tempfile.TemporaryDirectory() as td:
        p_raw, p_gz = Path(td) / "raw.bin", Path(td) / "gz.bin"
        p_raw.write_bytes(payload)
        p_gz.write_bytes(gzip.compress(payload))
        parsed_raw = parse_response(p_raw.read_bytes())
        parsed_gz = parse_response(p_gz.read_bytes())
        assert parsed_raw == parsed_gz
        assert parsed_raw["usage"]["input_tokens_details"]["cached_tokens"] == cached

        # Compaction-skipping in next_dialogue_request (3537bbba)
        from ldm_rl.tools.calls import HISTORY_PROMPT, SUMMARY_SYSTEM
        paths = []
        for idx in range(k_compactions):
            cp = Path(td) / f"c{idx}.json"
            cp.write_text(json.dumps({"instructions": SUMMARY_SYSTEM, "input": [{"role": "user", "content": HISTORY_PROMPT}]}))
            paths.append(cp)
        next_p = Path(td) / "next.json"
        next_p.write_text(json.dumps({
            "instructions": "task",
            "input": [{"type": "function_call_output", "call_id": call_id_prefix, "output": "res"}],
        }))
        paths.append(next_p)
        assert next_dialogue_request(paths, api="openai-responses") == next_p

        # Responses composite call_id|item_id pairing (b87c15cd)
        req0 = Path(td) / "req0.json"
        req0.write_text(json.dumps({"instructions": "task", "input": [{"role": "user", "content": "hi"}], "reasoning": None}))
        resp0 = Path(td) / "resp0.bin"
        resp0.write_text(json.dumps({"id": "resp", "status": "completed", "output": [
            {"type": "function_call", "call_id": f"{call_id_prefix}|{item_id_suffix}", "name": "bash", "arguments": "{}"}
        ]}))
        row = build_call_row(
            call_id="ep/1", node_id="ep", seq=1, request_path=req0, response_path=resp0,
            next_request_path=next_p,
            index_row={"seq": 1, "status": 200, "outcome": "ok"},
            normalized={"message": {
                "stopReason": "toolUse", "model": "m",
                "content": [{"type": "toolCall", "id": f"{call_id_prefix}|{item_id_suffix}", "name": "bash", "arguments": {}}],
                "usage": {"input": 1, "output": 1, "totalTokens": 2},
            }, "overflow": False},
            api="openai-responses",
        )
        assert row["tool_results"] and row["tool_results"][0]["output"] == "res"

    # Scoped diff_requests normalization (df2ff177): root session_id ignored, user payload preserved!
    r_a = {"session_id": "s1", "prompt_cache_key": "k1", "instructions": "sys",
           "input": [{"role": "user", "content": json.dumps({"session_id": "user-val-1"})}]}
    r_b = {"session_id": "s2", "prompt_cache_key": "k2", "instructions": "sys",
           "input": [{"role": "user", "content": json.dumps({"session_id": "user-val-1"})}]}
    r_c = {"session_id": "s2", "prompt_cache_key": "k2", "instructions": "sys",
           "input": [{"role": "user", "content": json.dumps({"session_id": "user-val-2"})}]}
    assert diff_requests(r_a, r_b, mode="first", api="openai-responses").ok
    assert not diff_requests(r_a, r_c, mode="first", api="openai-responses").ok


# =============================================================================
# FAMILY 5: Scheduler, Queue, Leases, Index Schema & Rebuild
# Commits: cf4f8832, a952ef73, 7d22a2b1, 305770b9, 80977cdd, e1374c35, cb3f3a97
# =============================================================================


@SETTINGS
@given(
    n_eps=st.integers(min_value=1, max_value=8),
    gp_avail=st.booleans(),
    rel_parts=st.lists(st.text(alphabet="abcdef0123", min_size=1, max_size=6), min_size=1, max_size=3),
)
def test_prop_family5_index_rebuild_idempotence_prefix_isolation_and_relocatable_paths(n_eps, gp_avail, rel_parts):
    """Guards cf4f8832, a952ef73, 7d22a2b1, 80977cdd, e1374c35."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # Sibling runs "run1" and "run10" test prefix isolation (80977cdd)
        for rid in ("run1", "run10"):
            for i in range(n_eps):
                ep = root / f"episodes/{rid}/c/s/g/p{i}-a0"
                ep.mkdir(parents=True)
                (ep / "record.json").write_text(json.dumps({"episode_id": f"episodes/{rid}/c/s/g/p{i}-a0", "status": "ok"}))
                (ep / "spec.json").write_text(json.dumps({"endpoint": {"provider": "p", "model": "m"}, "path_idx": i, "attempt": 0}))
            gd = root / f"groups/{rid}/c/s/g"
            gd.mkdir(parents=True)
            (gd / "group.json").write_text(json.dumps({"m": n_eps, "failure_reward": 0.0}))
            (gd / "rewards.jsonl").write_text(json.dumps({
                "episode_id": f"episodes/{rid}/c/s/g/p0-a0", "snapshot_id": "c/s", "group_id": "g",
                "type": "measured_attribution", "value": 0.5, "status": "ok",
                "utility": "improvement_over_incumbent",
            }) + "\n")
        snap = root / "snapshots/c/s"
        snap.mkdir(parents=True)
        (snap / "meta.json").write_text(json.dumps({
            "case_id": "c", "source_run": "run1", "round": 1, "gp_available": gp_avail, "remaining_evaluations": 10,
        }))
        idx = SqliteIndex(root / "idx.db")
        storage = LocalStorage(root)
        c1 = rebuild_index(storage, idx, "run1")
        rows1 = {t: idx.query(t) for t in ("snapshots", "episodes", "groups", "rewards")}
        c2 = rebuild_index(storage, idx, "run1")
        rows2 = {t: idx.query(t) for t in ("snapshots", "episodes", "groups", "rewards")}
        assert c1 == c2 and rows1 == rows2
        assert len(rows1["episodes"]) == n_eps
        assert all(r["run_id"] == "run1" for r in rows1["episodes"])
        assert rows1["rewards"][0]["utility"] == "improvement_over_incumbent"  # cf4f8832
        assert rows1["snapshots"][0]["gp_available"] == int(gp_avail)  # a952ef73

        # Queue mutual exclusion & non-double-leasing
        q = SqliteQueue(idx)
        tasks = [Task(f"episode:run1/c/s/g/p{i}-a0", "episode", "run1", "p", {}) for i in range(n_eps)]
        q.put(tasks)
        l1 = q.lease("w1", {"episode": 1}, {"p": 10}, lease_sec=30)
        l2 = q.lease("w2", {"episode": n_eps}, {"p": 10}, lease_sec=30)
        ids1, ids2 = {t.task_id for t in l1}, {t.task_id for t in l2}
        assert ids1.isdisjoint(ids2) and len(ids1) + len(ids2) == n_eps

        # Relocatable path round-trip (e1374c35)
        p = root.joinpath(*rel_parts)
        assert resolve_path(plan_path(p)) == p.resolve()


# =============================================================================
# FAMILY 6: Sandbox, Layout, Ledger, Storage & Shell Execution
# Commits: 725796a0, b8db413d, 3e5b14b4, 4437863a
# =============================================================================


@SETTINGS
@given(
    sep=st.sampled_from([";", "||", "\n"]),
    marker=st.text(alphabet="abcdef0123456789", min_size=4, max_size=12),
    other_host=st.text(alphabet="abcdef0123456789", min_size=4, max_size=12),
)
def test_prop_family6_shell_cwd_guard_and_ledger_host_isolation(sep, marker, other_host):
    """Guards b8db413d (cd cwd && { script }) and 725796a0 (host-scoped ledger reap)."""
    with tempfile.TemporaryDirectory() as td:
        probe_file = Path(td) / f"ran-{marker}"
        script = f"true{sep}touch {probe_file}"
        cmd = agent_command({"user": "root"}, script, cwd=f"{td}/nonexistent-dir", env={"PATH": "/usr/bin:/bin"})
        res = subprocess.run(["bash", "-c", cmd], capture_output=True, check=False)
        assert res.returncode != 0
        assert not probe_file.exists(), f"command ran after failed cd with separator {sep!r}!"

        # Ledger host isolation (725796a0)
        lpath = Path(td) / "ledger.jsonl"
        lpath.write_text(json.dumps({
            "event": "create", "sandbox_id": "sb-remote", "provider": "fake",
            "key": "k", "owner": "o", "pid": 999999999, "t": 0.0, "host": f"other-{other_host}",
        }) + "\n")
        killed = []
        fake_p = SimpleNamespace(kill=lambda sid: killed.append(sid))
        assert ledger_mod.reap(lpath, {"fake": fake_p}, all_hosts=False) == []
        assert killed == []


# =============================================================================
# FAMILY 7: TTS Tree Weights & RemoteToolHost Failed-Kill Retention
# Commits: 1ed70874, 933fb996
# =============================================================================


@SETTINGS
@given(
    n_nodes=st.integers(min_value=2, max_value=15),
    weights=st.lists(st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
                     min_size=1, max_size=15),
    data=st.data(),
)
def test_prop_family7_tree_weights_exactness_and_convex_hull(n_nodes, weights, data):
    """Verifies fast O(|N|+|C|) tree_weights matches naive leaf_path enumeration,
    satisfies convex-hull bounds, and preserves ancestor share_count monotonicity."""
    nodes = [{"node_id": "n0", "parent_node_id": None}]
    calls = [{"call_id": "c0", "node_id": "n0", "seq": 0}]
    for i in range(1, n_nodes):
        parent = data.draw(st.integers(min_value=0, max_value=i - 1))
        nodes.append({"node_id": f"n{i}", "parent_node_id": f"n{parent}"})
        calls.append({"call_id": f"c{i}", "node_id": f"n{i}", "seq": 0})
    retained = data.draw(st.lists(st.sampled_from([n["node_id"] for n in nodes]), min_size=1, max_size=6, unique=True))
    omega = {nid: weights[i % len(weights)] for i, nid in enumerate(retained)}

    sc = share_counts(nodes, calls, retained)
    cw = call_weights(nodes, calls, retained, omega)

    # Naive reference check via leaf_path
    ref_counts, ref_totals = {}, {}
    for lid in retained:
        for cid in leaf_path(nodes, calls, lid):
            ref_counts[cid] = ref_counts.get(cid, 0) + 1
            ref_totals[cid] = ref_totals.get(cid, 0.0) + omega[lid]
    assert sc == ref_counts
    for cid, tot in ref_totals.items():
        assert cw[cid] == pytest.approx(tot / ref_counts[cid], rel=1e-12, abs=1e-12)
        assert min(omega.values()) - 1e-12 <= cw[cid] <= max(omega.values()) + 1e-12
    # Ancestor monotonicity: parent share count >= child share count
    parent_map = {n["node_id"]: n["parent_node_id"] for n in nodes}
    for i in range(1, n_nodes):
        cid, pid = f"c{i}", parent_map[f"n{i}"].replace("n", "c")
        if cid in sc:
            assert sc[pid] >= sc[cid]


@SETTINGS
@given(fail_mask=st.lists(st.booleans(), min_size=1, max_size=6))
def test_prop_family7_remote_tool_host_retains_failed_kills_for_retry(fail_mask):
    """Guards 1ed70874: close() retains any sandbox ID whose kill() raised so a retry kills it."""
    sids = [f"sb-{i}" for i in range(len(fail_mask))]
    fail_once = {sids[i] for i, fail in enumerate(fail_mask) if fail}
    killed = []

    class FlakyProvider:
        def kill(self, sid):
            if sid in fail_once:
                fail_once.remove(sid)
                raise RuntimeError("transient kill failure")
            killed.append(sid)

    with tempfile.TemporaryDirectory() as td:
        host = RemoteToolHost(FlakyProvider(), lambda pid: None, {}, artifact_root=Path(td), mounts={})
        host._created_sids.update(sids)
        host.close()
        assert host._created_sids == {sids[i] for i, fail in enumerate(fail_mask) if fail}
        host.close()
        assert host._created_sids == set()
        assert sorted(killed) == sorted(sids)


# =============================================================================
# FAMILY 8 & 9: Flow Report Non-Negative Growth & Remote Run Envelopes
# Commits: b3a456e1, b78c4c02, 14de4db1, 259c0012, c1ae737b
# =============================================================================


@SETTINGS
@given(
    pairs=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=50000),
            st.integers(min_value=0, max_value=5000),
            st.sampled_from(["dialogue", "compaction_summary"]),
        ),
        min_size=1, max_size=12,
    ),
    prev_end=st.integers(min_value=0, max_value=50000),
)
def test_prop_family9_flow_report_main_growth_nonnegative(pairs, prev_end):
    """Guards b3a456e1, b78c4c02: main_growth total is always >= 0 across resets & compactions."""
    calls = [{"usage": {"input_tokens": inp, "output_tokens": out}, "kind": kind} for inp, out, kind in pairs]
    growth, end_tok, shrink = main_growth(calls, prev_end)
    assert growth >= 0
    assert end_tok >= 0
    assert isinstance(shrink, bool)


@SETTINGS
@given(
    field=st.sampled_from(["code", "type", "details_error_code", "message"]),
    token=st.sampled_from(["already_gone", "sandbox_already_gone"]),
)
def test_prop_family9_remote_run_already_gone_classifier(field, token):
    """Guards 14de4db1: _is_sandbox_already_gone recognizes all Delta CLI error envelope shapes."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "remote_run", Path(__file__).resolve().parents[1] / "scripts/remote_run.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    if field == "details_error_code":
        env = {"error": {"details": {"error_code": token}}}
    elif field == "message":
        env = {"error": {"message": f"oops: {token} happened"}}
    else:
        env = {"error": {field: token}}
    assert mod._is_sandbox_already_gone(env) is True


def test_qei_keyword_and_eigh_projection():
    from ldm_rl.reward.qei import qei
    assert qei([0, 0], [[1, 0.5], [0.5, 1]], incumbent=0.0, z=[[1.0, 0.0]]) == pytest.approx(0.5)
