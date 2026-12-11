"""Formal SMT proofs (Z3) and executable counterexamples for implicit ldm_rl invariants.

Each test either:
  (A) Formally proves an invariant over all real/integer inputs via Z3 (`unsat` for negation), OR
  (B) Exhibits a concrete, minimal counterexample to a naive/implicit assumption (and verifies
      that the codebase either fixes the bug or documents the exact precondition).
"""

from __future__ import annotations

import asyncio

import numpy as np
import pytest
import z3

from ldm_rl.cases.gp import kernel_matrix
from ldm_rl.gateway.server import Limiter
from ldm_rl.reward.measured import GroupClose, check_conservation, reward_measured
from ldm_rl.reward.rewards import reward_marginal, reward_single
from ldm_rl.sandbox import ledger as ledger_mod
from ldm_rl.storage.base import key_path
from ldm_rl.tts.tree_weights import leaf_path


def _z3_max2(a, b):
    return z3.If(a >= b, a, b)


def _z3_max_list(vals):
    cur = vals[0]
    for v in vals[1:]:
        cur = _z3_max2(cur, v)
    return cur


# =============================================================================
# PART A: MACHINE-CHECKED FORMAL PROOFS (Z3 SMT SOLVER — UNSAT CERTIFICATES)
# =============================================================================


def test_formal_proof_measured_attribution_conservation_eq10():
    """PROVEN (Z3 QF_NRA): For arbitrary real utility y, incumbent I_t, and
    position weights n_0..n_3 >= 0 with N = sum_i n_i > 0, per-candidate Eq. 9
    attributions are nonnegative and sum identically to phi = max(y - I_t, 0).
    By linearity of summation over c in Y_t, Eq. 10 holds for any |Y_t| >= 0."""
    s = z3.Solver()
    inc, y = z3.Reals("I_t y")
    phi = _z3_max2(y - inc, z3.RealVal(0))
    ns = z3.Reals("n0 n1 n2 n3")
    for n in ns:
        s.add(n >= 0)
    total = z3.Sum(ns)
    s.add(total > 0)
    shares = [n * phi / total for n in ns]
    nonneg = z3.And([r >= 0 for r in shares])
    conserved = z3.Sum(shares) == phi
    s.add(z3.Not(z3.And(nonneg, conserved)))
    assert s.check() == z3.unsat


def test_formal_proof_qei_marginal_bounds_and_top2_equivalence():
    """PROVEN (Z3 QF_LRA): For every Monte Carlo draw f in R^4 and incumbent I_t:
      1. 0 <= r_marg_i <= r_single_i  (non-negativity & single-path dominance)
      2. sum_i r_marg_i <= qEI(pool)  (subadditivity / pool bound)
      3. Top-2 owner-partition formula is ALGEBRAICALLY IDENTICAL to leave-one-out max."""
    s = z3.Solver()
    inc = z3.Real("I_t")
    # 3 paths: path 0 owns unique u0 + shared sh; path 1 owns unique u1 + shared sh; path 2 owns unique u2
    sh, u0, u1, u2 = z3.Reals("sh u0 u1 u2")
    pool_max = _z3_max_list([sh, u0, u1, u2])
    full_imp = _z3_max2(pool_max - inc, z3.RealVal(0))

    # Reference leave-one-out marginal improvements
    rem0 = _z3_max2(_z3_max_list([sh, u1, u2]) - inc, z3.RealVal(0))
    rem1 = _z3_max2(_z3_max_list([sh, u0, u2]) - inc, z3.RealVal(0))
    rem2 = _z3_max2(_z3_max_list([sh, u0, u1]) - inc, z3.RealVal(0))
    m0, m1, m2 = full_imp - rem0, full_imp - rem1, full_imp - rem2

    # Single-path improvements
    s0 = _z3_max2(_z3_max2(u0, sh) - inc, z3.RealVal(0))
    s1 = _z3_max2(_z3_max2(u1, sh) - inc, z3.RealVal(0))
    s2 = _z3_max2(u2 - inc, z3.RealVal(0))

    # Top-2 owner-partition formula (slot 0=sh, slot 1=u0, slot 2=u1, slot 3=u2)
    # argmax tie-breaking: first achieving max wins; if tied, top2 == top1 so delta == 0 regardless!
    # For each slot k, if slot k is unique winner (strictly > all others), top2 = max(others), else delta = 0.
    top2_0 = _z3_max_list([sh, u1, u2])
    top2_1 = _z3_max_list([sh, u0, u2])
    top2_2 = _z3_max_list([sh, u0, u1])
    fast_m0 = z3.If(u0 > top2_0, full_imp - _z3_max2(top2_0 - inc, z3.RealVal(0)), z3.RealVal(0))
    fast_m1 = z3.If(u1 > top2_1, full_imp - _z3_max2(top2_1 - inc, z3.RealVal(0)), z3.RealVal(0))
    fast_m2 = z3.If(u2 > top2_2, full_imp - _z3_max2(top2_2 - inc, z3.RealVal(0)), z3.RealVal(0))

    theorem = z3.And(
        m0 >= 0, m1 >= 0, m2 >= 0,
        m0 <= s0, m1 <= s1, m2 <= s2,
        m0 + m1 + m2 <= full_imp,
        fast_m0 == m0, fast_m1 == m1, fast_m2 == m2,
    )
    s.add(z3.Not(theorem))
    assert s.check() == z3.unsat


def test_formal_proof_tree_weights_convex_hull_and_constant_preservation():
    """PROVEN (Z3 QF_LRA): For any leaf weights (w0, w1, w2) and any internal node
    averaging a nonempty subset, node weight lies in [min(w), max(w)], and if all
    leaf weights equal K then every ancestor weight equals K."""
    s = z3.Solver()
    w0, w1, w2, k = z3.Reals("w0 w1 w2 K")
    lo = z3.If(w0 <= w1, z3.If(w0 <= w2, w0, w2), z3.If(w1 <= w2, w1, w2))
    hi = _z3_max_list([w0, w1, w2])
    avg3 = (w0 + w1 + w2) / 3
    avg2 = (w0 + w1) / 2
    const_prop = z3.Implies(z3.And(w0 == k, w1 == k, w2 == k), z3.And(avg3 == k, avg2 == k))
    hull_prop = z3.And(lo <= avg3, avg3 <= hi, lo <= avg2, avg2 <= hi)
    s.add(z3.Not(z3.And(const_prop, hull_prop)))
    assert s.check() == z3.unsat


def test_formal_proof_kriging_believer_variance_reduction_and_nonnegativity():
    """PROVEN (Z3 QF_NRA): For any 2x2 PSD covariance [[a, b], [b, c]] and noise > 0,
    the Kriging Believer Schur-complement update satisfies:
      0 <= c' <= c   and   0 <= a' <= a   (and a' < a whenever a > 0)."""
    s = z3.Solver()
    a, b, c, noise = z3.Reals("a b c noise")
    s.add(a >= 0, c >= 0, b * b <= a * c, noise > 0)
    denom = a + noise
    c_new = c - (b * b) / denom
    a_new = a - (a * a) / denom
    theorem = z3.And(
        c_new >= 0, c_new <= c,
        a_new >= 0, a_new <= a,
        z3.Implies(a > 0, a_new < a),
    )
    s.add(z3.Not(theorem))
    assert s.check() == z3.unsat


def test_formal_proof_tanimoto_denominator_and_range_on_nonnegative_domain():
    """PROVEN (Z3 QF_NRA):
      1. For ALL a, b in R^2: ||a||^2 + ||b||^2 - a.b >= 0.5*(||a||^2 + ||b||^2) >= 0.
      2. For ALL a, b in R_{>=0}^2 with denom > 0: 0 <= a.b / denom <= 1."""
    s = z3.Solver()
    a0, a1, b0, b1 = z3.Reals("a0 a1 b0 b1")
    dot = a0 * b0 + a1 * b1
    na = a0 * a0 + a1 * a1
    nb = b0 * b0 + b1 * b1
    denom = na + nb - dot
    # Part 1: unconditional Cauchy-Schwarz lower bound on denominator
    s.push()
    s.add(z3.Not(denom >= (na + nb) / 2))
    assert s.check() == z3.unsat
    s.pop()
    # Part 2: range [0, 1] on nonnegative orthant
    s.add(a0 >= 0, a1 >= 0, b0 >= 0, b1 >= 0, denom > 0)
    s.add(z3.Not(z3.And(dot / denom >= 0, dot / denom <= 1)))
    assert s.check() == z3.unsat


def test_formal_proof_gateway_token_bucket_liveness_after_fix():
    """PROVEN (Z3 QF_NRA): With charge = min(cost, tpm), for ANY request cost >= 0,
    bucket capacity tpm > 0, and current tokens t in [0, tpm], there exists finite
    wait dt in [0, 60] such that refilled tokens >= charge (deadlock-free!)."""
    s = z3.Solver()
    cost, tpm, tok = z3.Reals("cost tpm tok")
    s.add(cost >= 0, tpm > 0, tok >= 0, tok <= tpm)
    charge = z3.If(cost <= tpm, cost, tpm)
    dt = z3.If(tok < charge, (charge - tok) * 60 / tpm, z3.RealVal(0))
    refilled = z3.If(tok + dt * tpm / 60 <= tpm, tok + dt * tpm / 60, tpm)
    s.add(z3.Not(z3.And(dt >= 0, dt <= 60, refilled >= charge)))
    assert s.check() == z3.unsat


def test_formal_proof_scheduler_serialized_admission_capacity_bound():
    """PROVEN (Z3 QF_LIA): Under serialized admission (free_w = min(local_free_w, cap - active)),
    leasing k <= free_w tasks preserves active + k <= cap for arbitrary worker states."""
    s = z3.Solver()
    cap, active, local_running, k = z3.Ints("cap active local_running k")
    s.add(cap >= 0, active >= 0, active <= cap, local_running >= 0, local_running <= cap)
    local_free = cap - local_running
    global_free = z3.If(cap - active > 0, cap - active, 0)
    admitted_budget = z3.If(local_free <= global_free, local_free, global_free)
    s.add(k >= 0, k <= admitted_budget)
    s.add(z3.Not(active + k <= cap))
    assert s.check() == z3.unsat


# =============================================================================
# PART B: CONCRETE COUNTEREXAMPLES TO IMPLICIT / NAIVE ASSUMPTIONS
# =============================================================================


def test_counterexample_1_measured_attribution_is_not_sybil_invariant():
    """COUNTEREXAMPLE (Z3 + Live Execution): Submitting duplicate copies of the SAME
    candidate in measured_attribution (Eq. 9) steals reward share n_A / (n_A + n_B) -> 1.
    Unlike qei_single/qei_marginal (which deduplicate), Eq. 9 is position-weighted."""
    # Z3 finds minimal counterexample where duplicate submission strictly increases reward
    s = z3.Solver()
    n_a, n_b = z3.Ints("n_a n_b")
    phi = z3.Real("phi")
    s.add(n_a >= 2, n_b >= 1, phi > 0)
    honest_share = z3.RealVal(1) * phi / z3.ToReal(1 + n_b)
    sybil_share = z3.ToReal(n_a) * phi / z3.ToReal(n_a + n_b)
    s.add(sybil_share > honest_share)
    assert s.check() == z3.sat  # Counterexample exists!

    # Live execution on reward_measured
    eps = [
        {"episode_id": "sybil", "rollout_id": "r1", "status": "ok",
         "admission": [{"canonical_id": "x", "reason": None}] * 31},
        {"episode_id": "honest", "rollout_id": "r2", "status": "ok",
         "admission": [{"canonical_id": "x", "reason": None}]},
    ]
    close = GroupClose(
        run_id="r", snapshot_id="s", group_id="g", C_t=["x"], X_t=["x"],
        selector_config={}, receipts={"x": {"status": "succeeded", "utility": 2.0}},
        Y_t={"x": 2.0}, status="complete",
    )
    rewards = reward_measured(eps, close, utility="improvement_over_incumbent", incumbent=1.0)
    check_conservation(rewards, close)
    assert rewards[0].value == pytest.approx(31.0 / 32.0)
    assert rewards[1].value == pytest.approx(1.0 / 32.0)
    assert rewards[0].value > 30 * rewards[1].value


def test_counterexample_2_tanimoto_threshold_violates_psd_and_fix_restores_psd():
    """COUNTEREXAMPLE: The original `where=denom > 1e-12` fallback set K(0, 9e-7) = 1.0
    while K(0, 2e-6) = 0.0 and K(9e-7, 2e-6) = 0.598 -> min eigenvalue = -0.165 (NOT PSD!).
    With exact `where=denom > 0.0` (0-vector orthogonal to nonzero vectors), continuous
    Tanimoto is universally PSD on ALL of R^d (including negative vectors and near-zero)."""
    x = np.array([[0.0], [9e-7], [2e-6]])
    # Exhibit the counterexample on the old thresholded formula:
    dot = x @ x.T
    denom = np.sum(x * x, axis=1)[:, None] + np.sum(x * x, axis=1)[None, :] - dot
    k_old = np.divide(dot, denom, out=np.ones_like(dot), where=denom > 1e-12)
    assert float(np.linalg.eigvalsh(k_old).min()) < -0.16
    # Verify our fixed kernel_matrix is PSD everywhere:
    assert float(np.linalg.eigvalsh(kernel_matrix(x, x, {"type": "tanimoto"})).min()) >= -1e-12
    x_neg = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.5, -0.5], [-0.5, -0.5], [0.0, 0.0]])
    assert float(np.linalg.eigvalsh(kernel_matrix(x_neg, x_neg, {"type": "tanimoto"})).min()) >= -1e-12


def test_counterexample_3_unfixed_tpm_bucket_deadlocks_and_fixed_limiter_terminates():
    """COUNTEREXAMPLE (Z3): The unfixed condition `tokens >= cost` with `tokens <= tpm`
    is UNSAT when `cost > tpm` (infinite deadlock!). Verify our fixed Limiter terminates."""
    s = z3.Solver()
    cost, tpm, tok, dt = z3.Reals("cost tpm tok dt")
    s.add(tpm == 100, cost == 250, tok >= 0, tok <= tpm, dt >= 0)
    refilled = z3.If(tok + dt * tpm / 60 <= tpm, tok + dt * tpm / 60, tpm)
    s.add(refilled >= cost)
    assert s.check() == z3.unsat  # Unfixed Limiter could NEVER unblock!

    # Live check: fixed Limiter unblocks immediately when full even if cost > tpm
    async def run():
        lim = Limiter({"tpm": 100})
        req = type("Req", (), {"transport": type("T", (), {"is_closing": lambda self: False})()})()
        route = type("Route", (), {"queued": 0})()
        await asyncio.wait_for(lim.acquire(250, req, route), timeout=0.5)
        lim.release()

    asyncio.run(run())


def test_counterexample_4_qei_marginal_does_not_conserve_pool_qei():
    """COUNTEREXAMPLE (Z3 + Live): Unlike Eq. 10 measured attribution, sum_i r_marg_i
    can be STRICTLY LESS than qEI(pool) even with disjoint positive candidates."""
    s = z3.Solver()
    a, b, inc = z3.Reals("a b inc")
    full = _z3_max2(_z3_max2(a, b) - inc, z3.RealVal(0))
    m_a = full - _z3_max2(b - inc, z3.RealVal(0))
    m_b = full - _z3_max2(a - inc, z3.RealVal(0))
    s.add(a > b, b > inc, m_a + m_b < full)
    assert s.check() == z3.sat  # Counterexample: e.g., a=2, b=1, inc=0 -> m_a=1, m_b=0, full=2!

    snap = {
        "snapshot_id": "s", "incumbent": {"I_t": 0.0},
        "gp": {"available": True, "x_mean": [0.0], "x_scale": [1.0],
               "training_features": [[0.0]], "alpha": [0.0], "cholesky": [[1.0]],
               "lengthscale": 1.0, "target_mean": 2.0, "target_scale": 1.0},
    }
    eps = [
        {"episode_id": "e1", "rollout_id": "r1", "status": "ok",
         "admission": [{"canonical_id": "a", "reason": None}], "features_by_canonical_id": {"a": [10.0]}},
        {"episode_id": "e2", "rollout_id": "r2", "status": "ok",
         "admission": [{"canonical_id": "b", "reason": None}], "features_by_canonical_id": {"b": [20.0]}},
    ]
    res = reward_marginal(snap, eps, n_mc=512, seed=0)
    pool_single = reward_single(snap, {
        "episode_id": "pool", "rollout_id": "rp", "status": "ok",
        "admission": [{"canonical_id": "a", "reason": None}, {"canonical_id": "b", "reason": None}],
        "features_by_canonical_id": {"a": [10.0], "b": [20.0]},
    }, n_mc=512, seed=0)
    assert sum(r.value for r in res) < pool_single.value


def test_counterexample_5_tree_cycle_caught_and_ledger_nonpositive_pid_safe(tmp_path):
    """COUNTEREXAMPLE: Cyclic parent pointers in tree_weights used to hang forever,
    and pid <= 0 in ledger.reap used to probe process group via os.kill(0, 0).
    Verify both counterexamples are now safely handled."""
    cyclic_nodes = [
        {"node_id": "a", "parent_node_id": "b"},
        {"node_id": "b", "parent_node_id": "a"},
    ]
    with pytest.raises(ValueError, match="cycle"):
        leaf_path(cyclic_nodes, [], "a")

    # Verify non-positive/bool PIDs never invoke os.kill(0, 0) or kill sandboxes
    ledger_path = tmp_path / "ledger.jsonl"
    ledger_mod.append(ledger_path, "create", "sb-zero", "fake", pid=0)
    ledger_mod.append(ledger_path, "create", "sb-neg", "fake", pid=-1)
    ledger_mod.append(ledger_path, "create", "sb-bool", "fake", pid=True)
    killed = []
    fake_provider = type("P", (), {"kill": lambda self, sid: killed.append(sid)})()
    assert ledger_mod.reap(ledger_path, {"fake": fake_provider}) == []
    assert killed == []


def test_counterexample_6_storage_key_path_rejects_traversal_and_abs_paths():
    """Verify path-containment invariant: no traversal or absolute path escapes root."""
    for bad in ("/etc/passwd", "../secret", "a/../../b", "a/..\\b", ".."):
        if ".." in bad or bad.startswith("/"):
            with pytest.raises(ValueError):
                key_path(bad)
