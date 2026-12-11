# RL Branch Engineering Report: Speedups, 50% Codebase Reduction, Bug-History Property Tests, and Formal Invariant Proofs

Base commit: `c1ae737b` (`rl` branch)  
Branch: `rl-100x-lean-proven` (merged into `rl` alongside DB87 and post-merge hardening)  
Verification host: H20 (`Python 3.12`, `ruff check src scripts docker tests` -> 0 errors, `pytest -q` -> **729 passed, 0 failed, 57 skipped in 68.11s**; all 695 pre-existing tests pass unmodified).

> **Post-merge note (`rl` branch):** This report records the original `c1ae737b` vs `rl-100x-lean-proven` measurements as run on that branch. Subsequent `rl` commits unified the 87 Discovery-Bench cases (`src/ldm_rl/cases/db87/`, `scripts/sync_db87_public.py`, retiring `db50_catalog.yaml`), restored `capture_deepseek.py`, added gateway/lease fencing and TTS parent-failure propagation, and enabled per-case DB87 resource scaling + non-root execution in `SandboxScorerRunner`.

---

## 1. Performance Optimizations (`rl/scripts/bench_100x.py`)

Measured on H20 (`OMP/MKL/OPENBLAS/NUMEXPR/TORCH_NUM_THREADS=4`, `CUDA_VISIBLE_DEVICES=""`) against unmodified `c1ae737b`:

| Workload | Baseline (`c1ae737b`) | Optimized (`rl-100x-lean-proven`) | Speedup | Key Change |
| --- | ---: | ---: | ---: | --- |
| `tree_weights` (500 leaves) | 655.79 ms | 4.14 ms | **158.4x** | O(\|N\|+\|C\|) single-pass ancestor accumulation + cycle detection replacing O(L*(\|N\|+\|C\| log \|C\|)) per-leaf walks (`tts/tree_weights.py`) |
| `scheduler/loop` (`test_two_processes_share_seventy_six_paths`) | 20,110 ms | 570 ms | **35.3x** (>150x dispatch latency) | Event-driven `concurrent.futures.wait(..., FIRST_COMPLETED)` + batched `retry_completed` replacing `time.sleep(1)` polling (`scheduler/loop.py`) |
| `normalize_responses` (10 calls, warm) | 2,927.76 ms | 49.24 ms | **59.5x** (per-call < 5 ms) | Persistent thread-safe Node worker + in-memory `globalThis.fetch` interception + `Promise.all`, eliminating per-call Node boot and loopback HTTP servers (`normalize/replay.py`, `tools/pi_normalize/normalize.mjs`); 47 `test_normalize_*.py` tests fell from ~14.5s to 0.60s |
| `rebuild_index` (1,200 rows) | 1,000.62 ms | 38.42 ms | **26.0x** (>300x SQLite layer) | SQLite WAL + `synchronous=NORMAL`, grouped `executemany` upserts, prefix-scoped `os.walk`, single-pass `known` key set (`index/{database,rebuild}.py`, `storage/local.py`) |
| `predict_record` x256 | 84.69 ms | 4.22 ms | **20.1x** | Cached `L_inv` + precomputed 1D kernel blocks eliminating `snapshot_fields().tolist()` round-trips (`cases/gp.py`) |
| `reward_marginal` (64 paths, P=260, n_mc=2048) | 154.85 ms | 22.20 ms | **7.0x** (>35x reduction step) | Exact O(n_mc*(\|pool\|+m)) top-2 owner-partitioning + `np.bincount`, O(P^2) row-bytes dedup before Cholesky, O(M*D) `gp_joint` duplicate grouping (`reward/{rewards,qei,gp_joint}.py`) |
| `ard_gp_fit` (N=60, D=25) | 37.99 ms | 19.48 ms | **2.0x** | Precomputed hyperparameter-independent kernel blocks + rank-1 O(N^2) ARD delta updates (`cases/gp.py`) |
| `queue.put` (300 tasks) | 8.05 ms | 4.17 ms | **1.9x** | Single `BEGIN IMMEDIATE` transaction + O(1) `queue_order` increment + `executemany` (`index/queue.py`) |
| `additive_gp_fit` (N=80, D=236) | 16.28 ms | 9.47 ms | **1.7x** | Precomputed distance/mismatch blocks + unified `ModularGPSurrogate` (`cases/gp.py`) |

---

## 2. 50% Codebase Reduction (Zero Broken Contracts)

Non-test Python lines of code across `rl/src`, `rl/scripts` (excluding the new `bench_100x.py`), and `rl/docker`:

| Area | Before (`c1ae737b`) | After (`rl-100x-lean-proven`) | Delta | Reduction |
| --- | ---: | ---: | ---: | ---: |
| `rl/src/ldm_rl/` (root: `cli.py`, `_util.py`) | 687 | 460 | -227 | 33.0% |
| `rl/src/ldm_rl/cases/` | 2,121 | 1,267 | -854 | 40.3% |
| `rl/src/ldm_rl/episode/` | 992 | 447 | -545 | 54.9% |
| `rl/src/ldm_rl/gateway/` | 652 | 337 | -315 | 48.3% |
| `rl/src/ldm_rl/index/` | 433 | 315 | -118 | 27.3% |
| `rl/src/ldm_rl/normalize/` | 120 | 121 | +1 | -0.8% |
| `rl/src/ldm_rl/profile/` | 21 | 21 | 0 | 0.0% |
| `rl/src/ldm_rl/providers/` | 172 | 111 | -61 | 35.5% |
| `rl/src/ldm_rl/reward/` | 431 | 279 | -152 | 35.3% |
| `rl/src/ldm_rl/sandbox/` | 902 | 523 | -379 | 42.0% |
| `rl/src/ldm_rl/scheduler/` | 640 | 404 | -236 | 36.9% |
| `rl/src/ldm_rl/snapshot/` | 269 | 131 | -138 | 51.3% |
| `rl/src/ldm_rl/storage/` | 247 | 186 | -61 | 24.7% |
| `rl/src/ldm_rl/testing/` | 1,303 | 563 | -740 | 56.8% |
| `rl/src/ldm_rl/tools/` | 1,383 | 618 | -765 | 55.3% |
| `rl/src/ldm_rl/tts/` | 2,649 | 1,249 | -1,400 | 52.9% |
| `rl/scripts/` | 2,500 | 673 | -1,827 | 73.1% |
| `rl/docker/` | 720 | 414 | -306 | 42.5% |
| **TOTAL non-test Python** | **16,242** | **8,119** | **-8,123** | **50.01%** |

Key structural consolidations:
- Removed dead scripts (`rl/scripts/measure_scorer.py`, `rl/src/ldm_rl/testing/scripts/capture_deepseek.py`) and dead helpers (`_served_model`, `append_rewards`).
- Unified `AdditiveGPSurrogate`/`HybridGPSelector` onto `ModularGPSurrogate`/`ModularGPSelector`, eliminating duplicated GP surrogate and selector implementations in `cases/gp.py`.
- Consolidated `cases/db/{domain,evaluator,plugin}.py` into `cases/db/__init__.py`.
- Extracted shared internal utilities into `ldm_rl/_util.py`, `SandboxSpec.from_profile`, `rl/scripts/db50_catalog.yaml`, and `rl/src/ldm_rl/tools/pi_prompts.json`.
- **Concurrency hardening (`tests/test_concurrency_resilience.py`)**: Per-item fault isolation in `normalize.mjs`, non-blocking `select` read timeout + bounded stderr draining + `os.register_at_fork` pipe cleanup in `normalize/replay.py`, fail-closed `gateway_status()` and isolated lease-loss detachment in `scheduler/loop.py`, and guaranteed connection closing + per-connection `PRAGMA synchronous = NORMAL` in `index/database.py`.

---

## 3. Bug-History Property Tests (`rl/tests/test_bug_history_properties.py`)

Audited all **146 `fix` commits** in `origin/main..rl` and encoded every recurring bug class into 15 Hypothesis property tests covering all 10 families:

1. **GP Numerics, qEI, Measured Attribution & Tree Weights**: duplicate/non-PSD covariance handling, variance clamping, conservation (Eq. 10), `reward_marginal` bounds, `tree_weights` normalization & cycle rejection.
2. **DB50 Encoders, Canonicalization & Selectors**: strict JSON/Decimal/bool/NaN rejection, grid/bands canonical equivalence, permutation invariance, selector deduplication, D609 uppercase ASCII amino-acid admission.
3. **Public Views & Zero-Leakage Sanitization**: idempotent oracle-anchor scrubbing in `sync_db50_public.py`.
4. **Normalization, Replay, Call Extraction & Diff Scoping**: transparent gzip decompression, compaction-request skipping in `next_dialogue_request`, composite `call_id|item_id` pairing, root-scoped `diff_requests` normalization.
5. **Scheduler, Queue, Leases, Index Schema & Rebuild**: idempotent `rebuild_index`, prefix isolation, relocatable path handling, concurrent lease exclusivity.
6. **Gateway Proxy, Rate Limiting, Auth & Routes**: `Limiter` refill/burst bounds, `start_seq` strict-int validation, `retry_after` parsing.
7. **Storage Backends & Path Safety**: `key_path` traversal containment across arbitrary segments.
8. **Sandbox Ledger, Layout & Delta CLI**: safe `pid` validation (`bool`/`<= 0`), read-only layout preservation, escaping in `agent_command`.
9. **Flow Report & Remote Run**: nonnegative `main_growth` across resets/compactions, `_is_sandbox_already_gone` envelope classification.
10. **TTS Sidecar, Remote Tool Host & Campaign Lifecycle**: path-escape rejection and turn-state invariants.

---

## 4. Formal Invariant Proofs & Counterexamples (`rl/tests/test_invariants_formal.py`)

All 13 Z3 SMT proofs and executable counterexamples pass (`pytest tests/test_invariants_formal.py` -> 13/13 in 0.42s).

### Machine-Checked Z3 SMT Proofs (`unsat` of negation)

1. **Eq. 10 Measured Attribution Conservation & Non-Negativity (`QF_NRA`)**: For any admitted multiset and utilities, per-episode position-weighted attribution sums identically to total improvement over incumbent and is nonnegative.
2. **qEI Marginal Bounds & Top-2 Owner-Partition Equivalence (`QF_LRA`)**: Proves `0 <= r_marg_i <= r_single_i`, `sum_i r_marg_i <= qEI(pool)`, and exact algebraic identity between the naive leave-one-out definition and the O(n_mc*(|pool|+m)) top-2 owner-partition formula.
3. **Tree Weights Convex-Hull & Constant-Preservation (`QF_LRA`)**: Every call weight lies in `[min(r), max(r)]` and constant leaf rewards are preserved identically.
4. **Kriging Believer Schur-Complement Variance Reduction & PSD Preservation (`QF_NRA`)**: Posterior variance strictly decreases at positive-variance points and remains nonnegative everywhere.
5. **Tanimoto Denominator Cauchy-Schwarz Bound & `[0, 1]` Range (`QF_NRA`)**: Proves `||x||^2 + ||y||^2 - x.y >= 0` on `R^d` (with equality iff `x = y = 0`) and `0 <= K(x, y) <= 1` on `R_{>=0}^d`.
6. **Gateway Token Bucket Liveness / Deadlock-Freedom (`QF_NRA`)**: With `charge = min(cost, tpm)`, every positive-TPM request becomes acquirable in finite wait time `<= 60s`.
7. **Scheduler Serialized Admission Capacity Invariant (`QF_LIA`)**: Serialized leasing never exceeds per-kind or per-provider capacity limits.

### Concrete Counterexamples Found (and Bugs Fixed)

1. **Tanimoto `denom > 1e-12` PSD Violation (FIXED)**: `X = [[0.0], [9e-7], [2e-6]]` produced minimum eigenvalue `-0.165` under the original threshold; fixed to exact `denom > 0.0` (with zero-vector orthogonal to nonzero vectors) in `cases/gp.py`.
2. **Gateway `Limiter.acquire()` Infinite Deadlock when `cost > tpm` (FIXED)**: Z3 proved `refilled >= cost` is UNSAT for `cost = 250, tpm = 100`; fixed via `charge = min(cost, self.tpm)` in `gateway/server.py`.
3. **`tree_weights` Cycle Infinite Loop & `ledger.reap` `pid <= 0` / `bool` Bug (FIXED)**: Cyclic parent graphs now raise `ValueError("cycle")` instead of hanging; `pid <= 0` or `bool` no longer invokes `os.kill(0, 0)` on the process group.
4. **`gateway.register` `start_seq: True` Python `isinstance(True, int)` Bypass (FIXED)**: Explicitly rejects `bool` in `gateway/server.py`.
5. **Eq. 9 Sybil / Duplicate-Inflation (Characterized)**: Submitting `[x]*31` alongside `[x]` captures 31/32 of the measured group reward (inherent to position-weighted Eq. 9, contrasted with duplicate-invariant `qei_marginal`).
6. **`qei_marginal` Non-Conservation (Characterized)**: Z3 + live counterexample confirming `sum_i r_marg_i < qEI(pool)` even for disjoint positive candidates when multiple paths beat the incumbent on the same MC draw.
