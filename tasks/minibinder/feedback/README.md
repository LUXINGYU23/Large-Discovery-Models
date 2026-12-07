> Current live operations use [LDM Hub](../../../docs/ldm-hub.md).
> Sections 1–3 below document standalone WP03 reproduction components; their
> local cache/oracle paths are not used by Hub-connected sessions. Export/import
> CLI names are now Hub wrappers. Scientific contracts remain stdlib-only;
> Hub wrappers require the installed LDM package.

# Minibinder WP03 Feedback & CRO Handoff Module

`tasks.minibinder.feedback` is a standalone, **zero-third-party-dependency** (Python 3.12 stdlib only) package providing:

1. **WP03 three-fidelity mock feedback (`oracle.py`)**: an isolated reference-oracle worker that communicates strictly over the WP01 HTTP API (`mock` backend) to generate reproducible noisy qualitative supernatant binding and quantitative purified SPR affinity receipts with censoring, failure modes, and asynchronous delays.
2. **WP03 runner-embedded fast-compute cache (`fast_cache.py`)**: a single-writer WAL SQLite cache and deduplicated compute-accounting ledger for WP02 fast scoring providers.
3. **CRO contracts and legacy reproduction helpers (`cro.py`)**: reusable column validation/parsing, plus the old fixed `3 × 32` Python workflow retained for regression. Current `export-cro` / `import-cro` commands delegate to Hub (section 4).

---

## 1. Legacy reproduction architecture & isolation boundaries

```text
                        ┌──────────────────────────────────────────────┐
                        │  WP01 Lab HTTP Service (lab_service.py)      │
                        │  /v1/info  /v1/lab-requests  /v1/lab-results │
                        │  Enforced header: X-Minibinder-Expected-Backend
                        └─────────▲──────────────────────────▲─────────┘
                                  │ HTTP (mock)              │ HTTP (wet)
        ┌─────────────────────────┴──────┐     ┌─────────────┴──────────────────────┐
        │  Standalone process: run-oracle│     │  Legacy Python CRO helpers:        │
        │  feedback/oracle.py            │     │  fixed-panel reconciliation,      │
        │  · 0700 state_dir + FileLock   │     │  export/import (feedback/cro.py)  │
        │  · 0600 private score cache    │     │  · 3×32 pre-dispatch dedup         │
        │  · WP02 private reference fn   │     │  · Atomic plate.csv + manifest     │
        └────────────────────────────────┘     │  · Carterra CSV preflight + audit  │
                                               └─────────────┬──────────────────────┘
                                                             │ round-<N>/<method>.json
                                               ┌─────────────▼──────────────────────┐
                                               │  3 live wet runners (campaign.py)  │
                                               │  · RoundDirPanel (--panel-method)  │
                                               │  · Embedded SimulationTools cache  │
                                               └────────────────────────────────────┘
```

### Module Layout

| File | Responsibility | Deployment Mode |
| --- | --- | --- |
| `contracts.py` | Single source of truth for WP01 wire constants, sequence/receipt/method-name validation, `FastResult`, `OracleConfig`, `CampaignTarget`, atomic writes, `FileLock`, and `MODULE:FACTORY` loader. Shared by `tasks/minibinder/core/protocol.py`. | Shared stdlib |
| `client.py` | Strict HTTP `LabClient` over `/v1/info`, `/v1/lab-requests`, `/v1/lab-results`, `/v1/lab-results:validate`. Sends `X-Minibinder-Expected-Backend` on every request and normalizes HTTP/network/truncated-body (`IncompleteRead`) failures into `LabClientError(status_code, transient)`. | Standalone HTTP |
| `oracle.py` | `OracleWorker` & `OraclePermanentError`: private `0700` state dir, `0600` provider-bound reference cache, calibration/noise/censoring/failure/delay simulation, fail-loud on permanent rejections or exhausted retries. | Standalone process |
| `cro.py` | `reconcile_round_panels`, `publish_reconciled_panels`, `export_cro_plate`, `import_cro_results`: atomic directory publishing, cross-round/cross-method uniqueness, multi-campaign routing, preflight validation, and SHA-256 audit reports. | Standalone CLI / library |
| `fast_cache.py` | `SimulationTools`: WAL SQLite fast-compute cache keyed by `(target_construct_id, sequence, config_id)`, `execution_id`-deduplicated `actual_executions` accounting, crash recovery, and immutable round snapshots. | Embedded in `campaign.run()` |
| `__main__.py` | Standalone CLI entry point (`python3 -m tasks.minibinder.feedback ...`), also delegated from `python3 -m tasks.minibinder ...`. | Standalone CLI |

All subcommands accept either a local WP01 `--run-dir` (resolved via `endpoints.json`) or a remote HTTP `--lab-url` / URL, authenticating with `MINIBINDER_TOKEN` when set.

---

## 2. WP02 Fast-Compute Integration (`fast_cache.py`)

Connect a real WP02 fast-scoring model to `campaign.run()` via `--fast-provider MODULE:FACTORY` (and optional `--fast-config path.json`), alongside `--model-config` or `--mock-agent`:

```python
from tasks.minibinder.feedback import FastResult

def fast_provider(cfg: dict):
    config_id = f"wp02-fast-{cfg['model_version']}"

    def evaluate(spec: dict, *, job_id: str) -> FastResult | None:
        # spec contains {"candidate_id", "target_construct_id", "sequence"}
        # Return None if the model could not score this candidate.
        return FastResult(
            compute_score=score,
            artifact_ref="artifacts/run-01/job.json",  # public ref only; never embed private seeds
            elapsed_s=1.25,
            execution_id=upstream_execution_id,        # stable ID for deduplicated compute billing
        )

    return evaluate, config_id
```

Key guarantees:
- **Strict contract**: `evaluate` must return `FastResult | None` (bare floats are rejected so callers cannot bypass receipted execution accounting).
- **Cache & single writer**: `simulation.sqlite3` uses WAL mode plus a non-blocking exclusive `simulation.sqlite3.lock`. Configuration identity `[target, config_id, schedule, allow_shortlist]` is verified on reopen.
- **Deduplicated compute accounting**: `accounting()` reports `dispatches`, `actual_executions`, `inflight_reuses`, and `cache_hits`. `actual_executions` is counted transactionally from `recorded_executions(execution_id PRIMARY KEY)`, so crash recovery or upstream cache hits sharing an `execution_id` are never double-billed, and failed/`None` evaluations bill zero.
- **Immutable round snapshots**: `freeze(round_number)` locks the scores visible to that round; late completions cannot retroactively alter earlier decisions.

---

## 3. WP03 Hidden Reference Oracle Worker (`oracle.py`)

Run the reference oracle in a separate process with a private `0700` `--state-dir` and private `--oracle-config`:

```bash
export MINIBINDER_TOKEN="your-shared-token"

python3 -m tasks.minibinder.feedback run-oracle \
  --run-dir "$RUN_DIR" \
  --campaign-id "$CAMPAIGN_ID" \
  --provider tasks.minibinder.repro.synthetic_mf.world:reference_provider \
  --oracle-config /private/path/oracle-config.json \
  --state-dir /private/path/oracle-state
```

Use `--lab-url http://host:port` instead of `--run-dir` for remote WP01 services, or add `--once` for a single fail-fast poll pass.

### Provider Contract

```python
def reference_provider(provider_config: dict):
    def reference_score(spec: dict) -> float:
        # spec contains {"candidate_id", "target_construct_id", "sequence"}
        return float(raw_score)
    return reference_score
```

### `OracleConfig` JSON Schema

| Field | Default | Meaning |
| --- | --- | --- |
| `oracle_seed` | *(required `int`)* | Private deterministic RNG seed (never written into WP01 receipts). |
| `public_version` | `"wp03-oracle-v1"` | Public version tag written to `receipt.details.oracle_version`. |
| `reference_center`, `reference_scale` | `7.0`, `1.0` | Standardization of raw WP02 score: `z = (ref - reference_center) / reference_scale`. |
| `pkd_center`, `pkd_scale` | `7.0`, `1.0` | Affine map to mean $pK_D$: `pkd_mean = pkd_center + pkd_scale * z`. Use **negative** `pkd_scale` when raw WP02 scores are binding free energies ($\Delta G$, lower is stronger); qualitative direction automatically flips as well. |
| `supernatant_correlation`, `supernatant_noise`, `supernatant_intercept`, `supernatant_slope` | `0.8`, `0.0`, `-0.5`, `2.0` | Qualitative `supernatant_binding` channel with tunable correlation $\rho \in [-1, 1]$ to affinity truth and logistic detection probability. |
| `affinity_noise`, `kd_min_nm`, `kd_max_nm`, `interval_rate` | `0.25`, `0.5`, `1000.0`, `0.0` | Quantitative `purified_affinity` $pK_D$ noise, lower/upper censoring bounds (`lt`/`gt`), and optional `interval` rate. |
| `expression_fail_rate`, `qc_fail_rate`, `not_quantifiable_rate` | `0.0`, `0.0`, `0.0` | Deterministic failure injection (`not_quantifiable` applies to `purified_affinity` only). |
| `delay_min_s`, `delay_max_s` | `0.0`, `0.0` | Deterministic per-sample asynchronous receipt delay range (supports out-of-order settlement). |
| `max_provider_retries` | `3` | Consecutive provider errors allowed before fail-loud exit (`OraclePermanentError`). |
| `provider_config` | `{}` | Private dict passed to the `--provider` factory and included in the private cache identity digest. |

### Safety & Isolation Guarantees
- **Server-enforced `mock` backend**: every HTTP request carries `X-Minibinder-Expected-Backend: mock`; WP01 returns HTTP `409` if pointed at a `wet` service.
- **Private cache binding**: `oracle-cache.sqlite3` (`0600`) binds its `meta.identity` to `sha256([provider_id, public_version, provider_config])` and refuses to mix cached truth across different providers or configs.
- **Single-instance lock & fail-loud**: holds `oracle-<campaign_id>.lock`; exits non-zero with `experiment_id` JSON on stderr upon permanent HTTP rejection (4xx), exhausted provider retries, or `--once` failure so campaigns never silently stall.

---

## 4. Current experiment handoff: LDM Hub

See [LDM Hub](../../../docs/ldm-hub.md) for current operations. `export-cro`
and `import-cro` now delegate to that service and use its batch/request arguments.
The Hub owns frozen sample mappings, optional within-selection deduplication,
partial returns, atomic validation/commit and fanout to all source sessions.
There is no 3-method, 32-per-method, or 96-sample requirement.

```bash
python -m tasks.minibinder.feedback export-cro --hub-url http://127.0.0.1:52400 --batch-id batch-a --experiment-id run-a.d000001.s0 --plate96 --preview
python -m tasks.minibinder.feedback import-cro results.csv --batch-id batch-a --check-only
python -m tasks.minibinder.feedback import-cro results.csv --batch-id batch-a --commit
```

`cro.py` retains the WP03 legacy Python helpers for regression/reproduction, and
provides the CRO column parser used by the Hub. `reconcile-cro` retains its old
fixed-panel reproduction semantics and is not used before Hub export. Do not use
legacy helpers to create a second live handoff workflow.

## 5. Verification

Run the full minibinder test suite (including `test_wp03.py` and `test_cro.py`) and multi-fidelity smoke test on Linux / H20:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m unittest discover -s tasks/minibinder/tests -v

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m tasks.minibinder.repro.synthetic_mf.smoke \
  --out-dir /tmp/minibinder-wp03-smoke --quota 2 --pool-size 6
```
