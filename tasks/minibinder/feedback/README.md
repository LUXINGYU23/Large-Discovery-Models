# Minibinder WP03 Feedback & CRO Handoff Module

`tasks.minibinder.feedback` is a standalone, **zero-third-party-dependency** (Python 3.12 stdlib only) package providing:

1. **WP03 three-fidelity mock feedback (`oracle.py`)**: an isolated reference-oracle worker that communicates strictly over the WP01 HTTP API (`mock` backend) to generate reproducible noisy qualitative supernatant binding and quantitative purified SPR affinity receipts with censoring, failure modes, and asynchronous delays.
2. **WP03 runner-embedded fast-compute cache (`fast_cache.py`)**: a single-writer WAL SQLite cache and deduplicated compute-accounting ledger for WP02 fast scoring providers.
3. **Production CRO 96-well handoff & ingestion (`cro.py`)**: pre-dispatch cross-method/cross-round reconciliation (`reconcile-cro`), atomic 96-well (`3 × 32`, `A01–H12`) blind plate export (`export-cro`), and multi-campaign CSV result preflight/import/audit (`import-cro`) over the WP01 HTTP API (`wet` backend).

---

## 1. Architecture & Isolation Boundaries

```text
                        ┌──────────────────────────────────────────────┐
                        │  WP01 Lab HTTP Service (lab_service.py)      │
                        │  /v1/info  /v1/lab-requests  /v1/lab-results │
                        │  Enforced header: X-Minibinder-Expected-Backend
                        └─────────▲──────────────────────────▲─────────┘
                                  │ HTTP (mock)              │ HTTP (wet)
        ┌─────────────────────────┴──────┐     ┌─────────────┴──────────────────────┐
        │  Standalone process: run-oracle│     │  Standalone CLI:                   │
        │  feedback/oracle.py            │     │  reconcile-cro / export-cro /      │
        │  · 0700 state_dir + FileLock   │     │  import-cro (feedback/cro.py)      │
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

## 4. CRO 96-Well End-to-End Runbook (`cro.py`)

Because issued WP01 requests cannot be cancelled, wet-lab 96-well plates (`3 methods × 32 samples = 96 wells`, `A01–H12`) follow a 4-stage lifecycle.

### Step 1: Pre-Dispatch Reconciliation (`reconcile-cro`)

Each method provides an ordered JSON array of `{"candidate_id": "...", "sequence": "..."}` (primary + backups):

```bash
python3 -m tasks.minibinder.feedback reconcile-cro \
  --round 1 \
  --panel ldm ldm-r1-shortlist.json \
  --panel pure pure-r1-shortlist.json \
  --panel method3 m3-r1-shortlist.json \
  --out-dir "$HANDOFF_DIR/reconciled"
```

What this enforces before atomically publishing `$HANDOFF_DIR/reconciled/round-1/{ldm.json,pure.json,method3.json,reconcile-report.json}`:
- Deterministic round-robin slot allocation across sorted methods, pulling from each method's own backups on cross-method or prior-round collisions.
- Sequential round prerequisite: publishing round `N` requires `round-1 .. round-(N-1)/reconcile-report.json` to exist in `--out-dir`.
- Automatic cross-round deduplication: unions all sequences and per-method `candidate_id`s from prior `reconcile-report.json` files (plus any optional `--prior-manifest` files).
- Per-method `candidate_id` uniqueness across rounds (different methods may number independently).
- Runner-aligned row validation (`{"candidate_id", "sequence", "round"}`), safe single-segment method names, and reservation of `reconcile-report.json`. Any failure aborts before creating `round-<N>/` so fixed inputs can be re-published in place.

### Step 2: Run the 3 Live `wet` Runners (`RoundDirPanel`)

Start one WP01 `wet` service and one runner per method, pointing all three runners at the **same** reconciled root with their explicit `--panel-method` (independent of `--campaign-id`):

```bash
export MINIBINDER_TOKEN="wet-shared-token"

# Example for method "ldm" (repeat for "pure" / camp-pure and "method3" / camp-m3)
python3 -m tasks.minibinder serve --run-dir "$RUN_LDM" --backend wet

python3 scripts/run_ldm_tts.py config/minibinder/mock.yaml \
  --set "args.out-dir=$RUN_LDM" \
  --set "args.campaign-id=camp-ldm" \
  --set "args.backend=wet" \
  --set "args.embedded=false" \
  --set "args.target-construct=TL1A-human-v1" \
  --set "args.per-round=32" \
  --set "args.candidates=$HANDOFF_DIR/reconciled" \
  --set "args.panel-method=ldm" \
  --set "args.wait-seconds=null"
```

When Round 1 settles, the runners pause in `awaiting_next_round_panel`. Publishing Round 2 into the same `--out-dir "$HANDOFF_DIR/reconciled"` automatically advances the **same three running processes** to Round 2 without restarting them.

### Step 3: Atomic 96-Well Blind Plate Export (`export-cro`)

```bash
python3 -m tasks.minibinder.feedback export-cro \
  --round 1 \
  --plate-id PLATE-R1 \
  --campaign ldm camp-ldm "$RUN_LDM" \
  --campaign pure camp-pure "$RUN_PURE" \
  --campaign method3 camp-m3 "$RUN_M3" \
  --out-dir "$HANDOFF_DIR/plate-r1"
```

Pass `--prior-manifest "$HANDOFF_DIR/plate-r1/manifest.json"` when exporting subsequent plates as an additional belt-and-suspenders cross-plate check.

What `export-cro` enforces:
- Server-enforced `X-Minibinder-Expected-Backend: wet` on every campaign.
- Exactly 32 pending requests per campaign for `round`, shared `target_construct_id` and `assay`, zero in-plate or prior-round sequence duplicates.
- Deterministic well assignment (`A01–H12`) sorted by `(method, experiment_id)`, blind `cro_sample_id = "{plate_id}_{well}"`.
- Whole-directory atomic rename of `plate.csv` (sent to CRO; no method labels) and `manifest.json` (`cro_manifest_v1`; internal routing). Identical re-exports are idempotent; conflicting re-exports refuse to overwrite.

### Step 4: Preflight, Multi-Campaign Import & Audit (`import-cro`)

Two Carterra column-mapping templates are bundled in `config/minibinder/`:
- Qualitative supernatant binding: [`config/minibinder/cro_supernatant_map.json`](../../../config/minibinder/cro_supernatant_map.json)
- Quantitative purified multi-concentration SPR: [`config/minibinder/cro_affinity_map.json`](../../../config/minibinder/cro_affinity_map.json)

Always run `--check-only` first, then commit with `--audit-out`:

```bash
# 1. Full local + remote /v1/lab-results:validate preflight (writes nothing)
python3 -m tasks.minibinder.feedback import-cro \
  --manifest "$HANDOFF_DIR/plate-r1/manifest.json" \
  --campaign ldm camp-ldm "$RUN_LDM" \
  --campaign pure camp-pure "$RUN_PURE" \
  --campaign method3 camp-m3 "$RUN_M3" \
  --column-map config/minibinder/cro_supernatant_map.json \
  --report-ref reports/PLATE-R1.pdf \
  --check-only cro-round-01.csv

# 2. Commit receipts across all 3 WP01 services and write durable audit JSON
python3 -m tasks.minibinder.feedback import-cro \
  --manifest "$HANDOFF_DIR/plate-r1/manifest.json" \
  --campaign ldm camp-ldm "$RUN_LDM" \
  --campaign pure camp-pure "$RUN_PURE" \
  --campaign method3 camp-m3 "$RUN_M3" \
  --column-map config/minibinder/cro_supernatant_map.json \
  --report-ref reports/PLATE-R1.pdf \
  --audit-out "$HANDOFF_DIR/plate-r1/import-audit.json" \
  cro-round-01.csv
```

Import guarantees:
- **Zero partial writes on bad files**: validates column map (`assay` matches manifest, `binding_map` values are strict JSON booleans), row schema, optional `plate_id`/`well`/`sequence` cross-checks against `manifest.json`, live remote request registration, and `/v1/lab-results:validate` for **every row** before posting any receipt.
- **Route-scoped multi-campaign dispatch**: routes by `(method, campaign_id, experiment_id)`, so separate WP01 services sharing the same `campaign_id` and `experiment_id` never collide.
- **Rich CRO provenance**: every stored receipt records `details.cro` (`schema_version: "cro_v1"`, `plate_id`, `well`, `cro_sample_id`, `target_construct_id`, `assay_protocol`, plus any mapped batch, expression, purity, controls, QC/fit status, `ka`, `kd_off`, `rmax`, `chi2`, `lod`, `loq`, `curve_ref`).
- **Partial plates & crash-safe replay**: missing wells remain pending; if a transient network error or truncated 201/502 response occurs mid-commit, the row is logged as `status: "unknown"` in `--audit-out` (alongside raw-byte SHA-256 digests of the CSV, manifest, and column map), and replaying the same CSV returns `duplicate` for already-committed rows while committing the remaining ones.

---

## 5. Verification

Run the full minibinder test suite (26 tests, including `test_wp03.py` and `test_cro.py`) and multi-fidelity smoke test on Linux / H20:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m unittest discover -s tasks/minibinder/tests -v

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m tasks.minibinder.repro.synthetic_mf.smoke \
  --out-dir /tmp/minibinder-wp03-smoke --quota 2 --pool-size 6
```
