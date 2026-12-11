# ReaSyn Science Benchmark for LDM

This task adapts LDM to the source-pinned ReaSyn v2 **reconstruction**
(default) and released **TDC goal-directed optimization** evaluations through
`ldm_tts.campaign.run_campaign`. Registration is valid; scientific
qualification remains **draft** until official assets and a real GPU seed run
are verified (mock scores are synthetic).

New Pi research runs default to `ldm_harness_compiled` with the shared
**MainHistoryForks 1+3** tree (one persistent main researcher + 1 latest-main
and 3 dynamically selected main-history forks; select alternatives via
`--harness-research-strategy-config` with `config/research_strategies/`). See
[`docs/research-search-architecture.md`](../../docs/research-search-architecture.md),
[`docs/research-harness.md`](../../docs/research-harness.md), and
[`docs/cloud-sandbox.md`](../../docs/cloud-sandbox.md) (for local Gondolin vs.
zero-KVM Docker / zero-Docker Delta cloud sandboxes via
`--harness-runtime-config`, YAML `sandbox:`, or `LDM_HARNESS_RUNTIME_CONFIG`).

## Code Boundaries

`core/workflow.py` assembles the campaign and handles initialization/recovery;
`workflow_args.py` owns CLI parsing; `task_spec.py` declares contracts;
`provenance.py` checks pinned assets and freezes resume identity;
`reporting.py` writes benchmark outputs; `harness_runtime.py` and `harness.py`
assemble Pi proposal/policy clients and validate submissions. Shared
`ldm_tts.engine` owns evaluation reservation, publication, and checkpoint order
while ReaSyn supplies durable projection/oracle receipts and minibatch
replenishment. Completed resumes bypass provider preflight and Pi startup.

## Tracks & LDM Semantics

| Track | Reservoir & selection | Expensive evaluation | Reported metric |
| --- | --- | --- | --- |
| Reconstruction (default) | Proposes molecular SMILES queries (seeing target + measured history); empirical-`q0` Tanimoto GP/UCB selects independent `(query, seed)` trials. | One frozen ReaSyn projection preserving every replay-verified pathway. | Exact reconstruction, best similarity, product and building-block diversity over **all requested targets**. |
| TDC | Proposes SMILES targets projected by frozen ReaSyn (retaining first/highest-similarity product); empirical-`q0` Tanimoto GP/UCB selects products. | One previously unseen canonical isomeric product passed to the released TDC oracle. | Top-10 score and coarse-trapezoid AUC top-10 vs. unique oracle calls. |

- **Surrogate & Sampling**: Morgan radius-2 / 2,048-bit fingerprints with an
  exact Tanimoto GP (up to last 256 observations) and shared GP-UCB.
  `--proposal-batch-size` requests collect `--proposal-samples`
  (`--reservoir-size` alias) valid occurrences before canonical deduplication,
  maintained by `q0`-weighted sampling into `--bo-pool-size`, then sampled
  without replacement via `alpha * log(q0 + epsilon) + eta * robust_z(UCB)`
  (`--acquisition-alpha`, `--acquisition-eta`, `--acquisition-z-clip`).
- **Compiled Policy (`prior_mean@1`, `ldm_weights@1`)**: Both tracks expose
  compiled policies. Reconstruction distributes each query group's empirical
  mass uniformly across its retained independent seed trials using
  `alpha * log(group_q0 + epsilon) - log(group_trial_count) + eta * robust_z(UCB)`
  so multiplicity is never double-counted (this grouping version is frozen in
  scientific identity). TDC keeps one-group-per-product and canonical isomeric
  SMILES deduplication.
- **Provider Settings**: `--llm-wire-api` defaults to `responses`
  (`chat_completions` also supported for direct calls); `--llm-reasoning`
  defaults to `off` (explicitly sending `reasoning.effort=none` /
  `reasoning_effort=none`; `--harness-thinking` alias must agree),
  `--llm-temperature` to `0.7`, and `--llm-extra-body-json` to `{}`. Recovery
  uses a window of `2 * --harness-wall-time-seconds`.

## Scientific Contract

Source provenance is recorded in `resources/source_provenance.json` (aligned
with upstream `scripts/eval_recon.py`, `scripts/optimize_tdc.py`, and
`reasyn/sampler/sampler.py`):

- **Reconstruction**: Nonstereochemical exact equality, Morgan radius-2 /
  **4,096**-bit similarity, and `tdc.Evaluator('diversity')` on analog pathways
  with similarity `>= 0.8`. Missing/failed targets contribute zero. Published
  projector settings: width 8, exhaustiveness 4, 100 EB samples/cycle, and
  12/24/16 cycles for Enamine/ChEMBL/ZINC250k (ZINC250k also requires the
  extra building-block index). Full LDM configs use 4 selected trials/target
  with matched cycle caps (`4×3` / `4×6` / `4×4`); compare against matched
  4-trial restart baselines (`_matched_baseline`) as well as single evolving-cycle
  baselines (`_original`).
- **TDC**: **13 released oracles** across 3 seeds (`0, 1, 2`), budget **10,000**
  unique valid canonical queries (invalid SMILES and repeats are free),
  trapezoid AUC every 100 calls from zero (`auc_top10_observed` for partial
  runs; `auc_top10` stays null until budget exhaustion).
- **Subprocess Bridge**: Constructs upstream `Sampler` directly, replays every
  returned pathway against the stock/reaction matrix, and passes
  `weights_only=False` on PyTorch `>=2.6` for user-supplied Lightning
  checkpoints.

## Setup & Prerequisites

Obtain [ReaSyn v2](https://github.com/NVIDIA-BioNeMo/ReaSyn/tree/reasyn_v2)
matching `resources/source_provenance.json`, set `REASYN_ROOT` (fallback
`../ReaSyn-reasyn_v2`), and set `REASYN_PYTHON` to its upstream `env.yml` GPU
interpreter. Install `--extra chemistry` in the task venv for real RDKit/TDC
runs. Required external assets:

1. AR/EB checkpoints (`data/trained_model/nv-reasyn-ar-166m-v2.ckpt` and
   `nv-reasyn-eb-174m-v2.ckpt`, or comma-separated `REASYN_MODEL_PATHS` /
   `--model-paths`, AR first).
2. Converted `data/processed/comp_2048/{fpindex.pkl,matrix.pkl}` (plus
   `data/processed/zinc250k_2048/fpindex.pkl` for ZINC reconstruction).
3. Requested reconstruction target files (ZINC250k TXT `SMILES` header is
   stripped automatically).
4. Endpoint env vars: `LLM_BASE_URL`, `LLM_MODEL_NAME`, `LLM_API_KEY`
   (`LDM_LLM_*` / `OPENAI_*` aliases accepted).

```bash
# Run from the repository root with Python 3.10 or 3.11
uv sync --project tasks/reasyn --group dev
# Add --extra chemistry for real chemistry/oracle runs
tasks/reasyn/.venv/bin/python scripts/validate_tasks.py --task reasyn
tasks/reasyn/.venv/bin/python scripts/check_task_dependencies.py config/reasyn/mock.yaml --no-optional
tasks/reasyn/.venv/bin/python scripts/run_ldm_tts.py config/reasyn/mock.yaml --dry-run
tasks/reasyn/.venv/bin/python scripts/run_ldm_tts.py config/reasyn/mock.yaml
tasks/reasyn/.venv/bin/python scripts/run_ldm_tts.py config/reasyn/mock_tdc.yaml
tasks/reasyn/.venv/bin/python -m pytest tasks/reasyn/tests -q

# Inventory local real prerequisites and run tiny real configs
tasks/reasyn/.venv/bin/python tasks/reasyn/scripts/prepare_official_data.py --upstream-root "$REASYN_ROOT"
tasks/reasyn/.venv/bin/python scripts/check_task_dependencies.py config/reasyn/reconstruction_tiny.yaml
tasks/reasyn/.venv/bin/python scripts/run_ldm_tts.py config/reasyn/reconstruction_tiny.yaml
tasks/reasyn/.venv/bin/python scripts/run_ldm_tts.py config/reasyn/tdc_tiny.yaml
```

Full runner-enforced profiles cover
`config/reasyn/reconstruction_{enamine,chembl,zinc250k}_{original,matched_baseline,ldm}.yaml`
and `tdc_10000`. Generate full grids with `tasks/reasyn/scripts/write_suite_configs.py`,
and audit/aggregate completed suites with:

- `tasks/reasyn/scripts/aggregate_tdc_results.py` (enforces full `13×3` 10k-call
  inventory and shared `scientific_identity.json`).
- `tasks/reasyn/scripts/aggregate_reconstruction_results.py /path/to/suite.json --output /path/to/report`
  (enforces 1,000-target × 3-seed cases, or explicit `replication_protocol:
  single_seed` with `seeds: [42]`, emitting mean and `ddof=0` std).

## Persistent Research, Sandbox Runtime & Pilot Comparison

`--search-method` selects `ldm`, `bo` (requires score-blind SMILES pool via
`--bo-targets-file` or `REASYN_BO_TARGETS`), `llm`, `harness`, `ldm_harness`, or
`ldm_harness_compiled`. Roles, skills, tools, and the guest recipe live in
`resources/harness/`.

- **Default local Linux Gondolin**: build the pinned sidecar
  (`docker build -f harnesses/pi/Dockerfile.pinned -t ldm-pi-harness:latest harnesses/pi`)
  and task guest on a Docker + `/dev/kvm` host (use `--harness-docker-host`
  only if mounts resolve on that host).
- **Cloud / Remote Sandbox**: build the bare Node.js `>=22.15` sidecar
  (`npm --prefix harnesses/pi ci && npm --prefix harnesses/pi run build`) and
  pass `--harness-runtime-config` (or YAML `sandbox:` /
  `LDM_HARNESS_RUNTIME_CONFIG`) with your clean image built from
  `tasks/reasyn/resources/harness/image/Dockerfile` (see
  [`docs/cloud-sandbox.md`](../../docs/cloud-sandbox.md)).

```bash
tasks/reasyn/.venv/bin/python scripts/check_task_dependencies.py config/reasyn/tdc_ldm_harness_tiny.yaml
tasks/reasyn/.venv/bin/python scripts/run_ldm_tts.py config/reasyn/tdc_ldm_harness_tiny.yaml
tasks/reasyn/.venv/bin/python scripts/run_ldm_tts.py config/reasyn/tdc_ldm_harness_compiled_tiny.yaml

# 6-method pilot matrix (jnk3, 1 shared_start + 5 rounds, 3 seeds; set REASYN_RUNS_ROOT & REASYN_BO_TARGETS)
tasks/reasyn/.venv/bin/python scripts/run_pilot_evaluation.py config/pilot_evaluation/reasyn.yaml --dry-run
tasks/reasyn/.venv/bin/python scripts/run_pilot_evaluation.py config/pilot_evaluation/reasyn.yaml
```

Corresponding `reconstruction_{harness,ldm_harness,ldm_harness_compiled}_tiny.yaml`
and `tdc_harness_tiny.yaml` configs are provided. Configure MCP and per-tool
limits with `--harness-mcp-config` and `--harness-tool-budget` (default turn
deadline `1800s`, response timeout `2100s`).

## Resume, Artifacts & Data Collection

Resume with `python -m tasks.reasyn.ldm_task.procedure ... --resume-from <run-dir>`.
Target manifest, scientific settings, model config, and SHA-256 digests of all
real assets/sources are locked across resume; per-target projection checkpoints
and TDC caches prevent duplicate charging. `--projection-timeout` sets the
single-target allowance (each extra serial target adds `--projection-time-limit`);
`--recovery-attempts` (default `3`), `--projection-retry-targets`, and
`--max-replenishment-batches` bound retries and TDC repeat replenishment.

Each campaign writes shared `events.jsonl`, `checkpoint.json`, `summary.json`,
`budget.json`, `status.json`, `result.json`, `trajectory.csv`,
`search_manifest.json`, `selection_record.json`, and `benchmark_result.json`
(multi-target reconstruction). Opt-in fine-tuning collection
(`LDM_DATA_COLLECTION_ENABLED=1`) emits validated projection-target JSON before
projection/scoring, tagging mock records separately. See
`resources/verification_record.json` and
[`docs/science-benchmarks.md`](../../docs/science-benchmarks.md) for current
draft qualification limits, and [QUICKSTART.md](QUICKSTART.md) for concise
commands.
