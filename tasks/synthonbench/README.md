# SynthonBench LDM Task

This task applies `LDMEngine` to the official
[SynthonBench](https://github.com/mireklzicar/synthonbench) budgeted-search
interface (`4e89d72a19ebc5f9e59513bb57771ea8e8db4336`, `synthonbench==0.2.0`,
dataset `19f7bb669032f60b306139318d3f71a26f60134a`, official audit
`scripts/score_submission.py`; machine-readable provenance in
[`resources/upstream_contract.json`](resources/upstream_contract.json)). LDM
proposes valid `(reaction_id, synthon_ids)` tuples, evaluates them through the
official fixed oracle, and audits submissions with the unchanged upstream
scorer.

New Pi research runs default to `ldm_harness_compiled` with the shared
**MainHistoryForks 1+3** tree (one persistent main researcher + 1 latest-main
and 3 dynamically selected main-history forks; select alternatives via
`--harness-research-strategy-config` with `config/research_strategies/`). See
[`docs/research-search-architecture.md`](../../docs/research-search-architecture.md),
[`docs/research-harness.md`](../../docs/research-harness.md), and
[`docs/cloud-sandbox.md`](../../docs/cloud-sandbox.md) (for local Gondolin vs.
zero-KVM Docker / zero-Docker Delta cloud sandboxes via
`--harness-runtime-config`, YAML `sandbox:`, or `LDM_HARNESS_RUNTIME_CONFIG`).

## Task Boundary

```text
ldm_task/               stable shared-runner adapter
core/task_spec.py       declarative candidate, response, surrogate, and search contract
core/factory.py         domain, selector, evaluator, and engine assembly
core/workflow.py        campaign configuration and runtime orchestration
core/harness_runtime.py Pi proposal trees, policy assembly, and client lifetimes
core/research.py        measured-history projection and candidate-file admission
core/                   tuple validation, prompts, Tanimoto GP, policy adapter, oracle
scripts/                source-pinned official data preparation
resources/              immutable upstream and qualification contracts, Harness resources
tests/                  task-local contract and algorithm tests
runs/                   generated artifacts only; never committed
```

## LDM Method & Surrogate

Each outer round of direct `ldm`:

1. Draws `M=64` reaction-conditioned public slots (allocated proportionally to
   official product-space sizes with unique anchor synthons excluding previously
   evaluated anchors), partitioned into four concurrent 16-candidate requests
   (`--proposal-samples` must divide evenly by `--proposal-candidates-per-request`).
2. Validates every tuple against its slot and official `SynthonSpace` (no
   direct-API refill), estimates `q0(x) = count(x) / valid_occurrences` over
   valid unseen proposals, and maintains a `q0`-weighted Gumbel BO pool of size
   `K` (`K=32` for full-budget, qualification, and 6-round pilot; `K=48` for
   12-round confirmation).
3. Encodes each tuple `x = (r, s_1, ..., s_k)` by summing raw-connector
   2,048-bit Count-Morgan fingerprints across ordered synthon SMILES and fits a
   Nyström/FITC count-Tanimoto GP (`256` reaction-balanced landmarks,
   `--gp-reaction-weight=1.0`, kernel jitter `1e-8`, unit signal/mean/noise
   scales) over standardized utilities.
4. Samples without replacement via Gumbel top-k from
   `pi(x) proportional to q0(x)^alpha * exp(eta * robust_z(UCB(x)))` and scores
   each selected unseen tuple through `GlobalSynthonTask.score()`.

All reaction IDs, slots, and synthon IDs are canonically ordered before seeded
sampling so fixed seeds share identical initial designs and GP landmarks across
methods.

## Tracks

| Track | Oracle | Purpose |
| --- | --- | --- |
| Official Example | Bundled example space + `PairwiseSynthonOracle` | Deterministic lifecycle validation |
| Surrogate Oracle | Released surrogate tables (1M, 10M, or 100M) | Scalable benchmark track |
| Glide Ligand-Efficiency | Released 1M Glide ligand-efficiency table | Released real-oracle track |

Primary official budget: `10,000` unique oracle calls (`625 × 16` batch-BO
default; set `--evaluations-per-round=1` for sequential updates). Surrogate and
Glide tracks run unmodified `score_submission.py` for exact top-k recall and
DCRF.

## Installation, Data Preparation & Endpoint

Run from the repository root (`pyproject.toml` installs the source-pinned
`synthonbench` dependency directly from GitHub
`mireklzicar/synthonbench.git@4e89d72a19ebc5f9e59513bb57771ea8e8db4336`, so
`uv sync` requires GitHub access or a pre-populated `uv` cache):

```bash
uv sync --locked --project tasks/synthonbench
uv run --locked --project tasks/synthonbench python -m pytest tasks/synthonbench/tests
uv run --locked --project tasks/synthonbench python scripts/run_ldm_tts.py config/synthonbench/mock.yaml
```

Prepare source-pinned official data outside the repository (pass
`--hf-endpoint <URL>` if needed; `--scale all` prepares 1M/10M/100M):

```bash
export SYNTHONBENCH_WORK_ROOT=/path/to/synthonbench-workdir
export SYNTHONBENCH_DATA_ROOT="$SYNTHONBENCH_WORK_ROOT/data"
export SYNTHONBENCH_SOURCE_ROOT="$SYNTHONBENCH_WORK_ROOT/source"
export SYNTHONBENCH_RUNS_ROOT="$SYNTHONBENCH_WORK_ROOT/runs"

uv run --locked --project tasks/synthonbench \
  python -m tasks.synthonbench.scripts.prepare_official_data \
  --data-dir "$SYNTHONBENCH_DATA_ROOT" \
  --source-dir "$SYNTHONBENCH_SOURCE_ROOT" \
  --scale 1M
```

Configure endpoints via `LLM_BASE_URL`, `LLM_MODEL_NAME`, and `LLM_API_KEY`
(`OPENAI_API_KEY` fallback or `--harness-api-key-file`). Direct `ldm`/`llm`
use Chat Completions (optional `--llm-json-mode`, default
`--llm-extra-body-json '{"thinking":{"type":"disabled"}}'`; override with `'{}'`
if unsupported). Harness sessions use Pi's OpenAI Responses wire format.

## Persistent Research Harness

- **Proposal & Direct Modes**: `ldm_harness` runs a persistent main researcher
  and four 1+3 proposal branches sharing `comprehensive_research/AGENTS.md`;
  each branch autonomously explores the read-only `SynthonSpace` (no slot menu)
  and submits `candidates.json` with 16 distinct unseen `(reaction_id,
  synthon_ids, change_summary, rationale, optional comparison_candidate_ids)`
  entries (`64` combined occurrences into the unchanged `q0 + Tanimoto GP +
  LDM` selector). Direct `harness` runs one persistent session submitting 16
  tuples evaluated directly without GP selection.
- **Task Tools & Skills**: Exposes `list_synthon_reactions`,
  `search_synthon_space`, `validate_synthon_candidate` (including
  `already_evaluated`), and paginated `get_measured_history` (backed by
  `harness/measured_history/observations.json` + read-only `guest_file`
  exports). Candidate sessions load `rdkit`, `experimental-design`,
  `scientific-critical-thinking`, and `statsmodels` on demand (see
  [ATTRIBUTION.md](resources/harness/skills/ATTRIBUTION.md)); `policy_architect`
  loads `compile-ldm-policy`.
- **Compiled Policy (`ldm_harness_compiled`)**: Adds one independent
  `policy_architect` session exposing `prior_mean@1` (over reaction family,
  slot count/capacity, slot-presence masks, and globally standardized released
  source-synthon RDKit descriptors — not assembled-product descriptors) and
  `ldm_weights@1` (`alpha`, `eta`), sharing `ldm_tts/harness/ucb_diagnostics.py`
  for holdout diagnostics and frozen-prediction feedback. Artifacts live under
  `<run_dir>/policy_harness/`; configure policy tool budgets via
  `--policy-tool-budget`.
- **Guest & Sandbox Runtime**: The pinned guest (`resources/harness/image/`)
  includes RDKit, NumPy, SciPy, pandas, pyDOE3, statsmodels, scikit-learn,
  Matplotlib, and seaborn (never official score tables). Default execution uses
  local Docker + `/dev/kvm` + Gondolin (`--harness-cache-dir`, optional
  `--harness-docker-host`):

  ```bash
  export HARNESS_CACHE_DIR=/path/to/harness-cache
  npm --prefix harnesses/pi ci
  npm --prefix harnesses/pi run build:task-guest -- --task synthonbench --cache-dir "$HARNESS_CACHE_DIR"
  npm --prefix harnesses/pi run smoke:task-guest -- --task synthonbench --cache-dir "$HARNESS_CACHE_DIR"
  docker build -f harnesses/pi/Dockerfile.pinned -t ldm-pi-harness:latest harnesses/pi

  uv run --locked --project tasks/synthonbench python scripts/run_ldm_tts.py \
    config/synthonbench/ldm_harness_surrogate_smoke.yaml \
    --set args.harness-cache-dir="$HARNESS_CACHE_DIR"
  ```

  For zero-KVM local Docker or zero-Docker Delta cloud sandboxes, build the
  sidecar (`npm --prefix harnesses/pi ci && npm --prefix harnesses/pi run build`,
  Node.js `>=22.15`) and pass `--harness-runtime-config` (or top-level YAML
  `sandbox:` / `LDM_HARNESS_RUNTIME_CONFIG`); see
  [`docs/cloud-sandbox.md`](../../docs/cloud-sandbox.md).
- **Budgets, MCP & Recovery**: Default wall time is 30 min (60 min recovery
  window); configure MCP and limits with `--harness-mcp-config`,
  `--harness-tool-budget`, and `--policy-tool-budget` (see
  [`docs/research-harness.md`](../../docs/research-harness.md)).

## Real Runs, Pilot Evaluation & Outputs

```bash
# 1M surrogate qualification (or glide_1m_qualification.yaml; full 10k: *_budget10000_batch16.yaml)
uv run --locked --project tasks/synthonbench python scripts/check_task_dependencies.py \
  config/synthonbench/surrogate_1m_qualification.yaml --no-optional
uv run --locked --project tasks/synthonbench python scripts/run_ldm_tts.py \
  config/synthonbench/surrogate_1m_qualification.yaml

# 6-method Pilot Evaluation on 1M KIF11 surrogate (6-round screen & 12-round confirmation)
uv run --locked --project tasks/synthonbench python scripts/run_pilot_evaluation.py \
  config/pilot_evaluation/synthonbench.yaml --dry-run
uv run --locked --project tasks/synthonbench python scripts/run_pilot_evaluation.py \
  config/pilot_evaluation/synthonbench.yaml
uv run --locked --project tasks/synthonbench python scripts/run_pilot_evaluation.py \
  config/pilot_evaluation/synthonbench_extended.yaml
```

The pilot compares `ldm`, `ldm_harness`, `ldm_harness_compiled`, offline `bo`
(64 fresh score-blind tuples/batch), `llm` (16 single-candidate finite-choice
requests with `direct_v1`), and `harness` across 3 seeds (`B=16`, `beta=0.5`,
`alpha=2`, `eta=0.25`; 6-round uses `K=32, z-clip=2`; 12-round uses `K=48,
z-clip=5`; max reasoning effort, 600s direct request timeout).

Completed runs write `submission.csv`, `trajectory.csv`, `official_audit.json`
(real tracks), `result.json`, and shared `status.json` / `budget.json` /
`events.jsonl` / `checkpoint.json` (plus `harness/` and `policy_harness/`).
Qualification boundaries are recorded in
[`resources/qualification_evidence.json`](resources/qualification_evidence.json)
and [`resources/verification_record.json`](resources/verification_record.json).
See [QUICKSTART.md](QUICKSTART.md) for the staged command walkthrough.
