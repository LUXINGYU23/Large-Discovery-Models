# Iron Mind Reaction-Condition Optimization

This task evaluates LDM on source-pinned Iron Mind reaction-condition tables
(without running the upstream Iron Mind optimizer). Each external round
evaluates exactly one reaction condition (`20` rounds per standard campaign,
`20` campaigns per dataset in suite configs).

New Pi research runs default to `ldm_harness_compiled` with the shared
**MainHistoryForks 1+3** tree (one persistent main researcher + 1 latest-main
and 3 dynamically selected main-history forks; select alternatives via
`--harness-research-strategy-config` with `config/research_strategies/`). See
[`docs/research-search-architecture.md`](../../docs/research-search-architecture.md),
[`docs/research-harness.md`](../../docs/research-harness.md), and
[`docs/cloud-sandbox.md`](../../docs/cloud-sandbox.md) (for local Gondolin vs.
zero-KVM Docker / zero-Docker Delta cloud sandboxes via
`--harness-runtime-config`, YAML `sandbox:`, or `LDM_HARNESS_RUNTIME_CONFIG`).

## Architecture

```text
ldm_task/               stable shared-runner adapter
core/task_spec.py       declarative candidate, response, surrogate, and search contract
core/factory.py         domain, selector, evaluator, and engine assembly
core/workflow.py        campaign configuration and runtime orchestration
core/harness_runtime.py Pi proposal trees, policy assembly, and client lifetimes
core/research.py        measured-history projection and candidate-file admission
core/                   ldm_policy, proposal_base_measure, proposal_pool, ldm_selector,
                        factor-aware categorical GP, optimization_policy, frozen oracle
resources/              versioned fixtures, Harness profiles/tools/guest, provenance
scripts/                data preparation and result aggregation
tests/                  task-local tests
```

## Campaign Protocol & LDM Selection

| Method | Candidate generation | Selection before oracle evaluation |
| --- | --- | --- |
| `ldm` | 64 independent one-candidate Chat Completions requests (`--proposal-max-workers`). | Empirical `q0`, factor-aware categorical GP-UCB, and LDM tilt. |
| `ldm_harness` | Persistent main researcher + four 1+3 branches, each submitting 16 distinct unseen conditions (`64` occurrences). | Same `q0 + GP-UCB + LDM` path. |
| `ldm_harness_compiled` | Same 4×16 proposal branches + independent `policy_architect` session. | Policy sets standardized GP prior mean and round `alpha`/`eta`; GP kernel/variance/UCB/pool remain fixed. |
| `bo` | Offline score-blind evaluation over all unseen table conditions. | Factor-aware GP-UCB (no LLM calls). |
| `llm` | 1 independent request per round (`direct_v1` prompt). | None; direct evaluation. |
| `harness` | 1 persistent `comprehensive_research` session submitting 1 unseen condition. | None; direct evaluation. |

- **Proposal & Pool Sizes**: `--proposal-samples` (default `64`) and
  `--bo-pool-size` (default `32`, must satisfy `proposal-samples > bo-pool-size`)
  are internal LDM controls preserving the 1-evaluation-per-round protocol.
  Invalid and previously evaluated conditions are excluded from
  `q0(x_i) = n_i / sum_j n_j`; if unique candidates exceed `bo-pool-size`, a
  `q0`-weighted Gumbel top-k sample maintains the pool.
- **Surrogate & Tilt**: Fits a factor-aware categorical GP (with small
  model-mismatch variance regularization) and computes
  `a_t(x) = mu_t(x) + beta * sigma_t(x)`, then samples without replacement from
  `pi_t(x_i) proportional to q0(x_i)^alpha * exp(eta * robust_z(a_t(x_i)))`.
  Released defaults: `--acquisition-beta=1`, `--alpha=2`, `--eta=0.25`,
  `--z-clip=5` (pilot configs lock `--z-clip=2`).
- **Prompt Policies (`ldm`)**: Default `portfolio_v1` assigns each request a
  deterministic rotated factor focus under four roles (exploitation,
  counterfactual probing, underexplored coverage, mechanistic divergence).
  `baseline_v1` is available as an ablation:

  ```bash
  uv run --locked python scripts/run_ldm_tts.py \
    config/iron_mind/ldm_20_reductive_amination.yaml \
    --set contract_profile=ldm_prompt_baseline_20 \
    --set args.prompt-policy=baseline_v1
  ```

## Quick Start & Model Endpoint

```bash
uv sync --locked --project tasks/iron_mind
uv run --locked --project tasks/iron_mind python -m pytest tasks/iron_mind/tests
uv run --locked --project tasks/iron_mind python scripts/run_ldm_tts.py config/iron_mind/mock.yaml
```

Configure user-defined endpoints (overrides: `--llm-url`, `--llm-model-name`,
`--api-key`, `--harness-api-key-file`):

```bash
export LLM_BASE_URL=https://your-model-host.example/v1
export LLM_MODEL_NAME=your-served-model
export LLM_API_KEY=your-api-key
```

Direct sampling uses Chat Completions (`--llm-max-tokens` defaults to `512`,
`--llm-json-mode` optional, default `--llm-extra-body-json` disables optional
thinking; override with `--llm-extra-body-json '{}'` if unsupported). Harness
methods use the Pi Responses API. See [QUICKSTART.md](QUICKSTART.md) for the
staged first-run sequence.

## Persistent Research Harness

- **Proposal Sessions**: Four 1+3 branches share
  `comprehensive_research/AGENTS.md` in independent workspaces/transcripts,
  each writing `candidates.json` with 16 distinct legal unseen conditions
  (`dataset_id`, `conditions`, `change_summary`, `rationale`, optional
  `comparison_candidate_ids`) and submitting
  `{"artifact_path": "candidates.json"}`. Equal conditions across branches stay
  separate occurrences for `q0`; historical repeats (including failed
  evaluations) are rejected, while previously proposed unmeasured conditions
  remain eligible.
- **Task Tools & Skills**: Exposes `describe_reaction_space` (exports full legal
  catalog without scores), `search_reaction_conditions`,
  `validate_reaction_candidate`, and paginated `get_measured_history`
  (projecting `harness/measured_history/observations.json` + read-only
  `guest_file` exports). On-demand Skills: `experimental-design`,
  `scientific-critical-thinking`, and `statsmodels` (see
  [ATTRIBUTION.md](resources/harness/skills/ATTRIBUTION.md)); `policy_architect`
  loads `compile-ldm-policy`.
- **Compiled Policy (`ldm_harness_compiled`)**: Exposes `prior_mean@1` over
  schema-ordered one-hot factor groups (regularized / reference-coded) and
  `ldm_weights@1` (`alpha`, `eta`), sharing `ldm_tts/harness/ucb_diagnostics.py`
  for holdout diagnostics and frozen-prediction feedback. Artifacts live under
  `<run_dir>/policy_harness/`; configure limits via `--policy-tool-budget`.
- **Guest & Sandbox Runtime**: The pinned task guest (`resources/harness/image/`)
  includes NumPy, SciPy, pandas, pyDOE3, statsmodels, scikit-learn, Matplotlib,
  and seaborn. Default local execution uses Docker + `/dev/kvm` + Gondolin:

  ```bash
  export HARNESS_CACHE_DIR=/path/to/harness-cache
  npm --prefix harnesses/pi ci
  npm --prefix harnesses/pi run build:task-guest -- --task iron_mind --cache-dir "$HARNESS_CACHE_DIR"
  npm --prefix harnesses/pi run smoke:task-guest -- --task iron_mind --cache-dir "$HARNESS_CACHE_DIR"
  docker build -f harnesses/pi/Dockerfile.pinned -t ldm-pi-harness:latest harnesses/pi

  uv run --locked --project tasks/iron_mind python \
    scripts/check_task_dependencies.py config/iron_mind/ldm_harness_smoke.yaml --no-optional \
    --set args.harness-cache-dir="$HARNESS_CACHE_DIR"
  uv run --locked --project tasks/iron_mind python \
    scripts/run_ldm_tts.py config/iron_mind/ldm_harness_smoke.yaml \
    --set args.harness-cache-dir="$HARNESS_CACHE_DIR"
  ```

  For zero-KVM local Docker or zero-Docker Delta cloud sandboxes, build the
  sidecar (`npm --prefix harnesses/pi ci && npm --prefix harnesses/pi run build`,
  Node.js `>=22.15`) and pass `--harness-runtime-config` (or YAML `sandbox:` /
  `LDM_HARNESS_RUNTIME_CONFIG`); see
  [`docs/cloud-sandbox.md`](../../docs/cloud-sandbox.md).
- **Turn Budgets, MCP & Recovery**: Default wall time is 30 min (60 min recovery
  window); configure MCP and tool limits with `--harness-mcp-config`,
  `--harness-tool-budget`, and `--policy-tool-budget` (see
  [`docs/research-harness.md`](../../docs/research-harness.md)).

## Prepare Official Data & Run Real Campaigns

Keep upstream checkouts, prepared data, and runs outside the repository:

```bash
export IRON_MIND_WORK_ROOT=/absolute/path/to/iron-mind-work
export IRON_MIND_DATA_ROOT="$IRON_MIND_WORK_ROOT/data/official-complete"
export IRON_MIND_RUNS_ROOT="$IRON_MIND_WORK_ROOT/runs"
mkdir -p "$IRON_MIND_WORK_ROOT/sources" "$IRON_MIND_RUNS_ROOT"

git clone https://github.com/gomesgroup/iron-mind-public "$IRON_MIND_WORK_ROOT/sources/iron-mind-public"
git -C "$IRON_MIND_WORK_ROOT/sources/iron-mind-public" checkout 476c555e45e2556e2ee4b24c726e774c2bfb7762

git clone https://github.com/gomesgroup/olympus "$IRON_MIND_WORK_ROOT/sources/olympus"
git -C "$IRON_MIND_WORK_ROOT/sources/olympus" checkout 7b4bb35c04eb31dc57a8e46cc79a9cab71dee06d

uv run --locked --project tasks/iron_mind python \
  tasks/iron_mind/scripts/prepare_official_data.py \
  --iron-mind-checkout "$IRON_MIND_WORK_ROOT/sources/iron-mind-public" \
  --olympus-checkout "$IRON_MIND_WORK_ROOT/sources/olympus" \
  --output "$IRON_MIND_DATA_ROOT"
```

Run smoke, single-dataset, 2x-oversampled, or full suites:

```bash
uv run --locked --project tasks/iron_mind python \
  scripts/check_task_dependencies.py config/iron_mind/real_smoke.yaml --no-optional
uv run --locked --project tasks/iron_mind python \
  scripts/run_ldm_tts.py config/iron_mind/real_smoke.yaml

# Single 20-evaluation dataset campaign (or add --set args.proposal-samples=128 --set args.bo-pool-size=64)
uv run --locked --project tasks/iron_mind python \
  scripts/run_ldm_tts.py config/iron_mind/ldm_20_buchwald_hartwig.yaml

# Paper suite (6 datasets x 20 campaigns) or public-union suite (7 datasets x 20 campaigns)
uv run --locked --project tasks/iron_mind python \
  scripts/run_ldm_tts.py config/iron_mind/paper_v2_ldm_20x20.yaml
uv run --locked --project tasks/iron_mind python \
  scripts/run_ldm_tts.py config/iron_mind/public_union_ldm_20x20.yaml
```

## Fixed-Budget Pilot Evaluation

`config/pilot_evaluation/iron_mind.yaml` (6 rounds: 1 shared init + 5 active)
and `config/pilot_evaluation/iron_mind_extended.yaml` (12 rounds confirmation)
compare all 6 methods across 2 source-pinned datasets and 3 seeds (`K=32`,
`beta=1`, `alpha=2`, `eta=0.25`, `z-clip=2`, max reasoning effort). Harness
children use either local Gondolin or a configured remote/cloud sandbox runtime.

```bash
uv run --locked --project tasks/iron_mind python \
  scripts/run_pilot_evaluation.py config/pilot_evaluation/iron_mind.yaml --dry-run
uv run --locked --project tasks/iron_mind python \
  scripts/run_pilot_evaluation.py config/pilot_evaluation/iron_mind.yaml
uv run --locked --project tasks/iron_mind python \
  scripts/run_pilot_evaluation.py config/pilot_evaluation/iron_mind_extended.yaml
```

Outputs write below `$IRON_MIND_RUNS_ROOT/pilot_evaluation/` (including
`summary.json` and `compiled_policy_rounds.csv`). Use `--resume` only with
unchanged revision and configs; for source archives set
`LDM_PILOT_EVALUATION_COMMIT`.

## Outputs & Aggregation

Each campaign writes `campaign.json`, `budget.json`, `checkpoint.json`,
`selection_record.json`, `result.json`, and `trajectory.csv`. Aggregate a
completed paper suite into `summary.json`, `dataset_summary.csv`, and
`aggregate_trajectory.csv`:

```bash
uv run --locked --project tasks/iron_mind python \
  tasks/iron_mind/scripts/aggregate_official_results.py \
  --runs-root "$IRON_MIND_RUNS_ROOT/official_complete" \
  --output-dir "$IRON_MIND_RUNS_ROOT/summary/paper_v2" \
  --suite paper_v2
```
