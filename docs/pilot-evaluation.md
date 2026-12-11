# Fixed-Budget Pilot Evaluation

The Pilot Evaluation pipeline runs a reproducible comparison before a full
benchmark campaign. A registered task may expose six methods:

| Method | Candidate source | Pre-evaluation selection |
| --- | --- | --- |
| `ldm` | Direct model API | Task LDM surrogate and acquisition |
| `ldm_harness` | Multiple persistent research Agents | Task LDM surrogate and acquisition |
| `ldm_harness_compiled` | Multiple persistent proposal Agents plus one policy Agent | Task residual GP and compiled LDM weights |
| `bo` | Task-local score-blind search space | Task BO surrogate and acquisition |
| `llm` | Direct model API | None; evaluate the requested minibatch |
| `harness` | One persistent research Agent | None; evaluate the requested minibatch |

Supplied matrices use three seeds; custom matrices may pick any non-empty set of
distinct seeds and supported methods. All methods share the same task case,
initialization, optimization rounds, oracle, and real-evaluation count, while
each task retains ownership of candidate identity, prompts, refill, surrogate,
acquisition, and scientific dependencies.

## Module Boundary

```text
config/pilot_evaluation/<task>.yaml
  -> ldm_tts.pilot_evaluation.config       validate the task-neutral matrix
  -> ldm_tts.pilot_evaluation.execution    invoke standard task runner configs
  -> tasks/<task>/ldm_task/procedure.py    execute each task-owned campaign
  -> ldm_tts.pilot_evaluation.reporting    validate and aggregate artifacts
```

The shared pipeline contains no benchmark-specific imports or algorithms; every
child campaign runs through the task's normal registered procedure and shared
`LDMEngine`.

## Running A Matrix

Preview resolved child plans before making endpoint calls, then run or resume
from the exact same repository and configuration revision:

```bash
uv run --locked python scripts/run_pilot_evaluation.py \
  config/pilot_evaluation/iron_mind.yaml --dry-run

uv run --locked python scripts/run_pilot_evaluation.py \
  config/pilot_evaluation/iron_mind.yaml

uv run --locked python scripts/run_pilot_evaluation.py \
  config/pilot_evaluation/iron_mind.yaml --resume
```

Filter children with `--case`, `--method`, and `--seed` (for example
`--method ldm_harness_compiled --seed 0`). Aggregate reports are written only
after every configured child completes.

To execute Harness methods in hybrid Docker (zero-KVM) or Delta cloud sandboxes
instead of default local Gondolin, configure top-level `sandbox:` in the task
base config or set `LDM_HARNESS_RUNTIME_CONFIG` (see
[Cloud Sandbox And Unified Harness Runtime](cloud-sandbox.md)).

## Configuration Layout

Each matrix references one task base config under `config/` and sets
`method_overrides` for experiment profiles and method-specific arguments while
the runner injects method, proposal backend, case, seed, rounds, and output
path. Scientific profiles stay in `tasks/<task>/experiment.json`.

| Matrix (`config/pilot_evaluation/`) | Task base config (`config/`) | Campaign rounds |
| --- | --- | --- |
| `iron_mind.yaml` | `iron_mind/pilot_evaluation_base.yaml` | 6 |
| `iron_mind_extended.yaml` | `iron_mind/pilot_evaluation_extended.yaml` | 12 |
| `synthonbench.yaml` | `synthonbench/pilot_evaluation_base.yaml` | 6 |
| `synthonbench_extended.yaml` | `synthonbench/pilot_evaluation_extended.yaml` | 12 |
| `nucleobench.yaml` | `nucleobench/malinois_k562_pilot_base.yaml` | 12 |
| `atomworld.yaml` | `atomworld/ldm_harness_compiled.yaml` | 3 |
| `reasyn.yaml` | `reasyn/pilot_evaluation_base.yaml` | 5 |

Round one is shared initialization. Mock, qualification, Harness smoke, and full
official benchmark configs stay under `config/<task>/`.

## Outputs And Integrity

The output root writes:

- `evaluation_manifest.json`: matrix identity, repository provenance, child
  status, integrity results, and safe Harness manifest references;
- `campaigns/<case>/<method>/seed_<n>/`: standard task artifacts;
- `summary.csv` and `summary.json`: per-run/aggregate scores, trajectory AUC,
  budgets, task metrics, and paired method verdicts;
- `trajectories.csv` and `best_so_far.png`: normalized round-level best-so-far
  trajectories;
- `compiled_policy_rounds.csv`: policy actions, epochs, weights, validation,
  usage, degraded/fallback state, and selection diagnostics when
  `ldm_harness_compiled` is present.

Integrity validation enforces complete rounds, shared initialization (checkpoint
round zero), unique real evaluations (`init_count + optimization_rounds * batch_size`),
zero model calls from `bo`, and method-specific proposal budgets:

- `ldm_harness` executes one turn per profile per optimization round; `harness`
  executes one turn per round submitting the exact evaluation minibatch.
- `ldm_harness_compiled` attempts one policy turn per round with separate
  proposal and policy manifests (`policy_harness_turns` counts attempts
  including recorded degraded decisions, while a missing result fails validation).
  Known failed-call usage is included; unknown usage sets `usage_complete=false`
  and marks aggregates as lower bounds.
- Under `tool_backend: remote` (Docker or Delta cloud sandbox),
  `evaluation_manifest.json` also records `tool_backend` and
  `remote_environment` per pool; local Gondolin omits them to keep baseline
  provenance unchanged. Infrastructure failures (`PolicyInfraError` /
  `HarnessInfraError`) abort cleanly for `--resume` without writing degraded
  fallbacks (see [cloud-sandbox.md](cloud-sandbox.md)).
- Policy reports read `candidates_selected` from `events.jsonl`. Proposal and
  policy pools may use different providers/models; provenance verifies matching
  campaign, task, and seed identity.

Scientific policy diagnostics are mapped from selection metadata in the matrix:

```yaml
policy_fields:
  objective_diagnostics: compiled_policy.objective_diagnostics
  residual_means: base_selection.residual_target_mean
  rank_agreement: compiled_policy.rank_agreement
policy_mean_fields: [rank_agreement]
```

Arrays/objects serialize as JSON in CSV cells; only `policy_mean_fields`
scalars produce `policy_mean_<field>` summaries, and mappings cannot overwrite
lifecycle columns. Multiobjective tasks choose an explicit scalar progress
metric (such as hypervolume) for the trajectory plot. Automatic verdicts compare
against both `bo` and `llm` and require a strict majority of paired seeds to win
(omitted when either baseline is absent).

## Final-Submission And Replenished-Sampling Protocols

The default `selection_protocol: best_so_far` covers standard optimization
matrices. Tasks whose last answer is authoritative set
`selection_protocol: final_submission`: the reporter consumes normalized rows
(`step`, `candidate_id`, `canonical_key`, `objective`, `status`), permits
repeated measured candidates verified against checkpoint evaluations, applies
task-defined missing-submission penalties, and counts `optimization_rounds + 1`
scheduled submissions. Tasks may declare extra method mappings in
`task.json`'s `pilot_evaluation.methods` and a `submission_adapter` hook
(`python.module:function`), as AtomWorld does for `harness_public_audit`.

Child runs declare native Harness manifests in `harness_provenance.json`
(`{"schema_version": 1, "pools": {"research": ["native/manifest.json"]}}`),
enabling layout-agnostic validation across pools aligned by index. Adapters with
projection-driven rejection may declare `proposal_counting: bounded_minibatches`
in persisted campaign config so reporting validates bounded minibatch and
replenishment caps separately from persistent session counts.

## Registering Another Task

1. Implement the applicable method names in `tasks/<task>/ldm_task/procedure.py`,
   emitting `trajectory.csv`, `result.json`, and standard campaign artifacts.
2. Add a real task base config under `config/<task>/` (keeping provider fields
   null/env-driven and profiles enforced in `experiment.json`). Compiled methods
   also require a task feature/policy adapter, residual-GP path, independent
   policy profile, isolated executor (`DockerPolicyExecutor` /
   `SandboxPolicyExecutor`), and explicit policy budgets.
3. Add `config/pilot_evaluation/<task>.yaml` without adding task-specific
   branches to `ldm_tts.pilot_evaluation`.
4. Add unit coverage, run `--dry-run`, and pass a mock campaign for every
   registered method before running real endpoints (synthetic tests do not
   qualify live Harness runs).
