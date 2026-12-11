# AtomWorld And ReaSyn Benchmark Adapters

Both tasks use manifest discovery and the shared Campaign lifecycle. Scientific
candidate identities, proposal validation, legal history views, projection, and
reporting remain inside their task packages.

| Task | Research and candidate generation | Scientific feedback and selection |
| --- | --- | --- |
| AtomWorld blind baselines | Direct CIF/refinement, packaged geometry operations, persistent parallel Harness research, independent public-audit policy | Input CIF, public instruction, and syntax feedback only; no judge feedback. The last scheduled submission determines accuracy. |
| AtomWorld LDM extension | Direct or persistent Harness proposal pools, fixed residual RBF GP/UCB, optional independent compiled policy | Same-question past scalar correctness is available for optimization. Private targets, judge diagnostics, and cross-question history stay inaccessible. This is not the official no-feedback protocol; report the last scheduled submission, not the best observed answer. |
| ReaSyn reconstruction | Direct or persistent Harness projection queries, exact molecular GP with empirical proposal frequency, optional independent compiled policy | Query plus restart seed identifies a projection trial. Similarity is measured against the original reconstruction target. Failures remain in the requested target denominator. |
| ReaSyn TDC | Molecular research, frozen ReaSyn projection, canonical-product admission, empirical-`q0`/GP-UCB sampling | Only selected unique products consume oracle calls. Previously measured products trigger bounded replenishment. Full-budget AUC remains unavailable for partial campaigns. |

Read the [AtomWorld guide](../tasks/atomworld/README.md) and
[ReaSyn guide](../tasks/reasyn/README.md) for isolated installation, exact
flags, external assets, and real-run preflight. Geometry operations ship in this
repository; no sibling checkout is required. Official source archives, model
weights, and datasets remain explicit external inputs with digest verification.

## Sampling And Recovery

ReaSyn requests independent minibatches and retains legal occurrences before
canonical deduplication. Reconstruction `q0` groups canonical queries (restart
seeds distinguish evaluation trials, not proposal groups); TDC groups canonical
projected products. The trial logit is
`alpha * log(q0_group + epsilon) - log(group_trial_count) + eta * robust_z(UCB)`.
Each surviving query's mass divides across its retained trials after separate
BO-pool maintenance (TDC has one trial per product group). Sampling is
reproducible and without replacement. Compiled policies can modify both the
standardized prior mean and `alpha`/`eta` in both ReaSyn benchmarks; direct and
BO baselines stay separately named.

Projection workers persist each completed target, including empty results.
Serial batch deadlines include the per-target allowance, and resume reuses
verified completed rows and deterministic seeds. Endpoint/projection recovery
and proposal replenishment have separate finite limits that never increase
scientific rounds or oracle budgets. Incomplete campaigns exit nonzero.
Completed oracle/judge receipts replay without charging another evaluation,
while ambiguous interrupted judge calls surface explicitly rather than repeating
silently or scoring incorrect.

## Research Harness And Pilots

Each task provides digest-bound roles, research skills, structured history
tools, submission validators, and a guest-image recipe (`tasks/<task>/resources/harness/image/Dockerfile`).
Shared Harness clients own native session persistence, provider traces, MCP
tools, and validation/repair; independent policy sessions use the shared
compiled-policy controller and isolated executor (`DockerPolicyExecutor` or
`SandboxPolicyExecutor`). AtomWorld's `ldm`, `ldm_harness`, and
`ldm_harness_compiled` form an explicit measured-feedback optimization extension
(`prior_mean@1` and `ldm_weights@1`) while keeping private targets, judge
internals, and cross-question history inaccessible; blind baselines remain
available under their separate protocol.

Pilot matrices live in `config/pilot_evaluation/atomworld.yaml` and
`config/pilot_evaluation/reasyn.yaml`. AtomWorld declares the task-neutral
`final_submission` protocol (permitting repeated answers and reporting the last
scheduled score); ReaSyn uses matched initialization and `best_so_far`
reporting. Synthetic pilots validate infrastructure, not scientific performance.

## Evidence Status

Both experiment contracts remain **draft**. Regression suites cover sampling
distributions, endpoint recovery, interrupted projection, optional-dependency
boundaries, packaged geometry, hidden-answer isolation, and persistent Harness
protocol behavior. A real Harness acceptance run requires a live model endpoint,
a local Linux/KVM Gondolin runtime or configured `remote_sandbox` runtime (see
[Cloud Sandbox And Unified Harness Runtime](cloud-sandbox.md)), native/provider
trace review, and the task's official evaluator assets. Never upgrade
qualification or report paper scores from mock or fake-sidecar runs.
