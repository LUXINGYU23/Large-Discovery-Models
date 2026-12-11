# Shared Pi Research Trees

NucleoBench, Iron Mind, SynthonBench, ReaSyn, AtomWorld, and AlphaBench share a
single Pi research-tree runtime and default to `ldm_harness_compiled` with the
`main_history_1plus3` strategy. Explicit method flags still select `ldm`,
`ldm_harness`, `bo`, `llm`, or `harness`. Tasks on the older direct-proposal
interface are outside this runtime.

In `main_history_1plus3`, one persistent main coordinator writes a short
research brief and four parallel proposal branches inherit native conversation
and workspace snapshots. The first branch forks the latest main node; three side
branches select main-history nodes by measured gain, least expansion, and
temporal coverage (early steps may share the only available parent). Every
branch receives the same latest authorized history plus a delta relative to its
inherited cursor—old notes never replace current evidence. For blind AtomWorld,
public drafts are not correctness observations and selection never invents
hidden labels or gains.

Shared instructions live in `ldm_tts/harness/research_instructions.py`. The four
branch priorities are main refinement, competitive alternative, reconsideration,
and challenge; all own critical review and record contrary evidence, an open
alternative, and a discriminating comparison in existing notes without extending
submission schemas. The coordinator delegates investigations rather than running
long serial searches, and generated scripts must keep bounded inner loops and
preserve valid partial work on timeout.

Task tools, skills, candidate admission, empirical `q0`, surrogate fitting,
acquisition coefficients, feedback visibility, and evaluation budgets remain
task-owned. There is no second campaign engine, no LLM call inside a fork or
archive policy, and no extra oracle calls. Changing prompts or strategies
creates a new campaign identity; existing frozen experiments must not be resumed
under a different configuration.

Scalar UCB policy draft diagnostics live in `ldm_tts.harness.ucb_diagnostics`.
Iron Mind, SynthonBench, NucleoBench, ReaSyn, and AtomWorld mount this trusted
file read-only for the policy runner and verify its digest. ReaSyn's grouped
trials preserve group-level proposal mass and per-trial weighting. Compiled
AtomWorld and ReaSyn campaigns include the shared diagnostic digest in their
resume identity.

## Strategies And Configuration

Select the lifecycle and fork/archive rules across all six Pi tasks with
`--harness-research-strategy-config PATH` (or `args.harness-research-strategy-config`
in runner YAML; AlphaBench also accepts the JSON object as
`research_strategy_config` in its frozen protocol, and any CLI override must
agree with it). Ready-to-use configs live under `config/research_strategies/`
(NucleoBench-only measurement coverage lives under
`config/nucleobench/research_strategies/`):

| Config | Proposal branches (4 profiles) |
| --- | --- |
| `config/research_strategies/main_history_1plus3.json` (default) | 1 latest-main + 3 dynamically selected main-history forks |
| `config/research_strategies/coverage_2plus2.json` | 2 latest-main forks + 1 older-main restart + 1 archived-lineage continuation |
| `config/research_strategies/main_forks.json` | 4 forks of the latest main node |
| `config/research_strategies/independent.json` | 4 independent persistent sessions; no main researcher |
| `config/nucleobench/research_strategies/coverage_2plus2_measurement.json` | `coverage_2plus2` + optional Hamming-shell reservations (NucleoBench only) |

The single-session `harness` baselines in NucleoBench, Iron Mind, SynthonBench,
ReaSyn, and AlphaBench stay independent. AtomWorld's multi-profile `harness` and
`harness_public_audit` also support the tree with public-only feedback (four
default identities using two geometry and two audit role templates; explicit
`independent` may still use two). AtomWorld and AlphaBench default to four
proposal identities instead of two, doubling proposed occurrences at the same
per-profile quota while keeping evaluation limits unchanged; matched comparisons
must align profile count and total proposal budget. NucleoBench's in-process
mock path does not execute Pi, and SoL-Pi is supported only with `independent`
in local Gondolin mode (external reduction archives lie outside native
session/workspace snapshots).

### Strategy JSON Schema And Custom Factories

Built-in rules use declarative JSON:

```json
{
  "name": "main_forks",
  "fork_policy": {"name": "coverage"},
  "archive_policy": {"name": "diverse", "capacity": 3, "overlap_threshold": 0.5}
}
```

Either policy—or the entire `ResearchStrategy`—may instead point to a trusted,
deterministic, side-effect-free Python factory on `PYTHONPATH`:

```json
{
  "name": "main_forks",
  "fork_policy": {"factory": "my_research.rules:MyForkPolicy", "options": {"seed": 42}},
  "archive_policy": {"factory": "my_research.rules:MyArchivePolicy", "options": {"capacity": 3}}
}
```

`ForkPolicy.plan(ForkContext)` returns one `ForkAssignment` per profile
(`profile_id`, parent node ID, purpose `main` / `restart` / `continue`, and
`lineage_id`, where continuations preserve the parent's lineage ID and restarts
start a new one). `ArchivePolicy.retain(nodes)` selects reusable leaves. Both
expose a deterministic versioned `identity()` pinned in `fork-plan.json`—bump
the rule identity whenever behavior changes. Custom rules cannot alter
observations, schedule extra evaluator calls, or cross task privacy boundaries.

### Coverage And Archive Semantics

- **Role rotation (`coverage_2plus2`)**: requires `N >= 3` profiles; roles
  rotate once per round with `N - 2` latest-main forks, 1 historical restart,
  and 1 archived-lineage continuation.
- **Historical restart anchors**: first, one-third, and two-thirds nodes of
  older main history (rounded down, deduplicated), choosing least recently
  expanded (ties broken by visit count, then age). Round 1 shares the single
  available main node until history develops.
- **Archive continuation**: picks the archived lineage with fewest cumulative
  expansions (ties broken by oldest visit, then node ID; counts survive leaf
  replacement), falling back to a historical anchor when the archive is empty.
- **Archive retention (`diverse`, default capacity 3)**: new exploratory leaves
  remain pending until next round's measurements arrive (unselected proposals are
  unknown, never failures). Retention keeps one unmeasured direction, ranks
  measured directions by best observed utility, and merges proposal sets with
  exact-candidate Jaccard overlap `>= 0.5`. Evidence accumulates per lineage;
  only the selectable archive is bounded while on-disk snapshots remain for audit.

### Optional Measurement Coverage (NucleoBench Only)

`ldm_tts.optimization.measurement.MeasurementPolicy` is a pure interface over
`MeasurementContext` returning disjoint `EvaluationGroup` reservations in
`SelectionRequirements` (configurable via `"measurement_policy": {"factory": ..., "options": ...}`).
The selector rejects overlapping groups, unknown candidates, and reservations
exceeding fixed pool/batch budgets; the other five Pi tasks reject measurement
coverage at configuration time rather than ignoring it.

NucleoBench's `tasks/nucleobench/core/measurement.py` (`HammingShellCoverage`)
partitions candidates by editable Hamming distance from the current incumbent at
fixed lower-inclusive boundaries `1/12`, `1/3`, and `2/3` (shell 0 `<= 1/12`; up
to 3 nonzero shells), ordered by successful measurement count, recency, and
shell ID. Each selected shell reserves up to 4 pool positions and 1 evaluation
position within the fixed pool/batch budget (unused slots return to global
competition; zero extra model or oracle calls). Each stage draws one full Gumbel
ranking using existing weights and seed, takes reserved candidates first, and
fills remaining slots globally without replacement. Committed selections record
`metadata.measurement_coverage` and replay unchanged on resume
(`selection_probability` remains the underlying single-draw weight, not the
marginal inclusion probability after reservations).

## Responsibilities And Interfaces

| Component | Responsibility |
| --- | --- |
| `ldm_tts.harness.research_strategy` | Load trusted configs; resolve fork/archive/measurement rules and versioned identities |
| `research_tree` | Pure parent selection and archive retention |
| `research_store.ResearchTree` | Freeze plans, verify parent hashes, materialize snapshots, record branch outcomes and archive leaves |
| `research_runtime.ResearchCoordinator` | Run main turn, deliver preceding branch panel, close pool before snapshotting, prepare/commit tree |
| Task adapter | Export authorized history, define credit keys and finite scores, validate submissions, preserve `q0` and budgets |
| Pi Harness (`harnesses/pi/`) | Native history, compaction, sandbox lifecycle, strict turn commits, provider traces, recovery guards |
| Campaign / `LDMEngine` | Assembly, admission, selection, `engine/state.py`, `engine/evaluation.py`, and `engine/run_store.py` |

`ResearchCoordinator.prepare(step, history, measurements, message=...)` returns
a frozen `fork-plan.json` and one `PiForkSource` per profile. The task runs the
branch pool and calls `commit(prepared, sessions, proposal_keys, proposals=...)`
only after every planned branch accepts its exact submission.
`MeasuredResearchExpander` is the shared adapter for Iron Mind and SynthonBench;
the remaining tasks wrap `ResearchCoordinator` with their own submission and
evidence adapters.

Each node contains native session bytes, ordinary workspace files (not guest
installed packages, running processes, or VM state), and a history cursor.
Shared tool exports are included in workspace snapshots; child roles and skills
are installed read-only by Pi, and writable workspaces are never shared. Forks
of older nodes receive all missing evidence since their inherited cursor plus
compact indexes and task tools—never only the prior physical round's feedback,
and never the latest main narrative injected into an old parent. The main
session receives the preceding branch panel and task-authorized evidence rather
than full child transcripts. Changing role prompts or tools can reduce shared
provider cache hits; native forking does not guarantee free KV reuse.

## Task Boundaries

| Task | Tree step and measured evidence | Candidate and evaluation contract |
| --- | --- | --- |
| NucleoBench | One active search round; finite utility | Mutation validation, global empirical `q0`, selected oracle batches |
| Iron Mind | One active search round; measured reaction score | Legal reaction conditions, task-owned historical exclusion |
| SynthonBench | One active search round; measured synthon utility | Official tuple/product identity, exact-count candidate files |
| ReaSyn | One proposal minibatch (including bounded replenishment); measured projection outcomes credited by occurrence lineage | Targets pass through projection; products or query+seed remain evaluator identities; zero-quota roles submit empty arrays without extra oracle calls |
| AtomWorld | One revision within one sample (separate tree per sample) | Blind modes expose public drafts only; LDM modes add past scalar correctness, never private CIFs or judge internals |
| AlphaBench | One active search round; signed search-period objective | Host-authorized checks/requests, occurrence-based `q0`; validation/test feedback stays private |

Research feedback refreshes from authoritative observations on the next
`prepare`. Final-step observations remain in the campaign checkpoint (offline
analysis must join that checkpoint rather than treating pending final leaves as
failures); there is no extra post-budget research turn.

## Budgets, Provenance, And Recovery

For `R` active steps with four proposal profiles, forked strategies use at most
`5R` research turns (`R` main + `4R` branch) versus `4R` for `independent`. Main
turns do not create candidate occurrences or consume proposal-attempt quotas;
compiled-policy turns use a separate budget. AlphaBench charges main turns to
`harness_turns` and includes main Host requests in `costs` while keeping
`generation_cost` scoped to candidate-generating turns. Changing strategies adds
no evaluation, retry, or per-request output allowance; compare all provider,
summary, failed, and recovered calls (cached input and reasoning are subsets of
total tokens, never additive).

Tree layout on disk:

```text
main/sessions/main_research/{session.jsonl,workspace/}
branches/round_0001/
  fork-source/{session.jsonl,workspace/,snapshot.json}
  fork-plan.json
  fork-sources/<profile>/{session.jsonl,workspace/,snapshot.json}
  sessions/<profile>/...
  tree.json
  panel.json
```

`harness_provenance.json` lists active main, branch, and policy pool manifests
(including per-sample pools in AtomWorld). Preserve active provider traces and
never double-count backup snapshots as fresh usage.

Replay requires identical history prefix, strategy identity, parent snapshot
digests, and immutable turn inputs; mismatches or corrupt snapshots fail closed.
An interrupted barrier reuses committed native turns without generating a new
plan, and panel replay preserves original turn accounting (`usage.validationSubmissions`
may be zero on replay). Campaign resume checks frozen scientific settings and
task spec; monotonic budget extensions record old/new limits in the resume event
while `config.json` stays immutable and `budget.json` tracks current limits.

Context compaction uses Pi's native hook (`65,536`-token reserve, `20,000`
kept recent tokens, `low`-thinking summaries with bounded deadline and at most
one transient retry), recording `history-events.jsonl` and
`history-recovery.json`. Unresolved length stops or failed compactions block
further dispatch until repaired, submission continuation prompts are capped at
two per turn (including across restarts), and wall-time expiry is terminal after
draining cancellation. Changing defaults affects **new campaigns only**; never
bypass a failed identity check to resume a frozen experiment.

## Validation

Task-adapter and shared tree tests (`tests/test_research_tree.py`,
`tests/test_research_task_adapters.py`, and the six task suites) exercise native
snapshots, inherited cursors, `q0`, interrupted barriers, snapshot tampering,
and failed-call accounting using synthetic Harness responses. Run them on a
configured compute target via `./scripts/remote_run.sh` (see
[Testing and coverage](testing.md)). These are engineering checks, not
real-provider optimization experiments.
