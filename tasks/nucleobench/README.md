# NucleoBench LDM Task

This task adapts the shared LDM engine to the official
[NucleoBench](https://github.com/move37-labs/nucleobench) sequence-design
interface (pinned to `a6d8b040a4fa80b18266ee5416c904d01f842428`,
`nucleobench==2.0.10`). It proposes start-relative nucleotide mutation patches,
evaluates rebuilt sequences through the source-pinned official model wrapper,
and returns sequences through the unchanged official runner (without running
NucleoBench's reference optimizers).

New Pi research runs default to `ldm_harness_compiled` using the shared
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
core/task_spec.py       declarative candidate, proposal, surrogate, and method contract
core/factory.py         task-local proposal and selector assembly
core/workflow_args.py   CLI defaults, validation, campaign budgets, and method identity
core/harness_runtime.py role resources, Pi clients, proposal trees, and policy assembly
core/provider.py        provider settings and request-body configuration
core/workflow.py        case preparation, checkpoint restore, and campaign execution
core/official_driver.py official runner invocation and completion reporting
core/                   mutation validation, prompts, Hamming GP, policy, oracle, reports
scripts/                source-pinned external-data preparation
resources/              case catalog, provenance, Harness roles, tools, guest, policy skill
tests/                  task-local scientific and integration tests
runs/                   generated artifacts only; never committed
```

Shared orchestration, checkpointing, and evaluation reservation/replay live in
`ldm_tts`; NucleoBench-specific mutation legality, Hamming GP, empirical `q0`,
oracle batching, and official driver reporting stay inside this directory.
Resumes load checkpoints before opening clients or loading the oracle; completed
runs return stored results directly without new model/provider calls.

## Cases and Qualification

| Family | Cases | Sequence length | Editable positions | Official time limit |
| --- | ---: | ---: | ---: | ---: |
| Malinois | 3 | 200 | 200 | 8 hours |
| BPNet-lite | 12 | 3,000 | 3,000 | 8 hours |
| RiNALMo MRL | 1 | 100 | 100 | 8 hours |
| Enformer | 1 | 196,608 | 256 | 12 hours |

The 17-case source contract lives in
[`resources/cases/catalog.json`](resources/cases/catalog.json).
`malinois_k562` and `enformer_muscle_not_liver` are qualified through real
start evaluations and tiny campaigns (Enformer includes two active
Harness-Compiled rounds with physical inference minibatches; see
[`resources/enformer_qualification.json`](resources/enformer_qualification.json)).
Fourteen additional cases are digest-pinned (`prepared`); RiNALMo remains
`planned` because the official 100-sequence paired start set is absent from
published benchmark artifacts.

## Search Methods & LDM Semantics

| Method | Candidate generation | Selection before official evaluation |
| --- | --- | --- |
| `ldm` | Four concurrent model requests, each returning one `B`-candidate minibatch. | Empirical `q0`, exact normalized-Hamming GP-UCB, and LDM tilt. |
| `ldm_harness` | Persistent main researcher + four 1+3 proposal branches, each submitting `B` validated occurrences. | Same `q0 + Hamming GP-UCB + LDM` path. |
| `ldm_harness_compiled` | Same proposal sessions + one independent `policy_architect` session. | Policy sets standardized GP prior mean and round `alpha`/`eta`; kernel, variance, UCB, pool, and evaluator remain fixed. |
| `bo` | Task-local score-blind mutation search (`--proposal-samples` defaults to `4B`). | Hamming GP-UCB without a model proposal distribution. |
| `llm` | `B` independent one-candidate model requests. | None; direct evaluation. |
| `harness` | One persistent research Agent submitting `B` candidates. | None; evaluate in submission order. |

For Pilot Evaluation (`B=16`), LDM collects 64 valid occurrences per active
round into a BO pool of up to 48 unique candidates (`evaluations-per-round <=
bo-pool-size < proposal-samples`), with fixed defaults `alpha=2.0`, `eta=0.25`.

- **Validation & `q0`**: Malformed patches, non-editable positions, unchanged
  bases, and previously *measured* candidates are rejected and refilled before
  commit (previously proposed but unmeasured candidates remain eligible). Equal
  accepted sequences across sessions stay separate occurrences for
  `q0(x) = count(x) / valid_occurrences`; `--harness-unique-candidates`
  additionally rejects duplicates within each single session. If unique
  candidates exceed `bo-pool-size` (default `3B`), a `q0`-weighted Gumbel sample
  maintains the pool.
- **Independent Session Counts**: Repeat `--harness-profile` once per session
  (repeating a role gives independent sessions sharing `AGENTS.md`) and set
  `--harness-candidates-per-session` so their product equals
  `--proposal-samples`.
- **Surrogate & Selection**: Encodes categorical DNA codes in editable-mask
  order with kernel `exp(-normalized_hamming_distance / length_scale)`
  (marginal-likelihood grid length scale, bounded best+recent history) and
  samples without replacement from
  `pi(x) proportional to q0(x)^alpha * exp(eta * robust_z(UCB(x)))`.
- **Oracle Batching**: `--oracle-batch-size` controls inference minibatching
  independently of `--evaluations-per-round` (Enformer defaults to 4 sequences
  without gradients; other families default to the full batch).
- **Optional Baseline GP Query (`--harness-surrogate-query`)**: Disabled by
  default. Freezes a measured-history baseline GP before each round and exposes
  `query_surrogate` to candidate sessions (`harness/surrogate/`); queries do not
  spend oracle calls or alter `q0`.
- **Compiled Policy (`ldm_harness_compiled`)**: Uses `prior_mean@1` over
  aggregate patch summary features (edit burden, position/adjacency statistics,
  GC/transition/target-base composition, 8 editable-region bins) and
  `ldm_weights@1` (`alpha`, `eta`), sharing `ldm_tts/harness/ucb_diagnostics.py`
  for draft diagnostics and frozen-prediction feedback. `disable` restores zero
  prior and configured default weights. Artifacts live under
  `<run_dir>/policy_harness/`.

## Persistent Research Harness

Default specialist proposal roles cover target biology, regulatory grammar,
sequence landscape, and evidence criticism (plus selectable off-target
selectivity, sequence composition, module recombination, alternative regulatory
programs, and `comprehensive_research` for unified complete-panel proposals).

- **Task Tools**: `get_task_context`, `get_sequence_window` (returns exact
  zero-based half-open window `bases`, `bases_sha256`, and editable positions),
  `compile_candidate_panel` (applies fixed-length edits to start or measured
  parents and writes `candidates.json`; see
  [panel-construction.md](resources/harness/skills/biopython/references/panel-construction.md)),
  `validate_mutations`, `get_measured_history` (paginated `concise`/`detailed`
  index + read-only `guest_file` exports from
  `harness/measured_history/observations.json`), and optional `query_surrogate`.
- **On-Demand Skills**: Candidate roles expose `biopython`,
  `experimental-design`, `scientific-critical-thinking`, and `statsmodels` (see
  [ATTRIBUTION.md](resources/harness/skills/ATTRIBUTION.md)); `policy_architect`
  loads `compile-ldm-policy`.
- **Submission File**: Sessions write `candidates.json` (`candidates` entries
  with `mutations`, `change_summary`, `rationale`, optional
  `comparison_candidate_ids` verified against measured history) and call
  `submit_candidates({"artifact_path": "candidates.json"})`. Annotations are
  metadata preserved across deduplication and never alter identity, `q0`, or GP
  features.
- **Task Guest & Runtime**: `resources/harness/image/` defines the pinned guest
  environment (Biopython, pyfaidx, NumPy, SciPy, pandas, scikit-learn,
  statsmodels/patsy, pyDOE3, Matplotlib, Seaborn, Logomaker, ViennaRNA, SeqKit,
  BEDTools, SAMtools, MAFFT — never model weights or official evaluators).
  Default runs use local Docker + `/dev/kvm` + Gondolin (`--harness-cache-dir`);
  pass `--harness-runtime-config`, YAML `sandbox:`, or
  `LDM_HARNESS_RUNTIME_CONFIG` for zero-KVM Docker or zero-Docker Delta cloud
  sandboxes (Node.js `>=22.15` for `process` transport; see
  [`docs/cloud-sandbox.md`](../../docs/cloud-sandbox.md)). Optional
  `--harness-sol-pi-config` is supported in local Gondolin mode only.

See [QUICKSTART.md](QUICKSTART.md) for commands and
[`docs/research-harness.md`](../../docs/research-harness.md) for MCP,
`--harness-tool-budget` / `--policy-tool-budget`, partial-turn recovery, and
sidecar trace contracts.

## Official Runner and Profiles

`NucleoBenchDesigner` adapts `LDMEngine` to the source-pinned
`docker_entrypoint.run_loop` (`SequenceOptimizer` surface):

- `pilot_evaluation`: 1 shared init round + 11 active rounds, 3 seeds, 6 methods
  (development comparison, not an official benchmark claim).
- `official_benchmark`: unchanged official wall-time limit (8h Malinois/BPNet/
  RiNALMo; 12h Enformer), no task-level round cap. `--start-index` selects one
  of the 100 paired starts (Malinois rows 1300–1399); `--campaign-index` sets
  optimization randomness.
- **Wall-Time Accounting & Resume**: `result.json.wall_time_result` reports the
  strictly in-budget score (`best_found_utility` retains any final round
  finishing past the wall-time check). Round-limited runs reuse recorded
  energies on export and allow a recovery window of `2 * --harness-wall-time-seconds`;
  wall-time runs use remaining campaign time. Resuming a stopped wall-time run
  (`args.resume-from=<campaign>`) deducts prior elapsed runtime and labels the
  result `cumulative_runtime` (`benchmark_comparable=false`).

## Provider, External Data & Outputs

Configure user-defined endpoints via `LLM_BASE_URL`, `LLM_MODEL_NAME`, and
`LLM_API_KEY` (`OPENAI_API_KEY` fallback or `--api-key-file`). Direct proposal
methods support `chat_completions` and `responses` via `--llm-wire-api`; Harness
methods use the Pi Responses sidecar. Keep official source checkouts, weights,
paired starts, prepared manifests, caches, traces, and runs outside Git.
Malinois uses the official CPU path; Enformer uses CUDA when available.

Every campaign writes shared `campaign.json`, `budget.json`, `status.json`,
`events.jsonl`, `checkpoint.json`, `summary.json`, `result.json`, and
`trajectory.csv`, plus `official/`, `harness/`, and `policy_harness/`. Mock
runs verify integration without a model endpoint, weights, or benchmark claims.
