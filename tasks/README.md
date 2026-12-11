# Registering LDM Tasks

Each directory under `tasks/` is a domain adapter behind the shared runner
interface. A task registers itself by adding a versioned `task.json` manifest;
no shared Python registry or dependency-check dispatch table needs editing.

## Standard Layout

```text
tasks/<task_id>/
├── task.json                 # registration manifest
├── experiment.json           # benchmark, metrics, evaluator, and budget contract
├── README.md                 # domain setup and run tutorial
├── QUICKSTART.md             # validated clean-room workflow
├── pyproject.toml            # isolated task dependencies
├── __init__.py
├── ldm_task/
│   ├── __init__.py
│   ├── procedure.py          # stable shared-runner adapter
│   └── dependencies.py       # optional dependency-check adapter
├── core/                     # private task implementation
│   └── __init__.py
├── resources/                # versioned schemas, seeds, inputs, metadata
│   ├── README.md
│   ├── harness/              # optional Agent profiles, skills, image recipe, tools
│   └── qualification_evidence.json  # ordered machine-readable gate evidence
├── scripts/                  # optional maintenance/training CLIs
├── environments/             # optional Conda or external-tool specs
├── tests/                    # task-local tests
│   └── test_procedure.py
└── runs/                     # generated runtime artifacts; Git-ignored

config/<task_id>/
├── mock.yaml                 # local, service-free smoke run
└── real.yaml                 # real model and evaluator settings
```

`ldm_task` is the external seam. The shared runner and dependency checker know
only `procedure.main(argv)` and the optional manifest hook. Export `main`,
`parse_args`, and `describe_ldm_task` directly from `core.workflow`; keep
domain implementation inside `core/`, versioned inputs inside `resources/`,
auxiliary CLIs in `scripts/`, optional env specs in `environments/`, tests in
`tests/`, and all generated outputs under Git-ignored `runs/`. Do not create
alternate task entrypoints or sibling implementation packages.

## Scaffold A Task

From the repository root:

```bash
python scripts/scaffold_task.py protein_design \
  --description "Optimize protein candidates against structure objectives."
```

This creates `tasks/protein_design/` and `config/protein_design/mock.yaml`
without overwriting existing tasks. The generated mock adapter runs immediately
but contains semantic placeholders that must be replaced before a real run.

## Registration Manifest

`task.json` uses schema version 1:

```json
{
  "schema_version": 1,
  "task_id": "protein_design",
  "description": "Optimize protein candidates against structure objectives.",
  "dependency_checker": "tasks.protein_design.ldm_task.dependencies:check_dependencies"
}
```

- `task_id` must match the directory name and be a lowercase Python identifier.
- `description` must be a non-empty one-line domain description.
- `dependency_checker` is optional (`python.module:function`).
- Procedure module and working directory are convention-derived
  (`tasks.<task_id>.ldm_task.procedure` and `tasks/<task_id>`) and cannot be
  overridden by the manifest. Unknown fields or schema versions fail
  registration.

## Experiment Contract & Qualification Evidence

New tasks carry `experiment.json` alongside `task.json`. While `task.json`
registers the adapter, `experiment.json` locks benchmark provenance, metric
roles (reported/optimized/diagnostic), official evaluator settings,
per-candidate limits, proposal-provider capabilities, and named campaign
profiles. Endpoint preflight is required only when
`proposal_provider.requires_endpoint_preflight` is true. For
`proposal_provider.kind: hybrid`, declare per-method provider types under
`evaluation.settings` so offline BO remains service-free while direct and
Harness methods preflight their actual runtime and wire API.

Scaffolds start at `qualification: draft` and promote to `qualified` only after
an official-budget seed evaluation and a tiny LDM-selected real run pass. Real
configs lock budgets by selecting a top-level profile:

```yaml
contract_profile: official_campaign
```

`resources/qualification_evidence.json` starts at `scaffolded` and advances
through `registered`, `mock_verified`, `contract_verified`, `seed_evaluated`,
`tiny_campaign_verified`, and `campaign_qualified`, citing Git-tracked
repository-relative evidence under `tasks/<task_id>/resources/` (never ignored
`runs/`, `ldm_runs/`, or `data/generated/` files). Before advancing a gate,
verify clean-checkout tracking:

```bash
git status --short --untracked-files=all -- tasks/<task_id> config/<task_id>
git ls-files --error-unmatch -- <evidence-path>
python scripts/validate_tasks.py --task <task_id> --require-stage <stage>
```

## Procedure Interface

`ldm_task/procedure.py` exposes:

```python
def main(argv: list[str] | None = None) -> int | None: ...
def parse_args(argv: list[str] | None = None) -> argparse.Namespace: ...
def describe_ldm_task(...) -> LDMTaskSpec: ...
```

The shared runner changes into `tasks/<task_id>`, applies config environment
variables, and calls `main(plan_argv)`.

- Implement campaigns through `ldm_tts.campaign.run_campaign` with a
  `CampaignRecipe` (`ReservoirExpander`, `CandidateDomainAdapter`,
  `CandidateEvaluator`, plus `SurrogateEncoder` and `AcquisitionSelector` when
  surrogate-guided). Forward `round_idx` passed into `AcquisitionSelector.select`
  rather than inferring it from successful observations.
- Use authoritative `Candidate`, `EvaluationResult`, and `Observation` records.
  Specialized evaluators that cannot fit `CampaignRecipe` may construct
  `LDMEngine` and `CampaignRuntime` directly under `core/`, still delegating
  contract snapshots, `budget.json`, `status.json`, checkpoints, and summaries
  to shared components.
- `describe_ldm_task` must accurately describe candidate domain,
  reservoir-expansion actions, surrogate representation, measured objectives,
  model response contracts, and acquisition rules via `ldm_tts.contracts`.
- Every task must ship a deterministic, service-free `mode: mock` config.

### Optional Research Harness & Cloud Sandbox Backends

Tasks may back reservoir expansion (and optional compiled optimization policies)
with persistent Pi sessions via `ldm_tts.harness` behind their ordinary
`ReservoirExpander`:

- Keep `AGENTS.md` profiles, optional skills, pinned guest Docker recipes
  (`image/Dockerfile`, `guest-image.json`, `smoke.sh`), and digest-verified
  tools under `resources/harness/`.
- Assemble clients and policy executors through `ldm_tts.harness.HarnessRuntime`
  and register CLI runtime overrides with `add_runtime_cli_args()`. Omitting
  runtime config preserves default local Linux Docker + `/dev/kvm` + Gondolin
  execution; supplying `--harness-runtime-config`, top-level YAML `sandbox:`, or
  `LDM_HARNESS_RUNTIME_CONFIG` switches transparently to zero-KVM local Docker
  or zero-Docker Delta cloud sandboxes (`RemoteToolHost` +
  `SandboxPolicyExecutor`).
- Candidate canonicalization, scientific legality, and submission repair remain
  authoritative in Python via `HarnessClient.run_turn` validation callbacks.
  For `ldm_harness_compiled`, keep the policy pool, feature encoder,
  `OptimizationPolicyAdapter`, and isolated `PolicyExecutor` separate from
  candidate generation; never import or execute Agent-authored code in the host
  interpreter.
- Store Harness-native sessions and redacted provider captures under ignored
  run directories (`<run_dir>/harness/` and `<run_dir>/policy_harness/`). They
  are raw research traces, not automatic `ldm-2.0` training rows.

See [`docs/research-harness.md`](../docs/research-harness.md),
[`docs/cloud-sandbox.md`](../docs/cloud-sandbox.md), and
[`harnesses/pi/README.md`](../harnesses/pi/README.md).

## Optional Dependency Hook

Declare `dependency_checker` in `task.json` to receive the resolved runner plan
and return `DependencyCheck` records:

```python
from typing import Any

from ldm_tts.registration.dependencies import (
    DependencyCheck,
    ok,
    plan_check_context,
)


def check_dependencies(
    plan: dict[str, Any], *, include_optional: bool = True
) -> list[DependencyCheck]:
    task, args, env, cwd, mode = plan_check_context(plan)
    return [ok(task, "adapter", "Task dependency hook loaded.", str(cwd))]
```

Keep `dependencies.py` import-light (import optional scientific packages inside
the check function) and use `HarnessRuntime` dependency helpers for Harness
tasks so preflight is backend-aware (for example, checking Node.js `>=22.15`,
`harnesses/pi/dist/main.js`, and `delta-cli` in cloud mode without requiring
local Docker or `/dev/kvm`).

## Fine-Tuning Data Collection Contract

Every task that accepts model-generated actions must make an explicit data
collection decision using `DataCollectionSink.from_env` (`ldm_tts.data`),
defaulting to `<run_dir>/ldm_data` and staying off unless
`LDM_DATA_COLLECTION_ENABLED` or `LDM_DATA_COLLECTION_DIR` is set.

- Emit canonical `ldm-2.0` IR at the accepted-action boundary (after parsing and
  validation, before downstream evaluation alters visible context). Never train
  on raw responses, rejected retries, or random fallbacks.
- Put run identity, selection results, and evaluator outcomes under
  `collection.provenance` or `collection.outcome` (excluded from rendered SFT).
- Keep distinct semantic actions on separate contracts; if a task cannot emit
  trainable actions yet, document why and the intended boundary in its README.
- Cover collection in mock tests: enable collection, validate emitted IR, and
  confirm collection-only metadata is excluded from rendered SFT.

## Config Contract

Store runner configs under `config/<task_id>/`:

```yaml
name: protein_design_mock
task: protein_design
algorithm: mean
mode: mock
args:
  mock: true
  iterations: 1
```

Put CLI flags under `args`, environment variables under `env`, and positional
arguments under `extra_args`. For Harness tasks targeting Docker (zero-KVM) or
Delta cloud sandboxes, configs (or suites) may set top-level `sandbox:` to a
runtime YAML/JSON file or inline mapping (see
[`docs/cloud-sandbox.md`](../docs/cloud-sandbox.md)). Use `contract_profile`
for real configs whose budgets must not drift; never select a qualified profile
from a mock config.

## Required Verification

Run in order from the repository root:

```bash
python scripts/validate_tasks.py --task protein_design
uv run --locked --project tasks/protein_design python -m pytest tasks/protein_design/tests
python scripts/check_task_dependencies.py config/protein_design/mock.yaml --no-optional
python scripts/run_ldm_tts.py config/protein_design/mock.yaml --dry-run
python scripts/run_ldm_tts.py config/protein_design/mock.yaml
```

Before adding a real config, replace all scaffold placeholders, document
endpoint and evaluator requirements in `tasks/<task_id>/README.md`, and provide
a staged real-run workflow in `QUICKSTART.md` (endpoint probe, dependency check,
dry/zero-iteration check, then a tiny evaluated run).

## Registration Checklist

- `scripts/validate_tasks.py --task <task_id>` passes with zero warnings/errors.
- `experiment.json` defines metric roles and honest `draft` / `qualified` state.
- `main(argv)` runs via the shared runner; `ldm_task/` holds only the adapter;
  implementation lives in `core/`, versioned inputs in `resources/`, outputs in
  Git-ignored `runs/`.
- `describe_ldm_task` matches actual candidates, objectives, parsing, and
  acquisition (`ldm_tts.optimization.acquisition` unless documented otherwise).
- Mock tests cross the same procedure interface as real runs. Harness tasks test
  digests, strict minibatches, provisional rejection/repair, lineage, budgets,
  and secret redaction before live capability smoke.
- Secrets come from environment variables or ignored local files; generated
  runs, caches, external model artifacts, and virtual environments remain
  untracked.
- Qualified runs snapshot the contract, enforce a budget ledger, emit status
  heartbeats, serialize zero counters, run required preflight before iteration
  1, and keep artifact paths relative to the run directory.
