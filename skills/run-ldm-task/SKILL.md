---
name: run-ldm-task
description: Validate, configure, dry-run, smoke-test, execute, monitor, and summarize an existing manifest-registered LDM task through this repository's config runner. Use when asked to run LDM, run a task config or suite, test an existing task, perform a minimal first real run, verify a direct model, research-Harness, or Harness-Compiled LDM backend, resume a task run, or diagnose preflight failures for a registered task.
---

# Run An Existing LDM Task

Execute registered tasks through their checked-in configs and the shared runner.
Preserve task configuration unless the user asks for an edit. Use temporary
`--set` overrides only when they do not violate a selected experiment-contract
profile.

Read [references/built-in-tasks.md](references/built-in-tasks.md) when running
`nanogpt`, `small_molecule`, `antibody`, `iron_mind`, `synthonbench`, or
`nucleobench`. For
another task, read its `tasks/<task_id>/README.md` and `task.json` instead of
inventing flags.

## Resolve The Run

1. Work from the repository root.
2. Identify the task, config, requested mode, budget, and acquisition function
   from the request. If the config is unspecified, list configs with:

   ```bash
   python scripts/run_ldm_tts.py --list
   ```

3. Read the selected config, `tasks/<task_id>/task.json`, and the relevant task
   README. Also read `experiment.json` when present. Confirm that the config's
   `task` matches the intended task.
4. Classify the runtime implementation:
   - **Engine-native**: the executed task path calls
     `ldm_tts.campaign.run_campaign` with a `CampaignRecipe`, or directly uses
     the shared `LDMEngine` and `CampaignRuntime` for a documented specialized
     lifecycle; expect
     the shared lifecycle, budget, event, checkpoint, status, and summary
     artifacts. All twelve built-in tasks (`nanogpt`, `small_molecule`,
     `antibody`, `llm_kv_adaptive_quantization`, `causal_discovery_discrete`,
     `ai4bio_mutation_effect_prediction`, `iron_mind`, `synthonbench`,
     `nucleobench`, `reasyn`, `atomworld`, and `alphabench`) are engine-native
     (AlphaBench's native CoT/ToT/EA reference paths use shared `CampaignRuntime`
     directly).
   - **Task-owned runtime**: a task-specific loop is not engine-native; follow
     its README and do not claim shared lifecycle, budget, or resume behavior.
   - Emitting `LDMTaskSpec` does not by itself make a task engine-native. Verify
     the executed code path rather than inferring runtime ownership from names.
5. Classify the requested execution level:
   - **Inspect**: list or explain configs; make no run.
   - **Mock**: local deterministic execution with no model or evaluator.
   - **Contract**: validate resolution and task specification without objective
     evaluation; use runner `--dry-run` first, then task-level dry/zero work if
     documented.
   - **Tiny real**: one or a few real proposals and evaluations.
   - **Full real**: the checked-in or explicitly overridden production budget.
6. Do not silently promote a mock/contract request to a real run. Do not launch
   a full real budget merely because a tiny real run succeeds.

## Use The Task Environment

Run task-aware commands through the task project:

```bash
uv run --locked --project tasks/<task_id> python <script> ...
```

Use `--no-sync` only when the environment is already prepared and the user does
not want dependency synchronization. If `uv` needs network or user-cache access
and the environment blocks it, request the required approval rather than
bypassing the task environment with an unrelated interpreter.

## Preflight Every Execution

Run these gates in order:

```bash
python scripts/validate_tasks.py --task <task_id>
uv run --locked --project tasks/<task_id> python scripts/check_task_dependencies.py \
  <config_path> [--set path=value ...] [--no-optional]
uv run --locked --project tasks/<task_id> python scripts/run_ldm_tts.py \
  <config_path> --dry-run [--set path=value ...]
```

Use `--no-optional` only when the selected task path genuinely omits those
dependencies. Never use it to suppress a dependency required by the requested
evaluation.

When a config selects `contract_profile`, treat its locked arguments as
immutable. Do not shrink a profiled campaign with `--set`. Use a checked-in
smoke profile when available. Clear `contract_profile` only when the task README
explicitly documents that action for a non-qualified diagnostic or tiny run,
and report that the resulting run is outside the named campaign contract.

Stop before execution when registration validation or a required dependency
check fails. Report the exact failed dependency and configured path. Warnings
may proceed only when they do not invalidate the requested mode.

## Verify Required Providers

Read `experiment.json.proposal_provider`, the selected config, and the task
README before a tiny or full real run. When `requires_endpoint_preflight` is
true, identify the configured backend, base URL, API key source, model ID, and
wire API. Keep the base URL at the API root, normally ending in `/v1`.

For a direct proposal backend, probe its configured wire API, not a different
route exposed by the same provider. For a research Harness, run its documented
sidecar capability smoke with the configured wire API, sandbox backend,
profiles, and task tools; the Pi sidecar (`0.5.0`) defaults to OpenAI Responses.
Do not certify a Harness with only a `/chat/completions` request. For unified
local Gondolin vs. zero-KVM Docker / zero-Docker Delta cloud sandboxes
(`--harness-runtime-config`, top-level YAML `sandbox:`, or
`LDM_HARNESS_RUNTIME_CONFIG`), follow
[`docs/cloud-sandbox.md`](../../docs/cloud-sandbox.md): under `remote_sandbox`
with `process` transport and `delta_cli`, `scripts/check_task_dependencies.py`
checks Node.js `>=22.15`, `harnesses/pi/dist/main.js`, and `delta-cli` without
requiring local Docker or `/dev/kvm`. Skip endpoint-only probes when the
declared provider does not require them, while still running its documented
dependency and contract checks.

For Harness-Compiled LDM, preflight both independent pools. Confirm that the
proposal pool and policy pool resolve the intended provider, model, wire API,
thinking level, profiles, submission contracts, guest image, MCP tools, and
separate tool budgets. The policy pool must expose the built-in policy MCP and
write to its own artifact root.

For a `hybrid` provider, resolve the selected method's backend from the config,
`evaluation.settings`, and task README. Do not let an offline BO mode suppress
the preflight required by an online direct or Harness mode, and do not block an
offline method on credentials it cannot use.
Do not print, log, commit, or place a real key on a command line as a literal.
Use an existing environment variable or the task's documented ignored,
protected key file. `EMPTY` is acceptable only for a local server that does not
validate credentials. If the endpoint is unreachable, stop and report it; do
not start or replace a model server unless the user asks.

## Execute Progressively

For mock mode, run the checked-in mock config after the three preflight gates.

For real mode, reread and follow the task README's **Minimal First Real Run**
exactly. Do not copy an older recipe from this skill over a newer task README:

1. Run the backend-specific direct-provider or Harness preflight when required.
   For Harness, verify the selected profile and on-demand Skill digests and
   run the task guest's dependency smoke after a recipe change. Check exact
   submission admission, including snapshots for file contracts, and
   measured-history queries through the task's actual tools, not only a
   provider response.
2. Run the light dependency check.
3. Run the task-level zero-iteration or dry contract smoke.
4. Run the documented tiny real budget.
5. Inspect its summary, trajectory, and failure status.
6. Immediately before a full real launch, present the resolved tasks, methods,
   cases, seeds, rounds, evaluation counts, endpoint, model, wire API, thinking
   level, concurrency, proposal and policy tool budgets, output root, and resume
   policy. Wait for explicit user confirmation even when the earlier request
   asked to complete the full experiment.

Use `--set` for temporary output directories and budgets so existing artifacts
are not overwritten. Choose a new run name or trajectory directory unless the
user explicitly requests resume behavior.

## Monitor And Report

Keep long-running commands attached or poll their execution session until they
finish, fail, or the user stops them. Do not leave a model/evaluator run active
without reporting its session state. Track detached work by its durable backend
handle (local PID or remote execution ID), and treat repeated terminal status
or cancellation responses as idempotent.

For an engine-native run, inspect `ldm_task_spec.json`, `events.jsonl`,
`checkpoint.json`, `budget.json`, `status.json`, and `summary.json`. When a
qualified contract is active, also inspect `experiment_contract.json`. Built-in
tasks also re-export their historical trajectory files (see
[references/built-in-tasks.md](references/built-in-tasks.md)). For a
Harness-backed run, also inspect the run-local Harness manifest, committed turn
records, session lineage, redacted provider index, and Harness/provider/tool
budget counters. Inspect research notes on accepted candidate artifacts and
measured checkpoints, within-session uniqueness rules, cross-session agreement
before `q0`, and bounded failed-session recovery. Reconcile measured usage
from failed attempts as well as committed turns; cumulative per-turn reports
must not be summed again on replay. Missing provider usage is unknown, not zero.
Verify that policy results use the engine's current round even when the last
round has no successful measurement. Query compact history before
opening selected detailed records; do not paste complete raw traces into model
context. For Harness-Compiled LDM, inspect both `harness/` and
`policy_harness/`, each compiled round result, accepted epoch and artifact
digest, action/source/stage, validation failures, degraded/fallback status, and
separate policy budget counters. For a task-owned runtime, inspect the task-specific artifacts named by its README and
do not claim shared-engine resume or budget semantics unless the executed path
actually provides them.

For recovery, distinguish the single-session timeout from the task's recovery
window, which includes the first attempt. Resume unchanged turn identities so
accepted peers replay and unfinished sessions continue. In `remote_sandbox`
mode, `HarnessInfraError` and `PolicyInfraError` abort cleanly without writing
`runtime_fallback`, and orphan remote sandboxes can be reaped from
`sandbox_ledger.jsonl` via `python -m ldm_tts.sandbox reap` (see
[`docs/cloud-sandbox.md`](../../docs/cloud-sandbox.md)). Check the task's
remaining campaign allowance; never reset a benchmark clock or remove budget
receipts to make a resumed run fit. Changed profiles, Skills, or guest/runtime
identities require a new artifact root, not a forced resume.

For a remote backend, pull the complete run directory as an archive when
available rather than reconstructing selected files. A remote backend used for
campaigns should provide task-aware upload, archive pull, and blocking
cancellation (`kill --wait` or equivalent); report missing capabilities instead
of substituting local PID semantics.

After execution, report:

- task, config, mode, and effective overrides;
- interpreter/project used;
- dependency and endpoint results;
- proposal backend, wire API, and Harness profile/session counts when applicable;
- compiled-policy capabilities, latest action/epoch/stage/weights, and any
  degraded or fallback rounds when applicable;
- runtime classification and whether a named contract profile remained active;
- output, event/trajectory, checkpoint, status, summary, and best-candidate
  paths that apply to that runtime;
- iterations/evaluations completed and early-stop reason;
- acquisition function and objective directions;
- best observed candidate and objective values when available;
- any skipped integration, warning, failure, or residual external requirement.

Do not claim scientific success from a contract smoke, mock score, surrogate
prediction, or unevaluated candidate.
