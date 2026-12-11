# Research Harness Integration

The research Harness lets persistent tool-using Agents inspect measured
optimization history, run scripts in an isolated sandbox, and submit validated
terminal artifacts behind three search methods:

| Method | Candidate generation | Pre-evaluation selection |
| --- | --- | --- |
| `ldm_harness` | Four task-defined branches submit an oversampled reservoir (default parents: `main_history_1plus3`). | Task estimates empirical `q0`, fits surrogate, applies fixed LDM acquisition. |
| `ldm_harness_compiled` | Same proposal sessions build the reservoir; one independent persistent policy Agent submits a complete `optimization_policy.py`. | Task validates and runs the policy artifact, fits its residual GP to `z - prior_mean`, and applies compiled `alpha`/`eta`. |
| `harness` | One persistent Agent submits exactly the evaluation minibatch. | None; every accepted candidate is evaluated in submission order. |

NucleoBench, Iron Mind, SynthonBench, ReaSyn, AtomWorld, and AlphaBench
integrate the shared Pi Harness (`harnesses/pi/`, protocol `0.5.0`, Node.js
`>=22.15`) and default to `ldm_harness_compiled` with
[shared `main_history_1plus3` trees](research-search-architecture.md). The
shared Harness stays domain-agnostic: candidate identity, legal space,
duplicates, surrogates, and evaluators remain inside each task package.

## Architecture And Runtime Assembly

```text
Campaign / LDMEngine
  -> task-owned ReservoirExpander
     -> proposal HarnessClient -> Pi sidecar (protocol 0.5.0)
        -> isolated shell/file tools (local Gondolin or RemoteToolHost sandbox)
        -> web, Context7, task-local .mjs, and configured MCP tools
        <- provisional structured submission -> task validation (accept / retry / reject_turn)
  -> ldm_harness_compiled only:
     -> independent policy HarnessClient -> optimization_policy.py (replace / keep / disable)
     -> immutable snapshot -> PolicyExecutor (DockerPolicyExecutor or SandboxPolicyExecutor)
     -> accepted policy epoch or deterministic fallback
  -> task surrogate / residual GP / acquisition -> authoritative evaluator -> Observations
```

All six tasks assemble Pi clients and policy executors through
`ldm_tts.harness.HarnessRuntime` (`ldm_tts/harness/runtime.py`), preserving
default local Linux Docker + `/dev/kvm` + Gondolin when unconfigured while
supporting zero-KVM Docker and zero-Docker Delta cloud sandboxes
(`CLI > YAML sandbox: > LDM_HARNESS_RUNTIME_CONFIG > default`). See
[Cloud Sandbox And Unified Harness Runtime](cloud-sandbox.md) for full remote
runtime wiring, `RemoteToolHost`, and `SandboxPolicyExecutor` details.

Task-level runtime notes:

- Iron Mind, SynthonBench, NucleoBench, ReaSyn, and AtomWorld expose
  `create_client` in `core/harness_runtime.py`; AlphaBench also owns its host
  tool socket service there (closing clients before the socket service).
  AtomWorld owns pools per sample and mounts only the sample's public workspace.
- Task workflows manage clients and tool services with an `ExitStack`
  (`HarnessClient.__enter__` cleans up failed startups); credentials pass
  exclusively through `HarnessClient`'s secret bootstrap, never CLI arguments.
- Main, proposal, and compiled-policy pools keep separate configs and artifact
  roots. Task query tools export exact read-only files into the guest with
  SHA-256 digests so scripts avoid retranscribing history; private proposal
  files never enter authoritative measurement history.
- Shared engine persistence (`engine/{state,runtime,evaluation,run_store}.py`)
  persists selections before dispatch, receipts/charges before evaluation,
  batch results before publishing observations, and completed-round checkpoints
  before clearing active selection. Completed resumes never start a new turn,
  and unknown dispatched results without durable receipts pause explicitly.

## Shared `ldm_tts.harness` Interface

| Symbol | Purpose |
| --- | --- |
| `HarnessPoolConfig` / `HarnessProfile` | Backend-neutral campaign identity, profiles (`AGENTS.md`, skills, digests), submission contract, limits. |
| `HarnessSubmissionContract` / `HarnessArtifactRule` | Dynamic terminal tool name, strict JSON Schema, JSON-Pointer artifact suffixes/size limits, attempt cap. |
| `HarnessToolExtension` / `HarnessMcpServer` | Digest-verified task `.mjs` tool modules and allowlisted stdio / Streamable HTTP MCP servers. |
| `HarnessLimits` / `HarnessTurn` | Per-turn wall time, per-tool budgets, and deterministic turn identity/history lineage. |
| `HarnessClient` / `HarnessInfraError` | Sidecar lifecycle, secret bootstrap, protocol `0.5.0` (Gondolin `0.4.0`/`0.3.0` compat), concurrent tool RPCs, recovery; `infra_error` aborts cleanly without degraded fallback. |
| `HarnessRuntime` / `add_runtime_cli_args` / `RemoteToolHost` | Local Gondolin vs remote sandbox assembly, `argparse.SUPPRESS` CLI registration, and per-profile remote sandbox bridge. |
| `HarnessSubmissionValidation` / `HarnessTurnResult` | Task-owned `accept`/`retry`/`reject_turn` decisions and committed turn artifacts, lineage, and usage. |
| `PolicyCapabilityContract` / `PolicyRoundInput` / `OptimizationPolicyAdapter` | Versioned feature schema (`prior_mean@1`, `ldm_weights@1`), aligned history inputs, and task prediction feedback/validation. |
| `PolicyResearchController` / `PolicyExecutor` / `PolicyInfraError` | Policy turn orchestration, isolated execution (`DockerPolicyExecutor`, `SandboxPolicyExecutor`), and infrastructure-failure abort semantics. |

`ldm_tts.harness.pi.PiHarnessConfig` extends `HarnessPoolConfig` with provider
settings, tools, MCP servers, network policy, `tool_backend` (`"gondolin"`
default or `"remote"`), optional `PiGuestRuntime` (required for `"gondolin"`,
omitted for `"remote"`), and optional `remote_environment`. Optional Pi
extensions stay disabled unless configured; `PiHarnessConfig.sol_pi` is
supported only in local `gondolin` mode and explicitly rejected under
`tool_backend="remote"` (see [`harnesses/pi/README.md#sol-pi`](../harnesses/pi/README.md#sol-pi)).

### Compiled Policy Ownership (`policy_*.py`)

| Module | Owns |
| --- | --- |
| `policy_contract.py` | Capability schema, validated round inputs, compiled results, adapter protocol, `replace`/`keep`/`disable` contract. |
| `policy.py` | `PolicyResearchController`: feedback deltas, turns, validation, execution, fallback selection, usage accounting. |
| `policy_store.py` | `PolicyStore`: frozen `rounds/round_NNN`, immutable `epochs/epoch_NNN`, `active_round.json`, `active_policy.json`, resume digest checks. |
| `policy_execution.py` | `DockerPolicyExecutor`, `SandboxPolicyExecutor`, `PolicyInfraError`, shared output validation. |

Each round freezes inputs before the policy turn starts, copies and hashes
submitted artifacts before updating `active_policy.json`, and writes compiled
arrays before `result.json` (only digest-matched results replay without another
turn). Scientific/validation failures retain usage and fall back to the
previous valid epoch or static defaults; infrastructure failures
(`PolicyInfraError` / `HarnessInfraError`) abort without writing
`runtime_fallback` or `result.json` for clean resume (see
[cloud-sandbox.md](cloud-sandbox.md)). Prediction records are immutable.

## MCP Tools And Tool Budgets

Pass `--harness-mcp-config` a YAML allowlist (empty allowlists are invalid;
Streamable HTTP requires HTTPS except loopback and forbids credentials in URLs):

```yaml
servers:
  local_analysis:
    transport: stdio
    command: node
    args: [/absolute/path/to/server.js]
    env:
      SERVICE_TOKEN: {secret_file: /absolute/path/to/protected-token}
    tools: [analyze_candidate]
  literature:
    transport: streamable_http
    url: https://mcp.example.org/mcp
    headers:
      Authorization: {secret_env: LITERATURE_API_KEY, prefix: "Bearer "}
    tools: [search, fetch]
```

Exposed names are `mcp__<server>__<tool>`. Literals use `{value: ...}`; secrets
(`secret_env` / `secret_file`) resolve in Python before sidecar bootstrap and
never enter commands, manifests, sessions, or provider captures.

Hard per-Agent, per-turn budgets use `--harness-tool-budget NAME=COUNT` (and
`--policy-tool-budget NAME=COUNT` for policy sessions, or YAML lists under
`args`). Reference tasks default to `web_search=8`, `web_fetch=16`,
`resolve-library-id=4`, and `query-docs=8` (Context7 keys omitted when
disabled). Absent tools are unlimited; `0` disables a tool; the terminal
submission tool cannot be budgeted. Execution attempts consume one unit even on
tool error (policy/budget rejections do not), and reservations persist before
execution so resume cannot reset budgets.

## Task Responsibilities

A Harness-enabled task in `tasks/<task_id>/core/` must:

1. Wrap each `HarnessClient` in a context manager; tree adapters close the main
   pool before snapshotting and launching branches via `ResearchCoordinator`.
2. Define deterministic turns, strict submission contracts, and digest-bound
   profiles/skills/tools; validate provisional submissions with the same
   canonicalizer/admission checks and actionable JSON-Pointer repair hints.
3. Expose authoritative evaluated membership via task tools/validators (for
   reference tasks, only evaluated candidates are repeats; unevaluated prior
   proposals stay eligible; optional `comparison_candidate_ids` validate
   against measured history without altering `q0` or GP features).
4. Preserve same-round occurrences before `q0`, record all main/proposal/policy
   usage in campaign budgets, and list active pool manifests in
   `harness_provenance.json`.
5. For `ldm_harness_compiled`: keep policy session, contract, and leak-free
   numeric features separate from generation; fit the unchanged task GP to
   residuals (`prior_mean@1` and `ldm_weights@1`; zero prior + default weights
   must reproduce `ldm_harness`); pass campaign `round_idx` as
   `PolicyRoundInput.round_index` alongside chronological
   `history_candidate_ids`, `history_rounds`, and `measured_observations`;
   support `(H,)` or `(H, M)` utility shapes; and record pre-evaluation
   prediction rows via `record_predictions` / `with_feedback`.

Each policy attempt consumes one `policy_harness_turns` (replays do not);
runtime failures do not advance the committed history cursor, and missing usage
from transport loss is marked unknown rather than zero.

### Policy Draft Diagnostics

Pi runs drafts in a sidecar Python subprocess. Tasks may
mount a trusted read-only module via
`ldm_tts.harness.pi.policy_mcp_server(diagnostics_path=..., diagnostics_sha256=...)`
exporting `evaluate_policy_draft(prior, inputs, outputs)`. NucleoBench, Iron
Mind, SynthonBench, ReaSyn, and AtomWorld mount the shared NumPy/stdlib module
`ldm_tts/harness/ucb_diagnostics.py` (at `/task_runtime/ucb_diagnostics.py` with
pinned digest), evaluating standardized conditional means
`z(x) = (utility(x) - target_location) / target_scale` on chronological
holdouts with frozen GP hyperparameters. Advisory draft diagnostics never
replace authoritative `PolicyExecutor` re-execution.

## Resources, Guest Runtime, And Partial-Turn Recovery

Versioned task inputs live under `tasks/<task_id>/resources/harness/`
(`profiles/<id>/AGENTS.md`, optional `skills/<id>/SKILL.md`, optional
`policy_diagnostics.py`, `image/{guest-image.json,Dockerfile,lock/,smoke.sh}`,
optional `tools/`). Before session start, the sidecar verifies resource digests
and snapshots selected files read-only at `/workspace/.ldm-resources`. Every
session shares the same guest contract (`/workspace` is not a repo checkout,
edits use `read`/`write`, structured tools are called directly, Node.js is not
assumed in guests; see
[`harnesses/pi/README.md#guest-runtime-contract`](../harnesses/pi/README.md#guest-runtime-contract)).

- **Default `local_gondolin` mode** (Linux host with Docker, `e2fsprogs`,
  `cpio`, `lz4`, KVM, and QEMU):
  ```bash
  npm --prefix harnesses/pi ci
  npm --prefix harnesses/pi run build:task-guest -- --task <task_id> --cache-dir /path/to/harness-cache
  npm --prefix harnesses/pi run smoke:task-guest -- --task <task_id> --cache-dir /path/to/harness-cache
  ```
  POSIX runners pass current `UID:GID` (plus KVM supplemental group; override
  with `--harness-container-user`). Absent or mismatched local images fail
  before startup.
- **`remote_sandbox` mode** (zero KVM, or zero Docker with `transport: process`
  + `delta_cli`): skip Gondolin guest builds, build `harnesses/pi` on Node.js
  `>=22.15` (or `Dockerfile.pinned`), and map clean task images in
  `sandbox.images` (never `discovery-bench-*-agent` images; see
  [cloud-sandbox.md](cloud-sandbox.md)).

Artifacts write under `<run_dir>/harness/` (and `<run_dir>/policy_harness/` for
compiled policies): native Pi session JSONL (the sole full transcript),
redacted provider request/response captures, turn validation/commit records,
and pinned run manifests. These are raw traces, not `ldm-2.0` IR.

**Partial-turn recovery**: enable with
`HarnessClient.run_turn(..., recovery_timeout_seconds=remaining_seconds)` (zero
disables recovery). On recoverable timeouts or transient provider failures, the
client retries with capped backoff using the same turn identities: committed
profiles replay without another model call, unfinished profiles resume their
existing session/workspace, quotas and attempt indices persist, and cumulative
usage is charged idempotently via
`CampaignRuntime.consume_many(totals, usage_key=stable_operation_id)` (including
`HarnessError.turn_usage` on failure). There is no partial-batch acceptance.

## Qualification

Use a protocol-faithful fake sidecar for offline unit tests (identity, strict
cardinality, repair, budgets, MCP allowlists, lineage). Before any real claim,
pass sidecar tests, guest smoke (or `scripts/smoke_cloud_sandbox.py` for remote
sandboxes), and a live capability smoke on the target Responses endpoint, then
verify:

- `ldm_harness`: accepted occurrences enter `q0`, surrogate, and acquisition.
- `ldm_harness_compiled`: separate proposal/policy manifests, artifact digest
  safety, same-session repair, zero-prior parity, residual-GP behavior, epoch
  resume, fallback/infra-abort accounting, and isolated execution.
- `harness`: accepted minibatch reaches the official evaluator directly with no
  surrogate or selector instantiated.

See [`harnesses/pi/README.md`](../harnesses/pi/README.md) and each task README
for runtime-specific commands.
