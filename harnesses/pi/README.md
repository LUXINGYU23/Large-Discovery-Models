# Pi Research Harness Sidecar

This directory contains the single pinned Node.js sidecar (`package.json` version
`0.5.0`) shared by `ldm_tts` and `rl/` (`ldm_rl`). It owns Pi session lifecycle,
isolated file and shell tools (local Gondolin microVM or remote sandbox RPC),
web/Context7/MCP extensions, task-defined terminal submission, and redacted raw
provider transport capture. Task validation, measured history, `q0`, surrogate
inference, acquisition, and evaluation remain in Python.

For host-side integration, Python interfaces, and task ownership boundaries, see
[`docs/research-harness.md`](../../docs/research-harness.md). For local vs.
Docker/Delta cloud sandbox configuration via `HarnessRuntime` and
`RemoteToolHost`, see [`docs/cloud-sandbox.md`](../../docs/cloud-sandbox.md).

## Architecture & Module Boundaries

- `session.ts`: session assembly, turn execution, and replay.
- `submission.ts`: terminal submission tools, immutable artifact snapshots, and
  task validation handshakes.
- `session-store.ts`: fork initialization, resource digests, and atomic publish
  of inherited workspaces and native Pi forks.
- `tool-backend.ts` / `gondolin.ts` / `remote-tools.ts`: pluggable tool backends
  (`GondolinController` for local KVM microVMs; `RemoteToolController` for
  protocol `0.5.0` host-delegated sandboxes).
- `history.ts` / `context-meter.ts` / `context-pressure.ts`: usage-anchored
  context metering, `.web-evidence/` projection, and compaction/continuation
  guards.
- `provider-proxy.ts`: upstream authorization, request forwarding, and raw usage
  traces.

The Responses model declares `supportsStrictMode` so ordinary tools transmit
`strict: false` (preserving omitted optional arguments) while task validators
enforce complete submissions and scientific legality before commit.

## Build & Runtime Modes

The control host selects the sidecar transport and tool backend through
`ldm_tts.harness.HarnessRuntime` (omitting runtime config preserves local
Docker + `/dev/kvm` + Gondolin):

1. **Bare Node.js process transport** (`sidecar.transport: process`, default for
   `remote_sandbox`, zero Docker/KVM; `package.json` requires Node.js `>=22.15`
   and remote/process modes are verified on Node `22.22`, while lockfile
   dependencies declare `>=22.19` for `@mariozechner/pi-coding-agent` and
   `>=23.6` for local `@earendil-works/gondolin` — use Node `>=22.19` or
   `>=23.6` if using local Gondolin or `npm --engine-strict`):

   ```bash
   npm --prefix harnesses/pi ci
   npm --prefix harnesses/pi run build
   ```

   This compiles `dist/main.js`, `dist/policy-mcp.js`, and
   `dist/sidecar-resolve.js`. When launching external `.mjs` MCP scripts without
   adjacent `node_modules`, `ProcessSidecarTransport` passes
   `--import harnesses/pi/dist/sidecar-resolve.js` so bare specifiers (such as
   `@modelcontextprotocol/server` and `zod`) resolve against
   `harnesses/pi/node_modules`.

2. **Pinned Docker sidecar image** (`Dockerfile.pinned`, shared with `rl/`,
   recommended for reproducible `sidecar.transport: docker` builds; tag to match
   `sidecar.image` in your runtime YAML, e.g. `ldm-pi-harness:latest` in
   `config/sandbox/docker.example.yaml`):

   ```bash
   docker build -f harnesses/pi/Dockerfile.pinned -t ldm-pi-harness:latest harnesses/pi
   ```

   `Dockerfile.pinned` builds strictly from `package.json` and
   `package-lock.json` with no floating remote fetches.

3. **SoL-Pi tracking Docker image** (`Dockerfile`):

   ```bash
   docker build -t ldm-pi-harness:latest harnesses/pi
   ```

   Resolves the current SoL-Pi `main` revision and its tested Pi package
   versions, recording the pair in `/app/sol-pi-version.json` and session
   manifests. Pin the resulting image digest across an experiment and its
   resumes.

### Local Gondolin Task Guest

For default `local_gondolin` runs, build and smoke-test the task-owned guest
image into an external cache directory before starting a campaign:

```bash
npm --prefix harnesses/pi ci
npm --prefix harnesses/pi run build:task-guest -- \
  --task synthonbench --cache-dir /path/to/harness-cache
npm --prefix harnesses/pi run smoke:task-guest -- \
  --task synthonbench --cache-dir /path/to/harness-cache
```

Building requires Docker, `e2fsprogs`, `cpio`, and `lz4` on Linux; local guest
smoke also requires `/dev/kvm` and the host-architecture QEMU system emulator.
The runtime resolves only that digest-addressed local image and never builds or
downloads guests mid-campaign. In `remote_sandbox` mode (Docker or Delta cloud
sandboxes), skip Gondolin guest builds and map clean task images built from each
task's `resources/harness/image/Dockerfile` under `sandbox.images.<provider>`
(see [`docs/cloud-sandbox.md`](../../docs/cloud-sandbox.md)).

## Protocol `0.5.0` & Remote Tool Backend

The Python runner invokes the sidecar over stdin/stdout JSONL; do not invoke it
manually for ordinary campaigns. Credentials enter memory once via
`bootstrap_secret` (including `namedSecrets` such as `DEEPSEEK_API_KEY` and MCP
secrets) and never appear in CLI arguments, inherited child environments,
manifests, or guest files.

- **Version & Compatibility**: The sidecar declares SemVer `0.5.0` at startup.
  Protocol `0.5.0` adds `toolBackend: "remote"` while remaining
  backward-compatible with `0.4.0` and `0.3.0` frames when `toolBackend` is
  omitted or `"gondolin"`. Unsupported protocol versions are rejected.
- **`initialize` Contract**:
  - `toolBackend`: `"gondolin"` (default, requires `guestRuntime`, forbids
    `remoteEnvironment`) or `"remote"` (requires protocol `0.5.0`, forbids
    `guestRuntime`, rejects `solPi`, accepts opaque `remoteEnvironment` pinned
    in `manifest.json`). Both regular tool mode and `alignment.builtinTools`
    subsets (`read`, `bash`, `edit`, `write` plus configured extensions/MCP) are
    supported.
  - Provider selection: `api` (`anthropic-messages`, `google-generative-ai`,
    `openai-completions`, or `openai-responses`; legacy `wireApi: "responses"`
    must match if both are supplied), `baseUrl`, optional `piModel`
    (`reasoning`, `compat`, `thinkingLevelMap`, `input`, `contextWindow`,
    `maxTokens`), and optional `providerRequestBody` (Responses only; omit for
    gateway routes). Set `alignment.gateway: true` to attach `x-ldm-request-id`.
  - Initialization pins configuration, profile/tool/skill digests, guest or
    remote environment identity, and sidecar release. Resuming with a changed
    identity fails without rewriting `manifest.json`.
- **Provider Authorization**: When `provider_authorizer` is configured on
  `HarnessClient.run_turn`, the proxy sends `provider_authorization_requested`
  and forwards upstream only after `provider_authorization_result` returns
  `authorized=true` (denials return HTTP 403 and are marked in `providerCalls`).
- **Provisional Submissions & Artifacts**: Terminal tools named by
  `HarnessSubmissionContract` stay provisional until Python answers
  `submission_validation_requested` with `accept`, `retry` (JSON-Pointer errors
  for in-session repair), or `reject_turn`. File fields reject unsafe paths,
  symlink escapes, disallowed suffixes, and oversize files, snapshotting
  immutable per-attempt files before validation and transmitting only
  descriptors/digests over JSONL.
- **Remote Tool RPC (`toolBackend: "remote"`)**:
  - Sidecar and host exchange bidirectional `tool_exec_request` /
    `tool_exec_response` frames handled by `RemoteToolHost` on the host.
    Operations: `open`, `exec`, `read_file`, `write_file`, `mkdir`, `access`,
    `stat`, `put_resource`, `sync`, `release`, and control op `cancel`.
  - Frame payloads are capped at 32 MiB (`EFBIG` on oversize reads/writes; tail
    retention with truncation notice on oversize `exec` output). Bash outputs
    exceeding 50 KiB written to local temp files are uploaded via `write_file`
    to `/tmp/<basename>` in the remote sandbox and rewritten in tool output.
  - `RemoteToolController` deterministically bridges host-side extension/MCP
    tools with the remote workspace: pre-pulling `artifact_path` /
    `designs_path` before tool calls (stripping `/workspace/`, rejecting `..`),
    pushing new/updated `.ldm-resources/` and `.web-evidence/` entries via
    `put_resource`, and pushing `compile_candidate_panel` outputs via
    `write_file` (marking the remote path stale on failure so `ArtifactFs`
    rejects stale submissions).
  - Non-replay turns run `open -> turn -> sync -> turn_committed.json ->
    release`, persisting `attemptId` and `sandboxId` in
    `<turn_root>/tool_backend.json`; replay turns emit zero tool RPCs. If `sync`
    fails, `release` is skipped so recovery can re-sync via `resumeSandboxId`.
    `open`/`sync` infrastructure failures return `error.code=infra_error`.
- **Recovery & Usage Accounting**: Committed turns are idempotent. Recoverable
  failures emit `error.code=recoverable_turn_error` with `error.turnUsage`
  counters (missing counters on transport exit remain unknown rather than zero).
  Retrying the same batch/turn IDs replays committed profiles and continues
  unfinished sessions without duplicating history deltas. Timeout cancellation
  aborts Pi compaction as well as inference.

## SoL-Pi

SoL-Pi is disabled unless `PiHarnessConfig.sol_pi` supplies its configuration
(for example via NucleoBench's `--harness-sol-pi-config`). **SoL-Pi is
supported only in local `gondolin` mode** and is explicitly rejected when
`toolBackend` is `"remote"`.

```json
{
  "version": 1,
  "actionFusion": true,
  "observationPack": true,
  "evidencePreservingReducer": true,
  "onlineContextCompact": true,
  "cacheWriteReadRatio": 50
}
```

Set `cacheWriteReadRatio` to your provider's cache-miss/cache-hit price ratio.
The effective `sol-pi.json` is saved in each session's `pi-agent` directory.
Reducer and compaction calls are traced alongside ordinary research requests
(native compaction uses its dedicated proxy route to keep low reasoning effort
and output budget; providers without forced tool use may set
`tool_choice: "auto"` while still requiring a validated terminal submission).

Action Fusion runs inside the task guest against the shared session workspace.
Observation/evidence archives are mounted read-only at `/workspace/.sol-pi`
(`obs_recall`, `update_plan`). Web Search/Fetch results are excluded from SoL-Pi
Observation Pack and remain managed by the `.web-evidence/` projection below.
See the [SoL-Pi repository](https://github.com/NVlabs/SoL-Pi) for schema
details.

## Compiled Optimization Policies

`ldm_harness_compiled` runs a second independent sidecar pool for one persistent
policy session (`<run_dir>/policy_harness/`). Its terminal contract accepts
exact payloads: `replace` (`action` + `artifact_path` pointing to a complete
`optimization_policy.py`), `keep` (`action`), or `disable` (`action`).

- The policy pool loads the task's `compile-ldm-policy` skill into read-only
  `/workspace/.ldm-resources` and attaches the built-in `ldm_policy` MCP server
  (`inspect_policy_contract`, `validate_policy_draft`, `evaluate_policy_draft`).
- Inspection exposes read-only `guest_snapshot.directory` files (`input.json`,
  `research_snapshot.json`, `arrays.npz`). Advisory draft checks run inside the
  sidecar's Python subprocess and optionally load a digest-verified task hook
  via `LDM_POLICY_DIAGNOSTICS` / `LDM_POLICY_DIAGNOSTICS_SHA256`.
- Accepted snapshots are re-executed authoritatively outside the host
  interpreter by `PolicyExecutor` (`DockerPolicyExecutor` in local mode or
  `SandboxPolicyExecutor` in remote mode). See
  [`docs/research-harness.md`](../../docs/research-harness.md) for task hook and
  diagnostic semantics.

## Context Management, Web Research & MCP

- **Context Metering & Web Archiving**: Sessions default to a 262,144-token
  context window with automatic compaction (65,536-token reserve, 20,000 recent
  tokens kept verbatim). A context meter anchors Pi's estimator to observed
  provider input/cache usage while envelope and prefix match
  (`ldm-context-measurement-v1`, `ldm-context-anchor-v1` internal trace entries).
  At `contextWindow - reserveTokens`, `web_search`/`web_fetch` outputs over
  8,192 Unicode code points are archived byte-for-byte under `.web-evidence/`
  (included and hashed in forks) and replaced in active context by a short
  receipt pointing to read-only `/workspace/.web-evidence/`.
- **DeepSeek Web Search & Fetch**: Set `DEEPSEEK_API_KEY` on the host when web
  budgets are nonzero (forwarded via `bootstrap_secret.namedSecrets`). Verify
  live endpoints with `npm --prefix harnesses/pi run smoke:search`. The
  model-facing contract follows the
  [pinned DeepSeek Harness vendor module](src/vendor/deepseek-web/README.md):
  `web_search` accepts 1–4 queries (`<=128` chars each, round-robin merged and
  capped at 8 URLs, `need_content=false`); `web_fetch` accepts a URL (`<=8,192`
  chars) and caps rendered Markdown at 200,000 characters. Both share a 30s
  timeout, no automatic retries, a per-sidecar FIFO `p-queue` (100 in-flight,
  128 waiting), and structured `type: web_error` envelopes. Context7 remains a
  separate library documentation extension.
- **MCP Servers & Tool Budgets**: Explicitly allowlisted stdio or Streamable
  HTTP MCP tools are exposed as `mcp__<server_id>__<tool_name>`. Per-tool turn
  budgets reserve counts before execution (zero disables; unlisted is unlimited;
  terminal tools cannot be limited) and persist across partial-turn recovery.
- **Stored Artifacts**: Native Pi session JSONL, redacted raw provider
  request/response bodies + `provider_index.jsonl`, per-turn `input.json` /
  `submission.json` / `turn_committed.json` (plus `tool_backend.json` in remote
  mode), and `manifest.json`.

## Guest Runtime Contract

Every session receives the same runtime contract regardless of backend:

- `/workspace` is an isolated research workspace, not a checkout of the host
  repository, benchmark oracle, credentials, or other sessions.
- Edit files through Pi's registered `read` and `write` tools (`apply_patch` is
  not a guest command), and invoke task or MCP tools directly.
- Task-tool implementation runtimes such as Node.js are not part of the guest
  contract; `git` is reserved for cloning public research material when network
  policy permits it.
- In `local_gondolin` mode, the microVM runs inside the container using Linux
  KVM and an external COW guest cache; in `remote_sandbox` mode,
  `RemoteToolHost` executes guest commands inside a non-root `ldmagent`
  environment (`TaskLayout`) with host-authoritative read-only `.ldm-resources/`
  and `.web-evidence/`.
