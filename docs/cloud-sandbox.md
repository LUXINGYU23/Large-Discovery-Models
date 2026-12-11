# Cloud Sandbox And Unified Harness Runtime

LDM-TTS executes persistent Pi research sessions and compiled optimization
policies across local and cloud backends behind one shared assembly layer
(`ldm_tts.harness.HarnessRuntime`). Both `ldm_tts` and `rl/` (`ldm_rl`) share
the repository's single Pi sidecar (`harnesses/pi/`, protocol `0.5.0`) and
**single repository-wide sandbox primitive layer (`ldm_tts/sandbox/`)** without
duplication (RL TTS Route B is assembled by `TeacherPi` from RL's `deploy.yaml`
rather than `HarnessRuntime` or `LDM_HARNESS_RUNTIME_CONFIG`).

**Local zero-regression guarantee**: omitting all new runtime flags, top-level
YAML `sandbox:`, and `LDM_HARNESS_RUNTIME_CONFIG` keeps execution on the local
Linux Docker + `/dev/kvm` + Gondolin path (`local_gondolin`). Sidecar command
args, `PiHarnessConfig.initialize_payload()`, `DockerPolicyExecutor` args,
`method_preset_sha256`, `T3Protocol.identity`, and existing `experiment.json`
resume behavior remain unchanged.

---

## 1. Execution Modes

| Mode | Configuration | Sidecar Transport | Agent Shell / File Tools | Compiled Policy Execution | Host Prerequisites |
| --- | --- | --- | --- | --- | --- |
| **Local Linux (default)** | No runtime config, no YAML `sandbox:`, no env var | `DockerSidecarTransport` (`kvm=True`) | Local Gondolin microVM (`GondolinController`) | `DockerPolicyExecutor` (10s default timeout) | Docker + `/dev/kvm` + task Gondolin guest cache |
| **Hybrid Local Docker (zero KVM)** | `mode: remote_sandbox`, `sandbox.provider: local_docker` (`type: docker`), `sidecar.transport: process \| docker` | Bare Node.js `process` or Docker container (`kvm=False`, no Gondolin cache mount) | `RemoteToolHost` -> `DockerSandbox` | `SandboxPolicyExecutor` -> `DockerSandbox` (30s default) or `DockerPolicyExecutor` | Docker only (**no `/dev/kvm`**); Node.js `>=22.15` for `transport: process` |
| **Pure Cloud Sandbox (Delta)** | `mode: remote_sandbox`, `sandbox.provider: delta` (`type: delta_cli`), `sidecar.transport: process` | Bare Node.js `process` (`harnesses/pi/dist/main.js`) | `RemoteToolHost` -> `DeltaCliSandbox` (`delta-cli`) | `SandboxPolicyExecutor` -> `DeltaCliSandbox` (30s default) | **No Docker, no `/dev/kvm`**; Python `>=3.10,<3.13`, Node.js `>=22.15`, authenticated `delta-cli` |

```text
Control Host (no Docker or KVM required in Pure Cloud mode)
  |-- scripts/run_ldm_tts.py / tasks.<task>.ldm_task.procedure
  |     |-- LDMEngine + ResearchCoordinator / ResearchTree / PolicyResearchController
  |     |-- HarnessRuntime (ProcessSidecarTransport + RemoteToolHost + SandboxPolicyExecutor)
  |     |     |-- Pi Sidecar (Node >= 22.15 bare process; protocol 0.5.0)
  |     |     |     |-- ProviderProxy -> LLM API (keys enter memory via bootstrap_secret only)
  |     |     |     |-- Task .mjs extensions, MCP servers (ldm_policy, t3, user MCP), web/Context7
  |     |     |     `-- stdio JSONL 0.5.0: tool_exec_request <-> RemoteToolHost
  |     |     `-- SandboxProvider (DeltaCliSandbox or DockerSandbox)
  |     |           |-- Main / branch / policy tool sandboxes (no API keys; released after commit)
  |     |           `-- Short-lived policy sandboxes (policy_runner.py; killed immediately)
  |     `-- Durable host run directory: runs/<run>/ (same layout as local runs)
```

---

## 2. Configuration Precedence And Schema

`HarnessRuntime.from_args()` resolves runtime configuration in fixed order:

```text
CLI (--harness-runtime-config / --harness-sidecar-transport / --harness-sidecar-image)
  > YAML top-level `sandbox:` (propagated by runner via LDM_HARNESS_YAML_SANDBOX)
  > Environment variable `LDM_HARNESS_RUNTIME_CONFIG`
  > Default (`local_gondolin`)
```

Compatibility invariants:

- All six Pi tasks (`nucleobench`, `iron_mind`, `synthonbench`, `reasyn`,
  `atomworld`, `alphabench`) register `--harness-runtime-config` and
  `--harness-sidecar-transport` via `ldm_tts.harness.add_runtime_cli_args()`
  with `default=argparse.SUPPRESS`, keeping omitted flags out of `vars(args)`
  and persisted `config.json`.
- `--harness-sidecar-transport` and `--harness-sidecar-image` override only
  their matching `sidecar.*` fields on the winning config source.
- Under `scripts/run_ldm_tts.py`, top-level `sandbox:` accepts a YAML/JSON path
  or inline mapping; suite configs inherit `sandbox:` into children unless a
  child sets its own. `--dry-run` preserves unresolved `$VAR` placeholders and
  redacts secrets/URL passwords.
- **AtomWorld compatibility**: default Docker transport keeps
  `public_context.mjs` verbatim for byte-identical `schedule.json` /
  `pinInitialization` resumes; `process` transport selects
  `public_context_process.mjs` and sets `LDM_ATOMWORLD_SCHEMA_PATH`.
- **Cross-snapshot resume (`toolBackend: "remote"`)**: Pi's `pinInitialization`
  strips volatile host absolute paths while pinning logical config, profile,
  skill, tool, MCP, and `remoteEnvironment` digests; `ProcessSidecarTransport`
  preserves symlinked paths and logical `config_sha256` across checkouts.

### Entry Point Examples

```bash
# 1. CLI flag (highest precedence)
python -m tasks.nucleobench.ldm_task.procedure \
  --harness-runtime-config /path/to/my-delta-runtime.yaml \
  --harness-sidecar-transport process ...

# 2. Experiment/suite YAML: set `sandbox: /path/to/my-delta-runtime.yaml` at top level
# 3. Environment variable (lowest explicit override)
export LDM_HARNESS_RUNTIME_CONFIG=/path/to/my-delta-runtime.yaml
python scripts/run_ldm_tts.py config/nucleobench/malinois_k562_pilot_base.yaml \
  --set args.search-method=ldm_harness_compiled --dry-run
```

### Runtime Configuration Schema

Copy a template outside Git before filling in real catalog image names:
[`config/sandbox/delta.example.yaml`](../config/sandbox/delta.example.yaml) or
[`config/sandbox/docker.example.yaml`](../config/sandbox/docker.example.yaml).

```yaml
mode: remote_sandbox                   # local_gondolin (default) | remote_sandbox

sidecar:
  transport: process                   # docker (default in local) | process (default in remote_sandbox)
  harness_dir: "{repo_root}/harnesses/pi"
  node: node                           # Node.js >= 22.15 for process transport
  image: ldm-pi-harness:latest         # Used when sidecar.transport is docker
  docker_host: ""
  container_user: null

sandbox:
  provider: delta                      # Key under sandbox.providers
  profile: task-cpu                    # Key under sandbox.profiles
  policy_profile: policy-cpu           # Optional; falls back to sandbox.profile
  ledger: "{run_dir}/sandbox_ledger.jsonl"
  providers:
    delta:
      type: delta_cli                  # delta_cli | docker
      cli_bin: delta-cli
      bypass_proxy: false              # Set true if host proxy blocks Delta API access
      no_proxy: []
    local_docker:
      type: docker
      docker_bin: docker
      docker_host: ""
      caps: []                         # Add SYS_ADMIN for bind_mount read-only layout
  profiles:
    task-cpu:   {cpu: 4, memory: 8Gi, gpu: 0, max_life_min: 90, ready_timeout_sec: 600}
    policy-cpu: {cpu: 2, memory: 4Gi, gpu: 0, max_life_min: 15, ready_timeout_sec: 300}
  images:
    delta:
      default: "<platform-cpu-python-image>"
      policy_runner: "<platform-cpu-python-numpy-image>"
      nucleobench: "<platform-nucleobench-image>"
      iron_mind: "<platform-iron-mind-image>"
      synthonbench: "<platform-synthonbench-image>"
      reasyn: "<platform-reasyn-image>"
      atomworld: "<platform-atomworld-image>"
      alphabench: "<platform-alphabench-image>"
  layout:
    user: ldmagent                     # Non-root tool user for permissions & bind_mount modes
    readonly: permissions              # permissions (default on Delta) | bind_mount (Docker + SYS_ADMIN)
    egress: open
    hide_platform_dirs: false

policy_executor:
  backend: sandbox                     # docker (default in local) | sandbox (default in remote_sandbox)
  timeout_seconds: 30                  # Default 30s for sandbox; 10s for docker
```

---

## 3. Sidecar Preparation, Clean Task Images, And Security Policy

- **Bare `process` sidecar (zero Docker; `package.json` requires Node.js `>=22.15`, verified on `22.22`; lockfile packages declare `>=22.19` for Pi coding agent and `>=23.6` for local Gondolin)**:
  ```bash
  npm --prefix harnesses/pi ci && npm --prefix harnesses/pi run build
  ```
  Produces `dist/main.js`, `dist/policy-mcp.js`, and `dist/sidecar-resolve.js`
  (auto-injected by `ProcessSidecarTransport` for external `.mjs` MCP scripts
  such as AlphaBench's `t3-mcp.mjs`).
- **Docker sidecar (lockfile-pinned; tag matches `sidecar.image` in `config/sandbox/docker.example.yaml`)**:
  ```bash
  docker build -f harnesses/pi/Dockerfile.pinned -t ldm-pi-harness:latest harnesses/pi
  ```
  Protocol `0.5.0` is required whenever `tool_backend` is `"remote"`; local
  `gondolin` stays backward-compatible with `0.4.0` and `0.3.0`.

### Clean Task Images

Repository code never hardcodes cloud image names. Images resolve via
`sandbox.images.<provider>.<logical_name>` (falling back to `default`), across
logical keys `default`, `policy_runner`, `nucleobench`, `iron_mind`,
`synthonbench`, `reasyn`, `atomworld`, and `alphabench`.

Every remote sandbox image must run as `root` by default (so `TaskLayout.apply`
can prepare `/workspace`, create/chown `ldmagent`, and drop privileges via
`setpriv`) and ship `bash`, `tar`, `gzip`, `base64`, `stat`, `setpriv`,
`useradd`, and `python3` (`policy_runner` images must also ship `numpy`). Build
each clean image from its pinned recipe under
`tasks/<task>/resources/harness/image/Dockerfile`:

```bash
docker build -t ldm-guest-<task>:v1 tasks/<task>/resources/harness/image
```

Push and register clean images in your sandbox platform catalog (for Delta,
verify CPU-only eligibility via `delta-cli sandbox images --cpu-only`) and map
them in your private runtime config outside Git.

> **SECURITY PROHIBITION — DO NOT USE `discovery-bench-*-agent` IMAGES**:
> Never map any task, `default`, or `policy_runner` entry to prebuilt
> `discovery-bench-*-agent` images that bundle platform evaluators or
> ground-truth scorers inside the guest filesystem. Doing so leaks hidden
> evaluation logic into the model's sandbox. Always build and register clean
> task images that exclude evaluators.

---

## 4. Storage, Performance, Resilience, And Unified `rl/` Reuse

### Host-Owned Persistence (`shared_workspace: false`)

The control host owns all durable state (`runs/<run>/`, checkpoints, native
sessions, branches, policy epochs, `sandbox_ledger.jsonl`); remote sandboxes
are transient:

- `RemoteToolHost` seeds `/workspace` on `open`, syncs modified files back on
  `sync` (preserving host-authoritative `.ldm-resources/` and `.web-evidence/`
  across 1+3 forks while excluding platform dirs), and destroys the sandbox via
  idempotent `release` once commit metadata is persisted atomically.
- `SandboxPolicyExecutor` spins up a fresh sandbox per policy execution,
  uploads `policy_runner.py`, the policy artifact, and round inputs, retrieves
  `result.json` and `arrays.npz`, and kills the sandbox in `finally`.
- Root `ldm_tts` stays dependency-light (`numpy`, `pyyaml`). Optional external
  backends live in `rl/` (`--extra s3` for generic S3-compatible storage in
  `rl/src/ldm_rl/storage/s3.py` supporting prefix isolation, `Content-MD5`,
  `addressing_style: virtual`, and `credentials_file` reloading when JSON
  contains an `expiration` timestamp—static files without `expiration` load
  once per `S3Storage` client—plus `--extra postgres` for PostgreSQL
  index/queue; see [RL backends](../rl/docs/config/backends.md) and
  [RL cloud runbook](../rl/docs/runbook/cloud.md)).

### Low-Level Primitives (`ldm_tts/sandbox/`)

All sandbox primitives live once under
`ldm_tts/sandbox/{base,delta,docker,fake,layout,ledger,transfer}.py`:

- **Split sync/async `DeltaCliSandbox.exec`**: short internal operations
  without `cancel` and with `timeout_sec <= 60` (`TaskLayout.apply`, `transfer`
  tar ops, `RemoteToolHost` file RPCs `mkdir`/`stat`/`access`/`read_file`/
  `write_file`) use synchronous `delta-cli sandbox run --format json`.
  Cancellable or longer commands (`cancel` set or `timeout_sec > 60`, including
  `bash` tool calls, RL episodes, and scorers) use `delta-cli sandbox run-bg`
  for an `execution_id`, stream/poll logs, and invoke real
  `delta-cli sandbox cancel` on cancellation.
- **Inline small output & fallback**: the exec wrapper base64-inlines `stdout`
  and `stderr` up to `4096 B` (`out_b64` / `err_b64`) into the trailing JSON
  summary while persisting `>{path}/summary` before `cat {path}/summary`. Both
  sync and `run-bg` paths share inline decoding and `{path}/summary` +
  `log_file` fallback retrieval when CLI stdout truncates.
- **Transient retries & atomic reads**: idempotent calls retry with backoff—up
  to 3 total attempts (2 retries) for `create` (with `--idempotency-key`),
  `working-directory`, `write`, `read`, `stat`, and `expose`, and up to 4 total
  attempts (3 retries) for `kill`. `exec` retries **only pre-connect DNS/TCP
  errors** (`dial tcp`, `lookup `, `no such host`, up to 3 attempts); once an
  `execution_id` exists it is never re-submitted, and post-connect
  interruptions raise `SandboxUnknownState`. `DeltaCliSandbox.read()` stages
  into a temporary sibling file and atomically replaces the destination.
- **Batched `TaskLayout.apply()`**: directory setup (including `/ldm/transfer`
  and non-directory `extra` parents) and post-transfer lockdown execute as
  batched `&&` commands (`timeout_sec=60`), with `put_tree(...,
  ensure_transfer_dir=False)` skipping extra `mkdir` round-trips. Writable
  paths are prepared before read-only lockdown; `permissions` enforces a
  non-root user via `setpriv`, while `bind_mount` also supports `user: root` on
  Docker hosts with `SYS_ADMIN` (for RL Harbor parity).
- **Zero-duplication `rl/` reuse & `resolve_layout()`**:
  `rl/src/ldm_rl/sandbox/{base,delta,docker,fake,layout,ledger,transfer}.py`
  alias directly to `ldm_tts.sandbox.*` via `sys.modules[__name__] = _shared`,
  so module/class identity and monkeypatches stay identical across packages.
  `rl/src/ldm_rl/sandbox/config.py` exposes `resolve_layout(deploy,
  provider_name=...)` normalizing RL defaults (`delta_cli` ->
  `ldmagent`/`permissions`; `docker` -> `root`/`bind_mount`; `egress: open`;
  `hide_platform_dirs: false`) across probes, cached `sandbox_env.json`, RL
  episodes, and RL TTS Route B (`SandboxScorerRunner` calls `SandboxProvider`
  directly without `TaskLayout`). RL TTS Route B (`rl/src/ldm_rl/tts/`, wired
  by `TeacherPi` from `deploy.yaml`) shares root `harnesses/pi/` (`0.5.0`)
  recovery (`tool_backend.json`, `sync(resumeSandboxId)`, `release`,
  `put_resource`, per-leaf `HarnessInfraError`) alongside `_BatchEvaluator`
  (see [RL architecture](../rl/docs/architecture.md) and
  [RL sandbox config](../rl/docs/config/sandbox.md)).

---

## 5. Failure Semantics, `solPi`, And Host-Tool Bridge

### Infrastructure vs Policy Code Failures

- **`PolicyInfraError`**: raised by `SandboxPolicyExecutor` after
  `max_infra_retries` (default `2`, rotating idempotency keys) on sandbox
  creation, transfer, or unknown execution state failures.
- **`HarnessInfraError`**: raised by `HarnessClient` when the sidecar returns
  `error.code == "infra_error"` (e.g., remote `open` or `sync` failure).
- **No silent fallback**: `PolicyResearchController.resolve()` propagates both
  errors directly without writing `runtime_fallback`,
  `rounds/round_NNN/result.json`, or modifying `active_policy.json`. Observed
  usage is preserved without double-charging so recreating the client and
  controller resumes cleanly.
- **Policy code errors unchanged**: syntax errors, forbidden imports, NaN
  outputs, missing runner outputs, and execution timeouts continue to raise
  `PolicyExecutionError`, preserving in-session repair and normal fallback.

### `solPi` Boundary

`PiHarnessConfig.sol_pi` is **explicitly rejected** whenever `tool_backend` is
`"remote"` (enforced in both Python `PiHarnessConfig` and Pi `0.5.0`); local
`gondolin` retains full `sol_pi` support.

### Host-Tool And Resource Bridge

Task `.mjs` extensions and MCP servers (`ldm_policy`, `t3`, user MCP) run on
the control host beside the Pi sidecar while `read`/`write`/`edit`/`bash` run
in the remote sandbox:

- **Pre-pull (`tool_call`)**: workspace inputs referenced via `artifact_path` or
  `designs_path` (e.g., `compile_candidate_panel`, `validate_policy_draft`,
  `evaluate_policy_draft`, `query_surrogate`) are pulled from the remote
  sandbox via `read_file` RPC before host tools execute.
- **Post-push (`tool_result`)**: updated files under `.ldm-resources/` and
  `.web-evidence/` are pushed into read-only remote dirs via `put_resource`;
  `compile_candidate_panel`'s `candidates.json` is pushed back to
  `/workspace/candidates.json` via `write_file` (pushback failure fails the
  tool call and invalidates that remote artifact path so stale data cannot be
  submitted).
- **Recovery**: if `sync` fails, the sandbox is kept alive and its `sandboxId`
  stays in `tool_backend.json` for re-sync via `resumeSandboxId` prior to
  commit and `release`.

---

## 6. Operations: Preflight, Reaping, Remote Runner, And Smoke Checks

### Backend-Aware Dependency Preflight

Under `remote_sandbox` + `process` + `delta_cli`, `check_task_dependencies.py`
checks Node.js `>=22.15`, `harnesses/pi/dist/main.js`, and `delta-cli` without
requiring local Docker or `/dev/kvm`:

```bash
python scripts/check_task_dependencies.py \
  config/nucleobench/malinois_k562_pilot_base.yaml \
  --set args.search-method=ldm_harness_compiled \
  --set args.harness-runtime-config=/path/to/my-delta-runtime.yaml
```

### Reaping Orphan Sandboxes

Each harness pool records `create` and `kill` events (with control-host
identity) to its `sandbox_ledger.jsonl` (under `harness/main/`, per-round
branch directories, and `policy_harness/`). After a hard crash or `SIGKILL`,
reap all ledgers under a campaign directory:

```bash
# Reap sandboxes created by the current host
find /path/to/campaign_run_dir -name sandbox_ledger.jsonl -exec \
  python -m ldm_tts.sandbox reap \
    --ledger {} --config /path/to/my-delta-runtime.yaml \;

# Add --all-hosts only when intentionally reaping entries from another host/container
find /path/to/campaign_run_dir -name sandbox_ledger.jsonl -exec \
  python -m ldm_tts.sandbox reap \
    --ledger {} --config /path/to/my-delta-runtime.yaml --all-hosts \;
```

### Remote Compute Runner (`scripts/remote_run.sh`)

`scripts/remote_run.sh` (`scripts/remote_run.py`, reused by
`rl/scripts/remote_run.sh`) executes committed `HEAD` snapshots on SSH hosts or
Delta cloud sandboxes (`config/remote.example.yaml`,
`rl/config/remote.example.yaml`). See [Testing and coverage](testing.md) for
dual-environment test commands; long-running Delta jobs also support
detach/attach/stop:

```bash
./scripts/remote_run.sh --worktree . --slot my-job --remote delta-cpu \
  --max-life 120 --detach -- <cmd...>
./scripts/remote_run.sh --remote delta-cpu --attach <SANDBOX_ID>:<EXEC_ID> --kill-on-finish
./scripts/remote_run.sh --remote delta-cpu --stop <SANDBOX_ID>
```

### Smoke Verification

```bash
# Zero-Docker E2E & fast-path regressions (included in default pytest tests/)
python -m pytest -v tests/test_cloud_sandbox_e2e.py

# Real DockerSandbox + real Pi sidecar E2E (clean root+python3+numpy image only)
LDM_E2E_DOCKER_SMOKE=1 LDM_SANDBOX_DOCKER_IMAGE=<local-root-python-numpy-image> \
  python -m pytest -v tests/test_cloud_sandbox_e2e.py

# Zero-cost Delta or Docker E2E smoke (1+3 + ldm_harness_compiled + PolicyInfraError resume + zero leaked SIDs)
python scripts/smoke_cloud_sandbox.py --runtime-config /path/to/my-delta-runtime.yaml
```
