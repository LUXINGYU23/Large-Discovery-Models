# Cloud Sandbox And Unified Harness Runtime

LDM-TTS supports running persistent Pi research sessions and compiled
optimization policies across three execution modes behind one shared assembly
layer (`ldm_tts.harness.HarnessRuntime`) and one sandbox primitive package
(`ldm_tts.sandbox`).

**Local zero-regression guarantee**: when you omit all new runtime flags, do
not declare top-level `sandbox:` in experiment YAML, and leave
`LDM_HARNESS_RUNTIME_CONFIG` unset, execution stays on the existing local
Linux Docker + `/dev/kvm` + Gondolin path (`local_gondolin`). Sidecar command
arguments, `PiHarnessConfig.initialize_payload()`, `DockerPolicyExecutor`
arguments, `method_preset_sha256`, `T3Protocol.identity`, and existing
`experiment.json` resume behavior remain unchanged.

---

## 1. Execution Modes

| Mode | Configuration | Sidecar Transport | Agent Shell / File Tools | Compiled Policy Execution | Host Prerequisites |
| --- | --- | --- | --- | --- | --- |
| **Local Linux (default)** | No runtime config, no YAML `sandbox:`, no env var | `DockerSidecarTransport` (`kvm=True`) | Local Gondolin microVM (`GondolinController`) | `DockerPolicyExecutor` (10s default timeout) | Docker + `/dev/kvm` + task Gondolin guest cache |
| **Hybrid Local Docker (zero KVM)** | `mode: remote_sandbox`, `sandbox.provider: local_docker` (`type: docker`), `sidecar.transport: process \| docker` | Bare Node.js `process` or Docker container (`kvm=False`, no Gondolin cache mount) | `RemoteToolHost` -> `DockerSandbox` | `SandboxPolicyExecutor` -> `DockerSandbox` (30s default timeout) or `DockerPolicyExecutor` | Docker only (**no `/dev/kvm`**); Node.js `>=22.15` if `transport: process` |
| **Pure Cloud Sandbox (Delta)** | `mode: remote_sandbox`, `sandbox.provider: delta` (`type: delta_cli`), `sidecar.transport: process` | Bare Node.js `process` (`harnesses/pi/dist/main.js`) | `RemoteToolHost` -> `DeltaCliSandbox` (`delta-cli`) | `SandboxPolicyExecutor` -> `DeltaCliSandbox` (30s default timeout) | **No Docker, no `/dev/kvm`**; Python `>=3.10,<3.13`, Node.js `>=22.15`, authenticated `delta-cli` |

### Pure Cloud Topology

```text
Control Host (no Docker or KVM required)
  |-- scripts/run_ldm_tts.py / tasks.<task>.ldm_task.procedure
  |     |-- LDMEngine + ResearchCoordinator / ResearchTree / PolicyResearchController
  |     |-- HarnessRuntime (ProcessSidecarTransport + RemoteToolHost + SandboxPolicyExecutor)
  |     |     |-- Pi Sidecar (Node >= 22.15 bare process; protocol 0.5.0)
  |     |     |     |-- ProviderProxy -> LLM API (keys enter memory via bootstrap_secret only)
  |     |     |     |-- Task .mjs extensions, MCP servers (ldm_policy, t3, user MCP), web/Context7
  |     |     |     `-- stdio JSONL 0.5.0: tool_exec_request <-> RemoteToolHost
  |     |     `-- SandboxProvider (DeltaCliSandbox or DockerSandbox)
  |     |           |-- Main / branch / policy tool sandboxes (no API keys; released after commit)
  |     |           `-- Short-lived policy execution sandboxes (policy_runner.py; killed immediately)
  |     `-- Durable host run directory: runs/<run>/ (same layout as local runs)
```

---

## 2. Configuration Entry Points And Precedence

Three entry points can select a runtime configuration. The resolution order is
fixed in `HarnessRuntime.from_args()`:

```text
CLI (--harness-runtime-config / --harness-sidecar-transport / --harness-sidecar-image)
  > YAML top-level `sandbox:` (propagated by runner via LDM_HARNESS_YAML_SANDBOX)
  > Environment variable `LDM_HARNESS_RUNTIME_CONFIG`
  > Default (`local_gondolin`)
```

Notes on compatibility and resume stability:

- All six Pi tasks (`nucleobench`, `iron_mind`, `synthonbench`, `reasyn`,
  `atomworld`, `alphabench`) register `--harness-runtime-config` and
  `--harness-sidecar-transport` through `ldm_tts.harness.add_runtime_cli_args()`
  with `default=argparse.SUPPRESS`. When omitted, neither key is added to
  `vars(args)` or persisted `config.json`, preserving resume compatibility for
  older `experiment.json` runs.
- Individual CLI overrides (`--harness-sidecar-transport` and
  `--harness-sidecar-image`) override the corresponding `sidecar.*` fields from
  the winning config source.
- Under `scripts/run_ldm_tts.py`, top-level `sandbox:` accepts either a path to
  a YAML/JSON runtime file or an inline mapping. Suite configs inherit
  top-level `sandbox:` into child experiments unless a child defines its own
  `sandbox:`. `--dry-run` preserves unresolved `$VAR` placeholders and redacts
  sensitive keys and URL passwords.
- **AtomWorld backward compatibility**: under default Docker sidecar transport,
  AtomWorld keeps the original `public_context.mjs` extension verbatim so
  existing Docker `schedule.json` and `pinInitialization` resumes remain
  byte-for-byte compatible. Under `process` transport, AtomWorld selects
  `public_context_process.mjs` and maps `LDM_ATOMWORLD_SCHEMA_PATH`.
- **Cross-snapshot resume in `remote` mode**: when `toolBackend` is `"remote"`,
  Pi's `pinInitialization` strips volatile absolute host paths while keeping
  logical configuration, profile, skill, tool, MCP, and `remoteEnvironment`
  digests pinned. `ProcessSidecarTransport` preserves symlinked paths and
  logical `config_sha256` values across repository checkouts.

### Entry Point Examples

1. **CLI flag** (highest precedence):

```bash
python -m tasks.nucleobench.ldm_task.procedure \
  --harness-runtime-config /path/to/my-delta-runtime.yaml \
  --harness-sidecar-transport process \
  ...
```

2. **Experiment or suite YAML top-level `sandbox:`**:

```yaml
name: nucleobench_cloud_pilot
task: nucleobench
mode: real
sandbox: /path/to/my-delta-runtime.yaml
args:
  search-method: ldm_harness_compiled
```

3. **Environment variable** (lowest explicit override):

```bash
export LDM_HARNESS_RUNTIME_CONFIG=/path/to/my-delta-runtime.yaml
python scripts/check_task_dependencies.py \
  config/nucleobench/malinois_k562_pilot_base.yaml \
  --set args.search-method=ldm_harness_compiled
python scripts/run_ldm_tts.py \
  config/nucleobench/malinois_k562_pilot_base.yaml \
  --set args.search-method=ldm_harness_compiled \
  --dry-run
```

### Runtime Configuration Schema

Start from the checked-in templates and copy them outside version control
before filling in real image names:

- Cloud Delta template: [`config/sandbox/delta.example.yaml`](../config/sandbox/delta.example.yaml)
- Local Docker (zero-KVM) template: [`config/sandbox/docker.example.yaml`](../config/sandbox/docker.example.yaml)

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
      bypass_proxy: false              # Set true on hosts whose proxy blocks direct Delta API access
      no_proxy: []
    local_docker:
      type: docker
      docker_bin: docker
      docker_host: ""
      caps: []                         # Add SYS_ADMIN to enable bind_mount read-only layout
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
    user: ldmagent                     # Non-root tool user required in both permissions & bind_mount modes
    readonly: permissions              # permissions (default on Delta) | bind_mount (Docker + SYS_ADMIN)
    egress: open
    hide_platform_dirs: false

policy_executor:
  backend: sandbox                     # docker (default in local) | sandbox (default in remote_sandbox)
  timeout_seconds: 30                  # Default 30s for sandbox backend; 10s for docker backend
```

---

## 3. Sidecar Preparation, Task Images, And Security Policy

### Preparing The Pi Sidecar

- **For `sidecar.transport: process`** (zero Docker; requires Node.js `>=22.15` on
  the control host):

```bash
npm --prefix harnesses/pi ci
npm --prefix harnesses/pi run build
```

This builds `harnesses/pi/dist/main.js`, `harnesses/pi/dist/policy-mcp.js`, and
`harnesses/pi/dist/sidecar-resolve.js` (the module-resolution hook injected
automatically by `ProcessSidecarTransport` for external task `.mjs` MCP scripts
such as AlphaBench's `t3-mcp.mjs`).

- **For `sidecar.transport: docker`** (reproducible lockfile-pinned image):

```bash
docker build -f harnesses/pi/Dockerfile.pinned -t ldm-pi-harness:pinned harnesses/pi
```

`harnesses/pi/Dockerfile.pinned` builds strictly from `package.json` and
`package-lock.json` without querying floating remote commits. Protocol `0.5.0`
is required whenever `tool_backend` is `"remote"`; local `gondolin` mode
remains backward-compatible with `0.4.0` and `0.3.0` sidecar images.

### Building And Registering Clean Task Images

Repository code never hardcodes cloud or platform image names. Every task
resolves its image through `sandbox.images.<provider>.<logical_name>` (falling
back to `default` if a task-specific entry is absent):

- Logical keys: `default`, `policy_runner`, `nucleobench`, `iron_mind`,
  `synthonbench`, `reasyn`, `atomworld`, `alphabench`.
- Every remote sandbox image must run its container entrypoint/default user as
  `root` (so `TaskLayout.apply` can configure `/workspace`, create/chown the
  non-root `ldmagent` user, and drop privileges via `setpriv` for every agent
  command; `ldm_tts/sandbox/layout.py` invokes `setpriv` directly) and provide
  standard POSIX utilities (`bash`, `tar`, `gzip`, `base64`, `stat`, `setpriv`,
  `useradd`, `python3`). Images used for `policy_runner` must also include
  `numpy`.

Each of the six Pi tasks provides a pinned guest recipe under
`tasks/<task>/resources/harness/image/Dockerfile`:

| Task | Dockerfile & Build Context | Build Command Example |
| --- | --- | --- |
| `nucleobench` | `tasks/nucleobench/resources/harness/image/Dockerfile` | `docker build -t ldm-guest-nucleobench:v1 tasks/nucleobench/resources/harness/image` |
| `iron_mind` | `tasks/iron_mind/resources/harness/image/Dockerfile` | `docker build -t ldm-guest-iron-mind:v1 tasks/iron_mind/resources/harness/image` |
| `synthonbench` | `tasks/synthonbench/resources/harness/image/Dockerfile` | `docker build -t ldm-guest-synthonbench:v1 tasks/synthonbench/resources/harness/image` |
| `reasyn` | `tasks/reasyn/resources/harness/image/Dockerfile` | `docker build -t ldm-guest-reasyn:v1 tasks/reasyn/resources/harness/image` |
| `atomworld` | `tasks/atomworld/resources/harness/image/Dockerfile` | `docker build -t ldm-guest-atomworld:v1 tasks/atomworld/resources/harness/image` |
| `alphabench` | `tasks/alphabench/resources/harness/image/Dockerfile` | `docker build -t ldm-guest-alphabench:v1 tasks/alphabench/resources/harness/image` |

To deploy on Delta or another cloud sandbox platform:

1. Build each task image (or a clean CPU Python + NumPy base image for
   `default` and `policy_runner`) from the pinned task `Dockerfile` above,
   ensuring `python3` and `numpy` are available where required.
2. Push and register the clean image in your cloud sandbox platform catalog
   (for Delta, verify CPU-only eligibility with
   `delta-cli sandbox images --cpu-only`).
3. Map each registered catalog image name under `sandbox.images.<provider>` in
   your private runtime config file outside Git.

> **SECURITY PROHIBITION — DO NOT USE `discovery-bench-*-agent` IMAGES**:
> Never map any task, `default`, or `policy_runner` entry to prebuilt
> `discovery-bench-*-agent` images (such as `discovery-bench-jak2-agent:*`)
> that bundle built-in platform evaluators or ground-truth scorers inside the
> guest filesystem. Doing so leaks hidden evaluation logic and ground-truth
> scoring assets into the model's sandbox. Always build and register clean task
> images that exclude evaluators.

---

## 4. Storage And Persistence Topology

In the current architecture, **the control host owns all durable campaign
state** (`runs/<run>/`, checkpoints, trajectories, native Pi sessions,
branches, policy epochs, and `sandbox_ledger.jsonl`), while **remote sandboxes
are stateless, transient execution environments** (`shared_workspace: false`):

- `RemoteToolHost` seeds the remote `/workspace` from the host session
  workspace on `open`, synchronizes modified workspace files back to the host
  on `sync` (preserving host-authoritative `.ldm-resources/` and
  `.web-evidence/` verbatim across 1+3 forks while excluding platform
  directories), and destroys the sandbox immediately via the idempotent
  `release` RPC once commit metadata is persisted atomically.
- `SandboxPolicyExecutor` creates a fresh short-lived sandbox per policy
  execution, uploads `policy_runner.py`, the policy artifact, and round inputs,
  retrieves `result.json` and `arrays.npz`, and kills the sandbox in `finally`.
- **No S3/OSS dependency is added** to `pyproject.toml` in this release so the
  shared `ldm_tts` package remains dependency-light (`numpy`, `pyyaml`).
- *Future note*: if the control plane itself is later moved into ephemeral
  cloud workers, external object storage can be introduced as an optional extra
  without changing the sandbox abstraction (note that Alibaba Cloud OSS over
  the S3-compatible API requires `addressing_style=virtual`).

---

## 5. Failure Semantics, Boundaries, And Host-Tool Bridge

### Infrastructure Failure Semantics (`PolicyInfraError` / `HarnessInfraError`)

Infrastructure failures are strictly separated from scientific or policy code
failures:

- **`PolicyInfraError`**: raised by `SandboxPolicyExecutor` when sandbox
  creation, file transfer, or unknown execution state fails after
  `max_infra_retries` (default `2`, rotating idempotency keys on each retry).
- **`HarnessInfraError`**: raised by `HarnessClient` when the sidecar reports
  `error.code == "infra_error"` (for example, remote tool backend `open` or
  `sync` failure).
- **No silent fallback**: `PolicyResearchController.resolve()` propagates both
  `PolicyInfraError` and `HarnessInfraError` directly without writing
  `runtime_fallback`, `rounds/round_NNN/result.json`, or modifying
  `active_policy.json`. Any already-observed real usage is accounted safely
  without double-charging, and recreating `HarnessClient` and
  `PolicyResearchController` resumes the round cleanly.
- **Policy code errors preserved**: syntax errors, forbidden imports, NaN
  outputs, missing runner outputs, and policy execution timeouts continue to
  raise `PolicyExecutionError`, preserving in-session submission repair and
  normal scientific fallback semantics.

### `solPi` Boundary

- `PiHarnessConfig.sol_pi` is **explicitly rejected** when `tool_backend` is
  `"remote"` (enforced in both Python `PiHarnessConfig` and the Pi `0.5.0`
  sidecar).
- Local `gondolin` mode retains full `sol_pi` support unchanged.

### Host-Tool And Resource Bridge In Remote Mode

Task extensions (`.mjs`) and MCP servers (`ldm_policy`, `t3`, configured user
MCP) run alongside the Pi sidecar on the control host while `read`, `write`,
`edit`, and `bash` execute inside the remote sandbox. `RemoteToolController`
and `RemoteToolHost` bridge the two boundaries transparently:

- **Pre-pull (`tool_call`)**: before non-builtin host tools run, workspace file
  inputs referenced via `artifact_path` or `designs_path` (such as
  `compile_candidate_panel`, `validate_policy_draft`, `evaluate_policy_draft`,
  and `query_surrogate`) are pulled from the remote sandbox via `read_file`
  RPC, stripping `/workspace/` and creating host parent directories as needed.
- **Post-push (`tool_result`)**: newly written or updated files under
  `.ldm-resources/` and `.web-evidence/` are pushed into the remote sandbox's
  read-only directories via `put_resource`; `compile_candidate_panel`'s
  generated `candidates.json` is pushed back to `/workspace/candidates.json`
  via `write_file` (if pushback fails, the tool call fails and invalidates that
  remote artifact path so `submit_candidates` cannot submit stale data).
- **Recovery and cleanup**: if `sync` fails, the remote sandbox is **not**
  destroyed; its `sandboxId` stays persisted in `tool_backend.json` so recovery
  can re-sync via `resumeSandboxId` before committing and calling `release`.

---

## 6. Operations: Reaping, Remote Runner, And Smoke Verification

### Dependency Preflight

`scripts/check_task_dependencies.py` is backend-aware. Under `remote_sandbox` +
`process` + `delta_cli`, it checks Node.js `>=22.15`, `harnesses/pi/dist/main.js`,
and `delta-cli` without requiring local Docker or `/dev/kvm`:

```bash
python scripts/check_task_dependencies.py \
  config/nucleobench/malinois_k562_pilot_base.yaml \
  --set args.search-method=ldm_harness_compiled \
  --set args.harness-runtime-config=/path/to/my-delta-runtime.yaml
```

### Reaping Orphan Sandboxes From A Ledger

Every `SandboxProvider` wrapped with a ledger records `create` and `kill`
events (including control-host identity) to `sandbox_ledger.jsonl`. When
`sandbox.ledger` uses the default template `"{run_dir}/sandbox_ledger.jsonl"`,
each harness pool writes its own ledger file under the campaign run directory
(for example `harness/main/sandbox_ledger.jsonl`, per-round fork/branch
directories under `harness/rounds/round_NNNN/`, and
`policy_harness/sandbox_ledger.jsonl`). If a control process is killed with
`SIGKILL` or crashes before cleanup, reap all pool ledgers under a campaign run
directory for the current host:

```bash
find /path/to/campaign_run_dir -name sandbox_ledger.jsonl -exec \
  python -m ldm_tts.sandbox reap \
    --ledger {} \
    --config /path/to/my-delta-runtime.yaml \;
```

You can also target a single pool ledger directly (`--ledger
/path/to/pool_dir/sandbox_ledger.jsonl`). Pass `--all-hosts` only when
intentionally cleaning up sandboxes originally created from a different host or
container that shares the same ledger file:

```bash
find /path/to/campaign_run_dir -name sandbox_ledger.jsonl -exec \
  python -m ldm_tts.sandbox reap \
    --ledger {} \
    --config /path/to/my-delta-runtime.yaml \
    --all-hosts \;
```

### Running Tests On Remote Compute (`scripts/remote_run.sh`)

`scripts/remote_run.sh` (wrapping `scripts/remote_run.py`) snapshots `HEAD` of
a git worktree and runs commands on either an SSH compute host (`driver: ssh`)
or a Delta cloud sandbox (`driver: delta_sandbox`). Copy
[`config/remote.example.yaml`](../config/remote.example.yaml) to
`~/.config/ldm/remote.yaml` (or pass `--remote-config FILE` / set
`LDM_REMOTE_CONFIG`):

```bash
# Run root tests on the default SSH target
./scripts/remote_run.sh --worktree . --slot my-check -- python -m pytest -q tests/

# Run a subproject test suite with its own isolated venv
./scripts/remote_run.sh --worktree . --slot my-reasyn --project tasks/reasyn -- \
  python -m pytest -q tasks/reasyn/tests

# Run a command inside a Delta cloud sandbox (auto-destroyed on exit)
./scripts/remote_run.sh --worktree . --slot my-delta --remote delta-cpu --no-venv -- \
  python3 --version

# Detach, attach, and explicitly stop a long-running Delta command
./scripts/remote_run.sh --worktree . --slot my-job --remote delta-cpu --max-life 120 --detach -- <cmd...>
./scripts/remote_run.sh --remote delta-cpu --attach <SANDBOX_ID>:<EXEC_ID> --kill-on-finish
./scripts/remote_run.sh --remote delta-cpu --stop <SANDBOX_ID>
```

### End-To-End Smoke Verification

- **Zero-Docker E2E regression** (runs by default in `pytest tests/`):

```bash
python -m pytest -v tests/test_cloud_sandbox_e2e.py
```

- **Real DockerSandbox + real Pi sidecar E2E** (requires built
  `harnesses/pi/dist/main.js` and a root-default local Docker image containing
  `python3` and `numpy`, **never** a `discovery-bench-*-agent` image):

```bash
LDM_E2E_DOCKER_SMOKE=1 LDM_SANDBOX_DOCKER_IMAGE=<local-root-python-numpy-image> \
  python -m pytest -v tests/test_cloud_sandbox_e2e.py
```

- **Configurable Delta or Docker E2E smoke script** (uses a local fake OpenAI
  Responses server or lightweight protocol-`0.5.0` driver, incurs zero LLM API
  cost, verifies 1+3 + `ldm_harness_compiled` + `PolicyInfraError` abort/resume
  + zero leaked self-created SIDs):

```bash
python scripts/smoke_cloud_sandbox.py --runtime-config /path/to/my-delta-runtime.yaml
```
