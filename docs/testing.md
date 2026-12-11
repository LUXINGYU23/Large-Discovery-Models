# Testing And Coverage

Validate task registration and conventional adapter layouts before running the
separate test lanes:

```bash
uv sync --locked --group dev
uv run --locked python scripts/validate_tasks.py
```

The repository has separate test lanes because the root package, the `rl/`
control plane, and the task packages use different Python and scientific
dependency stacks:

- **Root repository (`pyproject.toml`)**: Python `>=3.10,<3.13` with
  lightweight core dependencies (`numpy`, `pyyaml`); remote runner
  `./scripts/remote_run.sh`.
- **RL subproject (`rl/pyproject.toml`)**: Python `>=3.12,<3.13` depending on
  the root package via an editable path dependency, with optional extras
  (`--extra s3` for generic S3-compatible storage and `--extra postgres` for
  PostgreSQL index/queue); remote runner `./rl/scripts/remote_run.sh` (a thin
  wrapper delegating to root `scripts/remote_run.sh` with
  `--remote h20-rl --project rl --workdir rl` by default).
- **Task packages (`tasks/<task>/pyproject.toml`)**: isolated task-specific
  scientific environments.

Coverage commands use `pytest-cov`. It is declared by the root and each
task-specific development group.

## Shared and NanoGPT Core

From the repository root:

```bash
uv run --locked python -m pytest
uv run --locked python -m pytest tests tasks/nanogpt/tests \
  --cov --cov-config=.coveragerc --cov-report=term-missing
```

The coverage command measures branch coverage for the shared `ldm_tts`
package and the dependency-free NanoGPT search engine, search methods, mock
trainer, and single-search wrapper. `.coveragerc` enforces a minimum total of
80%. GPU training code, remote model clients, and domain adapters are verified
in their package environments instead of being counted as uncovered core code.

## Pi tasks, cloud sandbox, and shared recovery

Use the task environments for their scientific dependencies. Node.js `>=22.15`
is required for the Pi sidecar (`harnesses/pi`) and task `.mjs` extension tests.
In an environment containing the six tasks' test dependencies, run from the
repository root:

```bash
python -m pytest tests tasks/nucleobench/tests tasks/iron_mind/tests \
  tasks/synthonbench/tests tasks/reasyn/tests tasks/atomworld/tests \
  tasks/alphabench/tests
npm --prefix harnesses/pi ci
npm --prefix harnesses/pi run build
npm --prefix harnesses/pi test
npm --prefix harnesses/pi run typecheck -- --noUnusedLocals --noUnusedParameters
```

`tests/test_cloud_sandbox_e2e.py` provides permanent zero-Docker end-to-end
regression tests (real NucleoBench `sequence_context.mjs` + `compile_candidate_panel`,
1+3 fork inheritance of `.ldm-resources/` and `.web-evidence/`,
`SandboxPolicyExecutor` executing real `harnesses/pi/policy_runner.py`,
`PolicyInfraError` / `HarnessInfraError` abort-and-resume, local Gondolin
zero-regression checks, `RemoteToolHost` short-RPC fast-path vs `bash` cancel
passthrough, and an `importorskip("ldm_rl")` cross-package identity and
`resolve_layout` compatibility check) plus an opt-in real `DockerSandbox` +
real Pi sidecar test gated by `LDM_E2E_DOCKER_SMOKE=1` and
`LDM_SANDBOX_DOCKER_IMAGE`:

```bash
LDM_E2E_DOCKER_SMOKE=1 LDM_SANDBOX_DOCKER_IMAGE=<local-root-python-numpy-image> \
  python -m pytest -v tests/test_cloud_sandbox_e2e.py
```

To smoke-test a real Delta cloud sandbox or local Docker runtime config end to
end without calling a paid LLM API, run:

```bash
python scripts/smoke_cloud_sandbox.py --runtime-config /path/to/runtime.yaml
```

`tests/test_research_task_adapters.py` exercises task factories and default main-history 1+3
trees with synthetic Harness responses. Shared engine tests cover single and
batch result persistence, unknown-result pauses, failure replenishment and
completed replay. Task recovery tests verify receipt and checkpoint fault
windows, scientific budgets, private feedback and attribution. These tests do
not call a paid provider or qualify official benchmark scores.

Pi tests exercise the actual provider proxy against a local fixture server,
including research parameter overrides and native compaction's low reasoning
and output budget. Submission repair, partial commits, identity tampering,
timeouts and length-stop are tested in their owning modules.

For AlphaBench integration, set `ALPHABENCH_SOURCE_ROOT` to the pinned source
checkout to enable native algorithm tests. For local Gondolin guest tests, set
`ALPHABENCH_T3_SIDECAR_IMAGE` to an immutable built image only after building
the matching task guest in `$ALPHABENCH_RUNTIME_ROOT/cache` (local Gondolin
guest tests require KVM; `remote_sandbox` mode does not require KVM). Then run
`test_harness_mcp.py`, `test_harness_guest.py` and `test_policy.py` under
`tasks/alphabench/tests`. A sidecar image alone supports MCP and policy artifact
execution but does not satisfy local Gondolin tests that initialize Pi sessions.
Missing guest, upstream or real-model assets must be reported separately from
mock test passes.

## RL Control Plane (`rl/`)

The [`rl/`](../rl/README.md) subproject uses Python `>=3.12,<3.13`
([`rl/pyproject.toml`](../rl/pyproject.toml)) and shares the repository's
single `ldm_tts/sandbox/` primitive layer, root `harnesses/pi/` (`0.5.0`)
sidecar, and root `scripts/remote_run.py` runner. Running the full `rl/tests/`
suite in a fresh snapshot requires installing/building Node.js dependencies for
both `harnesses/pi` and `rl/tools/pi_normalize` inside that snapshot, plus
`discovery_suite` on `PYTHONPATH` (injected via `extra_pythonpath` on `h20-rl`
for full test collection such as `rl/tests/test_reward_qei.py`):

```bash
# Run the full RL suite on the configured RL compute host (Python 3.12 + [s3] extra)
./rl/scripts/remote_run.sh --worktree . --slot my-rl --extra s3 -- bash -lc '
  set -euo pipefail
  npm --prefix ../harnesses/pi ci --no-audit --no-fund
  npm --prefix ../harnesses/pi run build
  npm --prefix tools/pi_normalize ci --no-audit --no-fund
  python -m pytest -q tests/
'

# Cross-package architecture invariants + shared cloud sandbox E2E under Python 3.12
./rl/scripts/remote_run.sh --worktree . --slot my-unified --extra s3 -- \
  python -m pytest -v tests/test_unified_architecture.py ../tests/test_cloud_sandbox_e2e.py
```

`rl/tests/test_unified_architecture.py` asserts strict `sys.modules` module and
symbol identity between `ldm_rl.sandbox.*` and `ldm_tts.sandbox.*`, transparent
monkeypatching across packages, zero duplicate remote runner or sidecar
Dockerfiles, repository exclusion invariants, and lossless
`ldm_rl.sandbox.config.resolve_layout()` compatibility with
`ldm_tts.sandbox.layout.TaskLayout`. See the [RL testing guide](../rl/docs/dev/testing.md)
for scripted upstreams, fault injection, wire replay, and real-Docker / cloud
smoke lanes.

### Remote Test Execution (`scripts/remote_run.sh` & `rl/scripts/remote_run.sh`)

To execute tests on a remote SSH compute host or inside a Delta cloud sandbox
without running heavy workloads locally, configure remote targets outside Git.
Note that [`config/remote.example.yaml`](../config/remote.example.yaml) and
[`rl/config/remote.example.yaml`](../rl/config/remote.example.yaml) are **not
interchangeable**: if you use a single shared `~/.config/ldm/remote.yaml`,
merge both the root target (e.g. `h20` / `ssh-host`, Python 3.11) and the RL
target (`h20-rl`, Python 3.12) while keeping `default` on the root target (e.g.
`default: h20`), or keep them in separate files and pass `--remote-config FILE`
/ set `LDM_REMOTE_CONFIG`. Full `rl/tests/` collection requires
`discovery_suite` via `extra_pythonpath` and same-snapshot Node setup:

```bash
./scripts/remote_run.sh --worktree . --slot my-slot -- \
  python -m pytest -q --cov=ldm_tts --cov-branch --cov-fail-under=80 tests/
./rl/scripts/remote_run.sh --worktree . --slot my-rl-slot --extra s3 -- bash -lc '
  set -euo pipefail
  npm --prefix ../harnesses/pi ci --no-audit --no-fund
  npm --prefix ../harnesses/pi run build
  npm --prefix tools/pi_normalize ci --no-audit --no-fund
  python -m pytest -q tests/
'
./scripts/remote_run.sh --worktree . --slot my-reasyn --project tasks/reasyn -- \
  python -m pytest -q tasks/reasyn/tests
./scripts/remote_run.sh --worktree . --slot my-delta --remote delta-cpu --no-venv -- \
  python3 --version
```

`scripts/remote_run.py` automatically injects both `LDM_PILOT_EVALUATION_COMMIT`
and `LDM_RL_COMMIT` for archived snapshots without `.git`, supports `--project`,
`--workdir`, and repeatable `--extra` flags for `uv sync`, and adds
`<snapshot>/<project>/src` plus target `extra_pythonpath` entries to
`PYTHONPATH`. When running manually outside `remote_run.sh`, use an isolated
copy, a short `TMPDIR` for Unix sockets, distinct image tags, and explicit
`LDM_PILOT_EVALUATION_COMMIT`. Never change an old experiment's identity or
checkpoint to test a new implementation. See
[Cloud Sandbox And Unified Harness Runtime](cloud-sandbox.md) for full details.

## Antibody

Use the locked antibody environment documented in
`tasks/antibody/pyproject.toml`, then run:

```bash
uv sync --locked --project tasks/antibody --group dev
cd tasks/antibody
uv run --locked --group dev python -m pytest
uv run --locked --group dev python -m pytest \
  --cov --cov-config=.coveragerc --cov-report=term-missing
```

The acquisition search tests import PyTorch, which is a declared runtime
dependency of the antibody package. The coverage configuration measures all
of `core/ldm` with branch coverage and enforces a minimum total of 80%.

## Small Molecule

Install the package's scientific dependencies and run its suite from the
repository root. Prefer a standalone CPython rather than an Anaconda base
interpreter; some Anaconda macOS installations crash in the native `readline`
module before pytest collection begins.

```bash
uv sync --locked --project tasks/small_molecule --group dev
uv run --locked --project tasks/small_molecule \
  python -m pytest tasks/small_molecule/tests
cd tasks/small_molecule
uv run --locked --group dev python -m pytest \
  --cov --cov-config=.coveragerc --cov-report=term-missing
```

The small-molecule coverage configuration measures the unit-testable algorithm
core and service adapters with branch coverage and enforces a minimum total of
80%. It excludes the activity-model training script, docking implementation,
ReaSyn analogue client, dependency preflight, and top-level workflow. Those
operational boundaries are exercised by the mock workflow and opt-in real
integration lanes instead of being counted as uncovered unit-testable code.

The real ReaSyn, Vina, model-service, and GPU integration tests remain skipped
unless their documented environment variables and external assets are
available. Unit tests mock those process and service boundaries.
