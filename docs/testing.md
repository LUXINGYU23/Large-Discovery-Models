# Testing And Coverage

Validate task registration and adapter layouts before running test lanes:

```bash
uv sync --locked --group dev
uv run --locked python scripts/validate_tasks.py
```

The repository isolates test lanes across three environment tiers so core code
stays dependency-light:

- **Root (`pyproject.toml`, Python `>=3.10,<3.13`)**: core dependencies
  (`numpy`, `pyyaml`); remote runner `./scripts/remote_run.sh`.
- **RL subproject (`rl/pyproject.toml`, Python `>=3.12,<3.13`)**: editable
  dependency on root package plus optional `--extra s3` (generic S3-compatible
  storage) and `--extra postgres` (PostgreSQL index/queue); remote runner
  `./rl/scripts/remote_run.sh` (thin wrapper delegating to root
  `scripts/remote_run.sh` with `--remote h20-rl --project rl --workdir rl`).
- **Task packages (`tasks/<task>/pyproject.toml`)**: isolated domain dependency
  stacks.

All coverage lanes use `pytest-cov` and enforce a **minimum 80% branch
coverage** on their core packages.

## Shared And NanoGPT Core

```bash
uv run --locked python -m pytest
uv run --locked python -m pytest tests tasks/nanogpt/tests \
  --cov --cov-config=.coveragerc --cov-report=term-missing
```

`.coveragerc` measures branch coverage across `ldm_tts` and the dependency-free
NanoGPT engine, search methods, mock trainer, and single-search wrapper (GPU
training and external clients stay verified in their own lanes).

## Pi Tasks, Cloud Sandbox, And Shared Recovery

Node.js `>=22.15` is required for `harnesses/pi` and task `.mjs` extension
tests. In an environment with the six Pi tasks' test dependencies:

```bash
python -m pytest tests tasks/nucleobench/tests tasks/iron_mind/tests \
  tasks/synthonbench/tests tasks/reasyn/tests tasks/atomworld/tests \
  tasks/alphabench/tests
npm --prefix harnesses/pi ci
npm --prefix harnesses/pi run build
npm --prefix harnesses/pi test
npm --prefix harnesses/pi run typecheck -- --noUnusedLocals --noUnusedParameters
```

- **Zero-Docker cloud sandbox E2E** (`tests/test_cloud_sandbox_e2e.py`, runs by
  default in `pytest tests/`): verifies NucleoBench `sequence_context.mjs` +
  `compile_candidate_panel`, 1+3 fork inheritance of `.ldm-resources/` and
  `.web-evidence/`, `SandboxPolicyExecutor` executing `policy_runner.py`,
  `PolicyInfraError` / `HarnessInfraError` abort-and-resume, local Gondolin
  zero-regression, `RemoteToolHost` fast-path vs `bash` cancel passthrough, and
  an `importorskip("ldm_rl")` cross-package alias/`resolve_layout` check.
- **Opt-in real Docker + Pi sidecar E2E** (never use a `discovery-bench-*-agent`
  image):
  ```bash
  LDM_E2E_DOCKER_SMOKE=1 LDM_SANDBOX_DOCKER_IMAGE=<local-root-python-numpy-image> \
    python -m pytest -v tests/test_cloud_sandbox_e2e.py
  ```
- **Zero-cost Delta or Docker runtime smoke** (no paid LLM calls):
  ```bash
  python scripts/smoke_cloud_sandbox.py --runtime-config /path/to/runtime.yaml
  ```
- **Shared tree, engine, and Pi protocol tests**:
  `tests/test_research_task_adapters.py`, shared engine recovery tests, and Pi
  fixture-server tests cover 1+3 trees, batch/receipt persistence, unknown-result
  pauses, native compaction (`low` reasoning), submission repair, and timeouts
  without calling paid providers or qualifying benchmark scores.
- **AlphaBench native & guest tests**: set `ALPHABENCH_SOURCE_ROOT` for native
  algorithm tests. For local Gondolin guest tests (`tasks/alphabench/tests/`
  `test_harness_mcp.py`, `test_harness_guest.py`, `test_policy.py`), set
  `ALPHABENCH_T3_SIDECAR_IMAGE` after building the task guest under
  `$ALPHABENCH_RUNTIME_ROOT/cache` (requires KVM for local Gondolin;
  `remote_sandbox` mode does not require KVM). Report missing external assets
  separately from mock passes.

## RL Control Plane (`rl/`)

Running the full `rl/tests/` suite in a fresh snapshot requires installing and
building Node.js (`>=22.15`) dependencies for both `harnesses/pi` and
`rl/tools/pi_normalize` inside that snapshot, plus `discovery_suite` on
`PYTHONPATH` (injected via target `extra_pythonpath` on `h20-rl`, required for
collection of tests such as `rl/tests/test_reward_qei.py`).

`rl/tests/test_unified_architecture.py` asserts strict `sys.modules` identity
between `ldm_rl.sandbox.*` and `ldm_tts.sandbox.*`, transparent cross-package
monkeypatching, zero duplicate remote runner or sidecar Dockerfiles, repository
exclusion invariants, and `ldm_rl.sandbox.config.resolve_layout()` compatibility
with `ldm_tts.sandbox.layout.TaskLayout`. See the
[RL testing guide](../rl/docs/dev/testing.md) for scripted upstreams, fault
injection, wire replay, and Docker/cloud smoke lanes.

## Remote Execution (`scripts/remote_run.sh` & `rl/scripts/remote_run.sh`)

Run heavy test suites on a remote SSH host (`driver: ssh`) or Delta cloud
sandbox (`driver: delta_sandbox`) without running heavy workloads locally.
Configure targets outside Git from
[`config/remote.example.yaml`](../config/remote.example.yaml) (root, Python
3.11) and [`rl/config/remote.example.yaml`](../rl/config/remote.example.yaml)
(`h20-rl`, Python 3.12). The two templates are **not interchangeable**: if you
use a single `~/.config/ldm/remote.yaml`, merge both targets while keeping
`default` on the root target, or keep separate files with `--remote-config FILE`
/ `LDM_REMOTE_CONFIG`.

```bash
# Root core suite with branch coverage (Python 3.11)
./scripts/remote_run.sh --worktree . --slot my-core -- \
  python -m pytest -q --cov=ldm_tts --cov-branch --cov-fail-under=80 tests/

# Full RL suite on h20-rl (Python 3.12 + [s3] extra + same-snapshot Node build)
./rl/scripts/remote_run.sh --worktree . --slot my-rl --extra s3 -- bash -lc '
  set -euo pipefail
  npm --prefix ../harnesses/pi ci --no-audit --no-fund
  npm --prefix ../harnesses/pi run build
  npm --prefix tools/pi_normalize ci --no-audit --no-fund
  python -m pytest -q tests/
'

# Cross-package architecture + shared cloud sandbox E2E under Python 3.12
./rl/scripts/remote_run.sh --worktree . --slot my-unified --extra s3 -- \
  python -m pytest -v tests/test_unified_architecture.py ../tests/test_cloud_sandbox_e2e.py

# Isolated task subproject suite
./scripts/remote_run.sh --worktree . --slot my-reasyn --project tasks/reasyn -- \
  python -m pytest -q tasks/reasyn/tests

# Ephemeral Delta cloud sandbox check (auto-destroyed on exit)
./scripts/remote_run.sh --worktree . --slot my-delta --remote delta-cpu --no-venv -- \
  python3 --version
```

`scripts/remote_run.py` automatically exports both `LDM_PILOT_EVALUATION_COMMIT`
and `LDM_RL_COMMIT` for `.git`-free snapshots, supports `--project`, `--workdir`,
and repeatable `--extra` flags for `uv sync`, and adds `<snapshot>/<project>/src`
plus target `extra_pythonpath` entries to `PYTHONPATH`. When running outside
`remote_run.sh`, use an isolated copy, a short `TMPDIR` for Unix sockets,
distinct image tags, and explicit `LDM_PILOT_EVALUATION_COMMIT`, and never alter
an archived experiment's identity or checkpoint. See
[Cloud Sandbox And Unified Harness Runtime](cloud-sandbox.md) for detach/attach
and reaping operations.

## Antibody And Small Molecule

Both tasks maintain their own locked environments and 80% branch-coverage gates:

```bash
# Antibody (core/ldm branch coverage >= 80%; imports PyTorch)
uv sync --locked --project tasks/antibody --group dev
(cd tasks/antibody && uv run --locked --group dev python -m pytest \
  --cov --cov-config=.coveragerc --cov-report=term-missing)

# Small molecule (unit-testable core & adapters >= 80%; prefer standalone CPython over Anaconda on macOS)
uv sync --locked --project tasks/small_molecule --group dev
uv run --locked --project tasks/small_molecule python -m pytest tasks/small_molecule/tests
(cd tasks/small_molecule && uv run --locked --group dev python -m pytest \
  --cov --cov-config=.coveragerc --cov-report=term-missing)
```

Real ReaSyn, Vina, activity-model, and GPU integration tests stay skipped unless
their documented environment variables and external assets are provided; unit
tests mock those boundaries and run cleanly without the external G12D joblib
binary.
