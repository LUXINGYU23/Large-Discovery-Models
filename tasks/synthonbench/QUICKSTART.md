# SynthonBench Quick Start

LDM Harness defaults to **MainHistoryForks 1+3**. Use
`--harness-research-strategy-config` with `config/research_strategies/` to
select another strategy; see the
[shared tree guide](../../docs/research-search-architecture.md).

Run every command from the repository root.

## 1. Install and Verify the Official Example

Note: `tasks/synthonbench/pyproject.toml` installs the source-pinned
`synthonbench` package directly from GitHub (`mireklzicar/synthonbench.git`),
so `uv sync` needs GitHub access or a pre-populated `uv` cache.

```bash
uv sync --locked --project tasks/synthonbench
uv run --locked --project tasks/synthonbench python -m pytest tasks/synthonbench/tests
uv run --locked --project tasks/synthonbench python scripts/run_ldm_tts.py config/synthonbench/mock.yaml
```

This deterministic run uses the bundled example space (2,048-bit Count-Morgan
proxy, 256 Nyström landmarks; override `--gp-reaction-weight` or `--gp-*` for
ablations) with no external score table or model endpoint.

## 2. Prepare the Official 1M Track

```bash
export SYNTHONBENCH_WORK_ROOT=/path/to/synthonbench-workdir
export SYNTHONBENCH_DATA_ROOT="$SYNTHONBENCH_WORK_ROOT/data"
export SYNTHONBENCH_SOURCE_ROOT="$SYNTHONBENCH_WORK_ROOT/source"
export SYNTHONBENCH_RUNS_ROOT="$SYNTHONBENCH_WORK_ROOT/runs"

uv run --locked --project tasks/synthonbench \
  python -m tasks.synthonbench.scripts.prepare_official_data \
  --data-dir "$SYNTHONBENCH_DATA_ROOT" \
  --source-dir "$SYNTHONBENCH_SOURCE_ROOT" \
  --scale 1M
```

Pass `--hf-endpoint <URL>` if your network requires an alternate Hugging Face
endpoint.

## 3. Configure Endpoint & Sandbox Backend

```bash
export LLM_BASE_URL=https://your-provider.example/v1
export LLM_MODEL_NAME=your-model
export LLM_API_KEY=your-secret
```

Direct `ldm`/`llm` use Chat Completions (default `--llm-extra-body-json` is
`{"thinking":{"type":"disabled"}}`; override with `'{}'` if unsupported).
Harness methods use the Pi Responses API and support two sandbox modes:

- **Default local Linux Gondolin** (Docker, `/dev/kvm`, QEMU, `e2fsprogs`,
  `cpio`, `lz4`):

  ```bash
  export HARNESS_CACHE_DIR=/path/to/harness-cache

  npm --prefix harnesses/pi ci
  npm --prefix harnesses/pi run build:task-guest -- --task synthonbench --cache-dir "$HARNESS_CACHE_DIR"
  npm --prefix harnesses/pi run smoke:task-guest -- --task synthonbench --cache-dir "$HARNESS_CACHE_DIR"
  docker build -f harnesses/pi/Dockerfile.pinned -t ldm-pi-harness:latest harnesses/pi

  uv run --locked --project tasks/synthonbench python scripts/run_ldm_tts.py \
    config/synthonbench/ldm_harness_surrogate_smoke.yaml \
    --set args.harness-cache-dir="$HARNESS_CACHE_DIR"
  ```

- **Cloud / Remote Sandbox** (zero-KVM local Docker or zero-Docker Delta cloud
  sandbox; requires Node.js `>=22.15` for bare `process` transport):

  ```bash
  npm --prefix harnesses/pi ci
  npm --prefix harnesses/pi run build
  ```

  Pass `--set args.harness-runtime-config=/path/to/runtime.yaml` (or set
  top-level YAML `sandbox:` / `LDM_HARNESS_RUNTIME_CONFIG`) with your clean
  image built from `tasks/synthonbench/resources/harness/image/Dockerfile`. See
  [`docs/cloud-sandbox.md`](../../docs/cloud-sandbox.md).

Configure optional MCP tools and per-tool limits with `--harness-mcp-config`,
`harness-tool-budget`, and `policy-tool-budget` (see
[`docs/research-harness.md`](../../docs/research-harness.md) and
[README.md#persistent-research-harness](README.md#persistent-research-harness)).

## 4. Check and Run the Surrogate Oracle Track

```bash
uv run --locked --project tasks/synthonbench \
  python scripts/check_task_dependencies.py \
  config/synthonbench/surrogate_1m_qualification.yaml --no-optional

uv run --locked --project tasks/synthonbench \
  python scripts/run_ldm_tts.py \
  config/synthonbench/surrogate_1m_qualification.yaml
```

Replace with `glide_1m_qualification.yaml` for Glide ligand-efficiency, or
`*_budget10000_batch16.yaml` for 10,000-call runs.

## 5. Run the Six-Method Pilot Evaluation

```bash
uv run --locked --project tasks/synthonbench python \
  scripts/run_pilot_evaluation.py config/pilot_evaluation/synthonbench.yaml --dry-run

uv run --locked --project tasks/synthonbench python \
  scripts/run_pilot_evaluation.py config/pilot_evaluation/synthonbench.yaml
```

Runs `ldm`, `ldm_harness`, `ldm_harness_compiled`, offline `bo`, `llm`, and
`harness` across 3 seeds into `$SYNTHONBENCH_RUNS_ROOT/pilot_evaluation/`. Use
`--resume` only with unchanged revision and config files.
