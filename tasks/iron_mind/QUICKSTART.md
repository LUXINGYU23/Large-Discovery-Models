# Iron Mind: First Run Guide

LDM Harness defaults to **MainHistoryForks 1+3**. Use
`--harness-research-strategy-config` with `config/research_strategies/` to
select another strategy; see the
[shared tree guide](../../docs/research-search-architecture.md).

Run every command from the repository root.

## 1. Install and Verify the Mock Campaign

```bash
uv sync --locked --project tasks/iron_mind
uv run --locked --project tasks/iron_mind python -m pytest tasks/iron_mind/tests
uv run --locked --project tasks/iron_mind python scripts/run_ldm_tts.py config/iron_mind/mock.yaml
```

The mock path needs no external data, GPU, or model endpoint.

## 2. Configure a Model Endpoint

Direct runs use an OpenAI-compatible Chat Completions endpoint; Harness runs use
the Responses API:

```bash
export LLM_BASE_URL=https://your-model-host.example/v1
export LLM_MODEL_NAME=your-served-model
export LLM_API_KEY=your-api-key
```

Direct sampling can omit `LLM_API_KEY` for unauthenticated local endpoints.
Harness requires a non-empty key (`EMPTY` only if the endpoint skips auth).

## 3. Prepare the Source-Pinned Data

```bash
export IRON_MIND_WORK_ROOT=/absolute/path/to/iron-mind-work
export IRON_MIND_DATA_ROOT="$IRON_MIND_WORK_ROOT/data/official-complete"
export IRON_MIND_RUNS_ROOT="$IRON_MIND_WORK_ROOT/runs"
mkdir -p "$IRON_MIND_WORK_ROOT/sources" "$IRON_MIND_RUNS_ROOT"

git clone https://github.com/gomesgroup/iron-mind-public "$IRON_MIND_WORK_ROOT/sources/iron-mind-public"
git -C "$IRON_MIND_WORK_ROOT/sources/iron-mind-public" checkout 476c555e45e2556e2ee4b24c726e774c2bfb7762
git clone https://github.com/gomesgroup/olympus "$IRON_MIND_WORK_ROOT/sources/olympus"
git -C "$IRON_MIND_WORK_ROOT/sources/olympus" checkout 7b4bb35c04eb31dc57a8e46cc79a9cab71dee06d

uv run --locked --project tasks/iron_mind python \
  tasks/iron_mind/scripts/prepare_official_data.py \
  --iron-mind-checkout "$IRON_MIND_WORK_ROOT/sources/iron-mind-public" \
  --olympus-checkout "$IRON_MIND_WORK_ROOT/sources/olympus" \
  --output "$IRON_MIND_DATA_ROOT"
```

## 4. Run One Real Round

```bash
uv run --locked --project tasks/iron_mind python \
  scripts/check_task_dependencies.py config/iron_mind/real_smoke.yaml --no-optional
uv run --locked --project tasks/iron_mind python \
  scripts/run_ldm_tts.py config/iron_mind/real_smoke.yaml
```

Writes below `$IRON_MIND_RUNS_ROOT/smoke/` (64 independent requests, 32-item BO
pool, 1 oracle evaluation). Useful overrides:

- Baseline prompt ablation: `config/iron_mind/prompt_baseline_smoke.yaml` or
  `--set contract_profile=ldm_prompt_baseline_20 --set args.prompt-policy=baseline_v1`.
- Optional JSON mode / custom request body: `--set args.llm-json-mode=true`,
  `--set 'args.llm-extra-body-json={"thinking":{"type":"disabled"}}'` (or `{}`).
- Scale internal search (`M > K`): `--set args.proposal-samples=<M> --set args.bo-pool-size=<K>`.

## 5. Verify the Harness Backend

Harness runs support both local Linux Gondolin and unified remote/cloud
sandboxes:

- **Default local Linux Gondolin** (Docker, `/dev/kvm`, QEMU, `e2fsprogs`,
  `cpio`, `lz4`):

  ```bash
  export HARNESS_CACHE_DIR=/path/to/harness-cache

  npm --prefix harnesses/pi ci
  npm --prefix harnesses/pi run build:task-guest -- --task iron_mind --cache-dir "$HARNESS_CACHE_DIR"
  npm --prefix harnesses/pi run smoke:task-guest -- --task iron_mind --cache-dir "$HARNESS_CACHE_DIR"
  docker build -f harnesses/pi/Dockerfile.pinned -t ldm-pi-harness:latest harnesses/pi

  uv run --locked --project tasks/iron_mind python \
    scripts/check_task_dependencies.py config/iron_mind/ldm_harness_smoke.yaml --no-optional \
    --set args.harness-cache-dir="$HARNESS_CACHE_DIR"
  uv run --locked --project tasks/iron_mind python \
    scripts/run_ldm_tts.py config/iron_mind/ldm_harness_smoke.yaml \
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
  image built from `tasks/iron_mind/resources/harness/image/Dockerfile`. See
  [`docs/cloud-sandbox.md`](../../docs/cloud-sandbox.md).

Use `--set args.harness-api-key-file=/absolute/path/to/key` for file-backed
keys, `--set args.harness-mcp-config=/absolute/path/to/mcp.yaml` for allowlisted
MCP tools, and `harness-tool-budget` / `policy-tool-budget` for per-tool limits
(see [`docs/research-harness.md`](../../docs/research-harness.md) and
[README.md#persistent-research-harness](README.md#persistent-research-harness)).

## 6. Run the Six-Method Pilot Evaluation

```bash
uv run --locked --project tasks/iron_mind python \
  scripts/run_pilot_evaluation.py config/pilot_evaluation/iron_mind.yaml --dry-run
uv run --locked --project tasks/iron_mind python \
  scripts/run_pilot_evaluation.py config/pilot_evaluation/iron_mind.yaml
```

Runs `ldm`, `ldm_harness`, `ldm_harness_compiled`, offline `bo`, `llm`, and
`harness` into `$IRON_MIND_RUNS_ROOT/pilot_evaluation/`. Use `--resume` only
when repository revision and configs are unchanged.
