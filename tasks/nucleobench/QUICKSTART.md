# NucleoBench Quick Start

LDM Harness defaults to **MainHistoryForks 1+3**. Use
`--harness-research-strategy-config` with `config/research_strategies/` to
select another strategy; see the
[shared tree guide](../../docs/research-search-architecture.md).

Run every command from the repository root. Keep real source, data, model,
cache, trace, and run directories outside the clone.

## 1. Install and Verify the Task

```bash
uv sync --locked --project tasks/nucleobench

uv run --locked --project tasks/nucleobench \
  python scripts/validate_tasks.py --task nucleobench \
  --require-qualified --require-stage tiny_campaign_verified

uv run --locked --project tasks/nucleobench \
  python -m pytest tasks/nucleobench/tests

uv run --locked --project tasks/nucleobench \
  python scripts/run_ldm_tts.py config/nucleobench/mock.yaml
```

The mock campaign is deterministic and needs no official artifacts or endpoint.

## 2. Prepare a Source-Pinned Case

Install the official runtime on Linux and select external roots:

```bash
uv sync --locked --project tasks/nucleobench --extra official

export NUCLEOBENCH_WORK_ROOT=/absolute/path/to/nucleobench-work
export NUCLEOBENCH_SOURCE_ROOT="$NUCLEOBENCH_WORK_ROOT/source"
export NUCLEOBENCH_DATA_ROOT="$NUCLEOBENCH_WORK_ROOT/data"
export NUCLEOBENCH_RUNS_ROOT="$NUCLEOBENCH_WORK_ROOT/runs"
export NUCLEOBENCH_API_KEY_FILE="$NUCLEOBENCH_WORK_ROOT/secrets/api-key"
```

For Malinois or BPNet, provide the published CSV start table and official model
artifact (Enformer uses published Parquet starts and checkpoint; RiNALMo
requires an explicit digest-pinned start set):

```bash
uv run --locked --project tasks/nucleobench --extra official \
  python -m tasks.nucleobench.scripts.prepare_official_data \
  --case malinois_k562 \
  --source-dir "$NUCLEOBENCH_SOURCE_ROOT" \
  --output-dir "$NUCLEOBENCH_DATA_ROOT/malinois_k562" \
  --starts-file /external/nucleobench/start_sequences_df.csv \
  --model-artifact /external/nucleobench/malinois_artifacts.tar.gz \
  --bending-factor 1.0
```

Export the digest written into `prepared_manifest.json`:

```bash
export NUCLEOBENCH_START_SET_SHA256=<prepared-start-set-sha256>
```

## 3. Configure a Model Endpoint

```bash
export LLM_BASE_URL=https://your-provider.example/v1
export LLM_MODEL_NAME=your-model

install -d -m 700 "$(dirname "$NUCLEOBENCH_API_KEY_FILE")"
read -r -s -p 'API key: ' key_value; printf '\n'
printf '%s' "$key_value" > "$NUCLEOBENCH_API_KEY_FILE"
unset key_value
chmod 600 "$NUCLEOBENCH_API_KEY_FILE"
```

Direct proposal methods support `chat_completions` and `responses` via
`args.llm-wire-api` (committed real configs use Responses and maximum
reasoning). Harness methods use the Pi Responses sidecar. Inspect the resolved
plan without exposing secrets:

```bash
uv run --locked --project tasks/nucleobench --extra official \
  python scripts/run_ldm_tts.py \
  config/nucleobench/malinois_k562_tiny_campaign.yaml --dry-run
```

## 4. Prepare the Pi Sidecar and Sandbox Backend

Harness methods support two execution backends through `HarnessRuntime`:

- **Default local Linux Gondolin** (requires Docker, `/dev/kvm`, QEMU,
  `e2fsprogs`, `cpio`, and `lz4`):

  ```bash
  export HARNESS_CACHE_DIR="$NUCLEOBENCH_WORK_ROOT/gondolin-cache"

  npm --prefix harnesses/pi ci
  npm --prefix harnesses/pi run build:task-guest -- \
    --task nucleobench --cache-dir "$HARNESS_CACHE_DIR"
  npm --prefix harnesses/pi run smoke:task-guest -- \
    --task nucleobench --cache-dir "$HARNESS_CACHE_DIR"

  docker build -f harnesses/pi/Dockerfile.pinned -t ldm-pi-harness:latest harnesses/pi
  ```

- **Cloud / Remote Sandbox** (zero-KVM local Docker or zero-Docker Delta cloud
  sandbox; requires Node.js `>=22.15` for bare `process` transport):

  ```bash
  npm --prefix harnesses/pi ci
  npm --prefix harnesses/pi run build
  ```

  Copy `config/sandbox/delta.example.yaml` (or `docker.example.yaml`) outside
  Git, map your clean image built from
  `tasks/nucleobench/resources/harness/image/Dockerfile` under
  `sandbox.images.<provider>.nucleobench`, and pass
  `--set args.harness-runtime-config=/path/to/runtime.yaml` (or set top-level
  YAML `sandbox:` / `LDM_HARNESS_RUNTIME_CONFIG`). See
  [`docs/cloud-sandbox.md`](../../docs/cloud-sandbox.md).

Optional Harness knobs:

- `args.harness-mcp-config`, `args.harness-tool-budget`, and
  `args.policy-tool-budget` (see
  [`docs/research-harness.md`](../../docs/research-harness.md)).
- `args.harness-sol-pi-config=/absolute/path/to/sol-pi.json` (local Gondolin
  mode only; rejected in remote sandbox mode — see
  [`harnesses/pi/README.md#sol-pi`](../../harnesses/pi/README.md#sol-pi)).
- `args.llm-extra-body-json` for provider-specific options (e.g.,
  `{"tool_choice": "auto"}` if a provider disallows forced tool use).
- `args.harness-surrogate-query=true` to enable read-only baseline GP queries
  via `query_surrogate`.

Candidate roles load four task-local Skills on demand from
`resources/harness/skills/`; see
[README.md#persistent-research-harness](README.md#persistent-research-harness).

## 5. Run the Qualified Tiny Campaign

```bash
CUDA_VISIBLE_DEVICES='' \
uv run --locked --project tasks/nucleobench --extra official \
  python scripts/check_task_dependencies.py \
  config/nucleobench/malinois_k562_tiny_campaign.yaml

CUDA_VISIBLE_DEVICES='' \
uv run --locked --project tasks/nucleobench --extra official \
  python scripts/run_ldm_tts.py \
  config/nucleobench/malinois_k562_tiny_campaign.yaml
```

Malinois uses its official CPU path; Enformer uses CUDA when available and
defaults to `args.oracle-batch-size=4` independently of
`args.evaluations-per-round`.

## 6. Run the Six-Method Pilot Evaluation

```bash
uv run --locked --project tasks/nucleobench --extra official \
  python scripts/run_pilot_evaluation.py \
  config/pilot_evaluation/nucleobench.yaml --dry-run

uv run --locked --project tasks/nucleobench --extra official \
  python scripts/run_pilot_evaluation.py \
  config/pilot_evaluation/nucleobench.yaml
```

Compares `ldm`, `ldm_harness`, `ldm_harness_compiled`, `bo`, `llm`, and
`harness` across 3 seeds, 1 shared init round + 11 active rounds (`B=16`, 64 LDM
proposal occurrences). Results write under
`$NUCLEOBENCH_RUNS_ROOT/pilot_evaluation/`. Use `--resume` only with unchanged
revision, prepared inputs, model, and config. To test multi-round feedback
quickly, run a separately named tiny campaign with `args.iterations=3`.

## 7. Official Wall-Time Run

```bash
uv run --locked --project tasks/nucleobench --extra official \
  python scripts/run_ldm_tts.py \
  config/nucleobench/malinois_k562_official_base.yaml --dry-run

uv run --locked --project tasks/nucleobench --extra official \
  python scripts/run_ldm_tts.py \
  config/nucleobench/malinois_k562_official_base.yaml
```

Example override for eight independent `comprehensive_research` sessions with
compiled policy:

```bash
uv run --locked --project tasks/nucleobench --extra official \
  python scripts/run_ldm_tts.py \
  config/nucleobench/malinois_k562_official_base.yaml --dry-run \
  --set args.search-method=ldm_harness_compiled \
  --set args.proposal-mode=none \
  --set 'args.harness-profile=["comprehensive_research","comprehensive_research","comprehensive_research","comprehensive_research","comprehensive_research","comprehensive_research","comprehensive_research","comprehensive_research"]' \
  --set args.harness-unique-candidates=true \
  --set args.harness-candidates-per-session=32 \
  --set args.harness-research-strategy-config=config/research_strategies/independent.json \
  --set args.proposal-samples=256 \
  --set args.bo-pool-size=176 \
  --set args.evaluations-per-round=128 \
  --set args.campaign-index=42 \
  --set args.start-index=0
```

Use `result.json.wall_time_result` for the strict wall-time score. For an
interrupted campaign, pass `args.resume-from=<campaign-directory>` (deducts
prior elapsed runtime and labels results as `cumulative_runtime`, not
uninterrupted official runs).
