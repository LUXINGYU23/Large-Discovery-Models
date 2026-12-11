# LDM-TTS Agent Execution Guide

Operational contract for coding agents inspecting, testing, or running this
repository. Humans should start with the [project README](../README.md);
task-specific details live in each `tasks/<task>/{README,QUICKSTART}.md`.

## 1. Non-Negotiable Rules

1. Run commands from the repository root unless a task guide says otherwise.
2. Inspect `git status --short` before editing and preserve unrelated changes.
3. Never commit API keys, credential JSON, tokens, real cloud image names, or
   private endpoint URLs.
4. Keep provider credentials in environment variables—never in YAML, `--set`,
   CLI args, logs, summaries, or plots.
5. Progress in order: **mock -> dry-run -> dependency preflight -> tiny real
   check -> authorized full campaign**.
6. Treat real evaluator outputs as computational scores/predictions, not wet-lab
   measurements, and never silently replace real evaluators with mocks.
7. Never retry an expensive remote submission whose status is unknown; inspect
   persisted receipts/status first.
8. Keep generated runs under ignored `runs/` paths; never commit generated
   runs, caches, plots, or large binary artifacts.
9. Never report success while a run is still in progress: verify terminal
   status, completed iteration/evaluation counts, finite objectives, and
   acquisition metadata.

## 2. Repository Contract

The shared entry point dispatches manifest-registered tasks (`task.json`) to
`tasks.<task_id>.ldm_task.procedure:main`:

```bash
python scripts/run_ldm_tts.py <config.yaml> [--dry-run] [--set path=value ...]
```

- Task-specific logic belongs in `tasks/<task>/core/`.
- Shared search, acquisition, parsing, contracts, harness runtime, and the
  single repository-wide sandbox layer (`ldm_tts/sandbox/`) belong in `ldm_tts/`.
- The RL control plane lives in [`rl/`](../rl/README.md) (`ldm_rl`, Python
  `>=3.12,<3.13`) and directly reuses `ldm_tts/sandbox/` (via `sys.modules`
  aliases), root `harnesses/pi/` (`0.5.0`), and root `scripts/remote_run.py`
  (via `rl/scripts/remote_run.sh`). Never duplicate these shared layers.

## 3. First Inspection And Mock Gate

```bash
git status --short
uv run --locked python scripts/validate_tasks.py
uv run --locked python scripts/run_ldm_tts.py --list
uv run --locked python scripts/run_ldm_tts.py config/suites/mock_all.yaml --dry-run
```

Read [`tasks/README.md`](../tasks/README.md) plus only the `README.md` and
`QUICKSTART.md` for the target task. Before any real evaluator run, verify the
task's isolated environment and mock path (never claim mock results as real
scientific results):

```bash
uv sync --locked --project tasks/nanogpt
uv run --locked --project tasks/nanogpt \
  python scripts/run_ldm_tts.py config/nanogpt/mock_best_of_n.yaml

CUDA_VISIBLE_DEVICES='' uv run --locked --project tasks/small_molecule \
  python scripts/run_ldm_tts.py config/small_molecule/mock_m1_stratified_oversample.yaml

CUDA_VISIBLE_DEVICES='' uv run --locked --project tasks/antibody \
  python scripts/run_ldm_tts.py config/antibody/mock_ei.yaml
```

## 4. Environment, Secrets, And Real-Run Gate

Classic direct-proposal tasks (`nanogpt`, `small_molecule`, `antibody`, etc.)
accept OpenAI-compatible Chat Completions provider variables (`LLM_BASE_URL`
must be the API root ending in `/v1`, not `/chat/completions`; `nanogpt` also
accepts `TTS_LLM_URL`, `TTS_LLM_MODEL`, `TTS_LLM_API_KEY`):

```bash
export LLM_BASE_URL=https://your-model-host.example/v1
export LLM_MODEL_NAME=your-served-model
export LLM_API_KEY=your-secret
```

When loading a protected JSON credential file (`url`, `model`, `key`), read it
into the environment outside Git without ever printing the key, and confirm
committed YAML configs keep provider fields `null`. Note that endpoint and
credential conventions vary by task: `reasyn`, `atomworld`, and the Pi sidecar
(`0.5.0`) default to OpenAI Responses, while `alphabench` accepts
`DEEPSEEK_API_KEY` or a credential file (`tasks/alphabench/core/workflow.py`)
and `rl/` reads `providers.yaml`. Always check the target task's `README.md` /
`QUICKSTART.md`.

Before launching any real run for an exact config and override set:

1. Run `scripts/check_task_dependencies.py <config.yaml> [--set ...]` (add
   `--no-optional` when skipping unused optional stacks such as ReaSyn in
   direct-only small-molecule runs).
2. Run `scripts/run_ldm_tts.py <config.yaml> --dry-run [--set ...]` and verify
   resolved mode, evaluator paths, budget, output dir, CUDA visibility, and
   zero leaked secrets.
3. For `small_molecule`, obtain the external KRAS G12D model binary outside Git
   and verify its SHA-256 against
   [`tasks/small_molecule/resources/models/best_g12d_model_metadata.json`](../tasks/small_molecule/resources/models/best_g12d_model_metadata.json)
   (see [`tasks/small_molecule/resources/models/README.md`](../tasks/small_molecule/resources/models/README.md)),
   then pass `G12D=/trusted/path/best_g12d_model.joblib` and `VINA_BIN=/path/to/vina`.
4. Run one tiny real evaluation from the task's `QUICKSTART.md`, inspect its
   persisted objective and terminal status, and only then launch a full budget.

## 5. Reference Task Artifacts And Completion Checks

| Task group | Primary artifacts | Mandatory completion checks |
| --- | --- | --- |
| Pi Harness tasks (`nucleobench`, `iron_mind`, `synthonbench`, `reasyn`, `atomworld`, `alphabench`) | `campaign.json`, `events.jsonl`, `checkpoint.json`, `summary.json`, `result.json`, `harness_provenance.json`, `harness/`, `policy_harness/` | Terminal status `completed`, exact expected evaluation count, valid `harness_provenance.json` pool manifests, finite objectives, no unrecorded missing usage. |
| `antibody` | `results.csv`, `llm_acq_decisions.jsonl`, `config.json` | Exact row count matching budget; first `n_init` decisions without acquisition; later decisions `used=true`; finite monotone non-increasing `BestValue` (`fallback-random=true` recommended). |
| `small_molecule` | `history.json`, `rounds.jsonl`, `summary.json`, `vina_cache/` | `history_size` equals `budget` (initializations + optimization evaluations; `round_count` counts optimization rounds excluding initialization); contiguous round indices; finite Vina/activity scores; monotone non-decreasing hypervolume. |
| `nanogpt` | `model_based_buffer.jsonl`, `model_based.log`, `summary.json`, state dirs | Launcher exit 0 and status `completed`; contiguous outer iterations; expected `surrogate_mode`; failed evaluations recorded explicitly and excluded from GP fitting. |

See each task's `QUICKSTART.md` for full real-campaign launch flags and
`config/pilot_evaluation/` for fixed-budget multi-method comparisons
([Pilot evaluation](pilot-evaluation.md)).

## 6. Resume And Recovery

- Never delete or overwrite a partial run while diagnosing it; validate the last
  complete record and write to a new log file before resuming.
- `small_molecule` supports `args.resume=true` + `args.resume-from=<dir>`;
  `nanogpt` supports `args.resume-from=<run-dir-or-summary>`; Pi Harness tasks
  and `scripts/run_pilot_evaluation.py` support strict identity-checked resume.
- `antibody` writes per-evaluation artifacts without a general resume contract;
  preserve partial directories and relaunch only under an explicit recovery plan.
- Under remote sandbox compiled-policy execution, `PolicyInfraError` and
  `HarnessInfraError` abort the current round without writing
  `runtime_fallback` or `result.json` so resume is clean once the backend
  recovers (see [cloud-sandbox.md](cloud-sandbox.md)).

## 7. Data Collection And Augmentation

Task code emits accepted teacher actions via `ldm_tts.data` (never import CLI
scripts from `data/` into task runtime code). Keep generated corpora under
ignored `data/generated/<campaign>/`:

```bash
export LDM_DATA_COLLECTION_ENABLED=1
export LDM_DATA_COLLECTION_DIR="$PWD/data/generated/my_campaign"
export LDM_DATA_COLLECTION_RENDER=prose
python scripts/run_ldm_tts.py <config.yaml>

python data/augment.py \
  --input data/generated/my_campaign/ldm_ir.jsonl \
  --output data/generated/my_campaign/ldm_ir_augmented.jsonl \
  --checkpoint data/generated/my_campaign/augmentation.checkpoint.jsonl \
  --sft-output data/generated/my_campaign/ldm_sft_augmented.jsonl

python data/build_ldm2.py audit --in-ir data/generated/my_campaign/ldm_ir_augmented.jsonl
python data/verify.py validity --in-ir data/generated/my_campaign/ldm_ir_augmented.jsonl
python data/verify.py alpaca --sft data/generated/my_campaign/ldm_sft_augmented.jsonl
```

Never expose post-action outcomes to reasoning generation, silently repair
invalid actions, augment `reasoning_available=false` rows, or commit generated
corpora/checkpoints. See [Data collection](data-collection.md) and
[`data/SCHEMA.md`](../data/SCHEMA.md).

## 8. Cloud Sandbox And Remote Execution

Persistent Pi tasks default to local Linux Docker + `/dev/kvm` + Gondolin when
unconfigured. Override to zero-KVM Docker or zero-Docker Delta cloud sandboxes
in strict precedence order:

1. CLI flags (`--harness-runtime-config`, `--harness-sidecar-transport`,
   `--harness-sidecar-image`)
2. Experiment/suite YAML top-level `sandbox:`
3. Environment variable `LDM_HARNESS_RUNTIME_CONFIG`
4. Default (`local_gondolin`)

Operational rules (authoritative details in [cloud-sandbox.md](cloud-sandbox.md)):

- Copy [`config/sandbox/delta.example.yaml`](../config/sandbox/delta.example.yaml)
  or [`config/sandbox/docker.example.yaml`](../config/sandbox/docker.example.yaml)
  outside Git; never hardcode platform image names or credentials in Git.
- **Never** map any task or `policy_runner` to `discovery-bench-*-agent` images
  bundling platform evaluators/scorers.
- For `sidecar.transport: process`, build once with
  `npm --prefix harnesses/pi ci && npm --prefix harnesses/pi run build`
  (Node.js `>=22.15`).
- Verify a runtime config at zero LLM cost via
  `python scripts/smoke_cloud_sandbox.py --runtime-config <runtime.yaml>`.
- After hard crashes, reap orphan sandboxes across all pool ledgers:
  ```bash
  find <campaign_run_dir> -name sandbox_ledger.jsonl -exec \
    python -m ldm_tts.sandbox reap --ledger {} --config <runtime.yaml> \;
  ```
- Run heavy tests on remote compute via `./scripts/remote_run.sh` (root Python
  `>=3.10,<3.13`) or `./rl/scripts/remote_run.sh` (`rl/` Python `>=3.12,<3.13`,
  see [Testing and coverage](testing.md)). For RL cloud deployments, follow
  [RL cloud runbook](../rl/docs/runbook/cloud.md) and
  [RL sandbox config](../rl/docs/config/sandbox.md).

## 9. Evidence And Claims

Always separate three levels of evidence when reporting results:

- **Runnable**: verified end-to-end execution against real evaluators.
- **Optimization progress**: observed incumbent improvement across rounds.
- **Causal LDM advantage**: requires controlled multi-seed random, direct-LLM,
  BO-only, and acquisition-ablation baselines.
