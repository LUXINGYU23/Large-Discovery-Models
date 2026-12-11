# Unified LDM Data Collection

This guide describes collecting supervised fine-tuning (SFT) data across the
tasks that emit `ldm-2.0` intermediate representation (IR) via
`DataCollectionSink`: `nanogpt`, `small_molecule`, `antibody`, and `alphabench`.

The training boundary is the **accepted teacher proposal event** prior to BO
selection or evaluation:

```text
model-visible task + search state + request  ->  accepted teacher action
```

Keep BO selections, scores, runtime metadata, and provenance under the
top-level `collection` object for auditing/filtering; the renderer ignores
`collection` so post-action outcomes never leak into model-visible prompts.
Persistent Pi research-Harness traces (`<run_dir>/harness/`) are a separate raw
trace artifact class and are not emitted through `DataCollectionSink`.

See [`data/SCHEMA.md`](../data/SCHEMA.md) for the full IR schema and
[`data/README.md`](../data/README.md) for offline tools.

## Output Files And Shared Interface

Runtime collection writes three files per output directory (either
`LDM_DATA_COLLECTION_DIR` or a run-local default `<run_dir>/ldm_data/`):

- `ldm_ir.jsonl` — authoritative `ldm-2.0` IR (one record per accepted proposal)
- `ldm_sft.jsonl` — rendered LlamaFactory Alpaca training rows (regenerable)
- `dataset_info.json` — LlamaFactory dataset registration snippet

Public helpers live in [`ldm_tts.data`](../ldm_tts/data/__init__.py)
(`collection.py`, `ir.py`, `rendering.py`, `augmentation.py`; small-molecule
round extraction lives in `tasks.small_molecule.core.data_ir:smallmol_irs_from_round_record`):

- `DataCollectionSink.from_env(default_root=...)`: opt-in append-only writer.
- `make_complete_design_ir(...)` / `make_parameter_edit_ir(...)`: IR builders.
- `render_record(ir)` / `render_prose(ir)`: render IR into Alpaca format.
- `validate_ir_record(ir)`: validate minimum `ldm-2.0` contract.
- `ExpertJustificationPipeline`: resumable expert-reasoning augmentation.

Runtime environment variables:

```bash
LDM_DATA_COLLECTION_ENABLED=1                 # Truthy enables collection
LDM_DATA_COLLECTION_DIR=/path/to/collection   # Optional shared dir (default: <run_dir>/ldm_data)
LDM_DATA_COLLECTION_RENDER=prose              # prose (recommended for SFT) | json
LDM_DATA_COLLECTION_STRIP_PARENT_ARTIFACT=0   # Omit large parent artifacts (e.g. train.py) only if forced
```

## Unified Record Contract And Collection Rules

Every IR record follows:

```json
{
  "schema_version": "ldm-2.0",
  "task": {},
  "search_state": {},
  "request": {},
  "action": {},
  "collection": {"provenance": {}, "outcome": {}}
}
```

- **Representations** (`search_state.design_space.representation`):
  `parameter_edits` (edit active parameters or expand schema) or
  `complete_design` (emit complete candidate objects).
- **Action types**: `propose`, `expand_design_space` (activate a known inactive
  dimension), and `add_new_parameter` (introduce a brand-new primitive not in
  the known inactive schema).
- **Never collect**: rejected attempts as targets, BO-filtered subsets as if
  directly emitted by the LLM, model-predicted scores, leaked answers or stale
  `required_output` fields, provenance inside instruction text, or raw Harness
  sessions without an explicit converter.

## Task Mapping And Runtime Hooks

| Task | IR `task.id` | Domain | Representation | Actions | Hook location |
| --- | --- | --- | --- | --- | --- |
| `nanogpt` | `nanogpt` | `training_program` | `parameter_edits` | `propose`, `expand_design_space` | `tasks/nanogpt/core/workflow.py` (`OperationSearchEngine._generate_one`) |
| `small_molecule` | `smallmol` | `molecule` | `complete_design` | `propose` | `tasks/small_molecule/core/engine_adapters.py` |
| `antibody` | `protein` | `antibody_sequence` | `complete_design` | `propose` | `tasks/antibody/core/ldm_light/ldm_acq.py` (`run_one`) |
| `alphabench` | `alphabench` | `financial factor expressions` / `optimization policies for financial factor search` | `complete_design` | `propose` | `tasks/alphabench/core/collection.py` (`AcceptedActions.export`) |

Enable collection on any of these tasks with `LDM_DATA_COLLECTION_ENABLED=1`:

```bash
LDM_DATA_COLLECTION_ENABLED=1 \
LDM_DATA_COLLECTION_DIR="$PWD/data/generated/my_campaign" \
python scripts/run_ldm_tts.py config/nanogpt/mock_best_of_n.yaml
```

Task-specific capture rules:

- **`small_molecule`**: captures accepted `m1_direct` LLM calls (`direct_smiles`,
  rationales, role-tagged `observations`, `avoid_exact_smiles` -> `do_not_repeat`,
  diversity alerts -> `progress`); keeps selected candidates, scores, EHVI/SIR
  probabilities, and drop counts in metadata only. Seed-plan and ReaSyn
  analog-generation prompts require separate adapters if collected.
- **`nanogpt`**: hooks after `validate_generator_action(...)` accepts
  `operations_payload` (ignoring earlier rejected tool calls in `response.md`).
  Maps `action.kind == "feature"` to `expand_design_space` and edits to
  `propose`, deriving `active_parameters` (with `current_value`),
  `inactive_parameters`, role-tagged `observations`, `best_so_far`,
  model-visible `surrogate_feedback`, `progress`, `expansion_history`, and
  `raw_context.parent_train_py`. Reserve `add_new_parameter` for genuinely
  unknown primitives not in the inactive schema.
- **`antibody`**: captures direct sequence generation (`reasoning_available: false`,
  `allows_new_parameters: false`, `do_not_repeat` from observed sequences)
  before `evaluator.energy(...)` using the full validated LLM candidate set
  prior to acquisition filtering. Deliberately skips random fallback and
  post-warmup policy/DSL actions. Include `candidate_pool` in model-visible
  state whenever the model selects from one, drop stale/leaking
  `required_output`, and never fabricate rationales for sequence-only traces.
  - **Post-warmup DSL mode** (`select_with_parallel_ldm`): DSL trust-region
    updates are semantically distinct from direct sequence proposals—keep them
    in a separate shard (`ldm_ir_antibody_dsl.jsonl` vs
    `ldm_ir_antibody_sequence.jsonl`) and never mix contracts unless inference
    expects the mixed contract.

## Expert Justification Augmentation

Augment read-only `ldm_ir.jsonl` into a new file (`action.reasoning`) using
only information visible at proposal time, and regenerate SFT rows in one pass:

```bash
export LLM_BASE_URL=https://your-model-host.example/v1
export LLM_MODEL_NAME=your-served-model
export LLM_API_KEY=your-secret

python data/augment.py \
  --input data/generated/my_campaign/ldm_ir.jsonl \
  --output data/generated/my_campaign/ldm_ir_augmented.jsonl \
  --checkpoint data/generated/my_campaign/augmentation.checkpoint.jsonl \
  --sft-output data/generated/my_campaign/ldm_sft_augmented.jsonl
```

- Responses append to `<output>.checkpoint.jsonl` keyed by row index, content
  digest, and expert config (model, endpoint, temperature, prompt), so reruns
  resume cleanly without reusing stale configs. Provenance is stored in
  `collection.augmentation` (excluded from rendered prompts).
- Also accepts legacy Alpaca JSON/JSONL (updating JSON `reasoning` or
  prepending `<think>`), always writing JSONL.
- By default skips rows with existing reasoning, `task.reasoning_available: false`,
  and rendered protein rows lacking rationale evidence (`--overwrite-reasoning`
  and `--include-reasoning-unavailable` exist only for explicit overrides).
- Reads `LLM_API_KEY` from the environment and imports `openai` lazily.

## Historical Conversion, Verification, And Quality Gates

Convert historical bundles or nanoGPT run directories, render, and verify:

```bash
python data/build_ldm2.py from-sample \
  --in /path/to/ldm_data_sample.json \
  --out-ir data/generated/imported/ldm_ir.jsonl

python data/build_ldm2.py from-nanogpt-run \
  --run-dir /path/to/nanogpt_run \
  --out-ir data/generated/imported/ldm_ir.jsonl \
  --min-status evaluated

python data/build_ldm2.py render \
  --in-ir data/generated/imported/ldm_ir.jsonl \
  --out data/generated/imported/ldm_sft.jsonl \
  --render prose \
  --dataset-info data/generated/imported/dataset_info.json

python data/build_ldm2.py audit --in-ir data/generated/imported/ldm_ir.jsonl
python data/verify.py all \
  --run-dir /path/to/run \
  --in-ir data/generated/imported/ldm_ir.jsonl \
  --sft data/generated/imported/ldm_sft.jsonl \
  --dataset-info data/generated/imported/dataset_info.json \
  --cutoff-len 16384
```

Run unit tests before training (`pytest tests/test_data_collection.py
tests/test_data_augmentation.py tests/test_ldm_tts_core.py`) and confirm:

- Every `action.type` is in `request.allowed_actions`; active/inactive parameter
  sets match the action.
- Zero `collection`, `provenance`, `required_output`, or legacy tool-contract
  text leaks into rendered prompts.
- `do_not_repeat` never conflicts with the target action; nanoGPT uses accepted
  operations only; protein keeps missing rationales as `null`; prompts fit
  `cutoff_len`.

## Splitting, Fine-Tuning, And Inference Parity

- **Grouped splits**: always split by run, trajectory, antigen, or seed—never
  random row-level splits, which leak adjacent rounds into validation. Keep
  synthetic augmentation out of validation/test splits, and check nanoGPT's
  `expand_design_space` ratio (below ~5% risks being ignored in plain SFT).
- **Preparation & standalone LLaMA-Factory training**: run
  [`finetune/prepare_dataset.py`](../finetune/prepare_dataset.py) on augmented
  IR to generate provenance-grouped train/eval shards and `dataset_info.json`
  under ignored `data/generated/full_sft/`, then train using a standalone
  LLaMA-Factory installation (there is no in-repo submodule; see
  [`finetune/README.md`](../finetune/README.md) and
  [`data/ldm_lora_sft.yaml`](../data/ldm_lora_sft.yaml)). Use a large cutoff
  (e.g., `16384`) when `train.py` is embedded; document any
  `LDM_DATA_COLLECTION_STRIP_PARENT_ARTIFACT=1` mismatch explicitly.
- **Inference-time parity**: prompt the fine-tuned proposer with the exact same
  renderer (`from ldm_tts.data import render_prose`), not legacy task-specific
  prompts.
