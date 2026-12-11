# Small-Molecule Task Guide

The small-molecule task proposes SMILES strings, evaluates docking and activity
objectives, and uses direct LLM ordering or shared BO acquisition (`ehvi` or
`mean`) to select candidates. Mock runs use deterministic local scorers; real
runs use AutoDock Vina, an external KRAS G12D activity model, and optional
ReaSyn analog generation.

For a new installation, follow the numbered
[clean-room quick start](QUICKSTART.md) first.

## Directory Architecture

```text
ldm_task/      shared-runner adapter only (tasks.small_molecule.ldm_task.procedure:main)
core/          molecular search, surrogate, and scorer implementation
resources/     tracked model metadata (best_g12d_model_metadata.json) and inputs
scripts/       docking extraction and Pareto hypervolume plotting utilities
environments/  optional docking Conda specification
tests/         task-local unit and integration tests
runs/          generated run artifacts (Git-ignored)
```

`pyproject.toml` and `uv.lock` define the Python environment; the task declares
the shared `single_turn` proposal topology per LLM batch while keeping the
budgeted multi-round loop, acquisition, and docking in `core/`.

## Quick Start

From the repository root (mock runs need no Vina, ReaSyn, G12D model, or LLM
endpoint):

```bash
uv sync --locked --project tasks/small_molecule
CUDA_VISIBLE_DEVICES='' uv run --locked --project tasks/small_molecule \
  python scripts/run_ldm_tts.py \
  config/small_molecule/mock_m1_stratified_oversample.yaml
```

## Environment & Dependencies

| Dependency | What It Is | Required For | Configure With |
| --- | --- | --- | --- |
| Python environment | RDKit, Meeko, Gemmi, Gauche/gpytorch, sklearn/LightGBM, OpenAI client, plotting. | Molecule prep, GP models, NN scoring, LLM calls. | `uv sync --locked --project tasks/small_molecule` |
| AutoDock Vina | External docking executable (lower score is better). | Real Vina scoring. | `args.vina-bin`, `env.VINA_BIN`, or `vina` on `PATH` |
| G12D activity model | **External** caller-supplied joblib artifact (not stored in Git), verified against tracked `resources/models/best_g12d_model_metadata.json` (higher score is better). | Real activity scoring. | `args.nn-model-path` or `env.G12D` |
| ReaSyn | External checkout (`reasyn/sampler/parallel.py`) + AR/Edit Bridge checkpoints (requires CUDA). | Seed-analog proposal methods. | `args.reasyn-repo` / `REASYN_HOME` / `REASYN_REPO`; `args.reasyn-python` / `REASYN_PYTHON` / `REASYN_BIN` |
| LLM endpoint | OpenAI-compatible Chat Completions endpoint (`.../v1`). | Real LLM proposals. | `LLM_BASE_URL`, `LLM_MODEL_NAME`, environment-only `LLM_API_KEY` |

Configure deployment paths and credentials via environment variables (`null`
fields in real YAML omit CLI flags so environment values apply without leaking
keys into process args or dry-run output):

```bash
export CUDA_VISIBLE_DEVICES=''
export LLM_BASE_URL=https://your-model-host.example/v1
export LLM_API_KEY=your-api-key
export LLM_MODEL_NAME=your-served-model

export VINA_BIN=/path/to/vina
export G12D=/trusted/path/best_g12d_model.joblib
# Only needed for analog methods:
export REASYN_REPO=/path/to/ReaSyn
export REASYN_PYTHON=/path/to/ReaSyn/.venv/bin/python
export REASYN_MODEL_PATH=/path/to/ReaSyn/data/trained_model/ar.ckpt,/path/to/ReaSyn/data/trained_model/eb.ckpt
```

**G12D Activity Model Integrity**: `best_g12d_model.joblib` is an external
binary artifact not stored in Git. Obtain a trusted copy or train one locally,
keep the tracked metadata sidecar
`tasks/small_molecule/resources/models/best_g12d_model_metadata.json` alongside
it, and point `G12D` or `args.nn-model-path` to the file. Both
`tasks/small_molecule/core/dependencies.py` and the scorer automatically verify
the declared SHA-256 (`a4c15c1124eced2e8dc80a18fdf94752da106168209d804002b0defbf63986ed`)
before deserializing. Because joblib uses pickle deserialization, never load an
artifact from an untrusted source. See
[`resources/models/README.md`](resources/models/README.md).

## Install AutoDock Vina

Create (or update) the provided Conda environment from `conda-forge`, or install
an [official AutoDock Vina release](https://github.com/ccsb-scripps/AutoDock-Vina/releases):

```bash
conda env create -f tasks/small_molecule/environments/docking.yaml
# Or update: conda env update -n markush-dock -f tasks/small_molecule/environments/docking.yaml --prune
export VINA_BIN="$(conda run -n markush-dock which vina | sed '/^[[:space:]]*$/d' | tail -n 1)"
test -x "$VINA_BIN" && "$VINA_BIN" --help
```

Preflight requires `vina --help` to exit `0`. Important Vina config fields:
`args.vina-bin`, `args.vina-pdb-id` (default `8UN5`), `args.vina-chain-id`,
`args.vina-cache-dir` (default `<trajectory-dir>/vina_cache`),
`args.vina-exhaustiveness`, and `args.vina-n-poses`. Acquisition uses shared
`ldm_tts.optimization.acquisition` via `args.acq` (`ehvi` or `mean` with
`args.acq-weights`, e.g. `0.5,0.5`).

## Install ReaSyn (Analog Methods Only)

Clone or unpack your ReaSyn distribution (`REASYN_GIT_URL`), create its venv,
verify imports, and configure its two non-empty checkpoints:

```bash
export REASYN_REPO=/opt/ReaSyn
git clone "$REASYN_GIT_URL" "$REASYN_REPO"
cd "$REASYN_REPO" && uv venv .venv
# Install with `uv sync` (pyproject.toml) or `uv pip install --python .venv/bin/python -r requirements.txt`
export REASYN_PYTHON="$REASYN_REPO/.venv/bin/python"
"$REASYN_PYTHON" -c \
  'import sys; sys.path.insert(0, sys.argv[1]); from reasyn.chem.mol import Molecule; import reasyn.sampler.parallel; print(Molecule("CCO"))' \
  "$REASYN_REPO"
export REASYN_MODEL_PATH="$REASYN_REPO/data/trained_model/nv-reasyn-ar-166m-v2.ckpt,$REASYN_REPO/data/trained_model/nv-reasyn-eb-174m-v2.ckpt"
```

Interpreter resolution order: `args.reasyn-python` > `env.REASYN_PYTHON` >
`env.REASYN_BIN` > `<REASYN_REPO>/.venv/bin/python` > current task interpreter.
ReaSyn requires CUDA (`CUDA_VISIBLE_DEVICES=0`, `args.reasyn-devices`,
`args.reasyn-time-limit`).

## Dependency Preflight

The shared runner runs preflight automatically before non-mock runs (do not use
`--skip-preflight` for real campaigns). Run standalone preflight first (add
`--no-optional` for direct-only methods without ReaSyn):

```bash
uv run --locked --project tasks/small_molecule python scripts/check_task_dependencies.py \
  config/small_molecule/real_m1_seed_analog.yaml \
  --set args.vina-bin="$VINA_BIN" \
  --set args.nn-model-path="$G12D" \
  --set args.reasyn-repo="$REASYN_REPO" \
  --set args.reasyn-python="$REASYN_PYTHON" \
  --set args.reasyn-model-path="$REASYN_MODEL_PATH"
```

Preflight checks LLM settings, requested CUDA visibility, executable Vina
`--help`, external G12D model existence + SHA-256 verification against metadata
sidecar, and (when requested) ReaSyn checkout/import/checkpoints/CUDA.

## Minimal First Real Run

De-risk a new deployment in four stages:

1. Probe the model API using the environment-only check in
   [QUICKSTART.md#6-probe-the-model-api](QUICKSTART.md#6-probe-the-model-api).
2. Run direct-only preflight (`--no-optional` skips ReaSyn while checking LLM,
   CPU, Vina, and external G12D model):

   ```bash
   CUDA_VISIBLE_DEVICES='' uv run --locked --project tasks/small_molecule \
     python scripts/check_task_dependencies.py \
     config/small_molecule/real_m1_seed_analog.yaml \
     --set args.vina-bin="$VINA_BIN" \
     --set args.nn-model-path="$G12D" \
     --no-optional
   ```

3. Run the task adapter contract dry-run (no LLM, Vina, G12D, or ReaSyn calls):

   ```bash
   CUDA_VISIBLE_DEVICES='' uv run --locked --project tasks/small_molecule \
     python scripts/run_ldm_tts.py \
     config/small_molecule/real_m1_seed_analog.yaml \
     --skip-preflight \
     --set contract_profile= \
     --set args.dry-run=true \
     --set args.budget=1 \
     --set args.init-size=1 \
     --set args.trajectory-dir=runs/first_real_contract
   ```

4. Evaluate one real direct-LLM molecule:

   ```bash
   CUDA_VISIBLE_DEVICES='' uv run --locked --project tasks/small_molecule \
     python scripts/run_ldm_tts.py \
     config/small_molecule/real_m1_seed_analog.yaml \
     --set contract_profile= \
     --set args.budget=1 \
     --set args.init-size=1 \
     --set args.batch-size=1 \
     --set args.m1-k-direct-llm=4 \
     --set args.max-candidates-per-round=4 \
     --set args.max-empty-reservoir-rounds=2 \
     --set args.allow-early-stop=true \
     --set args.vina-bin="$VINA_BIN" \
     --set args.nn-model-path="$G12D" \
     --set args.vina-exhaustiveness=1 \
     --set args.vina-n-poses=1 \
     --set args.trajectory-dir=runs/first_real_tiny
   ```

## Real Runs & Plotting

Inspect resolved paths with `--dry-run`, then run the full starter config:

```bash
python scripts/run_ldm_tts.py config/small_molecule/real_m1_seed_analog.yaml --dry-run
uv run --locked --project tasks/small_molecule \
  python scripts/run_ldm_tts.py config/small_molecule/real_m1_seed_analog.yaml
```

Plot a completed run into `<run_dir>/plots/` (`pareto_hv.png`, `pareto_hv.pdf`,
`pareto_hv_hypervolume.csv`, `pareto_hv_summary.csv`):

```bash
uv run --locked --project tasks/small_molecule \
  python tasks/small_molecule/scripts/plot_pareto_hv.py \
  tasks/small_molecule/runs/case2_mock_m1
```
