<h1 align="center">
  Large Discovery Models (LDM):<br>
  Empirically-Grounded Model-Based Open-Ended Search
</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2608.15669" title="Read the arXiv paper"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-Paper-B31B1B?style=flat-square" /></a>
  <a href="https://huggingface.co/Yangtze-ailab" title="View our models on Hugging Face"><img alt="Hugging Face" src="https://img.shields.io/badge/Hugging_Face-Models-FFD21E?style=flat-square" /></a>
  <a href="https://largediscovery.net/" title="Visit the Large Discovery website"><img alt="Website" src="https://img.shields.io/badge/Website-Project_Page-2563EB?style=flat-square" /></a>
  <a href="assets/wechat_group_invitation.JPG" title="Join our WeChat group"><img alt="WeChat group" src="https://img.shields.io/badge/WeChat-Join_Group-07C160?style=flat-square&amp;logo=wechat&amp;logoColor=white" /></a>
</p>

<p align="center">
  <img src="assets/evolution.drawio.png" alt="Evolution from LLM chat to reasoning and discovery" width="100%">
</p>

<p align="center"><em>From producing an answer, to reasoning about an answer,
to managing an open-ended discovery process.</em></p>

**Large Discovery Models (LDM)** unifies test-time scientific discovery and
reinforcement-learning control in one repository: the task-neutral **LDM-TTS**
search engine (`ldm_tts/`), a single **Unified Cloud Sandbox** primitive layer
(`ldm_tts/sandbox/` supporting local Linux Gondolin, zero-KVM Docker, and
zero-Docker Delta cloud sandboxes), the shared **Pi Research Harness** sidecar
(`harnesses/pi/`, protocol `0.5.0`, Node.js `>=22.15`), **12 Scientific Tasks**
(`tasks/`), and the **RL Production Control Plane** (`rl/`, `ldm_rl`).

In each discovery round, a direct proposer or persistent tool-using research
harness expands a candidate reservoir while a probabilistic surrogate and
acquisition function tilt selection toward high-value evaluations in a recurrent
`generate -> select -> evaluate -> update` loop grounded in external evidence
rather than model confidence alone (see [LDM discovery concepts](docs/concepts.md)).

<p align="center">
  <img src="assets/loop.drawio.png" alt="Large Discovery Model optimization loop" width="92%">
</p>

## Unified Architecture

| Layer | Location | Responsibility |
| --- | --- | --- |
| Shared runner & remote execution | `scripts/run_ldm_tts.py`, `scripts/remote_run.py`, `ldm_tts/cli/` | Manifest dispatch, config expansion, preflight checks, suites, and SSH / Delta remote execution (reused by `rl/scripts/remote_run.sh`). |
| Core engine & sandbox primitives | `ldm_tts/{contracts,engine,optimization,sandbox}/` | Campaign lifecycle, proposal traversal, acquisition scoring, checkpoints, and the single `SandboxProvider` / `TaskLayout` / `transfer` / `ledger` layer. |
| Shared Pi Research Harness | `ldm_tts/harness/`, `harnesses/pi/` (`0.5.0`) | Persistent agent sessions, `main_history_1plus3` trees, compiled policies, `HarnessRuntime`, `RemoteToolHost`, and `0.5.0` remote-sandbox recovery. |
| RL production control plane | `rl/` (`ldm_rl`, Python `>=3.12,<3.13`) | Recording gateway, lease scheduler, local or optional `[s3]` / `[postgres]` storage, Harbor/Sandbox episodes and scorers, TTS Route B, additive GP, group rewards, and exports; aliases `ldm_tts/sandbox/`. |
| Scientific task packages | `tasks/<task>/{ldm_task,core}/` | Isolated task environments owning candidate validation, prompts, tools, surrogate encoding, evaluators, and contract provenance (`experiment.json`). |

## Supported Tasks

All 12 built-in tasks are manifest-registered (`task.json`) behind
`scripts/run_ldm_tts.py`. Six research tasks integrate the shared Pi Harness
(`ldm_harness_compiled` with `main_history_1plus3` trees by default); six domain
tasks use direct-proposal / task-local adapters:

| Task | Domain / Optimizes | Pi Harness | Guides |
| --- | --- | --- | --- |
| `nucleobench` | Regulatory nucleotide sequence design against source-pinned NucleoBench oracles | Yes (default `1+3` / compiled) | [README](tasks/nucleobench/README.md) · [Quickstart](tasks/nucleobench/QUICKSTART.md) |
| `iron_mind` | Reaction-condition optimization over source-pinned Iron Mind tables | Yes (default `1+3` / compiled) | [README](tasks/iron_mind/README.md) · [Quickstart](tasks/iron_mind/QUICKSTART.md) |
| `synthonbench` | Official reaction and ordered-synthon tuple optimization (surrogate / Glide) | Yes (default `1+3` / compiled) | [README](tasks/synthonbench/README.md) · [Quickstart](tasks/synthonbench/QUICKSTART.md) |
| `reasyn` | Synthesizable molecular reconstruction and TDC goal-directed design | Yes (default `1+3` / compiled) | [README](tasks/reasyn/README.md) · [Quickstart](tasks/reasyn/QUICKSTART.md) |
| `atomworld` | Target-blind crystal structure manipulation with official AtomWorld evaluator | Yes (default `1+3` / compiled) | [README](tasks/atomworld/README.md) · [Quickstart](tasks/atomworld/QUICKSTART.md) |
| `alphabench` | AlphaBench T3 quantitative factor search and evaluation | Yes (default `1+3` / compiled) | [README](tasks/alphabench/README.md) · [Quickstart](tasks/alphabench/QUICKSTART.md) |
| `nanogpt` | `train.py` training-program code and hyperparameter operations | Direct | [README](tasks/nanogpt/README.md) · [Quickstart](tasks/nanogpt/QUICKSTART.md) |
| `small_molecule` | SMILES candidates for AutoDock Vina docking and KRAS G12D activity | Direct | [README](tasks/small_molecule/README.md) · [Quickstart](tasks/small_molecule/QUICKSTART.md) |
| `antibody` | Fixed-length CDRH3 amino-acid sequences for Absolut antigen binding | Direct | [README](tasks/antibody/README.md) · [Quickstart](tasks/antibody/QUICKSTART.md) |
| `llm_kv_adaptive_quantization` | Adaptive KV-cache quantization policies (MLS-Bench) | Direct | [README](tasks/llm_kv_adaptive_quantization/README.md) · [Quickstart](tasks/llm_kv_adaptive_quantization/QUICKSTART.md) |
| `ai4bio_mutation_effect_prediction` | Mutation-effect predictor architectures on pinned ProteinGym assays (MLS-Bench) | Direct | [README](tasks/ai4bio_mutation_effect_prediction/README.md) · [Quickstart](tasks/ai4bio_mutation_effect_prediction/QUICKSTART.md) |
| `causal_discovery_discrete` | Discrete causal-graph discovery on pinned Bayesian networks (MLS-Bench) | Direct | [README](tasks/causal_discovery_discrete/README.md) · [Quickstart](tasks/causal_discovery_discrete/QUICKSTART.md) |

> **Contract & artifact notes**: Qualification status is task-specific in each
> task's `experiment.json`; mock runs verify wiring only and never qualify
> benchmark claims. Large external model binaries—including the KRAS G12D
> joblib model for `small_molecule`—stay outside Git with SHA-256 verification
> metadata in [`tasks/small_molecule/resources/models/README.md`](tasks/small_molecule/resources/models/README.md).

## Quick Start

### 1. Environment Setup

The root package (`pyproject.toml`, Python `>=3.10,<3.13`) stays
dependency-light (`numpy`, `pyyaml`). Each task keeps its heavy scientific stack
in its own locked `uv` project. The Pi sidecar declares `engines.node >= 22.15`
(verified on Node `22.22` for process/remote-sandbox modes; lockfile packages
declare `>=22.19` for `@mariozechner/pi-coding-agent` and `>=23.6` for local
`@earendil-works/gondolin`, so use Node `>=22.19` or `>=23.6` when enabling
local Gondolin or strict npm engine checks):

```bash
uv sync --locked --group dev
uv sync --locked --project tasks/nanogpt   # repeat for any task you run

# Required for Pi Harness tasks (sidecar protocol 0.5.0)
npm --prefix harnesses/pi ci && npm --prefix harnesses/pi run build
```

### 2. Validate And Run Safe Mock Campaigns

Mock configs exercise manifest discovery, config expansion, candidate admission,
and campaign artifacts (`campaign.json`, `events.jsonl`, `checkpoint.json`,
`summary.json`) without LLM endpoints or external evaluators:

```bash
uv run --locked python scripts/validate_tasks.py
uv run --locked python scripts/run_ldm_tts.py --list
uv run --locked python scripts/run_ldm_tts.py config/suites/mock_all.yaml --dry-run
uv run --locked --project tasks/nanogpt \
  python scripts/run_ldm_tts.py config/nanogpt/mock_best_of_n.yaml
```

Override config fields with `--set args.<key>=<value>`, and run
`scripts/check_task_dependencies.py <config.yaml>` before any real run. For
model-backed runs, keep YAML provider fields `null` and inject credentials via
environment variables or protected credential files outside Git. Classic
direct-proposal tasks (`nanogpt`, `small_molecule`, `antibody`, etc.) use
OpenAI-compatible Chat Completions (`LLM_BASE_URL` ending in `/v1`,
`LLM_API_KEY`, `LLM_MODEL_NAME`; `nanogpt` also accepts `TTS_LLM_*`), whereas
several Harness/benchmark tasks default to OpenAI Responses (`reasyn`,
`atomworld`, Pi sidecar `0.5.0`) or provider-specific credentials
(`DEEPSEEK_API_KEY` / credential files in `alphabench`, `providers.yaml` in
`rl/`). Check each task's `README.md` / `QUICKSTART.md`, plus
[Agent execution](docs/agent-execution.md) and
[Research Harness integration](docs/research-harness.md).

### 3. Running With Cloud Sandboxes (Local Gondolin, Docker, Or Delta)

When unconfigured, Pi tasks default to local Linux Docker + `/dev/kvm` +
Gondolin (`local_gondolin`) with zero behavioral change. To run without
`/dev/kvm` (local Docker) or without Docker (Delta cloud sandboxes), copy
[`config/sandbox/delta.example.yaml`](config/sandbox/delta.example.yaml) or
[`config/sandbox/docker.example.yaml`](config/sandbox/docker.example.yaml)
outside Git and pass it via CLI, YAML `sandbox:`, or `LDM_HARNESS_RUNTIME_CONFIG`
(strict precedence: `CLI > YAML sandbox: > env > default`):

```bash
# CLI override on any Pi task
python -m tasks.nucleobench.ldm_task.procedure \
  --harness-runtime-config /path/to/my-delta-runtime.yaml ...

# Or set via top-level `sandbox:` in experiment/suite YAML, or:
export LDM_HARNESS_RUNTIME_CONFIG=/path/to/my-delta-runtime.yaml

# Zero-cost cloud sandbox smoke verification (no paid LLM calls)
python scripts/smoke_cloud_sandbox.py --runtime-config /path/to/my-delta-runtime.yaml
```

Build clean task images from `tasks/<task>/resources/harness/image/Dockerfile`;
never map tasks or `policy_runner` to `discovery-bench-*-agent` images
containing built-in scorers. See
[Cloud Sandbox And Unified Harness Runtime](docs/cloud-sandbox.md) for the full
schema, `resolve_layout()`, crash reaping, and infrastructure-failure semantics.

### 4. RL Production Control Plane (`rl/`)

[`rl/`](rl/README.md) (`ldm_rl`, Python `>=3.12,<3.13`) coordinates
protocol-native gateway recording, lease-based scheduling, local or optional
generic `[s3]` / `[postgres]` storage, Harbor/Sandbox episodes and scorers,
TTS Route B with `_BatchEvaluator`, pure-NumPy additive mixed-kernel GP, group
rewards, and four-table training exports while directly reusing
`ldm_tts/sandbox/`, `harnesses/pi/` (`0.5.0`), and `scripts/remote_run.py`:

```bash
# Run RL architecture tests on a remote Python 3.12 target (see rl/README.md)
./rl/scripts/remote_run.sh --worktree . --slot rl-check --extra s3 -- \
  python -m pytest -q tests/test_unified_architecture.py
```

### 5. Remote Execution On Compute Nodes

Run heavy test suites or workloads from a clean `HEAD` snapshot on an SSH host
or Delta cloud sandbox using the unified remote runner (configure targets
outside Git from [`config/remote.example.yaml`](config/remote.example.yaml) and
[`rl/config/remote.example.yaml`](rl/config/remote.example.yaml)):

```bash
./scripts/remote_run.sh --worktree . --slot core-tests -- \
  python -m pytest -q --cov=ldm_tts --cov-branch --cov-fail-under=80 tests/
./scripts/remote_run.sh --worktree . --slot reasyn --project tasks/reasyn -- \
  python -m pytest -q tasks/reasyn/tests
```

See [Testing and coverage](docs/testing.md) for dual-environment lanes, coverage
thresholds, and Docker/Delta E2E gates.

## Data Collection, Fine-Tuning, And Custom Tasks

- **Data collection & proposal fine-tuning**: Set `LDM_DATA_COLLECTION_ENABLED=1`
  to emit accepted teacher actions as `ldm-2.0` IR, augment with
  `data/augment.py`, create provenance-grouped splits with
  `finetune/prepare_dataset.py`, and train with a standalone LLaMA-Factory
  installation. See [data/README.md](data/README.md),
  [docs/data-collection.md](docs/data-collection.md), and
  [finetune/README.md](finetune/README.md).
- **Adding a custom task**: Scaffold and validate a manifest-registered adapter
  without editing shared runner code via `python scripts/scaffold_task.py <id>`
  and `python scripts/validate_tasks.py --task <id>`. See
  [tasks/README.md](tasks/README.md) or
  [skills/register-ldm-task/SKILL.md](skills/register-ldm-task/SKILL.md).

## Repository Layout

```text
.
├── ldm_tts/           # Shared search engine, contracts, acquisition, harness runtime, and single sandbox/ layer
├── harnesses/pi/      # Shared Pi research sidecar (protocol 0.5.0, Node >= 22.15, Dockerfile.pinned)
├── tasks/             # 12 isolated scientific task packages (6 Pi-integrated + 6 domain adapters)
├── config/            # Experiment YAML configs, suites, pilot matrices, research strategies, sandbox templates
├── rl/                # RL production control plane (Python >= 3.12, aliasing ldm_tts/sandbox/)
├── scripts/           # Shared CLI runner, task validation, remote_run.py, smoke_cloud_sandbox.py
├── data/              # Offline ldm-2.0 IR build, augmentation, rendering, and verification scripts
├── finetune/          # Provenance-grouped SFT dataset preparation and Qwen training config
├── skills/            # Repository-local agent skills (register-ldm-task, run-ldm-task, collect-ldm-data)
├── docs/              # Technical and operational documentation
└── tests/             # Root core, harness, cloud sandbox, and data pipeline test suites
```

## Documentation Map

| Area | Primary Guides |
| --- | --- |
| Overview & Concepts | [Documentation Index](docs/README.md) · [LDM Discovery Concepts](docs/concepts.md) · [Agent Execution](docs/agent-execution.md) |
| Cloud Sandbox & Pi Harness | [Cloud Sandbox & HarnessRuntime](docs/cloud-sandbox.md) · [Research Harness Integration](docs/research-harness.md) · [Shared Pi Research Trees](docs/research-search-architecture.md) · [Pi Sidecar Contract](harnesses/pi/README.md) |
| Evaluation & Testing | [Testing & Coverage](docs/testing.md) · [Pilot Evaluation](docs/pilot-evaluation.md) · [Science Benchmarks](docs/science-benchmarks.md) |
| RL Control Plane | [RL Quick Start](rl/README.md) · [RL Docs Index](rl/docs/index.md) · [RL Architecture](rl/docs/architecture.md) · [RL Cloud Runbook](rl/docs/runbook/cloud.md) |
| Tasks, Skills & Data | [Task Registration](tasks/README.md) · [Agent Skills](skills/README.md) · [Data Pipeline](data/README.md) · [Data Collection](docs/data-collection.md) · [Fine-Tuning](finetune/README.md) |

## Citation, License, And Contributing

- **Citation**: See [`CITATION.cff`](CITATION.cff) or cite [arXiv:2608.15669](https://arxiv.org/abs/2608.15669).
- **License**: Released under the [MIT License](LICENSE).
- **Contributing & Governance**: See [`CONTRIBUTING.md`](CONTRIBUTING.md), [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md), [`SECURITY.md`](SECURITY.md), and [`CHANGELOG.md`](CHANGELOG.md).
