# LDM reinforcement learning infrastructure

This framework collects teacher search trajectories, samples episodes, and computes group rewards for training. It uses the LDM task implementations and Pi harness in this repository. It is designed for industrial production, independently of any particular model provider: deployments run either locally (Docker and Gondolin) or against cloud task sandboxes (remote TTS tools, sandbox episodes, and sandbox scoring via `SandboxProvider`), with storage, index, queue and execution interfaces built for multi-machine scale. Multi-machine worker fleets and high-concurrency loads have not yet been load tested.

## Start with a fake model

The clean smoke run starts a scripted model and gateway, executes a two-round TTS campaign, exports snapshots, samples groups and calculates all three rewards. It also checks stage resumption and training input completeness. It makes no real provider calls. Run it from the repository root on H20:

Build the pinned sidecar for the current commit before running the smoke. Its
image tag contains the first eight characters of the commit; rebuild after every
new commit. The case agent and scorer images and Gondolin guest cache must also
be available (they need no rebuild if already prepared on H20):

```sh
rl/scripts/build_sidecar_image.sh
rl/scripts/remote_run.sh --rl-only --slot docs --threads 4 --timeout 5400 -- bash -c 'cd tools/pi_normalize && npm ci --no-audit --no-fund && cd ../.. && bash scripts/smoke_clean.sh'
```

The runner uses committed `HEAD`, not uncommitted edits, and reports `HEAD` and `REMOTE_RC` (`--rl-only` sends a gzip-compressed archive of `rl/`, `ldm_tts/`, and `harnesses/`). The smoke requires the case's d085 scorer and agent images, a pinned sidecar image tagged for the tested commit, Docker, and the Gondolin guest cache. See the [pipeline runbook](docs/runbook/pipeline.md) and [sidecar runbook](docs/runbook/sidecar.md) for preparation and operational details. A successful smoke prints `SMOKE_OK`; duration depends on image and cache availability.

## Bundled cases and images

`src/ldm_rl/cases/` bundles **76 cases** resolvable by bare case ID (`--case d609`, `--cases d815`, `--cases d018`) or YAML path: `d609` (dual-target peptide binding), `dev_d085`, `dev_d313`, **36** curated `final_human` Discovery-Bench evaluation tasks under `src/ldm_rl/cases/db36/`, and **37** disjoint RL training rollout tasks under `src/ldm_rl/cases/db37_train/` (each indexed in its own `registry.yaml`). Both Discovery-Bench suites share a single controller (`ldmrl-controller:v7`) and a single agent image (`ldmrl-db-agent:v1`), paired with separate scorer packs (`db36`: 4 `:v2` packs `s1`–`s4`; `db37_train`: 5 `:v1` packs `s1/s2/s3/s4/s6`). Build them with `scripts/build_db36_images.sh` (`--images controller,agent` for shared images) and push directly to the platform OCI/Harbor registry with `scripts/push_registry.py` (no OSS tarball staging required); use `scripts/build_d609_images.sh` for D609 images.

## Where to go next

- [Documentation by task](docs/index.md), including configuration, operations and data contracts.
- [Cloud runbook (Delta Infra)](docs/runbook/cloud.md), [Aliyun OSS & STS guide](docs/runbook/oss.md) and [sandbox configuration](docs/config/sandbox.md) for cloud sandboxes, remote TTS tools, `scripts/smoke_cloud.sh`, `scripts/cloud_flow.sh` and `scripts/oss_sts.py`.
- [Architecture](docs/architecture.md), [reward design](docs/rewards.md) and [training data contract](docs/data/contracts.md).
- `src/ldm_rl/` contains providers, gateway, scheduler, episodes, TTS, storage, index and reward code. `config/` has example configuration; `tests/` and `scripts/` (including `scripts/bench_100x.py`) contain verification, property/SMT invariant tests, and operational tools.
