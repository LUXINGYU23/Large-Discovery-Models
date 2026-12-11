# LDM reinforcement learning infrastructure

This framework collects teacher search trajectories, samples episodes, and computes group rewards for training. It uses the LDM task implementations, shared sandbox primitives (`ldm_tts/sandbox/`, aliased under `ldm_rl.sandbox`), and root Pi harness (`harnesses/pi/`, protocol `0.5.0`) in this repository. It is designed for industrial production, independently of any particular model provider: deployments run either locally (Docker and Gondolin) or against cloud task sandboxes (remote TTS tools, sandbox episodes, and sandbox scoring via `SandboxProvider`), with storage, index, queue and execution interfaces built for multi-machine scale. Multi-machine worker fleets and high-concurrency loads have not yet been load tested.

## Start with a fake model

The clean smoke run starts a scripted model and gateway, executes a two-round TTS campaign, exports snapshots, samples groups and calculates all three rewards. It also checks stage resumption and training input completeness. It makes no real provider calls. Run it from the repository root on a configured remote Docker/KVM host (default target `h20-rl`):

Build the pinned sidecar for the current commit before running the smoke (`rl/scripts/build_sidecar_image.sh` builds from the shared root `harnesses/pi/Dockerfile.pinned`). Its image tag contains the first eight characters of the commit; rebuild after every new commit. The case agent and scorer images and Gondolin guest cache must also be available on the target host:

```sh
rl/scripts/build_sidecar_image.sh
rl/scripts/remote_run.sh --slot dc-docs --threads 4 --timeout 5400 -- bash -c 'cd tools/pi_normalize && npm ci --no-audit --no-fund && cd ../.. && bash scripts/smoke_clean.sh'
```

`rl/scripts/remote_run.sh` is a thin wrapper delegating to the root `scripts/remote_run.sh` (`scripts/remote_run.py`) with `--remote h20-rl --project rl --workdir rl` by default. The runner uses committed `HEAD`, not uncommitted edits, and reports `HEAD` and `REMOTE_RC`. The smoke requires the case's d085 scorer and agent images, a pinned sidecar image tagged for the tested commit, Docker, and the Gondolin guest cache. See the [pipeline runbook](docs/runbook/pipeline.md) and [sidecar runbook](docs/runbook/sidecar.md) for preparation and operational details. A successful smoke prints `SMOKE_OK`; duration depends on image and cache availability.

## Where to go next

- [Documentation by task](docs/index.md), including configuration, operations and data contracts.
- [Cloud runbook (Delta Infra)](docs/runbook/cloud.md), [sandbox configuration](docs/config/sandbox.md), [storage & database backends](docs/config/backends.md), and the [unified cloud sandbox guide](../docs/cloud-sandbox.md) for cloud sandboxes, remote TTS tools, S3-compatible object storage, `scripts/smoke_cloud.sh`, and `scripts/cloud_flow.sh`.
- [Architecture](docs/architecture.md), [reward design](docs/rewards.md), [training data contract](docs/data/contracts.md), [RL testing](docs/dev/testing.md), and the [repository testing guide](../docs/testing.md).
- `src/ldm_rl/` contains providers, gateway, scheduler, episodes, TTS, storage, index, reward code, and thin `sandbox/` module aliases + `deploy.yaml` adapters over `../ldm_tts/sandbox/`. `config/` has example configuration; `docker/controller/` has the generic controller image definition; `tests/` and `scripts/` contain verification and operational tools.
