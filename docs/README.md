# Documentation

Start with the [project README](../README.md) for installation, supported tasks,
and runnable examples. The documents here cover the repository's deeper
technical and operational contracts.

## Core Guides

- [LDM discovery concepts](concepts.md): canonical task-neutral terminology
  for candidates, reservoirs, evaluation, acquisition, and campaigns.
- [Testing and coverage](testing.md): dual Python environments (root `>=3.10,<3.13`
  and `rl/` `>=3.12,<3.13`), remote execution runners, test lanes, and coverage
  thresholds.
- [Fixed-budget pilot evaluation](pilot-evaluation.md): reusable LDM, BO,
  direct-LLM, and Harness comparison matrices and task onboarding.
- [Shared Pi research trees](research-search-architecture.md): six task adapters, default main-history 1+3, strategy configuration, budgets, provenance and recovery.
- [Research Harness integration](research-harness.md): persistent Agent
  proposal and compiled-policy sessions, optional Pi extensions, task
  validation, resources, traces, and qualification.
- [Cloud sandbox and unified HarnessRuntime](cloud-sandbox.md): single
  repository-wide `ldm_tts/sandbox/` primitives shared with `rl/`, local
  Gondolin vs zero-KVM Docker vs zero-Docker Delta cloud modes, fast-path &
  resilience design, `resolve_layout()`, configuration precedence, clean task
  image builds, failure semantics, and operations.
- [Data collection](data-collection.md): the shared `ldm-2.0` collection,
  augmentation, rendering, and validation workflow.
- [Agent execution](agent-execution.md): machine-oriented rules for safely
  inspecting, testing, and running the repository.

## RL Production Control Plane (`rl/`)

- [RL quick start](../rl/README.md): end-to-end scripted-model smoke, shared
  layers (`ldm_tts/sandbox/`, root `harnesses/pi/` `0.5.0`, and
  `scripts/remote_run.sh`), and entry points.
- [RL documentation map](../rl/docs/index.md): task-oriented index for
  configuration, operations, providers, rewards, and data contracts.
- [RL architecture](../rl/docs/architecture.md): gateway recording, scheduler,
  TTS Route B, episodes, scorers, group closure, and zero-duplication reuse.
- [RL cloud runbook (Delta Infra)](../rl/docs/runbook/cloud.md): controller,
  agent, and scorer cloud deployment, `sandbox_expose` gateway, and cleanup.
- [RL sandbox configuration](../rl/docs/config/sandbox.md): `deploy.yaml`
  providers, profiles, image maps, and `resolve_layout()` normalization.
- [RL storage, index, and queue backends](../rl/docs/config/backends.md): local
  SQLite defaults plus optional generic `[s3]` and `[postgres]` extras.
- [RL reward design](../rl/docs/rewards.md) and
  [training data contract](../rl/docs/data/contracts.md): group rewards and
  authoritative vs derived training exports.
- [RL testing guide](../rl/docs/dev/testing.md): scripted upstreams, fault
  injection, wire replay, and `rl/scripts/remote_run.sh`.

## Implementation Plans

- [Architecture convergence plan](architecture-convergence-plan.md): staged task
  assembly, shared execution and recovery, Pi runtime cleanup, and acceptance checks.

## Task Guides

- [nanoGPT](../tasks/nanogpt/README.md)
- [Small molecule](../tasks/small_molecule/README.md)
- [Antibody](../tasks/antibody/README.md)
- [Adaptive KV-cache quantization](../tasks/llm_kv_adaptive_quantization/README.md)
- [AI4Bio mutation-effect prediction](../tasks/ai4bio_mutation_effect_prediction/README.md)
- [Discrete causal discovery](../tasks/causal_discovery_discrete/README.md)
- [Iron Mind](../tasks/iron_mind/README.md)
- [SynthonBench](../tasks/synthonbench/README.md)
- [NucleoBench](../tasks/nucleobench/README.md)
- [AtomWorld](../tasks/atomworld/README.md)
- [ReaSyn](../tasks/reasyn/README.md)
- [AlphaBench](../tasks/alphabench/README.md)
- [Task registration](../tasks/README.md)

## Runbooks And Agent Skills

- [Ready-to-run Delta-Infra examples](../ready2run_examples/README.md)
- [Agent skills](../skills/README.md): `collect-ldm-data`, `register-ldm-task`,
  and `run-ldm-task`.

## Project Policies

- [Contributing](../CONTRIBUTING.md)
- [Security](../SECURITY.md)
- [Code of Conduct](../CODE_OF_CONDUCT.md)
- [Changelog](../CHANGELOG.md)
