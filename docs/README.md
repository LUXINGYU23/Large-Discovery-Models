# Documentation

Start with the [project README](../README.md) for installation, supported tasks,
and quick-start commands. The guides here cover the repository's deeper
technical and operational contracts.

## Core Guides

- [LDM discovery concepts](concepts.md): canonical task-neutral terminology,
  acquisition-tilted policy, and campaign lifecycle.
- [Cloud sandbox and unified HarnessRuntime](cloud-sandbox.md): single
  repository-wide `ldm_tts/sandbox/` primitives shared with `rl/`, local
  Gondolin vs zero-KVM Docker vs zero-Docker Delta modes, `resolve_layout()`,
  precedence, clean task image rules, failure semantics, and operations.
- [Research Harness integration](research-harness.md): persistent Pi Agent
  proposal and compiled-policy sessions (`0.5.0`), MCP tools, budgets,
  validation, traces, and qualification.
- [Shared Pi research trees](research-search-architecture.md): six task
  adapters, default `main_history_1plus3`, strategy/coverage/archive/measurement
  configuration, provenance, and compaction recovery.
- [Fixed-budget pilot evaluation](pilot-evaluation.md): reusable LDM, BO,
  direct-LLM, and Harness comparison matrices and task onboarding.
- [AtomWorld and ReaSyn benchmarks](science-benchmarks.md): sampling, recovery,
  harness extensions, and evidence status for the two draft benchmark adapters.
- [Testing and coverage](testing.md): dual Python environments (root
  `>=3.10,<3.13` and `rl/` `>=3.12,<3.13`), remote execution runners, test
  lanes, and coverage thresholds.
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
- [RL provider matrix](../rl/docs/providers/matrix.md): verified upstream
  wire compatibility and onboarding entry points.
- [RL reward design](../rl/docs/rewards.md) and
  [training data contract](../rl/docs/data/contracts.md): group rewards and
  authoritative vs derived training exports.
- [RL testing guide](../rl/docs/dev/testing.md) and
  [extending guide](../rl/docs/dev/extending.md): scripted upstreams, fault
  injection, wire replay, and `rl/scripts/remote_run.sh`.

## Task Guides

- [NucleoBench](../tasks/nucleobench/README.md) · [Iron Mind](../tasks/iron_mind/README.md) · [SynthonBench](../tasks/synthonbench/README.md) · [ReaSyn](../tasks/reasyn/README.md) · [AtomWorld](../tasks/atomworld/README.md) · [AlphaBench](../tasks/alphabench/README.md)
- [nanoGPT](../tasks/nanogpt/README.md) · [Small molecule](../tasks/small_molecule/README.md) · [Antibody](../tasks/antibody/README.md) · [Adaptive KV-cache quantization](../tasks/llm_kv_adaptive_quantization/README.md) · [AI4Bio mutation-effect prediction](../tasks/ai4bio_mutation_effect_prediction/README.md) · [Discrete causal discovery](../tasks/causal_discovery_discrete/README.md)
- [Task registration](../tasks/README.md)

## Subsystems, Skills, And Pipelines

- [Pi sidecar contract](../harnesses/pi/README.md)
- [Agent skills](../skills/README.md): `collect-ldm-data`, `register-ldm-task`,
  and `run-ldm-task`.
- [Data pipeline](../data/README.md) and [IR schema](../data/SCHEMA.md)
- [Fine-tuning guide](../finetune/README.md)

## Project Policies

- [Contributing](../CONTRIBUTING.md) · [Security](../SECURITY.md) · [Code of Conduct](../CODE_OF_CONDUCT.md) · [Changelog](../CHANGELOG.md)
