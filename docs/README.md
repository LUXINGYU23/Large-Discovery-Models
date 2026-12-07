# Documentation

Start with the [project README](../README.md) for installation, supported tasks,
and runnable examples. The documents here cover the repository's deeper
technical and operational contracts.

## Core Guides

- [LDM Hub](ldm-hub.md): service and administrator CLI on the LDM device, public
  dashboard access, evaluation routing, administrator handoffs and task registration.

- [LDM discovery concepts](concepts.md): canonical task-neutral terminology
  for candidates, reservoirs, evaluation, acquisition, and campaigns.
- [Testing and coverage](testing.md): isolated environments, test lanes, and
  coverage thresholds.
- [Fixed-budget pilot evaluation](pilot-evaluation.md): reusable LDM, BO,
  direct-LLM, and Harness comparison matrices and task onboarding.
- [Shared Pi research trees](research-search-architecture.md): six task adapters, default main-history 1+3, strategy configuration, budgets, provenance and recovery.
- [Research Harness integration](research-harness.md): persistent Agent
  proposal and compiled-policy sessions, optional Pi extensions, task
  validation, resources, traces, and qualification.
- [Data collection](data-collection.md): the shared `ldm-2.0` collection,
  augmentation, rendering, and validation workflow.
- [Agent execution](agent-execution.md): machine-oriented rules for safely
  inspecting, testing, and running the repository.

## Implementation Plans

- [Architecture convergence plan](architecture-convergence-plan.md): staged task
  assembly, shared execution and recovery, Pi runtime cleanup, and acceptance checks.

## Task Guides

- [nanoGPT](../tasks/nanogpt/README.md)
- [Small molecule](../tasks/small_molecule/README.md)
- [Antibody](../tasks/antibody/README.md)
- [Minibinder](../tasks/minibinder/README.md)
- [Minibinder WP03 feedback & CRO handoff](../tasks/minibinder/feedback/README.md)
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
