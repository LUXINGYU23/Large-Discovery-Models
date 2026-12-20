# Documentation

Start with the [project README](../README.md) for installation, supported tasks,
and runnable examples. The documents here cover the repository's deeper
technical and operational contracts.

## Where to put documents

See [source, configuration and artifact versioning](repository-artifact-policy.md)
for what belongs in Git, what stays in local run storage, and the current Minibinder cleanup inventory.

Start drafts, temporary analyses, rendering scripts, intermediate files and
one-off exports in `tmp/<topic>/` at the repository root. Move material into
`docs/` once the team confirms it needs ongoing maintenance or archival.
Keep final local exports such as PDFs in `output/`. Git ignores both local
directories. Published guides should link to files available in a fresh checkout.

| Material | Repository location |
| --- | --- |
| Maintained architecture, usage and interface guides | `docs/` |
| Shared research and engineering plans | `docs/plans/` |
| Reproducible experiments, completed plans and acceptance records | `docs/reports/<topic>/` |
| Curated machine-readable validation evidence | `docs/validation/` |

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

- [Research strategies and fork history](main-research-forks.md)
- [Multi-role PoC research harness](poc-full-ldm-harness.md)
- [Absolut scoring](absolut-oracle.md)
- [Science benchmark adapters](science-benchmarks.md)

## Research and engineering plans

- [LDM post-training](plans/ldm-branch-reward-ppo.md)
- [Minibinder research and multi-fidelity optimization](plans/minibinder-ldm-research-plan.md)

## Reports and acceptance records

### Architecture

- [Architecture convergence and acceptance](reports/architecture/architecture-convergence-plan.md)
- [Default Pi research validation](reports/architecture/default-research-validation.md)

### Antibody

- [PoC smoke baseline](reports/antibody/antibody-poc-smoke-baseline.md)
- [HER2 three-round study](reports/antibody/her2-research-20261118.md)
- [Batch research and recovery](reports/antibody/poc-batch-research.md)
- [Asynchronous integration](reports/antibody/poc-async-integration.md)
- [Asynchronous migration acceptance](reports/antibody/poc-async-acceptance-20261118.md)
- [Full LDM harness acceptance](reports/antibody/poc-full-ldm-acceptance-20261118.md)

### Minibinder

- [Weighted three-conformer multiview comparison](reports/minibinder/minibinder-multiview-analysis-20261217.md): affinity quantiles, threshold curves, batch quality, successful-sequence diversity and compute usage.
- [Research loop integration and acceptance](reports/minibinder/minibinder-research-loop-report.md)
- [Purified hit rollout](reports/minibinder/minibinder-purified-hit-rollout-report.md)
- [Portfolio rollout](reports/minibinder/minibinder-portfolio-rollout-report.md)
- [MF-KG and MF-MES experiments](reports/minibinder/minibinder-mfkg-mes-report.md)
- [Heterogeneous-fidelity mock experiments](reports/minibinder/minibinder-heterogeneous-fidelity-mock-report.md)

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
