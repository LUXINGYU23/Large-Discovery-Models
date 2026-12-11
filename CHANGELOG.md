# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Unified repository-wide sandbox primitive layer (`ldm_tts/sandbox/`:
  `SandboxProvider`, `DeltaCliSandbox`, `DockerSandbox`, `FakeSandboxProvider`,
  `TaskLayout`, tar `transfer`, crash-safe `ledger` with
  `python -m ldm_tts.sandbox reap`, and split sync/async exec with retry and
  inline output fast-paths) shared directly with `rl/` (`ldm_rl.sandbox.*` via
  `sys.modules` aliases).
- Unified harness runtime assembly (`ldm_tts.harness.HarnessRuntime`,
  `RemoteToolHost`, `ProcessSidecarTransport`, `SandboxPolicyExecutor`,
  `PolicyInfraError`, `HarnessInfraError`, and `add_runtime_cli_args`)
  preserving default local Linux Docker + `/dev/kvm` Gondolin execution when
  unconfigured while supporting zero-KVM Docker and zero-Docker Delta cloud
  sandboxes via `CLI > YAML sandbox: > LDM_HARNESS_RUNTIME_CONFIG > default`.
- Shared Pi research sidecar (`harnesses/pi/`, protocol `0.5.0`, Node.js
  `>=22.15`, lockfile-pinned `Dockerfile.pinned`) with remote sandbox RPC,
  `resumeSandboxId` / `release` / `put_resource` recovery, `main_history_1plus3`
  research trees, compiled optimization policies, and explicit `solPi`
  local-Gondolin-only enforcement.
- Unified RL production control plane (`rl/`, `ldm_rl`, Python `>=3.12,<3.13`)
  with protocol-native recording gateway, lease-based scheduler, local and
  optional generic `[s3]` / `[postgres]` backends, Harbor/Sandbox episodes and
  scorers, TTS Route B with parallel `_BatchEvaluator`, pure-NumPy additive
  mixed-kernel GP, group rewards (`measured_attribution`, `qei_single`,
  `qei_marginal`), four-table exports, `rl/docker/controller/Dockerfile`, and
  provider-aware `ldm_rl.sandbox.config.resolve_layout()`.
- Unified remote compute runner (`scripts/remote_run.py` / `scripts/remote_run.sh`,
  reused by `rl/scripts/remote_run.sh`) supporting SSH hosts and Delta cloud
  sandboxes, plus zero-cost cloud sandbox smoke verification
  (`scripts/smoke_cloud_sandbox.py`).
- Twelve manifest-registered scientific tasks: six Pi-integrated research tasks
  (`nucleobench`, `iron_mind`, `synthonbench`, `reasyn`, `atomworld`,
  `alphabench`) and six domain tasks (`nanogpt`, `small_molecule`, `antibody`,
  `llm_kv_adaptive_quantization`, `ai4bio_mutation_effect_prediction`,
  `causal_discovery_discrete`), with automatic manifest-declared dependency
  preflight and fixed-budget pilot evaluation matrices.
- Root package metadata (`pyproject.toml`), locked development environments,
  public CI lanes, governance files, `ldm-2.0` data-collection / augmentation
  pipeline, and SHA-256 verification metadata for external task artifacts.

### Changed

- NucleoBench GP selection computes candidate posteriors as one batch while
  preserving the UCB formula, compiled prior mean, and selection ordering.
- Small-molecule real runs keep macrocycles rigid during Meeko ligand
  preparation for legacy AutoDock Vina 1.1.2 compatibility and scale engine
  `proposal_attempts` by chunk count per reservoir round.
- Clarified task qualification states (`draft` vs source-pinned qualified
  contracts) and enforced strict separation between mock passes and benchmark
  claims.
- Slimmed repository layout and deduplicated documentation across root,
  `docs/`, `rl/docs/`, `harnesses/pi/`, `tasks/`, and `skills/`.
- Replaced the pinned LLaMA-Factory external repository dependency with
  standalone LLaMA-Factory installation guidance.

### Removed

- Large `tasks/small_molecule/resources/models/best_g12d_model.joblib` binary
  from Git (retaining `best_g12d_model_metadata.json`, SHA-256 verification,
  and trust instructions).
- Historical `ldm_tts` package-root aliases and migration tests; import shared
  interfaces from their owning packages (`ldm_tts.contracts`, `ldm_tts.engine`,
  `ldm_tts.harness`, `ldm_tts.sandbox`, `ldm_tts.transport`) and task symbols
  from `tasks.<task>`.
- Obsolete planning and point-in-time validation docs, duplicate PDF diagrams,
  unreferenced plotting and auxiliary scripts, legacy demo examples, archived
  experiment fork scripts, and static sample JSONL corpora.

[Unreleased]: https://github.com/yzailab/Large-Discovery-Models/commits/main
