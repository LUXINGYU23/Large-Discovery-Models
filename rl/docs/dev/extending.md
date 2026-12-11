# Extending the framework

Follow the repository-wide guidelines in [CONTRIBUTING.md](../../../CONTRIBUTING.md) and [docs/testing.md](../../../docs/testing.md) alongside the RL-specific extension points below:

- **Provider:** configure an existing Pi API and model first; use [onboarding](../providers/onboarding.md) and record verification provenance. A new API also needs defaults in `providers/apis.py`, a request view in `normalize/request.py`, and a scripted or replay upstream; Pi must support parsing it. Prefer existing Pi provider and parsing components over duplicate protocol implementations.
- **Execution backend:** implement the `ExecutionBackend` protocol in `scheduler/backend.py`: report available slots (`episode`, `campaign`, `close`) and run a leased `Task` with a `RunContext`, returning a `TaskResult`. Handle the same artifact publication and completion semantics as `LocalDockerBackend`. Register a factory `factory(cfg, deploy) -> ExecutionBackend` via `register_backend(name, factory)` and configure it under `scheduler.backend` in `deploy.yaml`, either directly (`type: <name>`) or routed per task kind with `type: composite` (`backends` and `by_kind`). Distributed workers also require shared storage, index and queue backends; see [backends](../config/backends.md).
- **Storage backend:** implement `Storage` in `storage/base.py`, including tree transfer, reads, writes and existence checks, and preserve data-root-relative keys. Add configuration/factory wiring and run the shared storage contract tests. Index and queue have separate interfaces; see [backends](../config/backends.md).
- **Reward:** add a calculation under `reward/`, wire the CLI and group closure as appropriate, define row type and status semantics, and cover failure, null and conservation behavior. Update [group rewards](../data/rewards-groups.md) and the [training contract](../data/contracts.md).
- **Case:** follow the existing `cases/dev_d085` and `cases/dev_d313` layouts, case configuration and adapter. Supply public task files, candidate validation, objective and evaluator, images and a compatible guest. Keep private evaluator inputs out of agent-visible snapshots. The second case does not yet have a complete image and guest build workflow. See [case and profile](../config/case-profile.md).

## Contribution and verification discipline

- Work in a branch or isolated worktree and keep configuration examples limited to placeholders; gateway processes read real keys from files outside Git. Never commit credentials, generated runs, local configurations, or caches.
- Keep interfaces and serialized data compatible where possible; document intentional contract changes and migrations in the [training contract](../data/contracts.md). Validate concrete supported contracts and failure modes rather than adding speculative integrity layers, and review resource limits and cleanup when running shared infrastructure.
- Test at the smallest useful layer first: unit tests in isolation, protocol replay for provider and normalization changes, then the fake-model pipeline for integration. Harness or provider changes also require the relevant request comparisons and onboarding checks. Use the [RL testing guide](testing.md) and [repository testing guide](../../../docs/testing.md), and record actual validation scope; replay is not evidence of live-provider behavior.

## Sandbox backend routing and retries

`sandbox` (also registered as `delta_sandbox`) selects sandbox episode and scorer runners. Its sidecar and tool settings use explicit `execution` values first, then deployment `tts` settings, and otherwise default to process and remote. `profile` selects a configured sandbox profile. Configure providers, profiles and image mappings under `sandbox`; low-level sandbox primitives are shared from `ldm_tts/sandbox/` (aliased at `rl/src/ldm_rl/sandbox/`) and effective layouts are normalized via `ldm_rl.sandbox.config.resolve_layout`. For example, a composite backend can keep campaigns local while routing episodes and scoring to a sandbox:

```yaml
scheduler:
  slots: {episode: 4, campaign: 1, close: 2}
  backend:
    type: composite
    backends:
      local: {type: local_docker}
      remote: {type: sandbox, profile: task-cpu}
    by_kind: {campaign: local, episode: remote, close: remote}
```

Sandbox providers record lifecycle events in `data_root/sandbox/ledger.jsonl` by default; set `sandbox.ledger` to a path to override it or to `false` or an empty string to disable recording. Sandbox backend initialization reaps ledger entries owned by dead processes on the same host, plus legacy entries without host information. Infrastructure failures during scheduled scoring and paused campaign evaluations are retried with scheduler backoff, up to `scheduler.close_infra_retries` and `scheduler.campaign_infra_retries` respectively (default 3); completed receipts are retained. Retry counts are local to each backend instance.
