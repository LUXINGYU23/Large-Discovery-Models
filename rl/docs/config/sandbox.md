# Sandbox configuration

All low-level sandbox primitives (`base`, `delta`, `docker`, `fake`, `layout`,
`ledger`, `transfer`) live in the repository-wide shared package
`ldm_tts/sandbox/`. The corresponding modules under `rl/src/ldm_rl/sandbox/`
alias directly to `ldm_tts.sandbox.*` via `sys.modules` with zero duplicated
implementation, while `rl/src/ldm_rl/sandbox/config.py` provides RL's
`deploy.yaml` configuration helpers (`Execution`, `load_sandbox_config`,
`build_provider`, `resolve_profile`, `map_image`, and `resolve_layout`).

All sandbox configuration is optional. `sandbox.providers` maps names to
`{type: delta_cli, cli_bin: delta-cli, bypass_proxy: false, no_proxy: []}` or
`{type: docker, docker_bin: docker, caps: [SYS_ADMIN]}`. The CLI reads its own
credentials. `sandbox.profiles` maps names to resource settings: `provider`,
`cpu`, `memory`, optional `gpu`, `gpu_mem`, `gpu_type`, `max_life_min`, and
`ready_timeout_sec`. `sandbox.images` maps provider names and logical image names
to platform image names. `sandbox.scorer_profile` names a profile and
`sandbox.ledger` is the lifecycle JSONL path.

`sandbox.layout` selects `user`, `readonly` (`permissions` or `bind_mount`),
`egress` and `hide_platform_dirs`. `ldm_rl.sandbox.config.resolve_layout`
normalizes the effective layout by applying provider-aware RL defaults
(`delta_cli` defaults to `user: ldmagent` and `readonly: permissions`; `docker`
defaults to `user: root` and `readonly: bind_mount`; both default to
`egress: open` and `hide_platform_dirs: false`) and merging `sandbox.layout`
and optional per-profile `layout`. Initial probes, cached `sandbox_env.json`
resumes, episodes, and TTS all call `resolve_layout` so the effective layout
identity stays identical across restarts (`SandboxScorerRunner` invokes the
shared `SandboxProvider` directly without applying `TaskLayout`). Currently
only `egress: open` and `hide_platform_dirs: false` are supported;
`gateway_only` and hiding platform directories raise `ValueError`. These fields
are retained for future implementations. Permissions mode requires a non-root
user. Delta does not provide the capabilities required for bind mounts or
network filtering. `sandbox.runtime.pi` selects `mode: image`, `bundle` with a
bundle path, or `bootstrap` with a command; bundles must use gzip, not xz.

Local execution uses the existing defaults:

```yaml
scheduler: {backend: {type: local_docker}}
```

For mixed execution, configure a composite backend and route kinds to its local
and sandbox entries. The sandbox provider can be Docker or Delta:

```yaml
scheduler:
  backend:
    type: composite
    backends:
      local: {type: local_docker}
      remote: {type: sandbox, profile: task-cpu}
    by_kind: {campaign: local, episode: remote, close: remote}
sandbox:
  providers: {docker: {type: docker, caps: [SYS_ADMIN]}}
  profiles: {task-cpu: {provider: docker, cpu: 2, memory: 4Gi}}
  layout: {user: root, readonly: bind_mount, egress: open}
```

For cloud execution, map each logical image to a platform image and configure a
reachable gateway:

```yaml
scheduler: {backend: {type: sandbox, profile: task-cpu}}
sandbox:
  providers: {cloud: {type: delta_cli, cli_bin: delta-cli, bypass_proxy: true}}
  profiles: {task-cpu: {provider: cloud, cpu: 2, memory: 4Gi, gpu: 0}}
  images: {cloud: {logical-agent-image: platform-agent-image}}
  layout: {user: ldmagent, readonly: permissions, egress: open, hide_platform_dirs: false}
  runtime: {pi: {mode: image}}
  scorer_profile: task-cpu
  ledger: "{data_root}/sandbox/ledger.jsonl"
tts: {sidecar: {transport: process, harness_dir: /path/to/harnesses/pi, node: node}, tool_backend: remote}
gateway: {listen: "0.0.0.0:8900", url: "http://reachable-host:8900"}
```

A new provider implements `SandboxProvider` in `ldm_tts/sandbox/base.py`
(aliased at `ldm_rl.sandbox.base`), including idempotent cleanup and
binary-safe file operations, and is wired into `build_provider` in
`rl/src/ldm_rl/sandbox/config.py`. Directory transfer uses tar over `write`,
`read`, and `exec` via `ldm_tts/sandbox/transfer.py`. For shared `ldm_tts/sandbox/`
fast-paths, retries, and layout internals, see
[Cloud Sandbox And Unified Harness Runtime](../../../docs/cloud-sandbox.md).
