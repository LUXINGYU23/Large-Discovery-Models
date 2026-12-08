# Sandbox configuration

All sandbox configuration is optional. `sandbox.providers` maps names to
`{type: delta_cli, cli_bin: delta-cli, bypass_proxy: false, no_proxy: []}` or
`{type: docker, docker_bin: docker, caps: [SYS_ADMIN]}`. The CLI reads its own
credentials. `sandbox.profiles` maps names to resource settings: `provider`,
`cpu`, `memory`, optional `gpu`, `gpu_mem`, `gpu_type`, `max_life_min`, and
`ready_timeout_sec`. `sandbox.images` maps provider names and logical image names
to platform image names. `sandbox.scorer_profile` names a profile and
`sandbox.ledger` is the lifecycle JSONL path.

`sandbox.layout` selects `user`, `readonly` (`permissions` or `bind_mount`),
`egress` and `hide_platform_dirs`. Currently only `egress: open` and
`hide_platform_dirs: false` are supported; `gateway_only` and hiding platform
directories raise `ValueError`. These fields are retained for future implementations.
Permissions mode requires a non-root user. Delta does not provide the capabilities required for bind mounts or network
filtering. `sandbox.runtime.pi` selects `mode: image`, `bundle` with a bundle
path, or `bootstrap` with a command; bundles must use gzip, not xz.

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

A new provider implements `SandboxProvider` in `base.py`, including idempotent
cleanup and binary-safe file operations, and is selected by `build_provider`.
Directory transfer uses tar over `write`, `read`, and `exec`.
