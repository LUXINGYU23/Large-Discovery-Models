# Sandbox configuration

All sandbox configuration is optional. `sandbox.providers` maps names to
`{type: delta_cli, cli_bin: delta-cli, bypass_proxy: false, no_proxy: []}` or
`{type: docker, docker_bin: docker, network: none, caps: [SYS_ADMIN], env: {}, env_from_file: {}}`
(plus optional `allowed_tool_profiles: [tools-design-v1]`).
The CLI reads its own credentials. For Docker providers:

- `network` defaults to `none` (kernel-level offline, no public egress).
  `DockerSandbox.expose()` fails closed on `network: none`. Callers requiring
  container-to-host connectivity (`SandboxEpisodeRunner` connecting to the model
  gateway, or `warm_http` scorers) must explicitly configure an `--internal`
  Docker network (recommended, no public egress) or `bridge`.
- `env` accepts POSIX shell identifier keys (`[A-Za-z_][A-Za-z0-9_]*`).
- `env_from_file` reads each secret file once at provider construction time,
  strips trailing `\r\n` only, rejects empty/NUL content, overrides matching keys
  in `env`, and marks those keys as secrets. `sandbox reap` and scorers pass
  `load_env=False` so they never read or inherit agent tool credentials.
- All Docker provider env entries are provisioned inside the container at
  `/ldm/guest_env.json` (`0600 root:root`) and merged at exec time by an
  isolated `python3 -I -S` loader running from `/` before dropping privileges —
  never passed via `docker run -e` or `docker exec` argv.
- `allowed_tool_profiles` (optional) restricts which case `metadata.tool_profile`
  values may use the provider. **Omit** it for unrestricted non-design providers;
  an explicit empty list `[]` rejects every case. Providers carrying
  `BIO_TOOL_GATEWAY_URL` or `BIO_TOOL_GATEWAY_TOKEN` always fail closed unless
  `metadata.tool_profile == "tools-design-v1"`.

`sandbox.profiles` maps names to resource settings: `provider`,
`cpu`, `memory`, optional `gpu`, `gpu_mem`, `gpu_type`, `max_life_min`, and
`ready_timeout_sec`. `sandbox.images` maps provider names and logical image names
to platform image names. `sandbox.scorer_profile` names a profile and
`sandbox.ledger` is the lifecycle JSONL path.

`sandbox.layout` selects `user`, `readonly` (`permissions` or `bind_mount`),
`egress` and `hide_platform_dirs`. Currently only `egress: open` and
`hide_platform_dirs: false` are supported; `gateway_only` and hiding platform
directories raise `ValueError`. Note that `layout.egress: open` satisfies layout
validation only and does not override Docker's `--network none`. These fields are
retained for future implementations.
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
  # Use an --internal Docker network (recommended, no public egress) or bridge when
  # routing SandboxEpisodeRunner or warm_http scorers to Docker.
  providers: {docker: {type: docker, network: ldm-net, caps: [SYS_ADMIN]}}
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

`sandbox.scorer_pool` controls scorer sandbox reuse (optional; defaults to
`mode: warm_http`, set `mode: ephemeral` to opt out). In `warm_http` mode, an
authenticated HTTP/1.1 scoring daemon is injected at startup into reusable
exclusive single-job warm scorer sandboxes, bounded by a global physical cap
`max_total_sandboxes` (defaults to `scheduler.slots.scorer`, or `4` if unset,
covering both warm workers and ephemeral fallbacks). Additional options:
`idle_ttl_sec` (default `180`), `max_jobs_per_sandbox` (default `300`),
`life_margin_sec` (default `180`), `ephemeral_memory_threshold_gb` (default
`20`), `daemon_port` (default `18080`), `max_body_bytes` (default `16777216`),
`bootstrap_timeout_sec` (default `30`), and `poll_wait_sec` (default `15`).
Cases with embedded shell mount paths, payloads exceeding `max_body_bytes`,
`memory_gb >= ephemeral_memory_threshold_gb`, or pre-dispatch bootstrap failures
automatically fall back to ephemeral execution under the same physical cap.

`sandbox.standby_pool` controls single-use pre-warmed agent sandboxes
(optional; defaults to `enabled: true` with demand-driven `default_prefetch: 0`,
set `enabled: false` to opt out). When enabled and pending same-image demand is
reported, untouched agent sandboxes are prefetched up to `target_standby`
(default `2`), aged out after `standby_ttl_sec` (default `120`), created with
extra lifetime slack (`life_margin_min`, default `5`), transferred once per
episode or TTS leaf, and never reused. Both pools are lazily initialized by
`open_deployment` (creating zero sandboxes/threads until used), shared across
`RunContext`, and closed in `cli.py` `finally` and `atexit`.

A new provider implements `SandboxProvider` in `base.py`, including idempotent
cleanup and binary-safe file operations, and is selected by `build_provider`.
Directory transfer uses tar over `write`, `read`, and `exec`.
