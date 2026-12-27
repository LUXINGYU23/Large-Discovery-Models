# Deployment configuration

Copy `rl/config/deploy.example.yaml` outside the repository and replace its placeholders.
Use `load_deploy(Path(...))` from `ldm_rl.providers` to load it. The literal
`{data_root}` is expanded in string values, including nested mappings and lists; other
text is left intact. Choose an absolute data root accessible to the host.

| Field | Purpose |
| --- | --- |
| `data_root` | Local working root for campaign, episode and derived data. |
| `providers` | Path to the deployment's provider YAML; see [providers.md](providers.md). |
| `storage.backend` | `local` stores under data root; `s3` uses the S3-compatible settings below. |
| `database.url` | SQLite URL (the example uses a database under data root) or PostgreSQL URL. |
| `database.password_file` | PostgreSQL password file path, when needed. |
| `gateway.listen` | Host and port on which the gateway listens. |
| `gateway.url` | Gateway URL reachable from episode and sidecar containers (optional when using dynamic `gateway.advertise` + `url_file`). |
| `gateway.url_file`, `access_token_file`, `advertise` | Dynamic gateway URL publication and path-token protection for cloud sandboxes; see [gateway.md](../runbook/gateway.md) and [sandbox.md](sandbox.md). |
| `gateway.state_dir` | Local gateway route event directory. |
| `scheduler.slots` | Default `episode`, `campaign` and `scorer` sandbox limits. |
| `scheduler.backend` | Execution backend configuration (defaults to `{type: local_docker}`). Supports `local_docker`, `sandbox` (alias `delta_sandbox`), `composite`, or any registered backend type. |
| `scheduler.duty_cycle` | Average in-flight requests per episode; provider admission uses max inflight / duty cycle. |
| `scheduler.lease_sec`, `heartbeat_sec` | Task lease duration and renewal interval in seconds. |
| `scheduler.retry_backoff_sec` | Delay before resampling an infrastructure failure. |
| `scheduler.throttle_ratio` | Queue-time fraction at which a timed-out episode is classified as throttled. |
| `tts.sidecar_image` | Sidecar image tag. |
| `tts.guest_dir`, `guest_cache`, `guest_task_id`, `guest_label` | Guest build and task settings; `guest_label` is a label recorded in `run.json`. |
| `scorers.resident` | Optional list of persistent JSONL Docker scorer pools routed by verifier image. |
| `verify.real_providers` | Provider/model references selected for real-provider verification. Missing key files use replay. |

The example is a single-host local/SQLite configuration. To use PostgreSQL, change
`database` to `url: postgresql://user@host:5432/ldmrl` and set `password_file` to the
host's credential file. To use S3-compatible storage, change `storage` to a mapping
with `backend: s3`, `endpoint_url`, `bucket`, `prefix`, `region`, `access_key_file`,
and one credential mode: `access_key_file` plus `secret_key_file`, `access_key_env` plus `secret_key_env` (optionally `session_token_env`), or `credentials_file`. The latter is a JSON credential file supporting refreshable STS credentials. `addressing_style` accepts `virtual` or `path`; `bypass_proxy` adds the endpoint host to proxy exclusions. Credential fields are paths or environment variable names, not secrets. Install the
corresponding optional backend dependencies and rebuild the derived index and queue
after switching backends; the stored raw files remain the source of truth.

When `scheduler.backend` is omitted, the scheduler uses `LocalDockerBackend` with
`scheduler.slots`. An explicit `type: local_docker` entry may provide its own `slots`
mapping to override `scheduler.slots`. To mix execution backends by task kind, set
`scheduler.backend.type` to `composite` with:

- `backends`: mapping from arbitrary backend names to sub-backend configs (each with
  its own `type` and optional `slots`, inheriting `scheduler.slots` when omitted).
- `by_kind`: mapping from task kind (`episode`, `campaign`, `close`; `scorer` is
  accepted as an alias for `close`) to a backend name in `backends`. Uncovered kinds
  report `0` slots, and the composite backend must expose at least one slot in total.

On a single Docker host, obtain the bridge gateway address with
`docker network inspect bridge --format '{{range .IPAM.Config}}{{.Gateway}}{{end}}'`.
Set `gateway.listen` to an address reachable from containers (for example
`0.0.0.0:PORT`) and `gateway.url` to `http://BRIDGE_GATEWAY:PORT`.

Optional sandbox providers, profiles, layouts, image mappings, and execution
settings are described in [sandbox.md](sandbox.md). Existing deployment files
need no sandbox keys.

`scorers.resident` configures one or more persistent JSONL Docker scorer pools
that keep heavy verifier processes (for example, GPU structure predictors with
large read-only model/asset mounts) alive across jobs. Each enabled entry
specifies `image`, `entrypoint`, optional `gpus` (one worker container pinned per
GPU ID) or `workers` (default `1` for CPU-only pools), optional read-only
`mounts` (`{source, target}`), optional `expected_image_id` and
`expected_model_revision` pins, and container resource limits (`cpus`,
`memory_gb`, `pids_limit`, `tmpfs_size`, `init_timeout_sec`). When enabled,
`build_scorer_runner` wraps the configured fallback runner in
`RoutingScorerRunner` so matching verifier images dispatch to the resident pool
while all other images continue using the fallback runner. Pools are lazily
initialized on first use and closed in `cli.py` `finally`.
