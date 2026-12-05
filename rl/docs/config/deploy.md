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
| `gateway.url` | Gateway URL reachable from episode and sidecar containers. |
| `gateway.state_dir` | Local gateway route event directory. |
| `scheduler.slots` | Local `episode`, `campaign` and `scorer` sandbox limits. |
| `scheduler.duty_cycle` | Average in-flight requests per episode; provider admission uses max inflight / duty cycle. |
| `scheduler.lease_sec`, `heartbeat_sec` | Task lease duration and renewal interval in seconds. |
| `scheduler.retry_backoff_sec` | Delay before resampling an infrastructure failure. |
| `scheduler.throttle_ratio` | Queue-time fraction at which a timed-out episode is classified as throttled. |
| `tts.sidecar_image` | Sidecar image tag. |
| `tts.guest_dir`, `guest_cache`, `guest_task_id`, `guest_label` | Guest build and task settings; `guest_label` is a label recorded in `run.json`. |
| `verify.real_providers` | Provider/model references selected for real-provider verification. Missing key files use replay. |

The example is a single-host local/SQLite configuration. To use PostgreSQL, change
`database` to `url: postgresql://user@host:5432/ldmrl` and set `password_file` to the
host's credential file. To use S3-compatible storage, change `storage` to a mapping
with `backend: s3`, `endpoint_url`, `bucket`, `prefix`, `region`, `access_key_file`,
and `secret_key_file`. These credential fields are paths, not secrets. Install the
corresponding optional backend dependencies and rebuild the derived index and queue
after switching backends; the stored raw files remain the source of truth.

On a single Docker host, obtain the bridge gateway address with
`docker network inspect bridge --format '{{range .IPAM.Config}}{{.Gateway}}{{end}}'`.
Set `gateway.listen` to an address reachable from containers (for example
`0.0.0.0:PORT`) and `gateway.url` to `http://BRIDGE_GATEWAY:PORT`.
