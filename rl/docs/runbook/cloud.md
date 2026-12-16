# Cloud sandbox runbook (Delta Infra)

This runbook covers end-to-end deployment and operation on Delta Infra
unprivileged cloud sandboxes (no Docker daemon, no KVM, no `CAP_SYS_ADMIN`).
For object storage and STS setup, see the [Aliyun OSS and STS guide](oss.md).
For schema details, see [sandbox configuration](../config/sandbox.md) and
[deployment configuration](../config/deploy.md).

## Architecture

A full cloud deployment splits execution across three unprivileged container
images plus an external object store (Aliyun OSS):

1. **Controller sandbox (`ldmrl-controller:v7`, or `v1` for D609-only legacy clusters)**:
   - Runs the recording gateway (`0.0.0.0:8900`, advertised via
     `sandbox_expose` and protected by a random path token `/k/<token>`).
   - Runs the scheduler, SQLite index, sandbox ledger, Pi sidecar as a bare
     Node process (`ProcessTransport`), `RemoteToolHost`, and `DeltaCliSandbox`.
   - Holds short-lived credentials in memory-backed `/dev/shm` (`0600`) only.
2. **Agent sandbox (`ldmrl-db-agent:v1` shared by DB36 and DB37-train, or `<case>-agent:v1`, e.g. `ldmrl-d609-agent:v1`)**:
   - Runs as non-root `ldmagent` with `readonly: permissions`, `egress: open`,
     and `hide_platform_dirs: false`.
   - Single-layer flattened with all evaluator code and hidden references
     removed. Receives **zero** API keys, Delta tokens, or OSS credentials.
   - Serves both TTS Route B remote tool turns (`open` / `exec` / file ops /
     `sync`) and Student episodes (`EpisodeRunner`).
3. **Scorer sandbox (`ldmrl-scorer-<pack>:v2` for DB36 packs `s1`–`s4`, `:v1` for DB37-train packs `s1/s2/s3/s4/s6`, or `ldmrl-d609-scorer:v1`)**:
   - Black-box ground-truth evaluator. Only receives `/input/candidate.json`
     and returns `/output/report.json`. Never used as an agent image and holds
     zero credentials.
   - For DB36 cases, `SandboxScorerRunner` scales CPU and memory to
     `max(profile, case)` and drops root scorer images (e.g. DAFoam `s4`) to
     UID/GID `65534:65534`.

All agent sandboxes are strictly single-use and destroyed immediately upon
completion (`RemoteToolHost.close()` for TTS leaves and `SandboxEpisodeRunner`
`finally`). By default, `sandbox.scorer_pool.mode: warm_http` reuses exclusive
1-job-at-a-time warm scorer sandboxes (authenticated via per-sandbox
HMAC-SHA256) with automatic ephemeral fallback, idle TTL reaping, and `cli.py`
`finally` + `cloud_flow.sh` `sandbox reap` teardown; `sandbox.standby_pool.enabled: true`
(demand-driven, `default_prefetch: 0`) hides agent cold-start latency via a
single-use pre-warmed standby pool. Set `scorer_pool.mode: ephemeral` or
`standby_pool.enabled: false` in `deploy.yaml` to opt out.

## 1. Prerequisites on the trusted control host

1. **Install and authenticate `delta-cli`**:
   - Authenticate `delta-cli` so `~/.delta-infra/config.json` exists with mode
     `0600`.
   - Verify account access and CPU-only images:

     ```sh
     delta-cli usage
     delta-cli sandbox images --cpu-only
     ```

2. **Build and register the custom images**:
   - For unified **DB36 + D609** deployments, build and export on a Docker host with
     `rl/scripts/build_db36_images.sh --export-dir <export_dir> --delta-cli /path/to/delta-cli`
     (produces the shared `ldmrl-controller:v7` and `ldmrl-db-agent:v1`,
     plus the 4 DB36 `:v2` scorer packs `s1`–`s4`: `pysci-core:v2`
     26 tasks, `phys-heavy:v2` 6 tasks, `ubuntu-sim:v2` 2, `dafoam:v2` 2;
     verified by offline non-root oracle probes and exported as
     `.tar.gz` archives alongside `manifest.json` and `SHA256SUMS.txt`).
   - For **DB37-train** RL rollout sampling (37 tasks in
     `src/ldm_rl/cases/db37_train/`, strictly disjoint from `db36`), share the
     same `ldmrl-controller:v7` and `ldmrl-db-agent:v1` alongside the 5 `:v1`
     scorer packs (`pysci-core:v1` 29, `phys-heavy:v1` 4, `ubuntu-sim:v1` 2,
     `openfoam:v1` 1, `openmkm:v1` 1; `dafoam` omitted).
   - For **D609** agent/scorer images, build with `rl/scripts/build_d609_images.sh`
     (produces `ldmrl-d609-agent:v1`, `ldmrl-d609-scorer:v1`, and legacy
     `ldmrl-controller:v1`).
   - Push the built images directly to the platform Harbor/OCI registry with
     `rl/scripts/push_registry.py --config ~/.config/ldm-rl/<registry>.json`
     (streams credentials over stdin into an ephemeral `/dev/shm`
     `DOCKER_CONFIG` removed on exit, leaving no password on the build host and
     avoiding OSS tarball staging). Pushed images under the configured project
     (e.g. `opensandbox/<name>:<tag>`) automatically appear in
     `delta-cli sandbox images --cpu-only` as `<name>:<tag>`. Passing
     `--export-dir` to `build_db36_images.sh` is only needed for offline
     tarball backups.
3. **Prepare secrets outside the repository** (all `0600` on the trusted host):
   - `~/.delta-infra/config.json` — Delta CLI credentials
   - `~/.config/ldm-rl/aliyun_oss.json` — Aliyun RAM user key (`sts:AssumeRole`
     only; see [oss.md](oss.md))
   - `~/.config/ldm-rl/registry.json` — optional OCI/Harbor registry
     credentials (`registry`, `project`, `username`, `password`) for direct
     image push via `rl/scripts/push_registry.py`
   - `~/.config/ldm-rl/<provider>_api_key` — upstream model provider key (for
     example `deepseek_api_key`)

   Never place credentials in git, case directories, Docker images, command
   arguments, or logs.

## 2. Deployment configuration template (`deploy.yaml`)

Create a `deploy.yaml` inside the controller working directory (outside git)
with placeholders replaced:

```yaml
data_root: /tmp/ldmrl-run/data
providers: /tmp/ldmrl-run/providers.yaml
storage:
  backend: s3
  endpoint_url: https://oss-<region>.aliyuncs.com
  bucket: <BUCKET>
  prefix: rl_test/<RUN_ID>
  region: <region>
  addressing_style: virtual
  credentials_file: /dev/shm/ldmrl-oss.json
database:
  url: "sqlite:///{data_root}/index/ldmrl.sqlite"
scheduler:
  backend: {type: sandbox, profile: task-cpu}
  slots: {episode: 4, campaign: 1, scorer: 8}
  duty_cycle: 1.0
  lease_sec: 600
  heartbeat_sec: 30
  retry_backoff_sec: 5
  throttle_ratio: 0.2
sandbox:
  providers:
    cloud: {type: delta_cli, cli_bin: delta-cli, bypass_proxy: false}
  profiles:
    task-cpu:
      provider: cloud
      cpu: 2
      memory: 4Gi
      gpu: 0
      max_life_min: 45
      ready_timeout_sec: 300
    scorer-cpu:
      provider: cloud
      cpu: 2
      memory: 4Gi
      gpu: 0
      max_life_min: 20
      ready_timeout_sec: 300
  images:
    cloud:
      ldmrl-d609-agent:v1: ldmrl-d609-agent:v1
      ldmrl-d609-scorer:v1: ldmrl-d609-scorer:v1
  layout:
    user: ldmagent
    readonly: permissions
    egress: open
    hide_platform_dirs: false
  runtime:
    pi: {mode: image}
  scorer_profile: scorer-cpu
  scorer_pool:
    mode: warm_http
    max_total_sandboxes: 4
    idle_ttl_sec: 180
    max_jobs_per_sandbox: 300
    ephemeral_memory_threshold_gb: 20
  standby_pool:
    enabled: true
    target_standby: 2
    standby_ttl_sec: 120
    life_margin_min: 5
  ledger: "{data_root}/sandbox/ledger.jsonl"
tts:
  sidecar:
    transport: process
    harness_dir: /opt/ldm-rl/harnesses/pi
    node: node
  tool_backend: remote
gateway:
  listen: "0.0.0.0:8900"
  local_url: "http://127.0.0.1:8900"
  advertise:
    mode: sandbox_expose
    provider: cloud
    sandbox_id_env: OPENSANDBOX_ID
    port: 8900
  state_dir: "{data_root}/gateway"
  url_file: /tmp/ldmrl-run/gateway-url
  access_token_file: /dev/shm/gw-token
```

Key settings:

- **`scheduler.slots.scorer` & `sandbox.scorer_pool`**: `slots.scorer` bounds
  parallel scoring workers in TTS and RL `close` tasks; when
  `sandbox.scorer_pool.mode: warm_http` is enabled, `max_total_sandboxes` acts
  as the global physical cap across both warm workers and ephemeral fallbacks
  (heavy-memory tasks `>= ephemeral_memory_threshold_gb`, oversized payloads, or
  legacy shell-mounted graders). Tasks requiring `shm_mb > 0` or `tmpfs_exec`
  run a capability preflight before grading and abort with `ScorerInfraError`
  if the sandbox cannot satisfy them.
- **`sandbox.standby_pool`**: when `enabled: true`, prefetches up to
  `target_standby` untouched agent sandboxes with lifetime slack
  (`ceil(standby_ttl_sec / 60) + life_margin_min`) and reaps unclaimed standbys
  after `standby_ttl_sec` and on CLI exit.
- **`max_life_min`**: set `task-cpu` above the agent profile `wall_time_sec`
  (30 minutes → `max_life_min: 45`) and set the controller's `--max-life` above
  the expected campaign wall time (for example `240` minutes for a 10-round
  campaign).
- **`shared_workspace: false`**: always disable shared workspaces on controller,
  agent, and scorer sandboxes so `/dev/shm` and `/workspace` never leak across
  sandboxes.
- **`gateway.access_token_file`**: generate a random URL-safe token in
  `/dev/shm/gw-token` (`0600`). Because `sandbox_expose` publishes a public URL,
  every request must carry `/k/<token>`. Protect gateway URLs and logs.

See `rl/config/providers.example.yaml` and [providers.md](../config/providers.md)
for `providers.yaml` (point `auth.key_file` to `/dev/shm/<provider>_api_key`).

## 3. Step-by-step cloud launch workflow

### Step 1 — Create the controller sandbox

```sh
CREATE_OUT=$(delta-cli sandbox create \
  --image-name ldmrl-controller:v7 \
  --cpu 4 --memory 8Gi --gpu 0 \
  --max-life 240 \
  --shared-workspace=false \
  --ready-timeout 300)
CONTROLLER_SID=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["data"]["sandbox_id"])' "$CREATE_OUT")
```

### Step 2 — Inject runtime credentials into controller `/dev/shm` (`0600`)

```sh
delta-cli sandbox write "$CONTROLLER_SID" \
  --path /dev/shm/delta-infra-config.json \
  --source "$HOME/.delta-infra/config.json"

delta-cli sandbox write "$CONTROLLER_SID" \
  --path /dev/shm/deepseek_api_key \
  --source "$HOME/.config/ldm-rl/deepseek_api_key"

delta-cli sandbox run "$CONTROLLER_SID" --format json --timeout 30 --command 'set -euo pipefail
chmod 600 /dev/shm/delta-infra-config.json /dev/shm/deepseek_api_key
mkdir -p "$HOME/.delta-infra"
ln -sf /dev/shm/delta-infra-config.json "$HOME/.delta-infra/config.json"
'
```

### Step 3 — Start prefix-scoped OSS STS auto-refresh on the control host

```sh
python3 -u rl/scripts/oss_sts.py issue \
  --sandbox "$CONTROLLER_SID" \
  --cli-bin delta-cli \
  --role-arn "acs:ram::<ACCOUNT_ID>:role/<ROLE_NAME>" \
  --bucket "<BUCKET>" \
  --prefix "rl_test" \
  --duration 3600 \
  --refresh-every 1200 &
STS_PID=$!
```

### Step 4 — Verify with a `$0` fake-upstream cloud smoke (optional)

Before spending provider tokens on a new image or cluster, run the official
scripted-upstream smoke inside the controller:

```sh
delta-cli sandbox run-bg "$CONTROLLER_SID" --wait --cancel-on-timeout --timeout 1200 --format json --command '
cd /opt/ldm-rl/rl
bash scripts/smoke_cloud.sh --case src/ldm_rl/cases/d609/case.yaml --deploy /tmp/d609-cloud.yaml
'
```

`smoke_cloud.sh` overrides rounds/pool/batch to small values (`rounds=2`,
`submit_max <= 4`, `pool_size <= 16`, `k <= 2`), validates remote TTS,
`sandbox_expose` gateway, cloud episodes, cloud scoring, and all three reward
types, reaps sandboxes, and prints `SMOKE_CLOUD_OK`.

### Step 5 — Launch the real cloud pipeline

For multi-hour runs, launch `scripts/cloud_flow.sh` detached (`setsid`) inside
the controller so a transient control-host disconnect never cancels the run:

- **TTS sampling + snapshot export only** (`--through-stage export`):

  ```sh
  bash scripts/cloud_flow.sh \
    --deploy /tmp/ldmrl-run/deploy.yaml \
    --case src/ldm_rl/cases/d609/case.yaml \
    --teacher deepseek/deepseek-v4-flash \
    --student deepseek/deepseek-v4-flash \
    --run-id "<RUN_ID>" \
    --m 2 --reward all --through-stage export
  ```

- **Full RL data production** (TTS + export + Student episodes + Group Close +
  all 3 rewards): change `--through-stage export` to `--through-stage reward`.

Alternatively, `remote_run.py` can launch a committed snapshot against a
configured `delta_sandbox` target (`--detach` / `--attach` / `--stop`):

```sh
python3 rl/scripts/remote_run.py --remote-config /path/to/targets.json --remote cloud --slot cloud --detach -- \
  bash scripts/cloud_flow.sh --deploy /path/to/deploy.yaml --case /path/to/case.yaml \
    --teacher provider/model --student provider/model --run-id example --m 2 --reward all --through-stage reward
```

## 4. Monitoring, reaping, and cleanup

- **Active sandboxes**: `delta-cli sandbox list --status running` (expect at most
  `1 + leaves` during TTS expansion or `1 + slots.scorer` during batch scoring).
- **Progress inside controller**: inspect
  `data/campaigns/<case>/<run_id>/checkpoint.json` (`state.next_round`,
  `observations`), `receipts/r*.jsonl`, `gateway/index.jsonl`, and
  `data/sandbox/ledger.jsonl`.
- **Reap orphaned sandboxes**: `cloud_flow.sh` runs `sandbox reap` on exit.
  After an interrupted controller, run:

  ```sh
  python -m ldm_rl.cli sandbox reap --deploy /path/to/deploy.yaml
  ```

  If the old controller was destroyed, pass `--all-hosts` from a new controller
  sharing the same ledger (only after confirming no other live controller shares
  that ledger), and reconcile with `delta-cli sandbox list --status running`.
- **Teardown**: once the run finishes and OSS outputs are verified, stop the
  local `oss_sts.py` refresher (`kill "$STS_PID"`) and destroy the controller
  sandbox (`delta-cli sandbox kill "$CONTROLLER_SID"`). Confirm
  `delta-cli sandbox list --status running` shows zero leftover sandboxes from
  your run.

## 5. Performance and troubleshooting

- **Fast sync exec & inline small outputs**: `DeltaCliSandbox` uses synchronous
  `delta-cli sandbox run` for commands with `timeout_sec <= 60` (layout setup,
  tar transfer, directory creation, remote file tools) and inlines small
  `stdout`/`stderr` (`<= 4096 B`) in `result_summary` to avoid extra `read`
  round-trips. Commands with `timeout_sec > 60` (scorer and long agent commands)
  use `run-bg --wait --cancel-on-timeout`.
- **Transient concurrency & network retries**: idempotent `delta-cli` calls
  (`create` with `--idempotency-key`, `working-directory`, `write`, `read`,
  `stat`, `expose`, `kill`) and pre-connect `exec` DNS/TCP dial failures
  automatically retry up to 4 times with jittered exponential backoff (covering
  network errors, `429`/`502`/`503`/`504`, rate limits, and `frpc` download
  glitches while excluding quota errors). Warm scorer `POST /v1/jobs` drops
  verify daemon `boot_id` via `/v1/jobs/poll` and safely retry only when the
  exact same live daemon confirms `not_found`, while poll loops tolerate up to
  6 consecutive transient transport/5xx errors. Post-connect `exec` or unknown
  warm-daemon disconnects raise `SandboxUnknownState` / `ScorerInfraError(ambiguous=True)`
  rather than blindly re-executing. Standby-claimed agent sandboxes that fail
  pre-run setup automatically recover once on a fresh sandbox.
- **Cluster DNS latency (`ndots:5`)**: Kubernetes clusters often inject
  `options ndots:5` into `/etc/resolv.conf`, causing external lookups
  (`delta-cli`, OSS, provider APIs) to try multiple search domains first.
  `ldmrl-controller:v7` (and `v1`/`v3`–`v6`) sets `RES_OPTIONS="ndots:1 timeout:1 attempts:5"` for
  glibc/Python clients. Because `delta-cli` is a static Go binary that reads
  `/etc/resolv.conf` directly, ask cluster infra to configure
  `dnsConfig.options: [{name: ndots, value: "1"}]` (and ensure all CoreDNS
  replicas are healthy) if `delta-cli` calls show multi-second DNS stalls.
- **Fresh checkout dependencies on Delta**: `remote_run.py` automatically
  symlinks `/opt/ldm-rl/rl/tools/pi_normalize/node_modules`,
  `/opt/ldm-rl/harnesses/pi/node_modules`, and `/opt/ldm-rl/harnesses/pi/dist`
  into unpacked Delta checkouts so response normalization and process-mode
  sidecars run without network npm installs.
- **Gateway reachability**: if `gateway-url` is not published, verify
  `OPENSANDBOX_ID` is set in the controller environment, `delta-cli` auth works,
  and `sandbox expose` is enabled for the account.
- **Permissions layout**: `readonly: permissions` requires a non-root agent user
  (`ldmagent`) and root-owned `/workspace/inputs`; never silently weaken to a
  writable layout.
