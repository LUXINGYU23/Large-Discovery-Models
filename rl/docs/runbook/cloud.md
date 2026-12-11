# Cloud sandbox runbook (Delta Infra)

This runbook covers end-to-end deployment and operation on Delta Infra
unprivileged cloud sandboxes (no Docker daemon, no KVM, no `CAP_SYS_ADMIN`).
For S3-compatible object storage setup, see [storage backends](../config/backends.md).
For schema details, see [sandbox configuration](../config/sandbox.md) and
[deployment configuration](../config/deploy.md).

## Architecture

A full cloud deployment splits execution across three unprivileged container
images plus an optional S3-compatible object store:

1. **Controller sandbox (`ldmrl-controller:v1`)**:
   - Built from `rl/docker/controller/Dockerfile` (official Debian/PyPI defaults
     with optional mirror build-args, `RES_OPTIONS` for DNS resilience, and an
     explicit source whitelist).
   - Runs the recording gateway (`0.0.0.0:8900`, advertised via
     `sandbox_expose` and protected by a random path token `/k/<token>`).
   - Runs the scheduler, SQLite index, sandbox ledger, root Pi sidecar
     (`harnesses/pi`, protocol `0.5.0`) as a bare Node process
     (`ProcessTransport`), `RemoteToolHost`, and the repository-wide shared
     `DeltaCliSandbox` (`ldm_tts/sandbox/delta.py`, aliased at
     `ldm_rl.sandbox.delta`).
   - Holds short-lived credentials in memory-backed `/dev/shm` (`0600`) only.
2. **Agent sandbox (`images.agent` in case YAML, e.g. `ldmrl-dev-agent:d085`)**:
   - Runs as non-root `ldmagent` with `readonly: permissions`, `egress: open`,
     and `hide_platform_dirs: false` (normalized via
     `ldm_rl.sandbox.config.resolve_layout` across initial probes, resumes,
     TTS, episodes, and scorers).
   - Single-layer flattened with all evaluator code and hidden references
     removed. Receives **zero** API keys, Delta tokens, or object-storage
     credentials.
   - Serves both TTS Route B remote tool turns (`open` / `exec` / file ops /
     `put_resource` / `sync` / `release`) and Student episodes
     (`EpisodeRunner`).
3. **Scorer sandbox (`images.scorer` in case YAML, e.g. `ldm-discovery-bench100:d085`)**:
   - Black-box ground-truth evaluator. Only receives `/input/candidate.json`
     and returns `/output/report.json`. Never used as an agent image and holds
     zero credentials.

All child sandboxes are ephemeral and destroyed upon completion
(`RemoteToolHost` `release` / `close` for committed TTS turns,
`SandboxScorerRunner.run()` `finally` block for scorers, and `cloud_flow.sh`
`sandbox reap` on exit).

## 1. Prerequisites on the trusted control host

1. **Install and authenticate `delta-cli`**:
   - Authenticate `delta-cli` so `~/.delta-infra/config.json` exists with mode
     `0600`.
   - Verify account access and CPU-only images:

     ```sh
     delta-cli usage
     delta-cli sandbox images --cpu-only
     ```

2. **Build and register the controller and case images**:
   - Build the controller image from the repository root on a Docker host,
     passing `--build-context extrabin=...` with a directory containing the
     Linux `delta-cli` binary so `/usr/local/bin/delta-cli` is installed in the
     image (`delta-cli` is required inside a Delta cloud controller for both
     `DeltaCliSandbox` and `gateway.advertise.mode: sandbox_expose`; omitting
     `extrabin` leaves `delta-cli` absent and fails with `FileNotFoundError`):

     ```sh
     docker build \
       --build-context extrabin=/path/to/dir-with-delta-cli \
       -f rl/docker/controller/Dockerfile \
       -t ldmrl-controller:v1 .
     ```

     Official Debian and PyPI sources are used by default and can be overridden
     with `--build-arg DEBIAN_MIRROR=...` and `--build-arg UV_INDEX_URL=...`.
   - Build your case's agent and scorer images (for example via
     `rl/scripts/build_agent_image.sh` and your case scorer build) and upload
     all three image tarballs to the platform registry so they appear in
     `delta-cli sandbox images` with `cpu_only=True`.
   - **Runtime Discovery Suite provisioning**: cases with
     `backend: discovery_suite` (such as `dev_d085` or `dev_d313`) import
     `discovery_suite` inside `CaseAdapter`. Never bake private Discovery Suite
     packages or credentials into `ldmrl-controller:v1`. On Docker hosts, mount
     the read-only Discovery Suite directory at runtime
     (`-v /path/to/ds:/opt/ds:ro -e PYTHONPATH=/opt/ds`). On Delta controller
     sandboxes (where host bind mounts are unavailable), stage the read-only
     Discovery Suite directory into `/opt/ds` at runtime as shown in Step 2 and
     prepend `/opt/ds` to `PYTHONPATH` in every controller command.
3. **Prepare secrets outside the repository** (all `0600` on the trusted host):
   - `~/.delta-infra/config.json` — Delta CLI credentials
   - `~/.config/ldm-rl/<provider>_api_key` — upstream model provider key (for
     example `deepseek_api_key`)
   - Optional S3-compatible storage credentials — static key files
     (`access_key_file` / `secret_key_file`) or a refreshable JSON
     `credentials_file` written to `/dev/shm/ldmrl-s3.json` (see
     [storage backends](../config/backends.md))

   Never place credentials in git, case directories, Docker images, command
   arguments, or logs.

## 2. Deployment configuration template (`deploy.yaml`)

Create a `deploy.yaml` inside the controller working directory (outside git)
with placeholders replaced. If you use `storage: {backend: local}` instead of
external S3 storage, all artifacts stay inside the ephemeral controller
filesystem (for example `/tmp/ldmrl-run/data`) and must be copied out of the
sandbox before teardown (see Section 4):

```yaml
data_root: /tmp/ldmrl-run/data
providers: /tmp/ldmrl-run/providers.yaml
storage:
  backend: s3
  endpoint_url: https://s3.<region>.example.com
  bucket: <BUCKET>
  prefix: rl_test/<RUN_ID>
  region: <region>
  addressing_style: virtual
  credentials_file: /dev/shm/ldmrl-s3.json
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
      # Left-hand keys must exactly match `images.agent` and `images.scorer` in
      # the target case YAML (example below uses `src/ldm_rl/cases/dev_d085/case.yaml`):
      ldmrl-dev-agent:d085: <platform-agent-image>
      ldm-discovery-bench100:d085: <platform-scorer-image>
  layout:
    user: ldmagent
    readonly: permissions
    egress: open
    hide_platform_dirs: false
  runtime:
    pi: {mode: image}
  scorer_profile: scorer-cpu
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

- **`sandbox.images.<provider>`**: `map_image` performs exact key lookup against
  the logical image names declared in the case YAML (`images.agent` and
  `images.scorer`, for example `ldmrl-dev-agent:d085` and
  `ldm-discovery-bench100:d085` for `dev_d085`). Any unmapped logical name is
  passed verbatim to `delta-cli sandbox create`.
- **`scheduler.slots.scorer`**: controls parallel cloud scorer sandboxes during
  TTS evaluation (`_BatchEvaluator` runs up to `slots.scorer` concurrent scorer
  sandboxes, writing durable per-candidate receipts to `receipts/r<t>.jsonl` so
  interrupted batches replay without re-scoring).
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
  --image-name ldmrl-controller:v1 \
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

If using `storage.backend: s3`, also write the S3 credential file (for example
`/dev/shm/ldmrl-s3.json`, mode `0600`) and keep any short-lived STS token file
refreshed from the trusted host; `S3Storage` automatically reloads expiring
`credentials_file` tokens.

For cases that depend on Discovery Suite (such as `dev_d085` or `dev_d313`),
also stage the read-only Discovery Suite package tree into `/opt/ds` inside the
controller sandbox (skip this for self-contained cases that do not import
`discovery_suite`):

```sh
# Package the trusted host's Discovery Suite directory (containing `discovery_suite/`)
# and unpack it read-only inside the controller sandbox:
tar -C /path/to/discovery-suite-parent -czf /tmp/ds.tar.gz discovery_suite
delta-cli sandbox write "$CONTROLLER_SID" --path /tmp/ds.tar.gz --source /tmp/ds.tar.gz
rm -f /tmp/ds.tar.gz

delta-cli sandbox run "$CONTROLLER_SID" --format json --timeout 60 --command 'set -euo pipefail
mkdir -p /opt/ds
tar -xzf /tmp/ds.tar.gz -C /opt/ds
rm -f /tmp/ds.tar.gz
chmod -R a-w /opt/ds
'
```

### Step 3 — Verify with a `$0` fake-upstream cloud smoke (optional)

Before spending provider tokens on a new image or cluster, run the official
scripted-upstream smoke inside the controller (setting `PYTHONPATH` to include
`/opt/ds` so `CaseAdapter` can import `discovery_suite` for `dev_d085`):

```sh
delta-cli sandbox run-bg "$CONTROLLER_SID" --wait --cancel-on-timeout --timeout 1200 --format json --command 'set -euo pipefail
export PYTHONPATH="/opt/ds:${PYTHONPATH:-}"
cd /opt/ldm-rl/rl
bash scripts/smoke_cloud.sh --case src/ldm_rl/cases/dev_d085/case.yaml --deploy /tmp/ldmrl-run/deploy.yaml
'
```

`smoke_cloud.sh` overrides rounds/pool/batch to small values (`rounds=2`,
`submit_max <= 4`, `pool_size <= 16`, `k <= 2`), validates remote TTS,
`sandbox_expose` gateway, cloud episodes, cloud scoring, and all three reward
types, reaps sandboxes, and prints `SMOKE_CLOUD_OK`.

### Step 4 — Launch the real cloud pipeline

For multi-hour runs, launch `scripts/cloud_flow.sh` detached (`setsid`) inside
the controller so a transient control-host disconnect never cancels the run
(prepend `/opt/ds` to `PYTHONPATH` for Discovery Suite cases):

- **TTS sampling + snapshot export only** (`--through-stage export`):

  ```sh
  export PYTHONPATH="/opt/ds:${PYTHONPATH:-}"
  bash scripts/cloud_flow.sh \
    --deploy /tmp/ldmrl-run/deploy.yaml \
    --case /path/to/case.yaml \
    --teacher deepseek/deepseek-v4-flash \
    --student deepseek/deepseek-v4-flash \
    --run-id "<RUN_ID>" \
    --m 2 --reward all --through-stage export
  ```

- **Full RL data production** (TTS + export + Student episodes + Group Close +
  all 3 rewards): change `--through-stage export` to `--through-stage reward`.

Alternatively, `rl/scripts/remote_run.sh` (which delegates to the unified root
`scripts/remote_run.sh` / `scripts/remote_run.py` with `--project rl --workdir rl`)
can launch a committed snapshot against a configured `delta_sandbox` target
(`--detach` / `--attach` / `--stop`):

```sh
rl/scripts/remote_run.sh --remote-config /path/to/remote.yaml --remote delta-cpu --slot dc-cloud --detach -- \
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
- **Teardown**:
  - **If using `storage.backend: local`**, **export and verify all local
    artifacts before killing the controller sandbox**—destroying the sandbox
    permanently deletes `/tmp/ldmrl-run/data` (campaigns, episodes, receipts,
    snapshots, and rewards):

    ```sh
    delta-cli sandbox run "$CONTROLLER_SID" --format json --timeout 300 --command \
      'tar -C /tmp/ldmrl-run -czf /tmp/ldmrl-run-data.tar.gz data'
    delta-cli sandbox read "$CONTROLLER_SID" \
      --path /tmp/ldmrl-run-data.tar.gz \
      --output ./ldmrl-run-data.tar.gz
    tar -tzf ./ldmrl-run-data.tar.gz >/dev/null
    ```

  - Once external S3 outputs (or the copied-out local archive above) are
    verified readable, stop any external credential refresher if used and
    destroy the controller sandbox (`delta-cli sandbox kill "$CONTROLLER_SID"`).
    Confirm `delta-cli sandbox list --status running` shows zero leftover
    sandboxes from your run.

## 5. Performance and troubleshooting

- **Split sync/async exec & inline small outputs**: the shared
  `DeltaCliSandbox` (`ldm_tts/sandbox/delta.py`, aliased at
  `ldm_rl.sandbox.delta`) uses synchronous `delta-cli sandbox run --format json`
  for short internal operations without `cancel` and `timeout_sec <= 60`
  (layout setup, tar transfer, directory creation, remote file tools).
  Cancellable or long-running commands (`cancel` provided or
  `timeout_sec > 60`, such as model `bash` calls, episodes, and scorers) submit
  with `delta-cli sandbox run-bg` to obtain an `execution_id`, then stream logs
  (`logs --stream`) or poll status (`logs --execution-id`), issuing
  `delta-cli sandbox cancel` on cancellation. Both paths inline small
  `stdout`/`stderr` (`<= 4096 B`) as base64 (`out_b64`/`err_b64`) in the JSON
  summary and fall back to reading `{path}/summary` and `log_file` when CLI
  output is truncated.
- **Transient network retries**: idempotent `delta-cli` calls (`create` with
  `--idempotency-key`, `working-directory`, `write`, `read`, `stat`, `expose`,
  `kill`) and pre-connect `exec` DNS/TCP dial failures automatically retry on
  transient network errors (up to 3 total attempts; up to 4 for `kill`). Once
  an `execution_id` is obtained, `exec` never re-submits the
  command and raises `SandboxUnknownState` on unrecoverable post-connect
  interruptions.
- **Cluster DNS latency (`ndots:5`)**: Kubernetes clusters often inject
  `options ndots:5` into `/etc/resolv.conf`, causing external lookups
  (`delta-cli`, S3 endpoints, provider APIs) to try multiple search domains first.
  `ldmrl-controller:v1` sets `RES_OPTIONS="ndots:1 timeout:1 attempts:5"` for
  glibc/Python clients. Because `delta-cli` is a static Go binary that reads
  `/etc/resolv.conf` directly, ask cluster infra to configure
  `dnsConfig.options: [{name: ndots, value: "1"}]` (and ensure all CoreDNS
  replicas are healthy) if `delta-cli` calls show multi-second DNS stalls.
- **Gateway reachability**: if `gateway-url` is not published, verify
  `OPENSANDBOX_ID` is set in the controller environment, `delta-cli` auth works,
  and `sandbox expose` is enabled for the account.
- **Permissions layout**: `readonly: permissions` requires a non-root agent user
  (`ldmagent`) and root-owned `/workspace/inputs`; never silently weaken to a
  writable layout.
