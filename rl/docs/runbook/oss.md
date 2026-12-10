# Aliyun OSS and STS storage guide

This runbook explains how to configure Aliyun OSS as the durable object store for
cloud runs, using least-privilege RAM Roles and short-lived STS credentials that
never touch the repository, container images, or task/scorer sandboxes.

## Security model

- **Long-lived RAM credentials stay on the trusted control host only** (for
  example `~/.config/ldm-rl/aliyun_oss.json` with mode `0600`). Never commit
  keys, bake them into Docker images, pass them on command lines, or copy them
  into cloud sandboxes.
- **Least-privilege RAM separation**:
  - The control-host RAM user is granted **only** `sts:AssumeRole` on a single
    dedicated RAM Role (no direct `oss:*` permissions).
  - The RAM Role is scoped to a single dedicated OSS bucket (`<BUCKET>`).
  - `scripts/oss_sts.py issue` attaches an inline session policy that further
    restricts each issued STS token to one prefix (`<PREFIX>/*`), e.g.
    `rl_test/*` for validation or `rl/*` for formal runs.
- **Controller-only tmpfs injection**: STS credentials are written atomically to
  `/dev/shm/ldmrl-oss.json` (`0600`, memory-backed tmpfs, outside `data_root`)
  inside the controller sandbox only. Agent and scorer sandboxes never receive
  OSS credentials.

## 1. Bucket and prefix layout

Create a dedicated private bucket in the target region (for example
`oss-cn-beijing`, ACL `private`, Standard/LRS storage). Separate formal runs
from tests by prefix:

- `rl/<run_id>/` — formal experiment outputs
- `rl_test/<run_id>/` — smoke tests and trial runs
- `images/<release>/` — optional container image handoff tarballs (outside
  run prefixes)

## 2. Aliyun RAM user and role setup

### Control-host RAM user policy

Attach an inline policy to `<RAM_USER>` allowing only `sts:AssumeRole` on the
dedicated role:

```json
{
  "Version": "1",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": "sts:AssumeRole",
      "Resource": "acs:ram::<ACCOUNT_ID>:role/<ROLE_NAME>"
    }
  ]
}
```

With this policy, direct OSS calls using `<RAM_USER>`'s long-lived key fail with
`403 AccessDenied`.

### RAM Role trust policy and permissions

Create RAM Role `<ROLE_NAME>` with `MaxSessionDuration >= 3600`, trusting the
account:

```json
{
  "Statement": [
    {
      "Action": "sts:AssumeRole",
      "Effect": "Allow",
      "Principal": {
        "RAM": [
          "acs:ram::<ACCOUNT_ID>:root"
        ]
      }
    }
  ],
  "Version": "1"
}
```

Attach a bucket-scoped OSS permission policy to `<ROLE_NAME>`:

```json
{
  "Version": "1",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "oss:ListObjects",
        "oss:ListObjectsV2",
        "oss:GetObject",
        "oss:PutObject",
        "oss:DeleteObject",
        "oss:AbortMultipartUpload",
        "oss:ListParts"
      ],
      "Resource": [
        "acs:oss:*:*:<BUCKET>",
        "acs:oss:*:*:<BUCKET>/*"
      ]
    }
  ]
}
```

### Control-host credentials file

Save `<RAM_USER>`'s access key on the trusted control host only (outside any git
repository):

```sh
mkdir -p ~/.config/ldm-rl
chmod 700 ~/.config/ldm-rl
cat > ~/.config/ldm-rl/aliyun_oss.json <<'JSON'
{
  "access_key_id": "<RAM_USER_ACCESS_KEY_ID>",
  "access_key_secret": "<RAM_USER_ACCESS_KEY_SECRET>"
}
JSON
chmod 600 ~/.config/ldm-rl/aliyun_oss.json
```

`scripts/oss_sts.py` reads `~/.config/ldm-rl/aliyun_oss.json` by default (or
`--source /path/to/file`).

## 3. Probe endpoint reachability from a cloud sandbox

Before configuring `deploy.yaml`, test whether the cloud sandbox can reach the
internal OSS endpoint or requires the public endpoint:

```sh
delta-cli sandbox run "$CONTROLLER_SID" --format json --timeout 30 --command \
  'python3 /opt/ldm-rl/rl/scripts/oss_sts.py probe --bucket "<BUCKET>" --region cn-beijing'
```

- Use `https://oss-<region>-internal.aliyuncs.com` if internal connectivity
  succeeds (lower latency, no egress fee).
- Otherwise use the external endpoint `https://oss-<region>.aliyuncs.com` (for
  example `https://oss-cn-beijing.aliyuncs.com`).
- If proxy environment variables are present in the sandbox and interfere with
  OSS, set `bypass_proxy: true` in `storage`.

## 4. Configure `deploy.yaml`

Configure the `storage` section of your controller's `deploy.yaml` (see
[deploy.md](../config/deploy.md) and `rl/config/deploy.example.yaml`):

```yaml
storage:
  backend: s3
  endpoint_url: https://oss-<region>.aliyuncs.com
  bucket: <BUCKET>
  prefix: rl_test/<RUN_ID>
  region: <region>
  addressing_style: virtual
  credentials_file: /dev/shm/ldmrl-oss.json
  # bypass_proxy: true  # enable only if HTTP(S)_PROXY is set and should be skipped
```

`S3Storage` (`src/ldm_rl/storage/s3.py`) includes Aliyun OSS compatibility
settings out of the box:

- `signature_version: s3v4` with `addressing_style: virtual`
- `request_checksum_calculation: when_required` and
  `response_checksum_validation: when_required` (required for `boto3 >= 1.36`
  against Aliyun OSS)
- Automatic `Content-MD5` signing on `DeleteObjects` and explicit checking of
  batch `Errors`
- `botocore` `standard` retry mode (up to 5 attempts) with explicit connect/read
  timeouts
- `RefreshableCredentials` hot-reload whenever `/dev/shm/ldmrl-oss.json` is
  replaced on disk (zero controller restart required)
- Literal prefix isolation and handling of zero-byte `/` directory markers

## 5. Issue and auto-refresh STS credentials

For short runs (< 50 minutes), issue one-shot prefix-scoped STS credentials from
the trusted control host:

```sh
python3 rl/scripts/oss_sts.py issue \
  --sandbox "$CONTROLLER_SID" \
  --cli-bin delta-cli \
  --role-arn "acs:ram::<ACCOUNT_ID>:role/<ROLE_NAME>" \
  --bucket "<BUCKET>" \
  --prefix "rl_test" \
  --duration 3600
```

For multi-hour campaigns (for example 10–20 rounds of TTS), run `issue` with
`--refresh-every 1200` on the trusted control host so `/dev/shm/ldmrl-oss.json`
is atomically refreshed every 20 minutes (with 60-minute validity):

```sh
python3 -u rl/scripts/oss_sts.py issue \
  --sandbox "$CONTROLLER_SID" \
  --cli-bin delta-cli \
  --role-arn "acs:ram::<ACCOUNT_ID>:role/<ROLE_NAME>" \
  --bucket "<BUCKET>" \
  --prefix "rl_test" \
  --duration 3600 \
  --refresh-every 1200
```

Keep this process running while the controller sandbox is active, and stop it
once the run finishes and the controller is destroyed.

Inside a detached controller startup script, wait for credentials before
launching `cloud_flow.sh`:

```sh
python3 /opt/ldm-rl/rl/scripts/oss_sts.py wait /dev/shm/ldmrl-oss.json --timeout 120
```

`oss_sts.py issue` writes a temporary file to `/dev/shm` and replaces
`/dev/shm/ldmrl-oss.json` via `mv -f` inside the sandbox, preserving mode `0600`
without placing any secret in command arguments.

## 6. Disaster recovery and index rebuild

Every completed TTS round (`checkpoint.json`), exported snapshot, episode,
group close, and reward file is persisted to OSS under `<prefix>/`:

- `campaigns/<case_id>/<run_id>/` (`_tree.tar.zst`, `checkpoint.json`, `run.json`, `gateway/`)
- `tts_export/<case_id>/<run_id>/` (`nodes.jsonl`, `calls.jsonl`, `leaves.jsonl`, `rounds.jsonl`)
- `snapshots/<case_id>/<run_id>/r<t>/`
- `episodes/<run_id>/...`
- `groups/<run_id>/...`
- `rewards/<run_id>.jsonl`

If a controller sandbox is lost or replaced, start a new controller with an
empty local `data_root` pointing to the same OSS `bucket` and `prefix`, inject
STS credentials, and rebuild the local SQLite index and reward aggregates
strictly from OSS:

```sh
python -m ldm_rl.cli index rebuild --deploy /path/to/deploy.yaml --run-id "<RUN_ID>"
python -m ldm_rl.cli rewards collect --deploy /path/to/deploy.yaml --run-id "<RUN_ID>"
```

## 7. Verification checklist

1. Verify `ls -la /dev/shm/ldmrl-oss.json` inside the controller shows `-rw-------` (`0600`).
2. Confirm cross-prefix isolation: with a `rl_test`-scoped STS token, listing
   `rl/` or another bucket must return `403 AccessDenied`.
3. Clean up temporary test prefixes under `rl_test/` after smoke runs while
   keeping `rl/` untouched for formal runs.
