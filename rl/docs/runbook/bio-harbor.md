# Bio-Harbor Suite Rollout Runbook

Bio-Harbor suites are imported into standard LDM-RL `discovery_bench` case
directories via `ldm_rl.cases.bio_harbor.importer`. No Bio-Harbor-specific
logic lives in the core scheduler, CLI, evaluator, or warm-scorer code paths;
GPU-resident structure verifiers use the generic `scorers.resident` pool.

## 1. Build the Agent Image

Ensure the base image (`bio-agent:v1` for base tasks, or `bio-agent:v2` for
`tools-design-v1`) is already present locally on the Docker host. Then build the
matching `ldmrl-bio-agent` image (override `DEBIAN_MIRROR` / `NPM_REGISTRY` if
your environment uses mirrors):

```bash
# Base profile (tools-a-v1-base)
rl/scripts/build_bio_harbor_agent_image.sh

# Design profile (tools-design-v1): verifies bio-tool and anarci are present
BASE_IMAGE=bio-agent:v2 IMAGE_TAG=ldmrl-bio-agent:v2 REQUIRE_DESIGN_TOOLS=1 \
  rl/scripts/build_bio_harbor_agent_image.sh
```

The script verifies `pi --version` is `0.85.1`, checks design-tool clients when
`REQUIRE_DESIGN_TOOLS=1` (auto-enabled for `*:v2` / `*design*`), and confirms
no verifier or asset directories (`/opt/bench`, `/opt/absolut`, `/assets`,
`/models`) exist in the agent image.

## 2. Materialize a Suite

Convert a Bio-Harbor suite directory into LDM-RL case directories and split
manifest files (`all_cases.txt`, `train_cases.txt`, `eval_cases.txt`). Omit
`--agent-image` for mixed suites so each task keeps its declared image
(`bio-agent:v1` vs `bio-agent:v2`) and map logical names via `sandbox.images`:

```bash
python3 -m ldm_rl.cases.bio_harbor.importer \
  --suite /path/to/bio-harbor-suite \
  --out /path/to/ldm-rl-cases \
  --assets-root /path/to/bio-assets \
  --models-root /path/to/models \
  --write-manifests
```

Export `LDM_CASES_DIRS=/path/to/ldm-rl-cases` if you want `--case` / `--cases`
to resolve case IDs directly.

If a suite mixes `tools-a-v1-base` and `tools-design-v1` tasks, filter
`train_cases.txt` into separate per-profile manifests before launching each
deployment (since `assert_provider_allows_case` enforces strict per-profile
provider isolation in both directions):

```bash
python3 -c '
import pathlib, yaml
cases_dir = pathlib.Path("/path/to/ldm-rl-cases")
for target_prof, out_name in [("tools-a-v1-base", "train_base.txt"), ("tools-design-v1", "train_design.txt")]:
    ids = []
    for cid in (cases_dir / "train_cases.txt").read_text().splitlines():
        cid = cid.strip()
        if cid and (yaml.safe_load((cases_dir / cid / "case.yaml").read_text()).get("metadata") or {}).get("tool_profile") == target_prof:
            ids.append(cid)
    (cases_dir / out_name).write_text("\n".join(ids) + ("\n" if ids else ""))
'
```

## 3. Local Docker + Multi-GPU Resident Scorer Rollout

Create an isolated `--internal` Docker network (no public internet egress) for
the model gateway when running `SandboxEpisodeRunner`, copy
`rl/config/deploy.bio_harbor.example.yaml` outside the repository, and replace
all placeholder paths, `<INTERNAL_BRIDGE_GW_IP>`, `access_token_file`,
`expected_image_id`, and idle GPU IDs under `scorers.resident`. Start the
gateway first (see [gateway.md](gateway.md)):

```bash
docker network create --internal ldm-bio-net
docker network inspect -f '{{(index .IPAM.Config 0).Gateway}}' ldm-bio-net
python -m ldm_rl.gateway --deploy /path/to/deploy.bio_harbor.yaml
```

Then launch the rollout:

```bash
python -m ldm_rl.cli pipeline \
  --deploy /path/to/deploy.bio_harbor.yaml \
  --cases-file /path/to/ldm-rl-cases/train_cases.txt \
  --sampling sequential \
  --teacher <provider/model> \
  --student <provider/model> \
  --reward all \
  --m 2 --student-rounds 1 --scorer-parallel 2 \
  --through-stage reward
```

CPU verifiers (`bio-verifier-absolut:v1`) run via `local_docker`, while
`bio-verifier-struct:v1` jobs route automatically to the persistent GPU worker
pool configured under `scorers.resident`.

### Network Isolation & `tools-design-v1`

By default, `DockerSandbox` runs with `network: none` (kernel-level offline, no
public internet egress). Host-sidecar TTS (`ProcessTransport` /
`DockerTransport` Unix socket relay) for `tools-a-v1-base` can remain on
`network: none`. `SandboxEpisodeRunner` calls the model gateway from inside the
container and fails fast if configured with `network: none`, so attach it to an
`--internal` Docker network (`ldm-bio-net`).

When running `tools-design-v1` (`bio-tools-design:v1` with `RFD3` +
`ProteinMPNN` + `SolubleMPNN`), keep public internet blocked by attaching the
tool gateway and **only** the `tools-design-v1` agent provider to a dedicated
`--internal` Docker network (`ldm-bio-tools-net`):

```bash
docker network create --internal ldm-bio-tools-net
GW_IP=$(docker network inspect -f '{{(index .IPAM.Config 0).Gateway}}' ldm-bio-tools-net)
# Bind tool_gateway.py strictly to $GW_IP (with --agent-hide-metrics and a token file)
```

Configure a **separate** deploy config and provider (e.g. `docker_design`) with
`allowed_tool_profiles: [tools-design-v1]`, `network: ldm-bio-tools-net`,
`env.BIO_TOOL_GATEWAY_URL: "http://<GW_IP>:<PORT>"`, and
`env_from_file.BIO_TOOL_GATEWAY_TOKEN: <token_file>`. When running
`SandboxEpisodeRunner` with `tools-design-v1`, bind **both** the model gateway
and `tool_gateway.py` to that same `--internal` network (host-sidecar TTS uses
a Unix socket relay for the model gateway and only needs `tool_gateway.py` on
`ldm-bio-tools-net`). Run `tools-a-v1-base` and `tools-design-v1` case lists as
separate deployments — `assert_provider_allows_case` enforces both directions
(base providers reject `tools-design-v1`, design providers reject untagged or
base cases, and scorers pass `load_env=False`).

Provider env vars are stored inside `/ldm/guest_env.json` (`0600 root:root`) and
merged at exec time by an isolated `python3 -I -S` loader from `/` before
dropping privileges — they never enter `docker run` argv, container
`Config.Env`, `docker exec` argv, `sandbox_env.json`, or Pi Harness
`alignment.guestEnv` (keeping `initializationSha256` stable across port/token
rotation on resume).

> **Compatibility & trust-boundary notes**
> - **Pre-fix Pi manifests**: Campaigns initialized by older commits that baked
>   `BIO_TOOL_GATEWAY_URL` (or secrets) into `alignment.guestEnv` inside
>   `harness/main/manifest.json` must be started in a fresh `run_dir` rather than
>   weakening Pi Harness identity verification. Legacy `sandbox_env.json` and
>   `run.json` artifacts are automatically scrubbed before every campaign
>   publication (`sync()` and scheduler terminal `publish()`).
> - **Model gateway access token**: In upstream `ldm_rl.gateway.server`, route
>   inference and route administration currently share `access_token_file`. Keep
>   the gateway bound strictly to an isolated `--internal` network and rotate
>   the ephemeral token per run until inference/admin tokens are split upstream.

After any interrupted run or `SIGTERM`, reap any remaining sandboxes with (works
even after ephemeral token files are removed):

```bash
python -m ldm_rl.cli sandbox reap --deploy /path/to/deploy.bio_harbor.yaml
```

## 4. Hybrid Cloud Agent + Local GPU Scorer Rollout

To run unprivileged agent episodes in cloud sandboxes (e.g., `delta_sandbox`)
while keeping large read-only asset/model mounts local on GPU hosts:

1. Push `ldmrl-bio-agent:v1` to your cloud sandbox registry (see
   [cloud.md](cloud.md) and `rl/scripts/push_registry.py`).
2. Configure `storage` with S3/OSS credentials (see [oss.md](oss.md)) and an
   exposed token-protected `gateway.url` (see [gateway.md](gateway.md)).
3. Route task kinds with `scheduler.backend.type: composite`:
   - `episode`: `delta_sandbox` using `execution: {episode: sandbox, scorer: local_docker}` and mapping `ldmrl-bio-agent:v1` under `sandbox.images.cloud`.
   - `close` / `advance`: `local_docker` with `scorers.resident` configured for your GPU verifier image(s) and local read-only `mounts`.
4. Avoid `sandbox.scorer_pool.mode: warm_http` for suites with multi-GB
   read-only asset directory mounts; `warm_http` fails fast before base64
   encoding or ephemeral upload when a read-only directory exceeds
   `max_body_bytes`.
