# Bio-Harbor Suite Rollout Runbook

Bio-Harbor suites are imported into standard LDM-RL `discovery_bench` case
directories via `ldm_rl.cases.bio_harbor.importer`. No Bio-Harbor-specific
logic lives in the core scheduler, CLI, evaluator, or warm-scorer code paths;
GPU-resident structure verifiers use the generic `scorers.resident` pool.

## 1. Build the Agent Image

Ensure the base image (`bio-agent:v1`, or pass `BASE_IMAGE=<image>`) is already
present locally on the Docker host. Then build `ldmrl-bio-agent:v1` (override
`DEBIAN_MIRROR` / `NPM_REGISTRY` if your environment uses mirrors):

```bash
rl/scripts/build_bio_harbor_agent_image.sh
```

The script verifies `pi --version` is `0.85.1` and confirms no verifier or
asset directories (`/opt/bench`, `/opt/absolut`, `/assets`, `/models`) exist in
the agent image.

## 2. Materialize a Suite

Convert a Bio-Harbor suite directory into LDM-RL case directories and split
manifest files (`all_cases.txt`, `train_cases.txt`, `eval_cases.txt`):

```bash
python3 -m ldm_rl.cases.bio_harbor.importer \
  --suite /path/to/bio-harbor-suite \
  --out /path/to/ldm-rl-cases \
  --assets-root /path/to/bio-assets \
  --models-root /path/to/models \
  --agent-image ldmrl-bio-agent:v1 \
  --write-manifests
```

Export `LDM_CASES_DIRS=/path/to/ldm-rl-cases` if you want `--case` / `--cases`
to resolve case IDs directly.

## 3. Local Docker + Multi-GPU Resident Scorer Rollout

Copy `rl/config/deploy.bio_harbor.example.yaml` outside the repository, replace
all placeholder paths, `<DOCKER_BRIDGE_IP>`, `access_token_file`,
`expected_image_id`, and idle GPU IDs under `scorers.resident`. Start the
gateway first (see [gateway.md](gateway.md)):

```bash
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
public internet egress).

When running `tools-design-v1` (`bio-tools-design:v1` with `RFD3` +
`ProteinMPNN` + `SolubleMPNN`), keep public internet blocked by attaching both
the tool gateway and the agent sandboxes to an isolated `--internal` Docker
network:

```bash
docker network create --internal ldm-bio-tools-net
GW_IP=$(docker network inspect -f '{{(index .IPAM.Config 0).Gateway}}' ldm-bio-tools-net)
# Bind tool_gateway.py strictly to $GW_IP (with --agent-hide-metrics and a token file)
```

Then set `sandbox.providers.docker.network: ldm-bio-tools-net`,
`env.BIO_TOOL_GATEWAY_URL: "http://<GW_IP>:<PORT>"`, and
`env_from_file.BIO_TOOL_GATEWAY_TOKEN: <token_file>`. Secrets from
`env_from_file` are injected live into container processes and are never written
to `sandbox_env.json` or harness alignment artifacts; updated gateway ports on
resume override cached base environment entries automatically.

After any interrupted run or `SIGTERM`, reap any remaining sandboxes with:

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
