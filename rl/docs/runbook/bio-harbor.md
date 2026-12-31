# Bio-Harbor Suite Rollout Runbook (Zero-External-Repo Handoff)

This runbook takes a fresh operator from **zero to full 1,008-task Bio-Harbor rollout** using **only**:
1. This `ldm-rl` repository;
2. The private Hugging Face dataset **`Zhouhc/bio-harbor-eval`** (`v8.1.0` sanitized suite + `runtime/v8.1.0/` operator bundle);
3. Public upstream sources (PyTorch/Debian/npm, `biohub/ESMFold2`, `files.ipd.uw.edu`, `dauparas/ProteinMPNN`, Absolut! archives).

> **No external `bio-harbor-eval` GitHub repository is required.**
>
> **Trust-boundary honesty note**: The `bio-verifier-absolut:v1` and `bio-verifier-struct:v1` images and `runtime/v8.1.0/scorer_specs_v8.1.0.tar.zst` are **trusted-operator** artifacts (they do not hide verifier logic from the operator). Isolation strictly protects the **untrusted Agent** trust domain: separate containers, `network_mode = "no-network"` on verifiers, read-only mounts, and zero private reference sequences anywhere in the HF suite or runtime tools.

---

## 0. Host Prerequisites

- Linux (x86_64) with NVIDIA GPU(s) (driver supporting CUDA 12.6+ / 13.0 for local inference & `ESMFold2` / `RFD3`).
- Tools installed on host: `docker` (with Compose v2 + NVIDIA Container Toolkit), `zstd`, `python3` (`>= 3.12`), `uv`, `node` (`>= 22`), `npm`, and `hf` CLI (`huggingface_hub`).
- Disk & RAM guidance (observed on H20):
  - Shared Docker images (5 source + 2 derived): **~20–25 GiB**;
  - `ESMFold2` weights + `design` weights (`rfd3.ckpt` `2.69 GB` + `proteinmpnn` `13 MB`): **~12–15 GiB**;
  - `bio-assets/struct` (`280` targets): **~1 GiB**;
  - `bio-assets/absolut` caches: **multi-GB** depending on antigens (large antigen `1N8Z_C` is `2.3 GB` and peaks at `5.06 GiB` RSS — give Absolut! verifier containers `>= 8 GiB` RAM).
- **Large downloads**: Never route multi-GB weights, wheels, APT, or Docker layers through a metered proxy; use direct or domestic mirrors (`HF_ENDPOINT`, `DEBIAN_MIRROR`, `NPM_REGISTRY`).

Install host Python & Pi normalizer dependencies from the repository root (keep `LDM_RL_REPO` set so later commands can return cleanly):

```bash
export LDM_RL_REPO="$(pwd)"
(cd rl && uv sync) # or install rl + ldm_tts into your Python 3.12 venv
source "$LDM_RL_REPO/rl/.venv/bin/activate" # or prefix python3 commands below with: uv run --project "$LDM_RL_REPO/rl"
(cd rl/tools/pi_normalize && npm ci)
```

---

## 1. Download & Authenticate `runtime/v8.1.0/` from Hugging Face

Authenticate with standard HF tooling (never paste tokens into commands or logs):

```bash
hf auth login
# Or: export HF_TOKEN_PATH="$HOME/.config/ldm-rl/hf_token"
```

Pin the **immutable 40-hex commit SHA** published in the release notice for both runtime and suite downloads:

```bash
export BIO_HF_REV="<40-hex-commit-sha-from-release-notice>"
export BIO_RUNTIME_CACHE="$HOME/bio-handoff/runtime_cache"
export BIO_ASSETS_ROOT="$HOME/bio-handoff/bio-assets"
export BIO_MODELS_ROOT="$HOME/bio-handoff/bio-models"
export BIO_SUITE_DIR="$HOME/bio-handoff/suite_v8_1_0"

hf download Zhouhc/bio-harbor-eval \
  --repo-type dataset \
  --revision "$BIO_HF_REV" \
  --include "runtime/v8.1.0/*" "runtime/v8.1.0/**" \
  --local-dir "$BIO_RUNTIME_CACHE"
```

### Mandatory Out-of-Band Bootstrap Verification (BEFORE Execution)

Verify `bootstrap_runtime.py` against the independently published SHA-256 from the release notice **before** executing it:

```bash
cd "$BIO_RUNTIME_CACHE/runtime/v8.1.0"
echo "<EXPECTED_BOOTSTRAP_SHA256>  tools/bootstrap_runtime.py" | sha256sum -c -
sha256sum -c SHA256SUMS
```

---

## 2. Bootstrap Images, Assets, Scorer Specs & Public Models

First, pre-stage the approved design model checkpoints (`rfd3.ckpt`, `proteinmpnn`, `solublempnn`) under `${BIO_MODELS_ROOT}/design/` from the public upstream sources (`files.ipd.uw.edu`, `dauparas/ProteinMPNN`) — `bootstrap_runtime.py --with-design-models` **verifies** existing staged checkpoints against `design_models.json` rather than downloading them from scratch.

Run the authenticated standalone bootstrap script (validates exact 5-image set + `MANIFEST.json` + `SHA256SUMS` fail-closed, unpacks `struct/` and `absolut_ext_defs/` into **separate** namespaces, unpacks operator-only `scorer_specs/v8.1.0/` with `0644`/`0755` permissions for UID `65534` readability, downloads pinned `ESMFold2` weights and verifies both `ESMFold2` and pre-staged `design` weights against bundled SHA-256 manifests, and downloads the sanitized `v8.1.0` suite at the **same** `--hf-revision`):

```bash
python3 "$BIO_RUNTIME_CACHE/runtime/v8.1.0/tools/bootstrap_runtime.py" \
  --bundle-dir "$BIO_RUNTIME_CACHE/runtime/v8.1.0" \
  --hf-revision "$BIO_HF_REV" \
  --assets-root "$BIO_ASSETS_ROOT" \
  --models-root "$BIO_MODELS_ROOT" \
  --with-esmfold2 \
  --with-design-models \
  --suite-out "$BIO_SUITE_DIR"
```

Note:
- `absolut_ext_defs` unpacks to **`${BIO_ASSETS_ROOT}/absolut_ext_defs/`** (definition-only `EXT_*` inputs, never colliding with completed caches in `${BIO_ASSETS_ROOT}/absolut/`).
- `scorer_specs` unpacks to **`${BIO_ASSETS_ROOT}/scorer_specs/v8.1.0/`** (operator-only; never mounted into Agent sandboxes).

### Stage Family `A` `Absolut!` Scoring Caches

The runtime bundle ships `464` `EXT_*` definitions rather than multi-GB lattice `.txt` caches. Stage single targets for smoke tests or batch-initialize the full set:

```bash
# Single built-in target (quick smoke, e.g., PD-1 5GGR_Y_FuC_5.25 ~370 MB)
python3 "$BIO_RUNTIME_CACHE/runtime/v8.1.0/tools/fetch_absolut_assets.py" \
  5GGR_Y_FuC_5.25 --out "$BIO_ASSETS_ROOT"

# Batch built-in (92 targets from Absolut! public archive; may need --base-url mirror if upstream returns 503)
python3 "$BIO_RUNTIME_CACHE/runtime/v8.1.0/tools/fetch_absolut_assets.py" \
  --all-builtin --out "$BIO_ASSETS_ROOT" --workers 4

# Batch external EXT_* (464 targets computed locally offline from absolut_ext_defs/; --compute-local is required for offline mode)
python3 "$BIO_RUNTIME_CACHE/runtime/v8.1.0/tools/fetch_absolut_assets.py" \
  --all-ext --compute-local --defs-dir "$BIO_ASSETS_ROOT/absolut_ext_defs" \
  --out "$BIO_ASSETS_ROOT" --workers 4
```

---

## 3. Build Derived `ldmrl-bio-agent` Images

Build both derived Agent images from `$LDM_RL_REPO` (injecting Pi `0.85.1`; verifies zero `/opt/bench`, `/opt/absolut`, `/assets`, `/models` exist inside):

```bash
cd "$LDM_RL_REPO"

# Base profile (tools-a-v1-base / Family A)
rl/scripts/build_bio_harbor_agent_image.sh

# Design profile (tools-design-v1 / Families M & V: checks bio-tool and anarci)
BASE_IMAGE=bio-agent:v2 IMAGE_TAG=ldmrl-bio-agent:v2 REQUIRE_DESIGN_TOOLS=1 \
  rl/scripts/build_bio_harbor_agent_image.sh
```

*(Pass `DEBIAN_MIRROR=... NPM_REGISTRY=...` if building behind domestic mirrors.)*

---

## 4. Import the `1,008`-Task Suite & Partition Primary Manifests

Import the sanitized HF suite using the operator-only `--scorer-specs-dir` (verifies suite `SHA256SUMS`, `target_only_cif` coordinate purity, and cross-checks `task_spec.json` consistency; writes `case/verifier/task_spec.json` with `0644` permissions so UID `65534` local Docker verifiers can read it):

```bash
export BIO_CASES_DIR="$HOME/bio-handoff/ldm_cases_v8_1_0"

python3 -m ldm_rl.cases.bio_harbor.importer \
  --suite "$BIO_SUITE_DIR" \
  --scorer-specs-dir "$BIO_ASSETS_ROOT/scorer_specs/v8.1.0" \
  --out "$BIO_CASES_DIR" \
  --assets-root "$BIO_ASSETS_ROOT" \
  --models-root "$BIO_MODELS_ROOT" \
  --require-checksums \
  --write-manifests
```

The importer generates **4 clean primary manifests** strictly from the current invocation and automatically excluding the `17` diagnostic quarantined tasks (`991` primary total; each line is already an absolute path to `case.yaml`). In `v8.1.0`, all `1,008` active A/M/V tasks are assigned `split: train` for RL training (evaluation uses a separate independent benchmark):

| Manifest | Profile | Count |
|---|---|---:|
| `train_base_cases.txt` | `tools-a-v1-base` (`A`) | `556` |
| `eval_base_cases.txt` | `tools-a-v1-base` (`A`) | `0` |
| `train_design_cases.txt` | `tools-design-v1` (`M`/`V`) | `435` |
| `eval_design_cases.txt` | `tools-design-v1` (`M`/`V`) | `0` |

*(Agent runtime episodes also receive normal runner-generated context files such as `state.json` and `history.json` in their workspace alongside the benchmark payload.)*

### Instruction Rewrite & `scoring_digest` Notes

- **Deterministic path rewrite**: When materializing `public/task.md`, `ldm_rl.cases.bio_harbor.importer` rewrites Harbor input references `/workspace/inputs/<file>` to LDM-RL's `/workspace/inputs/public/<file>` for every declared file in `public_files` (leaving already-rewritten `/workspace/inputs/public/<file>` unchanged and preserving the audited upstream text verbatim).
- **Suite builder CLI flag**: Upstream `build_suite.py` accepts `--tool-profile` (not `--tool-profile-override`).
- **`scoring_digest` inputs**: Upstream `compute_scoring_digest()` hashes scoring- and execution-relevant task artifacts (verifier scripts, `solution/**`, environment/container config, and structure/asset payload files such as `target.cif` / `antigen.pdb` / `receptor.pdb` / `receptor.pdbqt`). It intentionally excludes purely Agent-visible wrapper files (`instruction.md`, `environment/payload/TOOLS.md`, `environment/payload/public_spec.json`, `environment/payload/check_submission.py`) and strips only `resource_digests.template_sha256` and `resource_digests.asset_yaml_sha256` from `tests/verifier_env/task_spec.json`.

---

## 5. Network Isolation, `tool_gateway.py` & Preflight Verification

### Network Boundaries (Profile-Specific)
- **Harbor native Agent profiles**: `tools-a-v1-base` runs strictly offline (`network_mode = "no-network"`); `tools-design-v1` uses an internal allowlist strictly scoped to the design tool gateway.
- **Harbor / LDM-RL verifiers**: Always isolated (`network_mode = "no-network"`, UID `65534:65534`, read-only mounts).
- **LDM-RL `SandboxEpisodeRunner`**: Connects to the model gateway from inside the sandbox, so attach base sandboxes to an isolated `--internal` Docker network (`ldm-bio-base-net`, zero public egress). Host-sidecar TTS for `tools-a-v1-base` may keep `DockerSandbox(network="none")`.
- **Note on adapter-specific validation**: `rl/src/ldm_rl/sandbox/config.py` includes explicit `tools-design-v1` checks ensuring both `BIO_TOOL_GATEWAY_URL` and `BIO_TOOL_GATEWAY_TOKEN` are present on design providers and absent from base providers and scorers.

Create the isolated `--internal` network and start `tool_gateway.py` (mandatory non-empty `BIO_TOOL_GATEWAY_TOKEN` via environment variable — `--auth-token` CLI argv is rejected):

```bash
docker network create --internal ldm-bio-tools-net
GW_IP=$(docker network inspect -f '{{(index .IPAM.Config 0).Gateway}}' ldm-bio-tools-net)

umask 077
python3 -c "import secrets; print(secrets.token_hex(24))" > /dev/shm/bio-tool-gw-token
python3 -c "import secrets; print(secrets.token_hex(24))" > /dev/shm/ldmrl-base-gw-token
python3 -c "import secrets; print(secrets.token_hex(24))" > /dev/shm/ldmrl-design-gw-token

BIO_TOOL_GATEWAY_TOKEN="$(cat /dev/shm/bio-tool-gw-token)" \
nohup python3 "$BIO_RUNTIME_CACHE/runtime/v8.1.0/tools/tool_gateway.py" \
  --host "$GW_IP" --port 18890 \
  --gpus 0 \
  --models-dir "$BIO_MODELS_ROOT/design" \
  --pool-sizes rfd3=1,proteinmpnn=1,solublempnn=1 \
  --agent-hide-metrics \
  > /tmp/bio_tool_gateway.log 2>&1 < /dev/null &
```

### Run One-Command Preflight Check

```bash
BIO_TOOL_GATEWAY_TOKEN="$(cat /dev/shm/bio-tool-gw-token)" \
python3 "$LDM_RL_REPO/rl/scripts/check_bio_harbor_env.py" \
  --profile all \
  --deploy /path/to/deploy.bio_harbor.design.yaml \
  --assets-root "$BIO_ASSETS_ROOT" \
  --models-root "$BIO_MODELS_ROOT" \
  --scorer-specs-dir "$BIO_ASSETS_ROOT/scorer_specs/v8.1.0" \
  --runtime-manifest "$BIO_RUNTIME_CACHE/runtime/v8.1.0/MANIFEST.json" \
  --check-network ldm-bio-tools-net \
  --tool-gateway-url "http://$GW_IP:18890"
```

---

## 6. Configure Providers & Launch Separate Base / Design Rollouts

Copy the runnable templates outside the repository and replace placeholders:
- `rl/config/providers.example.yaml` (includes the verified local SGLang `Qwen4-35B-A3B-FP8` `openai-completions` entry alongside cloud API templates).
- `rl/config/deploy.bio_harbor.base.example.yaml` (`tools-a-v1-base` / Family `A`).
- `rl/config/deploy.bio_harbor.design.example.yaml` (`tools-design-v1` / Families `M` & `V`).

Start one `ldm_rl.gateway` per deployment (fails closed if `access_token_file` is missing; mints per-route inference `route_token` separate from admin `/_routes`, `/_status`, `/_providers/{provider}/resume`, `/metrics`):

```bash
python3 -m ldm_rl.gateway --deploy /path/to/deploy.bio_harbor.base.yaml &
python3 -m ldm_rl.gateway --deploy /path/to/deploy.bio_harbor.design.yaml &
```

Launch base (`A`) and design (`M`/`V`) rollouts against their separate manifests:

```bash
# Family A (base)
python3 -m ldm_rl.cli pipeline \
  --deploy /path/to/deploy.bio_harbor.base.yaml \
  --cases-file "$BIO_CASES_DIR/train_base_cases.txt" \
  --sampling sequential \
  --teacher local-sglang/Qwen4-35B-A3B-FP8 \
  --student local-sglang/Qwen4-35B-A3B-FP8 \
  --reward all --m 2 --student-rounds 1 --scorer-parallel 2 \
  --through-stage reward

# Families M & V (tools-design-v1)
python3 -m ldm_rl.cli pipeline \
  --deploy /path/to/deploy.bio_harbor.design.yaml \
  --cases-file "$BIO_CASES_DIR/train_design_cases.txt" \
  --sampling sequential \
  --teacher local-sglang/Qwen4-35B-A3B-FP8 \
  --student local-sglang/Qwen4-35B-A3B-FP8 \
  --reward all --m 2 --student-rounds 1 --scorer-parallel 2 \
  --through-stage reward
```

Reap any leftover sandboxes after interruption:

```bash
python3 -m ldm_rl.cli sandbox reap --deploy /path/to/deploy.bio_harbor.design.yaml
```

### Operational Notes (Multi-Lane TTS & Local SGLang)

- **Default import budget**: `ldm_rl.cases.bio_harbor.importer` defaults to **`20` rounds × `32` evals/round = `640` total evaluations per task** (`--rounds 20 --leaves 4 --submit-max 32 --pool-size 128 --selector-k 32`, overridable via CLI flags).
- **`ldm_rl.cli campaign` host-sidecar `tts:` block**: The base/design example deploy YAMLs target `pipeline` (`SandboxEpisodeRunner`). When launching `ldm_rl.cli campaign` directly, add a `tts:` section (e.g. `tts: {tool_backend: remote, sidecar: {transport: process, ...}}`; commented template included in `deploy.bio_harbor.{base,design}.example.yaml`).
- **Gateway health probe**: Authenticated `ldm_rl.gateway` status probes use `/k/<access_token>/_status` (not bare `/_status`).
- **`tool_gateway.py` sizing for multi-lane TTS**: Allocate roughly **1 `rfd3` worker per 2 concurrent leaves** across dedicated GPUs (e.g. `rfd3=6..8` on 3–4 GPUs; single-GPU `rfd3=2` saturates under 3 concurrent design campaigns / 12 leaves). Consider `--memory-gb 32` for heavy RFD3 workloads to reduce risk of 24 GiB container OOM (`exit=137`).
- **Local SGLang (`Qwen4-35B-A3B-FP8`)**:
  - Pass `--trust-remote-code` alongside `--reasoning-parser qwen4 --tool-call-parser qwen4 --mamba-ssm-dtype float32`.
  - On shared GPUs, `--mem-fraction-static` scales against **pre-load free VRAM**, not total GPU VRAM.
  - When a secondary GPU runs high-SM neighbor compute jobs, **independent per-GPU DP instances** avoid `--tp 2` All-Reduce straggler slowdowns (observed on H20: `--tp 2` ~78 tok/s vs 2-GPU independent DP ~330 tok/s combined).
