#!/usr/bin/env bash
set -euo pipefail

# Build, verify, and optionally export the three cloud-ready D609 Docker images:
#   - ldmrl-d609-agent:<tag>
#   - ldmrl-d609-scorer:<tag>
#   - ldmrl-controller:<tag>

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RL_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
REPO_ROOT=$(cd "${RL_ROOT}/.." && pwd)

IMAGES_CSV="agent,scorer,controller"
TAG="v1"
AGENT_BASE="sha256:ab04881a129fb62ec0944e80b29fc46c3f42cec0f890d08ed5a8dcc714b790a0"
SCORER_BASE="sha256:8fbbd61cd8789e63c1cf15d0b4499dba9fb148cf7619a919c2bfa768744bc935"
DELTA_CLI_PATH=""
EXPORT_DIR=""
SKIP_VERIFY=0

usage() {
    cat <<'EOF'
Usage: build_d609_images.sh [OPTIONS]

Options:
  --images LIST        Comma-separated subset of agent,scorer,controller (default: agent,scorer,controller)
  --tag TAG            Image tag suffix (default: v1)
  --agent-base REF     Base image ref for D609 agent flattening
  --scorer-base REF    Base image ref for D609 scorer
  --delta-cli PATH     Optional path to Linux x86_64 delta-cli binary to embed in controller image
  --export-dir DIR     Optional directory to export .tar.gz archives, SHA256SUMS.txt, and manifest.json
  --skip-verify        Skip post-build verification probes
  -h, --help           Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --images)
            [[ $# -ge 2 ]] || { echo "ERROR: --images requires a value" >&2; exit 2; }
            IMAGES_CSV="$2"
            shift 2
            ;;
        --tag)
            [[ $# -ge 2 ]] || { echo "ERROR: --tag requires a value" >&2; exit 2; }
            TAG="$2"
            shift 2
            ;;
        --agent-base)
            [[ $# -ge 2 ]] || { echo "ERROR: --agent-base requires a value" >&2; exit 2; }
            AGENT_BASE="$2"
            shift 2
            ;;
        --scorer-base)
            [[ $# -ge 2 ]] || { echo "ERROR: --scorer-base requires a value" >&2; exit 2; }
            SCORER_BASE="$2"
            shift 2
            ;;
        --delta-cli)
            [[ $# -ge 2 ]] || { echo "ERROR: --delta-cli requires a value" >&2; exit 2; }
            DELTA_CLI_PATH="$2"
            shift 2
            ;;
        --export-dir)
            [[ $# -ge 2 ]] || { echo "ERROR: --export-dir requires a value" >&2; exit 2; }
            EXPORT_DIR="$2"
            shift 2
            ;;
        --skip-verify)
            SKIP_VERIFY=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

BUILD_AGENT=0
BUILD_SCORER=0
BUILD_CONTROLLER=0
IFS=',' read -r -a REQUESTED_IMAGES <<< "$IMAGES_CSV"
for item in "${REQUESTED_IMAGES[@]}"; do
    case "$item" in
        agent) BUILD_AGENT=1 ;;
        scorer) BUILD_SCORER=1 ;;
        controller) BUILD_CONTROLLER=1 ;;
        "") ;;
        *)
            echo "ERROR: invalid image selector '$item' (expected subset of agent,scorer,controller)" >&2
            exit 2
            ;;
    esac
done

if [[ $BUILD_AGENT -eq 0 && $BUILD_SCORER -eq 0 && $BUILD_CONTROLLER -eq 0 ]]; then
    echo "ERROR: no images selected" >&2
    exit 2
fi

if [[ -n "$DELTA_CLI_PATH" && ! -f "$DELTA_CLI_PATH" ]]; then
    echo "ERROR: --delta-cli file not found: $DELTA_CLI_PATH" >&2
    exit 2
fi

CLEANUP_CONTAINERS=()
CLEANUP_IMAGES=()
CLEANUP_DIRS=()

cleanup() {
    local c img d
    for c in "${CLEANUP_CONTAINERS[@]:-}"; do
        [[ -z "$c" ]] || docker rm -f "$c" >/dev/null 2>&1 || true
    done
    for img in "${CLEANUP_IMAGES[@]:-}"; do
        [[ -z "$img" ]] || docker image rm -f "$img" >/dev/null 2>&1 || true
    done
    for d in "${CLEANUP_DIRS[@]:-}"; do
        [[ -z "$d" ]] || rm -rf "$d" || true
    done
}
trap cleanup EXIT

DOCKER_MIRROR_BUILD_ARGS=()
for var in DEBIAN_MIRROR NPM_REGISTRY UV_INDEX_URL UV_PYTHON_INSTALL_MIRROR NODE_IMAGE; do
    if [[ -n "${!var:-}" ]]; then
        DOCKER_MIRROR_BUILD_ARGS+=(--build-arg "${var}=${!var}")
    fi
done

assert_no_proxy_env_in_image() {
    local image="$1"
    local leaked
    leaked=$(docker image inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$image" \
        | grep -iE '^(http_proxy|https_proxy|all_proxy)=' || true)
    if [[ -n "$leaked" ]]; then
        echo "ERROR: proxy env leaked into image ${image}: ${leaked}" >&2
        exit 1
    fi
}

resolve_buildkit_base_ref() {
    local ref="$1"
    local fallback_tag="$2"
    if [[ "$ref" != sha256:* ]]; then
        printf '%s\n' "$ref"
        return 0
    fi
    local existing_tag
    existing_tag=$(docker image inspect --format '{{if .RepoTags}}{{index .RepoTags 0}}{{end}}' "$ref")
    if [[ -n "$existing_tag" ]]; then
        printf '%s\n' "$existing_tag"
        return 0
    fi
    # Tagging an untagged sha256 image lets BuildKit resolve it locally without pulling.
    # Intentionally do not untag on cleanup so an otherwise untagged base image is never deleted.
    docker tag "$ref" "$fallback_tag"
    printf '%s\n' "$fallback_tag"
}

BLACKBOX_IMAGE="ldmrl-d609-blackbox:${TAG}"
AGENT_IMAGE="ldmrl-d609-agent:${TAG}"
SCORER_IMAGE="ldmrl-d609-scorer:${TAG}"
CONTROLLER_IMAGE="ldmrl-controller:${TAG}"

BUILT_NAMES=()
BUILT_REFS=()

build_agent() {
    echo "=== [1/3] Building ${AGENT_IMAGE} (flattened from ${AGENT_BASE}) ==="
    local container_name="ldmrl-d609-flatten-${TAG}-$$-${RANDOM}"
    CLEANUP_CONTAINERS+=("$container_name")

    docker run --name "$container_name" --network=none --entrypoint "" "$AGENT_BASE" rm -rf /opt/bench

    local changes=()
    local variable env_key
    while IFS= read -r variable; do
        [[ -z "$variable" ]] && continue
        env_key="${variable%%=*}"
        case "$env_key" in
            PATH|LANG|LC_*|PYTHON*|OPENBLAS_NUM_THREADS|OMP_NUM_THREADS|MKL_NUM_THREADS|DEBIAN_FRONTEND)
                changes+=(--change "ENV ${variable}")
                ;;
        esac
    done < <(docker image inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$AGENT_BASE")

    local workdir cmd
    workdir=$(docker image inspect --format '{{.Config.WorkingDir}}' "$AGENT_BASE")
    cmd=$(docker image inspect --format '{{json .Config.Cmd}}' "$AGENT_BASE")
    [[ -n "$workdir" ]] && changes+=(--change "WORKDIR ${workdir}")
    [[ -n "$cmd" && "$cmd" != "null" ]] && changes+=(--change "CMD ${cmd}")

    docker export "$container_name" | docker import "${changes[@]}" - "$BLACKBOX_IMAGE" >/dev/null
    docker rm -f "$container_name" >/dev/null

    DOCKER_BUILDKIT=1 docker build --pull=false \
        "${DOCKER_MIRROR_BUILD_ARGS[@]}" \
        --build-arg "BASE_IMAGE=${BLACKBOX_IMAGE}" \
        -t "$AGENT_IMAGE" \
        -f "${RL_ROOT}/docker/d609/agent.Dockerfile" \
        "${RL_ROOT}/docker/d609"

    BUILT_NAMES+=("ldmrl-d609-agent")
    BUILT_REFS+=("$AGENT_IMAGE")
}

verify_agent() {
    echo "=== Verifying ${AGENT_IMAGE} ==="
    local bb_layers
    bb_layers=$(docker image inspect --format '{{len .RootFS.Layers}}' "$BLACKBOX_IMAGE")
    if [[ "$bb_layers" != "1" ]]; then
        echo "ERROR: ${BLACKBOX_IMAGE} expected 1 flattened layer, got ${bb_layers}" >&2
        exit 1
    fi
    local bb_hist
    bb_hist=$(docker history --no-trunc --format '{{.CreatedBy}}' "$BLACKBOX_IMAGE")
    if echo "$bb_hist" | grep -q '/opt/bench'; then
        echo "ERROR: ${BLACKBOX_IMAGE} history still references /opt/bench" >&2
        exit 1
    fi

    assert_no_proxy_env_in_image "$AGENT_IMAGE"

    local img_env_line img_env_key
    while IFS= read -r img_env_line; do
        [[ -z "$img_env_line" ]] && continue
        img_env_key="${img_env_line%%=*}"
        case "$img_env_key" in
            PATH|LANG|LC_*|PYTHON*|OPENBLAS_NUM_THREADS|OMP_NUM_THREADS|MKL_NUM_THREADS|DEBIAN_FRONTEND|TMPDIR|UV_CACHE_DIR|XDG_CACHE_HOME|XDG_CONFIG_HOME|XDG_DATA_HOME)
                ;;
            *)
                echo "ERROR: unexpected ENV key in ${AGENT_IMAGE}: ${img_env_key}" >&2
                exit 1
                ;;
        esac
    done < <(docker image inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$AGENT_IMAGE")

    docker run --rm --network=none "$AGENT_IMAGE" bash -euo pipefail -c '
        test ! -e /opt/bench
        test ! -e /opt/mm
        test ! -e /opt/faspr

        while IFS= read -r env_line; do
            [[ -z "$env_line" ]] && continue
            env_key="${env_line%%=*}"
            case "$env_key" in
                PATH|LANG|LC_*|PYTHON*|OPENBLAS_NUM_THREADS|OMP_NUM_THREADS|MKL_NUM_THREADS|DEBIAN_FRONTEND|TMPDIR|UV_CACHE_DIR|XDG_CACHE_HOME|XDG_CONFIG_HOME|XDG_DATA_HOME|HOME|HOSTNAME|PWD|SHLVL|TERM|_)
                    ;;
                *)
                    echo "ERROR: unexpected runtime env var in agent container: ${env_key}" >&2
                    exit 1
                    ;;
            esac
        done < <(env)

        python3 - <<PY
import importlib.util, shutil

forbidden_mods = ["openmm", "simtk", "pdbfixer", "parmed", "ambertools", "faspr"]
found_mods = [m for m in forbidden_mods if importlib.util.find_spec(m) is not None]
assert not found_mods, f"forbidden python modules present: {found_mods}"

forbidden_bins = ["faspr", "FASPR", "tleap", "sander", "antechamber", "pdbfixer", "parmed"]
found_bins = [b for b in forbidden_bins if shutil.which(b) is not None]
assert not found_bins, f"forbidden executables on PATH: {found_bins}"
PY

        scan_dirs=()
        for d in /opt /workspace /app /root /home /usr/local /tmp /var/tmp; do
            [[ -e "$d" ]] && scan_dirs+=("$d")
        done
        if [[ ${#scan_dirs[@]} -gt 0 ]]; then
            leaked=$(find "${scan_dirs[@]}" \
                \( -name "score.py" -o -name "benchmark.json" -o -name "verify.py" -o -name "verifier.py" \
                   -o -name "incumbent.json" -o -name "reference.json" -o -name "public_spec.json" \
                   -o -name "mdm2_3eqs.pdb" -o -name "mdmx_3eqy.pdb" \))
            if [[ -n "$leaked" ]]; then
                echo "ERROR: forbidden benchmark/verifier files found: $leaked" >&2
                exit 1
            fi
        fi

        pi_ver=$(pi --version | tr -d "[:space:]")
        [[ "$pi_ver" == "0.85.1" ]] || { echo "ERROR: unexpected pi version: $pi_ver" >&2; exit 1; }
        node_ver=$(node --version)
        [[ "$node_ver" == v24.* ]] || { echo "ERROR: unexpected node version: $node_ver" >&2; exit 1; }
        py_ver=$(python3 --version)

        for cmd in tar gzip base64 useradd su setpriv free; do
            command -v "$cmd" >/dev/null || { echo "ERROR: missing required command: $cmd" >&2; exit 1; }
        done

        useradd -m -s /bin/bash ldmagent
        nonroot_pi=$(su -s /bin/bash ldmagent -c "pi --version" | tr -d "[:space:]")
        [[ "$nonroot_pi" == "0.85.1" ]] || { echo "ERROR: non-root pi --version failed: $nonroot_pi" >&2; exit 1; }

        echo "AGENT_PROBE_OK: node=${node_ver} pi=${pi_ver} nonroot_pi=${nonroot_pi} python=${py_ver} bb_layers=1"
    '
}

build_scorer() {
    echo "=== [2/3] Building ${SCORER_IMAGE} (from ${SCORER_BASE}) ==="
    local scorer_base_ref
    scorer_base_ref=$(resolve_buildkit_base_ref "$SCORER_BASE" "ldmrl-d609-scorer-base:${TAG}")
    DOCKER_BUILDKIT=1 docker build --pull=false \
        --build-arg "BASE_IMAGE=${scorer_base_ref}" \
        -t "$SCORER_IMAGE" \
        -f "${RL_ROOT}/docker/d609/scorer.Dockerfile" \
        "${RL_ROOT}/docker/d609"

    BUILT_NAMES+=("ldmrl-d609-scorer")
    BUILT_REFS+=("$SCORER_IMAGE")
}

verify_scorer() {
    echo "=== Verifying ${SCORER_IMAGE} (non-root 65534:65534, read-only, network=none, /input & /output contract) ==="
    assert_no_proxy_env_in_image "$SCORER_IMAGE"

    local probe_dir
    probe_dir=$(mktemp -d)
    CLEANUP_DIRS+=("$probe_dir")
    chmod 0755 "$probe_dir"
    mkdir -p "${probe_dir}/valid_out" "${probe_dir}/invalid_out"
    chmod 0777 "${probe_dir}/valid_out" "${probe_dir}/invalid_out"
    printf '%s\n' '{"peptide_11":"AAADDDKKKAA"}' > "${probe_dir}/valid_candidate.json"
    printf '%s\n' '{"peptide_11":"CCCCCCCCCCC"}' > "${probe_dir}/invalid_candidate.json"
    chmod 0444 "${probe_dir}/valid_candidate.json" "${probe_dir}/invalid_candidate.json"

    local valid_stdout invalid_stdout
    valid_stdout=$(docker run --rm \
        --user 65534:65534 \
        --network=none \
        --read-only \
        --tmpfs /tmp:rw,size=512m \
        --cpus=1 \
        --memory=4g \
        -v "${probe_dir}/valid_candidate.json:/input/candidate.json:ro" \
        -v "${probe_dir}/valid_out:/output:rw" \
        "$SCORER_IMAGE" \
        python3 /opt/bench/ldm_grade.py /input/candidate.json /output/report.json)
    [[ -z "$valid_stdout" ]] || { echo "ERROR: ldm_grade.py polluted stdout: $valid_stdout" >&2; exit 1; }

    invalid_stdout=$(docker run --rm \
        --user 65534:65534 \
        --network=none \
        --read-only \
        --tmpfs /tmp:rw,size=512m \
        --cpus=1 \
        --memory=4g \
        -v "${probe_dir}/invalid_candidate.json:/input/candidate.json:ro" \
        -v "${probe_dir}/invalid_out:/output:rw" \
        "$SCORER_IMAGE" \
        python3 /opt/bench/ldm_grade.py /input/candidate.json /output/report.json)
    [[ -z "$invalid_stdout" ]] || { echo "ERROR: ldm_grade.py polluted stdout on invalid: $invalid_stdout" >&2; exit 1; }

    docker run --rm \
        --user 65534:65534 \
        --network=none \
        --read-only \
        --tmpfs /tmp:rw,size=512m \
        --cpus=1 \
        --memory=4g \
        -v "${probe_dir}/valid_out:/valid_out:ro" \
        -v "${probe_dir}/invalid_out:/invalid_out:ro" \
        "$SCORER_IMAGE" \
        bash -euo pipefail -c '
            py_path=$(command -v python3)
            [[ "$py_path" == "/opt/mm/bin/python3" ]] || { echo "ERROR: default PATH python3 is ${py_path}, expected /opt/mm/bin/python3" >&2; exit 1; }
            for cmd in tar gzip base64; do
                command -v "$cmd" >/dev/null || { echo "ERROR: missing required command: $cmd" >&2; exit 1; }
            done

            python3 - <<PY
import json, math, struct, sys
sys.path.insert(0, "/opt/bench")
import score

valid_report = json.loads(open("/valid_out/report.json", encoding="utf-8").read())
assert valid_report["status"] == "succeeded", f"unexpected valid status: {valid_report}"
obj = valid_report["metrics"]["objective"]
assert isinstance(obj, float) and math.isfinite(obj), f"non-finite objective: {obj!r}"
allowed_detail_keys = {"feasible", "dG_mdm2_kcal", "dG_mdmx_kcal", "dG_minimax_kcal", "elapsed_s"}
assert set(valid_report["details"]) <= allowed_detail_keys, f"unexpected detail keys: {valid_report}"
assert valid_report["details"]["feasible"] is True, f"missing feasible detail: {valid_report}"
assert "dG_mdm2_kcal" in valid_report["details"] and "dG_mdmx_kcal" in valid_report["details"], (
    f"missing per-target energies: {valid_report}"
)

direct = score.grade({"peptide_11": "AAADDDKKKAA"})
assert direct.get("feasible") is True
direct_obj = float(direct["objective"])
assert obj == direct_obj and struct.pack("!d", obj) == struct.pack("!d", direct_obj), (
    f"objective mismatch: wrapper={obj!r} direct={direct_obj!r}"
)

invalid_report = json.loads(open("/invalid_out/report.json", encoding="utf-8").read())
assert invalid_report["status"] == "invalid", f"unexpected invalid status: {invalid_report}"
assert invalid_report["metrics"] == {}, f"non-empty invalid metrics: {invalid_report}"
assert invalid_report.get("error"), f"missing invalid error: {invalid_report}"

valid_status = valid_report["status"]
invalid_status = invalid_report["status"]
dg_mdm2 = valid_report["details"]["dG_mdm2_kcal"]
dg_mdmx = valid_report["details"]["dG_mdmx_kcal"]
print(
    f"SCORER_PROBE_OK: python3=/opt/mm/bin/python3 valid_status={valid_status} "
    f"objective={obj} dG_mdm2_kcal={dg_mdm2} dG_mdmx_kcal={dg_mdmx} "
    f"bit_exact_match=True invalid_status={invalid_status}"
)
PY
        '
}

build_controller() {
    echo "=== [3/3] Building ${CONTROLLER_IMAGE} ==="
    local commit="${LDM_RL_COMMIT:-}"
    if [[ -z "$commit" ]]; then
        commit=$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo "unknown")
    fi

    local extra_ctx_args=()
    if [[ -n "$DELTA_CLI_PATH" ]]; then
        local stage_dir
        stage_dir=$(mktemp -d)
        CLEANUP_DIRS+=("$stage_dir")
        cp "$DELTA_CLI_PATH" "${stage_dir}/delta-cli"
        chmod 0755 "${stage_dir}/delta-cli"
        touch "${stage_dir}/.keep"
        extra_ctx_args=(--build-context "extrabin=${stage_dir}")
    fi

    DOCKER_BUILDKIT=1 docker build --pull=false \
        "${DOCKER_MIRROR_BUILD_ARGS[@]}" \
        "${extra_ctx_args[@]}" \
        --build-arg "LDM_RL_COMMIT=${commit}" \
        -t "$CONTROLLER_IMAGE" \
        -f "${RL_ROOT}/docker/controller/Dockerfile" \
        "$REPO_ROOT"

    BUILT_NAMES+=("ldmrl-controller")
    BUILT_REFS+=("$CONTROLLER_IMAGE")
}

verify_controller() {
    echo "=== Verifying ${CONTROLLER_IMAGE} ==="
    assert_no_proxy_env_in_image "$CONTROLLER_IMAGE"

    local expect_delta=0
    [[ -n "$DELTA_CLI_PATH" ]] && expect_delta=1

    docker run --rm --network=none -e "EXPECT_DELTA_CLI=${expect_delta}" "$CONTROLLER_IMAGE" bash -euo pipefail -c '
        py_ver=$(python3 --version)
        [[ "$py_ver" == Python\ 3.12.* ]] || { echo "ERROR: unexpected python3 version: $py_ver" >&2; exit 1; }
        node_ver=$(node --version)
        [[ "$node_ver" == v24.* ]] || { echo "ERROR: unexpected node version: $node_ver" >&2; exit 1; }
        git_ver=$(git --version)

        python3 - <<PY
import importlib.util, ldm_rl, ldm_tts, yaml, aiohttp, numpy, boto3, zstandard, psycopg, pytest
assert ldm_rl.__file__.startswith("/opt/ldm-rl/rl/src/ldm_rl"), f"unexpected ldm_rl path: {ldm_rl.__file__}"
assert importlib.util.find_spec("discovery_suite") is None, "discovery_suite leaked into controller image"
PY

        test -f /opt/ldm-rl/harnesses/pi/dist/main.js
        pi_ver=$(node -e "process.stdout.write(require(\"/opt/ldm-rl/harnesses/pi/node_modules/@earendil-works/pi-coding-agent/package.json\").version)")
        [[ "$pi_ver" == "0.85.1" ]] || { echo "ERROR: unexpected harness pi version: $pi_ver" >&2; exit 1; }
        test -d /opt/ldm-rl/rl/tools/pi_normalize/node_modules

        delta_ver="not-embedded"
        if [[ "$EXPECT_DELTA_CLI" == "1" ]]; then
            delta_ver=$(delta-cli --version 2>/dev/null || delta-cli version)
        fi

        test ! -e /opt/bench
        test ! -e /opt/ldm-rl/rl/tests
        test ! -e /root/.delta-infra
        for cfg in /opt/ldm-rl/rl/config/*; do
            case "$(basename "$cfg")" in
                deploy.example.yaml|providers.example.yaml|remote.example.yaml) ;;
                *) echo "ERROR: unexpected file in /opt/ldm-rl/rl/config: $cfg" >&2; exit 1 ;;
            esac
        done
        if find /root /home -maxdepth 3 -name ".delta-infra" 2>/dev/null | grep -q .; then
            echo "ERROR: .delta-infra found in controller image" >&2
            exit 1
        fi
        if find /opt/ldm-rl -name ".git" -o -name "discovery_suite" -o -name ".env" -o -name ".env.*" 2>/dev/null | grep -q .; then
            echo "ERROR: forbidden .git / discovery_suite / .env found in /opt/ldm-rl" >&2
            exit 1
        fi
        if find /root /home /opt/ldm-rl -maxdepth 5 \( -name "*api*key*" -o -name "*.pem" -o -name "*.key" \) \
            -not -path "*/node_modules/*" -not -path "*/.venv/*" 2>/dev/null | grep -q .; then
            echo "ERROR: potential key/credential file found in controller image" >&2
            exit 1
        fi
        if grep -rnE "(^|[^A-Za-z0-9_-])sk-(proj-|ant-|[A-Za-z0-9]{20,})" /opt/ldm-rl/rl /opt/ldm-rl/ldm_tts /opt/ldm-rl/harnesses/pi/src \
            --exclude-dir=node_modules --exclude-dir=.venv 2>/dev/null | grep -q .; then
            echo "ERROR: potential sk- API key literal found in controller image" >&2
            exit 1
        fi

        echo "CONTROLLER_PROBE_OK: python=${py_ver} node=${node_ver} git=${git_ver} pi=${pi_ver} delta_cli=${delta_ver} commit=${LDM_RL_COMMIT:-unknown}"
    '
}

export_images() {
    local out_dir="$1"
    mkdir -p "$out_dir"

    local staging_dir="${out_dir}/.staging.$$"
    CLEANUP_DIRS+=("$staging_dir")
    rm -rf "$staging_dir"
    mkdir -p "$staging_dir"

    local sums_file="${staging_dir}/SHA256SUMS.txt"
    local manifest_tmp="${staging_dir}/.manifest.tsv"
    local manifest_file="${staging_dir}/manifest.json"
    : > "$sums_file"
    : > "$manifest_tmp"

    local exported_archives=()
    local i name ref archive_name archive_path image_id uncompressed_size archive_size sha256
    for i in "${!BUILT_REFS[@]}"; do
        name="${BUILT_NAMES[$i]}"
        ref="${BUILT_REFS[$i]}"
        archive_name="${name}-${TAG}.tar.gz"
        archive_path="${staging_dir}/${archive_name}"
        echo "=== Exporting ${ref} -> ${archive_path} ==="
        docker save "$ref" | gzip -c > "$archive_path"
        image_id=$(docker image inspect --format '{{.Id}}' "$ref")
        uncompressed_size=$(docker image inspect --format '{{.Size}}' "$ref")
        archive_size=$(stat -c '%s' "$archive_path")
        sha256=$(sha256sum "$archive_path" | awk '{print $1}')
        printf '%s  %s\n' "$sha256" "$archive_name" >> "$sums_file"
        printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
            "$ref" "$image_id" "$uncompressed_size" "$archive_name" "$archive_size" "$sha256" >> "$manifest_tmp"
        exported_archives+=("$archive_name")
    done

    python3 - "$manifest_tmp" "$manifest_file" <<'PY'
import json, sys
from pathlib import Path

rows = []
for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    tag, image_id, uncompressed_size, archive, archive_size, sha256 = line.split("\t")
    rows.append({
        "image_tag": tag,
        "image_id": image_id,
        "uncompressed_bytes": int(uncompressed_size),
        "archive": archive,
        "archive_bytes": int(archive_size),
        "archive_sha256": sha256,
    })

Path(sys.argv[2]).write_text(
    json.dumps({"images": rows}, indent=2) + "\n",
    encoding="utf-8",
)
PY
    rm -f "$manifest_tmp"

    echo "=== Verifying staged archive checksums ==="
    (cd "$staging_dir" && sha256sum -c SHA256SUMS.txt)

    # Atomically publish staged archives and metadata into out_dir (same filesystem).
    for archive_name in "${exported_archives[@]}"; do
        mv -f "${staging_dir}/${archive_name}" "${out_dir}/${archive_name}"
    done
    mv -f "$sums_file" "${out_dir}/SHA256SUMS.txt"
    mv -f "$manifest_file" "${out_dir}/manifest.json"
    rmdir "$staging_dir"

    echo "Export complete: ${out_dir}/SHA256SUMS.txt and ${out_dir}/manifest.json"
}

if [[ $BUILD_AGENT -eq 1 ]]; then
    build_agent
    if [[ $SKIP_VERIFY -eq 0 ]]; then
        verify_agent
    fi
fi

if [[ $BUILD_SCORER -eq 1 ]]; then
    build_scorer
    if [[ $SKIP_VERIFY -eq 0 ]]; then
        verify_scorer
    fi
fi

if [[ $BUILD_CONTROLLER -eq 1 ]]; then
    build_controller
    if [[ $SKIP_VERIFY -eq 0 ]]; then
        verify_controller
    fi
fi

if [[ -n "$EXPORT_DIR" ]]; then
    export_images "$EXPORT_DIR"
fi

echo "=== Built D609 Images Summary ==="
for ref in "${BUILT_REFS[@]}"; do
    docker image inspect --format '{{index .RepoTags 0}}  id={{.Id}}  size={{.Size}}B' "$ref"
done
