#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_RL_DIR=$(cd "$SCRIPT_DIR/.." && pwd)
DOCKERFILE="$REPO_RL_DIR/docker/bio_harbor/agent.Dockerfile"

IMAGE_TAG="${IMAGE_TAG:-ldmrl-bio-agent:v1}"
BASE_IMAGE="${BASE_IMAGE:-bio-agent:v1}"
DEBIAN_MIRROR="${DEBIAN_MIRROR:-https://deb.debian.org/debian}"
NPM_REGISTRY="${NPM_REGISTRY:-https://registry.npmjs.org}"

if ! docker image inspect "$BASE_IMAGE" >/dev/null 2>&1; then
  echo "Missing base image: $BASE_IMAGE" >&2
  exit 1
fi

docker build \
  --pull=false \
  --build-arg "BASE_IMAGE=${BASE_IMAGE}" \
  --build-arg "DEBIAN_MIRROR=${DEBIAN_MIRROR}" \
  --build-arg "NPM_REGISTRY=${NPM_REGISTRY}" \
  -t "$IMAGE_TAG" \
  -f "$DOCKERFILE" \
  "$REPO_RL_DIR/docker/bio_harbor"

docker run --rm --pull=never --network=none "$IMAGE_TAG" sh -lc '
  set -eu
  test "$(pi --version | tr -d "[:space:]")" = "0.85.1"
  test ! -e /opt/bench
  test ! -e /opt/absolut
  test ! -e /assets
  test ! -e /models
  echo "OK ${IMAGE_TAG:-ldmrl-bio-agent:v1} pi=$(pi --version)"
'
