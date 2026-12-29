#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_RL_DIR=$(cd "$SCRIPT_DIR/.." && pwd)
DOCKERFILE="$REPO_RL_DIR/docker/bio_harbor/agent.Dockerfile"

IMAGE_TAG="${IMAGE_TAG:-ldmrl-bio-agent:v1}"
BASE_IMAGE="${BASE_IMAGE:-bio-agent:v1}"
DEBIAN_MIRROR="${DEBIAN_MIRROR:-https://deb.debian.org/debian}"
NPM_REGISTRY="${NPM_REGISTRY:-https://registry.npmjs.org}"
REQUIRE_DESIGN_TOOLS="${REQUIRE_DESIGN_TOOLS:-auto}"

if [ "$REQUIRE_DESIGN_TOOLS" = "auto" ]; then
  case "${IMAGE_TAG}:${BASE_IMAGE}" in
    *:v2*|*design*) REQUIRE_DESIGN_TOOLS=1 ;;
    *) REQUIRE_DESIGN_TOOLS=0 ;;
  esac
fi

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

docker run --rm --pull=never --network=none \
  -e "IMAGE_TAG=${IMAGE_TAG}" \
  -e "REQUIRE_DESIGN_TOOLS=${REQUIRE_DESIGN_TOOLS}" \
  "$IMAGE_TAG" sh -lc '
  set -eu
  test "$(pi --version | tr -d "[:space:]")" = "0.85.1"
  test ! -e /opt/bench
  test ! -e /opt/absolut
  test ! -e /assets
  test ! -e /models
  if [ "$REQUIRE_DESIGN_TOOLS" = "1" ]; then
    bio-tool --help >/dev/null
    python3 -c "import anarci"
  fi
  echo "OK ${IMAGE_TAG} pi=$(pi --version) design_tools=${REQUIRE_DESIGN_TOOLS}"
'
