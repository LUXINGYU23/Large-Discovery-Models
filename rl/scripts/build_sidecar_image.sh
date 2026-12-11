#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
repo_root=$(cd "$root/.." && pwd)
"$root/scripts/remote_run.sh" --worktree "$repo_root" --slot "${LDM_SIDECAR_SLOT:-dc-sidecar}" --no-venv \
  --timeout 3600 -- bash -c '
    set -eu
    docker build -f ../harnesses/pi/Dockerfile.pinned -t "ldm-pi-harness:ldmrl-${LDM_RL_COMMIT:0:8}" ../harnesses/pi
  '
