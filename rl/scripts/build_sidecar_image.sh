#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
"$root/scripts/remote_run.sh" --worktree "$root" --slot ttrun-sidecar --no-venv \
  --timeout 3600 -- bash -c '
    set -eu
    docker build -f scripts/sidecar.pinned.Dockerfile -t "ldm-pi-harness:ldmrl-${LDM_RL_COMMIT:0:8}" ../harnesses/pi
  '
