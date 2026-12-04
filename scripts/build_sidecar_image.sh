#!/usr/bin/env bash
set -euo pipefail
# Both source trees are transported as committed snapshots by remote_run.
root=$(cd "$(dirname "$0")/.." && pwd)
alignment_tree=${LDM_TTS_ALIGNMENT_TREE:-/home/lu/workspaces/ldm-rl/wt/tt1}
revision=$(git -C "$alignment_tree" rev-parse HEAD)
local_revision=$(git -C "$root" rev-parse HEAD)
short=${revision:0:8}
dockerfile="/Aidata/shared/xingyulu/ldm-rl/cache/ttrun/$local_revision/sidecar.pinned.Dockerfile"
"$root/scripts/remote_run.sh" --worktree "$root" --slot ttrun-dockerfile --no-venv \
  -- bash -c 'mkdir -p "$(dirname "$1")"; cp scripts/sidecar.pinned.Dockerfile "$1"' _ "$dockerfile"
"$root/scripts/remote_run.sh" --worktree "$alignment_tree" --slot ttrun-sidecar --no-venv \
  --timeout 3600 -- bash -c '
    set -eu
    revision=$1
    short=$2
    dockerfile=$3
    dest="/Aidata/shared/xingyulu/ldm-rl/cache/ldm/$revision"
    mkdir -p "$dest"
    cp -a ldm_tts "$dest/"
    docker build -f "$dockerfile" -t "ldm-pi-harness:ldmrl-$short" harnesses/pi
  ' _ "$revision" "$short" "$dockerfile"
