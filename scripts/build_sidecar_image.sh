#!/usr/bin/env bash
set -euo pipefail
# Build and stage the exact alignment revision; remote_run snapshots committed HEAD.
root=$(cd "$(dirname "$0")/.." && pwd)
alignment_tree=${LDM_TTS_ALIGNMENT_TREE:-/home/lu/workspaces/ldm-rl/wt/tt1}
revision=$(git -C "$alignment_tree" rev-parse HEAD)
short=${revision:0:8}
"$root/scripts/remote_run.sh" --worktree "$alignment_tree" --slot ttrun-sidecar --no-venv \
  --timeout 3600 -- bash -c '
    set -eu
    revision=$1
    short=$2
    dest="/Aidata/shared/xingyulu/ldm-rl/cache/ldm/$revision"
    mkdir -p "$dest"
    cp -a ldm_tts "$dest/"
    docker build -t "ldm-pi-harness:ldmrl-$short" harnesses/pi
  ' _ "$revision" "$short"
