#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
ldm_root=${1:?usage: build_guest.sh /path/to/LDM}
cache=${GONDOLIN_CACHE_DIR:-/Aidata/shared/xingyulu/ldm-rl/cache/gondolin}
# Gondolin's builder stores its APK and helper caches under os.homedir().
# Keep these build assets inside the project cache without changing HOME.
mkdir -p "$cache/home"
export LDMRL_GONDOLIN_HOME="$cache/home"
printf '%s\n' 'require("node:os").homedir = () => process.env.LDMRL_GONDOLIN_HOME;' > "$cache/ldmrl-dev-homedir.cjs"
export NODE_OPTIONS="${NODE_OPTIONS:+$NODE_OPTIONS }--require=$cache/ldmrl-dev-homedir.cjs"
npm --prefix "$ldm_root/harnesses/pi" run build:task-guest -- \
  --task dev_d085 --cache-dir "$cache" --image-dir "$root/src/ldm_rl/cases/dev_d085/guest"
