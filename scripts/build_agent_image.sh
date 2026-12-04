#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
docker build --pull=false -t ldmrl-dev-agent:d085 \
  -f "$root/src/ldm_rl/cases/dev_d085/agent.Dockerfile" "$root/src/ldm_rl/cases/dev_d085"
