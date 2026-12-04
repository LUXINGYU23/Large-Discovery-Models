#!/usr/bin/env bash
set -euo pipefail
api=openai-responses
if [[ ${1:-} == --api && $# == 2 ]]; then
  api=$2
elif (( $# )); then
  echo "Usage: $0 [--api openai-responses]" >&2
  exit 2
fi
if [[ $api != openai-responses ]]; then
  echo "A–E integration is not yet implemented for API: $api" >&2
  exit 2
fi
export LDM_DIFF_AE=1
revision=${LDM_RL_COMMIT:-$(git rev-parse HEAD)}
export LDM_TTS_SIDECAR_IMAGE=${LDM_TTS_SIDECAR_IMAGE:-ldm-pi-harness:ldmrl-${revision:0:8}}
export LDM_TTS_GUEST_TASK_ID=dev_d085
export LDM_TTS_GUEST_DIR=src/ldm_rl/cases/dev_d085/guest
export LDM_TTS_GUEST_CACHE=/Aidata/shared/xingyulu/ldm-rl/cache/gondolin
python -m pytest -q -s tests/test_diff_ae.py
