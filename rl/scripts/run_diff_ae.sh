#!/usr/bin/env bash
set -euo pipefail
api=openai-responses
while (( $# )); do
  case "$1" in
    --api|--deploy)
      (( $# >= 2 )) || { echo "Missing value for $1" >&2; exit 2; }
      if [[ $1 == --api ]]; then api=$2; else export LDM_DIFF_DEPLOY=$2; fi
      shift 2 ;;
    *) echo "Usage: $0 [--api API] [--deploy PATH]" >&2; exit 2 ;;
  esac
done
case "$api" in
  openai-responses|openai-completions|anthropic-messages|google-generative-ai) ;;
  *) echo "Unsupported API: $api" >&2; exit 2 ;;
esac
export LDM_DIFF_API="$api"
export LDM_DIFF_AE=1
revision=${LDM_RL_COMMIT:-${LDMRL_CODE_COMMIT:-$(git rev-parse HEAD 2>/dev/null || echo unknown)}}
export LDM_TTS_SIDECAR_IMAGE=${LDM_TTS_SIDECAR_IMAGE:-ldm-pi-harness:ldmrl-${revision:0:8}}
export LDM_TTS_GUEST_TASK_ID=dev_d085
export LDM_TTS_GUEST_DIR=src/ldm_rl/cases/dev_d085/guest
export LDM_TTS_GUEST_CACHE=${LDM_TTS_GUEST_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/ldm-rl/gondolin}
python -m pytest -q -s tests/test_diff_ae.py
