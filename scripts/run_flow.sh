#!/usr/bin/env bash
set -euo pipefail

# Run inside a committed remote_run.sh snapshot; all artifacts stay under DATA_ROOT.
: "${DATA_ROOT:?set DATA_ROOT to the flow run directory}"
: "${LDM_RL_COMMIT:?set LDM_RL_COMMIT to the archived commit}"
export PYTHONPATH="/Aidata/shared/xingyulu/ldm-rl/cache/ldm/c077f5a672dad2975f93dca86e62d34315383a9f:$PYTHONPATH"
export LDM_TTS_SIDECAR_IMAGE=ldm-pi-harness:ldmrl-c077f5a6
export LDM_TTS_GUEST_TASK_ID=dev_d085
export LDM_TTS_GUEST_DIR=src/ldm_rl/cases/dev_d085/guest
export LDM_TTS_GUEST_CACHE=/Aidata/shared/xingyulu/ldm-rl/cache/gondolin
export LDM_TTS_KEY_FILE=/Aidata/shared/xingyulu/ldm-rl/secrets/deepseek_api_key
export LDM_TTS_RUN_DIR="$DATA_ROOT/campaigns/dev_d085/flow"

case "${1:-tts}" in
  tts)
    python - <<'PY'
import json
import os
from dataclasses import replace
from pathlib import Path

from ldm_rl.cases.config import load_case
from ldm_rl.episode.spec import ModelEndpoint
from ldm_rl.profile import load_profile
from ldm_rl.tts.campaign import run_tts_campaign

case = load_case('src/ldm_rl/cases/dev_d085/case.yaml')
case = replace(case, campaign={**case.campaign, 'rounds': 3})
run = Path(os.environ['LDM_TTS_RUN_DIR'])
checkpoint = run / 'checkpoint.json'
if checkpoint.exists() and json.loads(checkpoint.read_text())['state']['next_round'] >= 3:
    print('TTS already complete')
else:
    endpoint = ModelEndpoint('https://api.deepseek.com/v1', 'deepseek-v4-flash', 'openai-responses')
    result = run_tts_campaign(case, load_profile(), endpoint, run, resume=checkpoint.exists())
    print(f'TTS next_round={result.engine.state.next_round}')
PY
    ;;
  export)
    python - <<'PY'
import os
from pathlib import Path
from ldm_rl.snapshot.export_snapshots import export_snapshots
from ldm_rl.tts.export_tts_tree import export_tts_tree
root = Path(os.environ['DATA_ROOT'])
run = Path(os.environ['LDM_TTS_RUN_DIR'])
export_tts_tree(run, root / 'tts_export/dev_d085/flow')
print('exported snapshots:', export_snapshots(run, root))
PY
    ;;
  *) echo "usage: $0 {tts|export}" >&2; exit 2 ;;
esac
