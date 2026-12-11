#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == watch ]]; then
  : "${DATA_ROOT:?set DATA_ROOT}"
  export LDM_TTS_RUN_DIR="$DATA_ROOT/campaigns/${CASE_ID:-dev_d085}/${RUN_ID:-flow}"
    python - <<'PYWATCH'
import json
import os
import signal
import time
from pathlib import Path

run = Path(os.environ['LDM_TTS_RUN_DIR'])
expected_commit = os.environ['FLOW_WATCH_COMMIT']
seen = set()
while True:
    for path in sorted((run / 'harness/branches').glob('round_*/leaves.json')):
        if path in seen:
            continue
        leaves = json.loads(path.read_text())['leaves']
        infra = sum(leaf['status'] == 'infra_failure' for leaf in leaves)
        pool = {a['canonical_id'] for leaf in leaves for a in leaf['admission'] if a['reason'] is None}
        print(f'{path.parent.name}: infra={infra}, admitted_pool={len(pool)}', flush=True)
        seen.add(path)
        if infra >= 2 or not pool:
            # Match the one campaign Python process by both its run directory and commit.
            targets = []
            self_pid = os.getpid()
            parent_pid = os.getppid()
            for proc in Path('/proc').glob('[0-9]*'):
                pid = int(proc.name)
                if pid in (self_pid, parent_pid):
                    continue
                try:
                    env = (proc / 'environ').read_bytes().split(b'\0')
                    argv = (proc / 'cmdline').read_bytes().split(b'\0')
                except (FileNotFoundError, PermissionError, ProcessLookupError):
                    continue
                if (f'DATA_ROOT={os.environ["DATA_ROOT"]}'.encode() in env
                        and f'LDM_RL_COMMIT={expected_commit}'.encode() in env
                        and len(argv) > 1 and Path(os.fsdecode(argv[0])).name.startswith('python')
                        and (argv[1] == b'-' or (b'ldm_rl.cli' in argv and b'pipeline' in argv))):
                    targets.append(pid)
            print(f'SYSTEMIC_PROBLEM {path.parent.name} infra={infra} pool={len(pool)} '
                  f'matched_campaign_processes={len(targets)}', flush=True)
            if len(targets) == 1:
                os.kill(targets[0], signal.SIGTERM)
            raise SystemExit(1)
    status_path = run / 'status.json'
    if status_path.exists():
        status = json.loads(status_path.read_text())['status']
        if status in ('completed', 'failed', 'stopped'):
            print(f'CAMPAIGN_STATUS={status}', flush=True)
            raise SystemExit(0 if status == 'completed' else 1)
    time.sleep(15)
PYWATCH
  exit $?
fi

: "${DEPLOY:?set DEPLOY to deploy.yaml}"
: "${TEACHER:?set TEACHER to provider/model}"
: "${STUDENT:=$TEACHER}"
: "${CASE:=src/ldm_rl/cases/dev_d085/case.yaml}"
: "${CASE_ID:=dev_d085}"
: "${RUN_ID:=flow}"
: "${GROUP_ID:=group}"

common=(--deploy "$DEPLOY" --cases "$CASE" --sampling tts --teacher "$TEACHER" --student "$STUDENT"
        --run-id "$RUN_ID" --group-id "$GROUP_ID" --m "${FLOW_M:-4}" --reward all)
case "${1:-all}" in
  tts) python -m ldm_rl.cli pipeline "${common[@]}" --through-stage campaign ;;
  export) python -m ldm_rl.cli pipeline "${common[@]}" --from-stage export --through-stage export ;;
  groups) python -m ldm_rl.cli pipeline "${common[@]}" --from-stage sample --through-stage sample ;;
  rewards) python -m ldm_rl.cli pipeline "${common[@]}" --from-stage reward --through-stage reward
           python -m ldm_rl.cli rewards collect --deploy "$DEPLOY" --run-id "$RUN_ID" ;;
  all) python -m ldm_rl.cli pipeline "${common[@]}" --through-stage reward
       python -m ldm_rl.cli rewards collect --deploy "$DEPLOY" --run-id "$RUN_ID" ;;
  report) : "${DATA_ROOT:?set DATA_ROOT to the deploy data_root}"
          python -m ldm_rl.tools.flow_report "$DATA_ROOT" --deploy "$DEPLOY" --case-id "$CASE_ID" --run-id "$RUN_ID" --group-id "$GROUP_ID" --markdown --output "$DATA_ROOT/report.md" ;;
  *) echo "usage: $0 {tts|watch|export|groups|rewards|all|report}" >&2; exit 2 ;;
esac
