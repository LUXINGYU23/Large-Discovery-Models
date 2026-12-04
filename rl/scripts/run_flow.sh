#!/usr/bin/env bash
set -euo pipefail

: "${DEPLOY:?set DEPLOY to deploy.yaml}"
: "${TEACHER:?set TEACHER to provider/model}"
: "${STUDENT:=$TEACHER}"
: "${CASE:=src/ldm_rl/cases/dev_d085/case.yaml}"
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
          python -m ldm_rl.tools.flow_report "$DATA_ROOT" --markdown --output "$DATA_ROOT/report.md" ;;
  *) echo "usage: $0 {tts|export|groups|rewards|all|report}" >&2; exit 2 ;;
esac
