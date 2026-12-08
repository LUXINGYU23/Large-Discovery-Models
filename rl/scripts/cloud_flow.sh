#!/usr/bin/env bash
set -euo pipefail
usage() { echo "Usage: $0 --deploy PATH --case PATH --teacher PROVIDER/MODEL --student PROVIDER/MODEL --run-id ID [--m N] [pipeline options...]" >&2; exit 2; }
deploy='' case_file='' teacher='' student='' run_id='' m=2 reward='' through_stage=''
extra=()
while (( $# )); do
  case "$1" in
    --deploy|--case|--teacher|--student|--run-id|--m|--reward|--through-stage)
      (( $# >= 2 )) || usage
      case "$1" in
        --deploy) deploy=$2;; --case) case_file=$2;; --teacher) teacher=$2;;
        --student) student=$2;; --run-id) run_id=$2;; --m) m=$2;;
        --reward) reward=$2;; --through-stage) through_stage=$2;;
      esac
      shift 2;;
    --) shift; extra+=("$@"); break;;
    *) extra+=("$1"); shift;;
  esac
done
[[ -n $deploy && -n $case_file && -n $teacher && -n $student && -n $run_id ]] || usage
url_file=$(python - "$deploy" <<'PY'
import sys
from pathlib import Path
from ldm_rl.providers.config import load_deploy
config = load_deploy(Path(sys.argv[1]))['gateway']
if not config.get('url_file'):
    raise SystemExit('gateway.url_file is required')
print(config['url_file'])
PY
)
rm -f -- "$url_file"
gateway_pid='' pipeline_pid=''
cleanup() {
  rc=$?
  trap - EXIT INT TERM
  if [[ -n $pipeline_pid ]]; then kill -TERM "$pipeline_pid" 2>/dev/null || true; fi
  if [[ -n $gateway_pid ]]; then kill -TERM "$gateway_pid" 2>/dev/null || true; fi
  if [[ -n $pipeline_pid ]]; then wait "$pipeline_pid" 2>/dev/null || true; fi
  if [[ -n $gateway_pid ]]; then wait "$gateway_pid" 2>/dev/null || true; fi
  python -m ldm_rl.cli sandbox reap --deploy "$deploy" || rc=1
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
python -m ldm_rl.gateway --deploy "$deploy" &
gateway_pid=$!
for _ in {1..600}; do
  [[ -s $url_file ]] && break
  kill -0 "$gateway_pid" 2>/dev/null || { echo 'Gateway exited before publishing its URL' >&2; exit 1; }
  sleep .1
done
[[ -s $url_file ]] || { echo 'Timed out waiting for gateway URL' >&2; exit 1; }
python -m ldm_rl.cli pipeline --deploy "$deploy" --cases "$case_file" --sampling tts \
  --teacher "$teacher" --student "$student" --run-id "$run_id" --m "$m" \
  --reward "${reward:-all}" --through-stage "${through_stage:-reward}" "${extra[@]}" &
pipeline_pid=$!
wait "$pipeline_pid"
pipeline_pid=''
