#!/usr/bin/env bash
set -euo pipefail

# Run inside a committed remote_run.sh snapshot; all artifacts stay under DATA_ROOT.
: "${DATA_ROOT:?set DATA_ROOT to the flow run directory}"
: "${LDM_RL_COMMIT:?set LDM_RL_COMMIT to the archived commit}"
export PYTHONPATH="/Aidata/shared/xingyulu/ldm-rl/cache/ldm/4e2107e86b43cdadd4311a3950fa069fe163a928:$PYTHONPATH"
export LDMRL_CODE_COMMIT="$LDM_RL_COMMIT"
export LDM_TTS_SIDECAR_IMAGE=ldm-pi-harness:ldmrl-4e2107e8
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
rounds = int(os.environ.get('FLOW_ROUNDS', '3'))
case = replace(case, campaign={**case.campaign, 'rounds': rounds})
run = Path(os.environ['LDM_TTS_RUN_DIR'])
checkpoint = run / 'checkpoint.json'
if checkpoint.exists() and json.loads(checkpoint.read_text())['state']['next_round'] >= rounds:
    print('TTS already complete')
else:
    endpoint = ModelEndpoint('https://api.deepseek.com/v1', 'deepseek-v4-flash', 'openai-responses')
    result = run_tts_campaign(case, load_profile(), endpoint, run, resume=checkpoint.exists())
    print(f'TTS next_round={result.engine.state.next_round}')
PY
    ;;
  watch)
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
            for proc in Path('/proc').glob('[0-9]*'):
                try:
                    env = (proc / 'environ').read_bytes().split(b'\0')
                    argv = (proc / 'cmdline').read_bytes().split(b'\0')
                except (FileNotFoundError, PermissionError, ProcessLookupError):
                    continue
                if (f'DATA_ROOT={os.environ["DATA_ROOT"]}'.encode() in env
                        and f'LDM_RL_COMMIT={expected_commit}'.encode() in env
                        and len(argv) > 1 and Path(os.fsdecode(argv[0])).name.startswith('python')
                        and argv[1] == b'-'):
                    targets.append(int(proc.name))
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
  groups)
    python - <<'PYGROUP'
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from ldm_rl.cases.config import load_case
from ldm_rl.episode.run_group import run_group
from ldm_rl.episode.spec import EpisodeSpec, ModelEndpoint
from ldm_rl.profile import PROFILE_DIR

root = Path(os.environ['DATA_ROOT'])
case = load_case('src/ldm_rl/cases/dev_d085/case.yaml')
gateway = subprocess.check_output(['docker', 'network', 'inspect', 'bridge', '--format',
                                   '{{range .IPAM.Config}}{{.Gateway}}{{end}}'], text=True).strip()
with socket.socket() as sock:
    sock.bind(('0.0.0.0', 0))
    port = sock.getsockname()[1]
proxy = subprocess.Popen([sys.executable, '-m', 'ldm_rl.proxy.record_proxy', '--listen',
                          f'0.0.0.0:{port}', '--upstream', 'https://api.deepseek.com',
                          '--key-file', os.environ['LDM_TTS_KEY_FILE']],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(100):
        try:
            with socket.create_connection(('127.0.0.1', port), timeout=0.2):
                break
        except OSError:
            if proxy.poll() is not None:
                raise RuntimeError('recording proxy exited')
            time.sleep(0.1)
    else:
        raise RuntimeError('recording proxy did not start')
    endpoint = ModelEndpoint(f'http://{gateway}:{port}/v1', 'deepseek-v4-flash', 'openai-responses')
    total_infra, total_paths = 0, 0
    for line in (root / 'snapshots/index.jsonl').read_text().splitlines():
        snapshot = json.loads(line)['snapshot_id']
        specs = [EpisodeSpec('flow', snapshot, endpoint, 42 + i, 'group', i,
                             rollout_id=f'{snapshot}-p{i}') for i in range(4)]
        records = run_group(specs, case, PROFILE_DIR, root,
                            max_parallel=int(os.environ.get('FLOW_MAX_PARALLEL', '2')))
        print(snapshot, [(record.status, record.failure) for record in records], flush=True)
        infra = sum(record.status == 'infra_failure' for record in records)
        total_infra += infra
        total_paths += len(records)
        pool = {a['canonical_id'] for record in records if record.status == 'ok'
                for a in record.admission if a['reason'] is None}
        if infra >= 2 or (total_infra >= 4 and total_infra / total_paths >= 0.25) or not pool:
            raise RuntimeError(f'systemic group problem: {snapshot}: infra={infra}, '
                               f'cumulative_infra={total_infra}/{total_paths}, pool={len(pool)}')
finally:
    proxy.terminate()
    proxy.wait(timeout=10)
PYGROUP
    ;;
  rewards)
    python - <<'PYREWARD'
import json
import os
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from ldm_rl.cases.adapter import CaseAdapter
from ldm_rl.cases.config import load_case
from ldm_rl.cli import _episodes, _snapshot_info, close as close_cli
from ldm_rl.reward.measured import GroupClose, check_conservation, reward_measured
from ldm_rl.reward.rewards import reward_marginal, reward_single

root = Path(os.environ['DATA_ROOT'])
case = load_case('src/ldm_rl/cases/dev_d085/case.yaml')
adapter = CaseAdapter(case)
rows = []
for line in (root / 'snapshots/index.jsonl').read_text().splitlines():
    meta = json.loads(line)
    snapshot_id = meta['snapshot_id']
    if os.environ.get('FLOW_SNAPSHOT') and snapshot_id != os.environ['FLOW_SNAPSHOT']:
        continue
    snapshot = _snapshot_info(root, snapshot_id, 'group', case)
    eps, _ = _episodes(root, 'flow', snapshot_id, 'group', adapter)
    if len(eps) != 4:
        raise ValueError(f'{snapshot_id}: expected four completed episode records, got {len(eps)}')
    for ep in eps:
        reward = reward_single(snapshot, ep, n_mc=4096, seed=0)
        if reward is not None:
            rows.append(asdict(reward))
    rows.extend(asdict(r) for r in reward_marginal(snapshot, eps, n_mc=4096, seed=0))
    args = SimpleNamespace(data_root=root, run_id='flow', snapshot=snapshot_id, group_id='group')
    close_cli(args, case, adapter)
    close_file = root / 'groups/flow' / snapshot_id / 'group/close.json'
    closed = GroupClose(**json.loads(close_file.read_text()))
    measured = reward_measured(eps, closed, utility=case.reward['utility'],
                               incumbent=snapshot['incumbent']['I_t'])
    if closed.status == 'complete':
        check_conservation(measured, closed)
    rows.extend(asdict(r) for r in measured)
    print(snapshot_id, 'close:', closed.status, 'pool:', len(closed.C_t),
          'selected:', len(closed.X_t), flush=True)
    if not closed.C_t or closed.status != 'complete':
        raise RuntimeError(f'systemic group closure problem: {snapshot_id}: {closed.status}')
out = root / 'rewards/flow.jsonl'
out.parent.mkdir(parents=True, exist_ok=True)
selected_snapshot = os.environ.get('FLOW_SNAPSHOT')
if selected_snapshot and out.exists():
    existing = [json.loads(line) for line in out.read_text().splitlines()]
    rows = [row for row in existing if row['snapshot_id'] != selected_snapshot] + rows
out.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
PYREWARD
    ;;
  report)
    if [[ -n "${FLOW_COMPARE_ROOT:-}" ]]; then
      python -m ldm_rl.tools.flow_report "$DATA_ROOT" --comparison-root "$FLOW_COMPARE_ROOT" --markdown --output "$DATA_ROOT/report.md"
    else
      python -m ldm_rl.tools.flow_report "$DATA_ROOT" --markdown --output "$DATA_ROOT/report.md"
    fi
    ;;
  *) echo "usage: $0 {tts|watch|export|groups|rewards|report}" >&2; exit 2 ;;
esac
