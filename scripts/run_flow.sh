#!/usr/bin/env bash
set -euo pipefail

# Run inside a committed remote_run.sh snapshot; all artifacts stay under DATA_ROOT.
: "${DATA_ROOT:?set DATA_ROOT to the flow run directory}"
: "${LDM_RL_COMMIT:?set LDM_RL_COMMIT to the archived commit}"
export PYTHONPATH="/Aidata/shared/xingyulu/ldm-rl/cache/ldm/c077f5a672dad2975f93dca86e62d34315383a9f:$PYTHONPATH"
export LDMRL_CODE_COMMIT="$LDM_RL_COMMIT"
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
    for line in (root / 'snapshots/index.jsonl').read_text().splitlines():
        snapshot = json.loads(line)['snapshot_id']
        specs = [EpisodeSpec('flow', snapshot, endpoint, 42 + i, 'group', i,
                             rollout_id=f'{snapshot}-p{i}') for i in range(4)]
        records = run_group(specs, case, PROFILE_DIR, root, max_parallel=1)
        print(snapshot, [(record.status, record.failure) for record in records], flush=True)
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

from ldm_rl.cases.adapter import CaseAdapter
from ldm_rl.cases.config import load_case
from ldm_rl.reward.measured import check_conservation, close_group, reward_measured
from ldm_rl.reward.rewards import reward_marginal, reward_single

root = Path(os.environ['DATA_ROOT'])
case = load_case('src/ldm_rl/cases/dev_d085/case.yaml')
adapter = CaseAdapter(case)
rows = []
for line in (root / 'snapshots/index.jsonl').read_text().splitlines():
    meta = json.loads(line)
    snapshot_id = meta['snapshot_id']
    snapshot_dir = root / 'snapshots' / snapshot_id
    history = json.loads((snapshot_dir / 'visible/history.json').read_text())['observations']
    gp = json.loads((snapshot_dir / 'private/gp.json').read_text())
    incumbent = json.loads((snapshot_dir / 'private/incumbent.json').read_text())
    snapshot = {'snapshot_id': snapshot_id, 'group_id': 'group', 'gp': gp,
                'incumbent': incumbent, 'utility': case.reward['utility']}
    group_dir = root / 'episodes/flow' / snapshot_id / 'group'
    eps, candidates = [], {}
    for i in range(4):
        directory = group_dir / f'p{i}-a1'
        if not (directory / 'record.json').exists():
            directory = group_dir / f'p{i}-a0'
        record = json.loads((directory / 'record.json').read_text())
        spec = json.loads((directory / 'spec.json').read_text())
        features = {}
        if record['status'] == 'ok':
            submission_dir = directory / 'raw/agent/submission'
            files = json.loads((submission_dir / 'submission.json').read_text())
            for position, item in zip(record['admission'], files, strict=True):
                if position['reason'] is None:
                    candidate_id = position['canonical_id']
                    candidate = adapter._candidate(submission_dir / item['file'])
                    candidates[candidate_id] = candidate
                    features[candidate_id] = adapter.encode([candidate])[0].tolist()
        eps.append({'episode_id': record['episode_id'], 'rollout_id': spec['rollout_id'],
                    'status': record['status'], 'admission': record['admission'],
                    'features_by_canonical_id': features})
    for ep in eps:
        reward = reward_single(snapshot, ep, n_mc=4096, seed=0)
        if reward is not None:
            rows.append(asdict(reward))
    rows.extend(asdict(r) for r in reward_marginal(snapshot, eps, n_mc=4096, seed=0))
    def select(pool):
        selected = adapter.select([candidates[key] for key in pool], history, round_idx=meta['round'])
        return [candidate.canonical_key for candidate in selected]
    def evaluate(candidate_id):
        public, private = adapter.evaluate(candidates[candidate_id])
        if public['status'] == 'succeeded':
            sign = -1 if case.direction == 'minimize' else 1
            private['utility'] = sign * float(public['metrics'][case.metric])
        return private
    close_snapshot = {'data_root': str(root), 'run_id': 'flow', 'snapshot_id': snapshot_id,
                      'group_id': 'group', 'selector_config': case.bo['selector'],
                      'y_std': gp.get('target_scale')}
    close = close_group(close_snapshot, eps, select=select, evaluate=evaluate,
                        k=case.bo['selector']['k'], remaining=meta['remaining_evaluations'])
    measured = reward_measured(eps, close, utility=case.reward['utility'], incumbent=incumbent['I_t'])
    if close.status == 'complete':
        check_conservation(measured, close)
    rows.extend(asdict(r) for r in measured)
    print(snapshot_id, 'close:', close.status, 'pool:', len(close.C_t), 'selected:', len(close.X_t), flush=True)
out = root / 'rewards/flow.jsonl'
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
PYREWARD
    ;;
  report)
    python -m ldm_rl.tools.flow_report "$DATA_ROOT" --markdown --output "$DATA_ROOT/report.md"
    ;;
  *) echo "usage: $0 {tts|export|groups|rewards|report}" >&2; exit 2 ;;
esac
