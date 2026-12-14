#!/usr/bin/env bash
set -euo pipefail
deploy=${LDM_CLOUD_DEPLOY:-}
case_path=src/ldm_rl/cases/dev_d085/case.yaml
while (( $# )); do
  case "$1" in
    --deploy) [[ $# -ge 2 ]] || exit 2; deploy=$2; shift 2 ;;
    --case) [[ $# -ge 2 ]] || exit 2; case_path=$2; shift 2 ;;
    *) echo "Usage: $0 --deploy TEMPLATE.yaml [--case PATH]" >&2; exit 2 ;;
  esac
done
[[ -n $deploy ]] || { echo 'A deployment template is required' >&2; exit 2; }
root=$(mktemp -d "${TMPDIR:-/tmp}/ldmrl-cloud-smoke-XXXXXX")
echo "SMOKE_DATA=$root"
mkdir -p "$root/case"
if [[ -d $(dirname "$case_path")/public ]]; then cp -r "$(dirname "$case_path")/public" "$root/case/public"; fi
python - "$root" "$deploy" "$case_path" <<'PY'
import secrets, sys
from pathlib import Path
import yaml
root, template, case_path = map(Path, sys.argv[1:])
case = yaml.safe_load(case_path.read_text())
case['campaign']['rounds'] = 2
case['candidate']['submit_max'] = min(case['candidate']['submit_max'], 4)
case['bo']['selector']['pool_size'] = min(case['bo']['selector']['pool_size'], 16)
case['bo']['selector']['k'] = min(case['bo']['selector']['k'], 2)
(root / 'case/case.yaml').write_text(yaml.safe_dump(case))
token = root / 'token'
token.touch(mode=0o600)
token.write_text(secrets.token_urlsafe(32))
token.chmod(0o600)
config = yaml.safe_load(template.read_text())
config['data_root'] = str(root / 'data')
config['providers'] = str(root / 'providers.yaml')
config['storage'] = {'backend': 'local'}
config['database'] = {'url': f"sqlite:///{root}/data/index/ldmrl.sqlite"}
scheduler = config.setdefault('scheduler', {})
for name, value in {'slots': {'episode': 2, 'campaign': 1, 'scorer': 2}, 'duty_cycle': 1.0,
                    'lease_sec': 120, 'heartbeat_sec': 30, 'retry_backoff_sec': 1,
                    'throttle_ratio': 0.2}.items():
    scheduler.setdefault(name, value)
gateway = config['gateway']
gateway['state_dir'] = str(root / 'data/gateway')
gateway['url_file'] = str(root / 'gateway-url')
gateway['access_token_file'] = str(token)
(root / 'deploy.yaml').write_text(yaml.safe_dump(config))
PY
case_id=$(python -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["case_id"])' "$case_path")
backend=$(python -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1])).get("backend", "discovery_suite"))' "$case_path")
fake_case=d085
if [[ $case_id == d609 ]]; then
  fake_case=d609
elif [[ $backend == discovery_bench ]]; then
  fake_case=$root/case/case.yaml
fi
python -m ldm_rl.testing.fake_campaign --case "$fake_case" --port-file "$root/port" --data-root "$root/data" > "$root/fake.log" 2>&1 &
fake_pid=$!
cleanup() {
  rc=$?
  kill "$fake_pid" 2>/dev/null || true
  wait "$fake_pid" 2>/dev/null || true
  if (( rc != 0 )); then cat "$root/fake.log" >&2; fi
}
trap cleanup EXIT
for _ in {1..100}; do [[ -s $root/port ]] && break; kill -0 "$fake_pid"; sleep .1; done
[[ -s $root/port ]] || { echo 'Fake upstream did not start' >&2; exit 1; }
port=$(cat "$root/port")
cat > "$root/providers.yaml" <<YAML
providers:
  fake:
    api: openai-responses
    base_url: http://127.0.0.1:$port/v1
    auth: {scheme: none}
    limits: {max_inflight: 16}
    retry: {max: 0}
    models:
      fake:
        context_window: 262144
        max_output_tokens: 32768
        thinking: off
        reasoning_visibility: plaintext
        capabilities: {tools: true, streaming: true}
        pi: {reasoning: true, input: [text]}
YAML
bash scripts/cloud_flow.sh --deploy "$root/deploy.yaml" --case "$root/case/case.yaml" \
  --teacher fake/fake --student fake/fake --run-id pipeline --m 2 --reward all --through-stage reward
python -m ldm_rl.cli rewards collect --deploy "$root/deploy.yaml" --run-id pipeline
python -m ldm_rl.cli index export --deploy "$root/deploy.yaml" --table snapshots --output "$root/snapshots.jsonl"
python - "$root/data" "$root/snapshots.jsonl" "$root/deploy.yaml" "$case_id" <<'PY'
import json, math, sys
from pathlib import Path
from ldm_rl.providers.config import load_deploy
from ldm_rl.scheduler.backend import CompositeBackend, build_backend
root, index, deploy_path = map(Path, sys.argv[1:4])
case_id = sys.argv[4]
backend = build_backend(load_deploy(deploy_path))
close_backend = backend.by_kind['close'] if isinstance(backend, CompositeBackend) else backend
expected_scorer = close_backend.execution.scorer
run = root / f'campaigns/{case_id}/pipeline'
assert json.loads((run / 'checkpoint.json').read_text())['state']['next_round'] == 2
assert json.loads((run / 'run.json').read_text())['tool_backend'] == 'remote'
for name in ('nodes', 'calls', 'leaves', 'rounds'):
    assert (root / f'tts_export/{case_id}/pipeline/{name}.jsonl').is_file()
snapshots = [json.loads(line) for line in index.read_text().splitlines()]
assert snapshots
rewards = [json.loads(line) for line in (root / 'rewards/pipeline.jsonl').read_text().splitlines()]
for row in snapshots:
    snapshot = row['snapshot_id']
    records = list((root / 'episodes/pipeline' / snapshot / 'g0').glob('p*-a*/record.json'))
    assert len(records) == 2
    episode_ids = set()
    for path in records:
        record = json.loads(path.read_text())
        assert record['status'] == 'ok' and record['execution']['runner'] == 'sandbox'
        assert (path.parent / 'calls.jsonl').read_text().strip()
        episode_ids.add(record['episode_id'])
    assert len(episode_ids) == 2
    closed = json.loads((root / 'groups/pipeline' / snapshot / 'g0/close.json').read_text())
    assert closed['status'] == 'complete'
    assert expected_scorer == 'sandbox' and closed['scorer']['runner'] in ('sandbox', 'warm_http')
    assert closed['Y_t']
    for kind in ('qei_single', 'qei_marginal', 'measured_attribution'):
        selected = [r for r in rewards if r['type'] == kind and r['snapshot_id'] == snapshot]
        assert len(selected) == 2 and all(r['value'] is not None and math.isfinite(r['value']) for r in selected)
        assert {r['episode_id'] for r in selected} == episode_ids
    measured = [r for r in rewards if r['type'] == 'measured_attribution' and r['snapshot_id'] == snapshot
                and r['status'] in ('ok', 'no_measurement')]
    assert len(measured) == 2 and any(r['status'] == 'ok' for r in measured)
    incumbent = measured[0]['incumbent'] if measured else None
    expected = sum(max(value - incumbent, 0) for value in closed['Y_t'].values()) if incumbent is not None else 0
    assert math.isclose(math.fsum(r['value'] for r in measured), expected, rel_tol=1e-9, abs_tol=1e-12)
print('SMOKE_CLOUD_OK')
PY
