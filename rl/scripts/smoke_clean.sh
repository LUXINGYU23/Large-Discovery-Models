#!/usr/bin/env bash
set -euo pipefail
root=$(mktemp -d "${TMPDIR:-/tmp}/d31-clean-XXXXXX")
echo "SMOKE_DATA=$root"
revision=${LDM_RL_COMMIT:-$(git rev-parse HEAD)}
sidecar=${LDM_TTS_SIDECAR_IMAGE:-ldm-pi-harness:ldmrl-${revision:0:8}}
guest_dir=${LDM_TTS_GUEST_DIR:-$(pwd)/src/ldm_rl/cases/dev_d085/guest}
guest_cache=${LDM_TTS_GUEST_CACHE:-/Aidata/shared/xingyulu/ldm-rl/cache/gondolin}
mkdir -p "$root/case"
cp -r src/ldm_rl/cases/dev_d085/public "$root/case/public"
python - "$root" <<'PY'
import sys
from pathlib import Path
import yaml
root = Path(sys.argv[1])
case = yaml.safe_load(Path('src/ldm_rl/cases/dev_d085/case.yaml').read_text())
case['campaign']['rounds'] = 2
(root / 'case/case.yaml').write_text(yaml.safe_dump(case))
PY
cat > "$root/fake.py" <<'PY'
import json
import socket
import sys
from pathlib import Path
from aiohttp import web
from ldm_rl.testing.fake_model import _events, _response

async def response(request):
    body = await request.json()
    model = body.get('model')
    episodes = Path(sys.argv[1]).parent / 'data/episodes/inject'
    finished = any(episodes.rglob(f'{model}/p0-a0/record.json')) if model else False
    if model in ('retry-provider', 'retry-throttled') and not finished:
        status = 500 if model == 'retry-provider' else 429
        return web.json_response({'error': {'message': 'injected failure', 'type': 'server_error'}},
                                 status=status, headers={'Retry-After': '0'})
    if model == 'no-retry-long':
        return web.json_response({'error': {'message': "This model's maximum context length has been exceeded.",
                                            'type': 'invalid_request_error', 'code': 'context_length_exceeded'}},
                                 status=400)
    messages = body['input']
    latest = max(i for i, item in enumerate(messages) if item.get('role') == 'user')
    after = messages[latest + 1:]
    main = any(tool.get('name') == 'submit_research' for tool in body['tools'])
    if any(item.get('type') == 'function_call' for item in after):
        turn = {'text': 'Done.'}
    elif main:
        turn = {'function_calls': [{'name': 'submit_research', 'arguments': {'brief': 'Explore.'}}]}
    else:
        content = json.dumps(messages[latest])
        start = 1.25 if 'Round 1 of 2' in content else 0.5
        base = {'model_weights': [1, 1, 1], 'memory': 1, 'penetration': 1, 'surface_share': 0,
                'mix': 1, 'wind_power': 1, 'strat': 1, 'mix_depth': 1, 'weather': 0}
        calls = [{'name': 'write', 'arguments': {'path': f'c{i}.json',
                  'content': json.dumps({**base, 'model_share': start + i * 0.25})}} for i in range(2)]
        calls.append({'name': 'submit_candidates', 'arguments': {'candidates': ['c0.json', 'c1.json']}})
        turn = {'function_calls': calls}
    result = _response(turn, body.get('model', 'fake'))
    stream = web.StreamResponse(headers={'Content-Type': 'text/event-stream'})
    await stream.prepare(request)
    for event in _events(result):
        await stream.write(f'event: {event["type"]}\ndata: {json.dumps(event)}\n\n'.encode())
    await stream.write(b'data: [DONE]\n\n')
    await stream.write_eof()
    return stream

app = web.Application()
app.router.add_post('/v1/responses', response)
sock = socket.socket()
sock.bind(('0.0.0.0', 0))
sock.listen()
Path(sys.argv[1]).write_text(str(sock.getsockname()[1]))
web.run_app(app, sock=sock, print=None, access_log=None)
PY
python "$root/fake.py" "$root/port" > "$root/fake.log" 2>&1 &
fake_pid=$!
gateway_pid=''
cleanup() {
  rc=$?
  if (( rc != 0 )); then
    [[ ! -f "$root/fake.log" ]] || cat "$root/fake.log" >&2
    [[ ! -f "$root/gateway.log" ]] || cat "$root/gateway.log" >&2
  fi
  mapfile -t children < <(jobs -pr)
  if (( ${#children[@]} )); then kill "${children[@]}" 2>/dev/null || true; fi
  wait 2>/dev/null || true
}
trap cleanup EXIT
for _ in {1..100}; do [[ -s "$root/port" ]] && break; sleep .1; done
port=$(cat "$root/port")
host=$(docker network inspect bridge --format '{{range .IPAM.Config}}{{.Gateway}}{{end}}')
gateway_port=$(python -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')
cat > "$root/providers.yaml" <<YAML
providers:
  fake:
    api: openai-responses
    base_url: http://127.0.0.1:$port/v1
    auth: {scheme: none}
    limits: {max_inflight: 16}
    retry: {max: 0}
    models:
      fake: &fake_model
        context_window: 262144
        max_output_tokens: 32768
        thinking: off
        reasoning_visibility: plaintext
        capabilities: {tools: true, streaming: true}
        pi: {reasoning: true, input: [text]}
      retry-provider: *fake_model
      retry-throttled: *fake_model
      no-retry-long: *fake_model
YAML
cat > "$root/deploy.yaml" <<YAML
data_root: $root/data
providers: $root/providers.yaml
storage: {backend: local}
database: {url: "sqlite:///$root/data/index/ldmrl.sqlite"}
gateway: {listen: "0.0.0.0:$gateway_port", url: "http://$host:$gateway_port", state_dir: "$root/data/gateway"}
scheduler:
  slots: {episode: 2, campaign: 1, scorer: 2}
  duty_cycle: 1.0
  lease_sec: 120
  heartbeat_sec: 30
  retry_backoff_sec: 1
  throttle_ratio: 0.2
tts: {sidecar_image: "$sidecar", guest_dir: "$guest_dir", guest_cache: "$guest_cache", guest_task_id: dev_d085, guest_label: smoke}
YAML
python -m ldm_rl.gateway --deploy "$root/deploy.yaml" > "$root/gateway.log" 2>&1 &
gateway_pid=$!
python - "$gateway_port" <<'PYWAIT'
import socket, sys, time
for _ in range(100):
    try:
        with socket.create_connection(('127.0.0.1', int(sys.argv[1])), timeout=.2):
            break
    except OSError:
        time.sleep(.1)
else:
    raise SystemExit('gateway did not start')
PYWAIT
python -m ldm_rl.cli pipeline --deploy "$root/deploy.yaml" --cases "$root/case/case.yaml" --sampling tts \
  --teacher fake/fake --student fake/fake --reward all --m 2 --through-stage reward
python -m ldm_rl.cli rewards collect --deploy "$root/deploy.yaml" --run-id pipeline
python -m ldm_rl.cli index export --deploy "$root/deploy.yaml" --table snapshots --output "$root/snapshots.jsonl"
python - "$root/data" "$root/snapshots.jsonl" <<'PYVERIFY'
import json, math, sys
from pathlib import Path
root, index = map(Path, sys.argv[1:])
run = root / 'campaigns/dev_d085/pipeline'
assert json.loads((run / 'checkpoint.json').read_text())['state']['next_round'] == 2
for name in ('nodes', 'calls', 'leaves', 'rounds'):
    assert (root / f'tts_export/dev_d085/pipeline/{name}.jsonl').is_file()
snapshots = [json.loads(line) for line in index.read_text().splitlines()]
assert snapshots
rewards = [json.loads(line) for line in (root / 'rewards/pipeline.jsonl').read_text().splitlines()]
for row in snapshots:
    snapshot = row['snapshot_id']
    records = list((root / 'episodes/pipeline' / snapshot / 'g0').glob('p*-a*/record.json'))
    assert len(records) == 2 and all(json.loads(p.read_text())['status'] == 'ok' for p in records)
    closed = json.loads((root / 'groups/pipeline' / snapshot / 'g0/close.json').read_text())
    assert closed['status'] == 'complete'
    for kind in ('qei_single', 'qei_marginal', 'measured_attribution'):
        selected = [r for r in rewards if r['type'] == kind and r['snapshot_id'] == snapshot]
        assert len(selected) == 2 and all(r['value'] is not None and math.isfinite(r['value']) for r in selected)
print('SMOKE_OK')
PYVERIFY
cat > "$root/train-check.py" <<'PYTRAIN'
import json, os
from pathlib import Path
assert Path(os.environ['LDM_RL_REWARDS']).is_file()
assert Path(os.environ['LDM_RL_EPISODES']).is_dir()
assert json.loads(os.environ['LDM_RL_SNAPSHOTS'])
with Path(os.environ['LDM_RL_DATA_ROOT'], 'train-runs').open('a') as output:
    output.write('train\n')
PYTRAIN
export LDM_RL_DATA_ROOT="$root/data"
python - "$root/data" "$root/stage-before.json" <<'PYSTAGEBEFORE'
import json, sys
from pathlib import Path
root, target = map(Path, sys.argv[1:])
counts = {p.relative_to(root).as_posix(): len(p.read_text().splitlines())
          for p in root.rglob('index.jsonl') if 'raw/proxy' in p.as_posix() or '/gateway/' in p.as_posix()}
target.write_text(json.dumps(counts))
PYSTAGEBEFORE
for stage in campaign export sample reward train; do
  python -m ldm_rl.cli pipeline --deploy "$root/deploy.yaml" --cases "$root/case/case.yaml" --sampling tts \
    --teacher fake/fake --student fake/fake --reward all --m 2 --from-stage "$stage" --through-stage train \
    --train-cmd "python $root/train-check.py"
done
python - "$root/data" "$root/stage-before.json" <<'PYSTAGEAFTER'
import json, sys
from pathlib import Path
root, before = map(Path, sys.argv[1:])
counts = {p.relative_to(root).as_posix(): len(p.read_text().splitlines())
          for p in root.rglob('index.jsonl') if 'raw/proxy' in p.as_posix() or '/gateway/' in p.as_posix()}
assert counts == json.loads(before.read_text())
assert len((root / 'train-runs').read_text().splitlines()) == 5
print('STAGES_OK entries=5 no_new_requests=true')
PYSTAGEAFTER
group_rewards=$(find "$root/data/groups/pipeline" -name rewards.jsonl -print -quit)
cp "$group_rewards" "$root/rewards-saved.jsonl"
python - "$group_rewards" <<'PYCORRUPT'
import sys
from pathlib import Path
path = Path(sys.argv[1])
lines = path.read_text().splitlines()
assert lines
path.write_text('\n'.join(lines[:-1]) + '\n')
PYCORRUPT
set +e
python -m ldm_rl.cli pipeline --deploy "$root/deploy.yaml" --cases "$root/case/case.yaml" --sampling tts \
  --teacher fake/fake --student fake/fake --reward all --m 2 --from-stage train --through-stage train \
  --train-cmd "python $root/train-check.py" > "$root/incomplete.log" 2>&1
incomplete_rc=$?
set -e
cp "$root/rewards-saved.jsonl" "$group_rewards"
python -m ldm_rl.cli rewards collect --deploy "$root/deploy.yaml" --run-id pipeline >/dev/null
(( incomplete_rc != 0 )) || { echo 'incomplete training group was accepted' >&2; exit 1; }
[[ $(wc -l < "$root/data/train-runs") -eq 5 ]] || { echo 'training ran for an incomplete group' >&2; exit 1; }
echo 'TRAIN_CHECK_OK incomplete_group_rejected=true'

if [[ ${SMOKE_EQUIVALENCE:-0} == 1 ]]; then
  source_root=${SMOKE_SNAPSHOT_SOURCE:-/Aidata/shared/xingyulu/ldm-rl/runs/flow2-cee4a3d/snapshots/dev_d085/flow}
  python - "$root" "$source_root" <<'PYPLAN'
import json, shutil, sys
from pathlib import Path
import yaml
root, source = map(Path, sys.argv[1:])
snapshots = sorted((p for p in source.glob('r*/meta.json') if json.loads(p.read_text()).get('gp_available')),
                   key=lambda p: int(p.parent.name[1:]))
assert len(snapshots) >= 19, f'expected 19 eligible snapshots in {source}'
for label in ('pooled', 'serial'):
    for item in snapshots[:19]:
        dest = root / 'data/snapshots/dev_d085' / label / item.parent.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(item.parent, dest)
        meta = json.loads((dest / 'meta.json').read_text())
        meta['source_run'] = label
        (dest / 'meta.json').write_text(json.dumps(meta) + '\n')
config = yaml.safe_load((root / 'deploy.yaml').read_text())
config['scheduler']['slots']['episode'] = 4
config['scheduler']['slots']['scorer'] = 1
config['scheduler']['lease_sec'] = 10
config['scheduler']['heartbeat_sec'] = 2
(root / 'pooled.yaml').write_text(yaml.safe_dump(config))
config['scheduler']['slots']['episode'] = 1
(root / 'serial.yaml').write_text(yaml.safe_dump(config))
print('EQUIVALENCE_SNAPSHOTS', len(snapshots[:19]), flush=True)
PYPLAN
  python -m ldm_rl.cli index rebuild --deploy "$root/pooled.yaml" --run-id pooled
  pooled=(python -m ldm_rl.cli pipeline --deploy "$root/pooled.yaml" --cases "$root/case/case.yaml"
    --sampling tts --teacher fake/fake --student fake/fake --run-id pooled --m 4
    --reward all --n-mc 64 --scorer-parallel 1 --from-stage sample --through-stage reward)
  "${pooled[@]}" > "$root/pooled1.log" 2>&1 &
  first_pid=$!
  "${pooled[@]}" > "$root/pooled2.log" 2>&1 &
  second_pid=$!
  set +e
  wait "$first_pid"; first_rc=$?
  wait "$second_pid"; second_rc=$?
  set -e
  if (( first_rc != 0 || second_rc != 0 )); then
    cat "$root/pooled1.log" "$root/pooled2.log" >&2
    exit 1
  fi
  mapfile -t serial_snapshots < <(python - "$root/data/snapshots/dev_d085/serial" <<'PYIDS'
import sys
from pathlib import Path
root = Path(sys.argv[1])
for path in sorted(root.iterdir(), key=lambda value: int(value.name[1:])):
    print('dev_d085/serial/' + path.name)
PYIDS
  )
  for snapshot in "${serial_snapshots[@]}"; do
    sample=(python -m ldm_rl.cli sample --deploy "$root/serial.yaml" --case "$root/case/case.yaml"
      --run-id serial --snapshot "$snapshot" --group-id g0 --m 4 --model-ref fake/fake)
    if [[ $snapshot == "${serial_snapshots[0]}" ]]; then
      "${sample[@]}" > "$root/serial-before-kill.log" 2>&1 &
      serial_pid=$!
      found=''
      for _ in {1..12000}; do
        found=$(find "$root/data/episodes/serial" -name record.json -print -quit 2>/dev/null || true)
        [[ -z "$found" ]] || break
        if ! kill -0 "$serial_pid" 2>/dev/null; then
          cat "$root/serial-before-kill.log" >&2
          echo 'serial scheduler exited before the first record' >&2
          exit 1
        fi
        sleep .1
      done
      [[ -n "$found" ]] || { echo 'timed out waiting for the first record' >&2; exit 1; }
      kill -9 "$serial_pid"
      wait "$serial_pid" 2>/dev/null || true
      python - "$root/data" "$root/resume-before.json" <<'PYBEFORE'
import json, sys
from pathlib import Path
root, output = map(Path, sys.argv[1:])
completed = {}
for record in (root / 'episodes/serial').rglob('record.json'):
    index = record.parent / 'raw/proxy/index.jsonl'
    completed[record.relative_to(root).as_posix()] = len(index.read_text().splitlines()) if index.exists() else 0
assert completed
output.write_text(json.dumps(completed))
PYBEFORE
      sleep 11
    fi
    "${sample[@]}" > "$root/serial-sample.log" 2>&1 || { cat "$root/serial-sample.log" >&2; exit 1; }
    if [[ $snapshot == "${serial_snapshots[0]}" ]]; then
      python - "$root/data" "$root/resume-before.json" <<'PYAFTER'
import json, sys
from pathlib import Path
root, before = map(Path, sys.argv[1:])
completed = json.loads(before.read_text())
for key, count in completed.items():
    index = (root / key).parent / 'raw/proxy/index.jsonl'
    assert (len(index.read_text().splitlines()) if index.exists() else 0) == count, key
print('RESUME_OK completed_records_without_new_requests=', len(completed), flush=True)
PYAFTER
    fi
    python -m ldm_rl.cli close --deploy "$root/serial.yaml" --case "$root/case/case.yaml" \
      --run-id serial --snapshot "$snapshot" --group-id g0 --m 4 --scorer-parallel 1
    for kind in qei_single qei_marginal measured; do
      python -m ldm_rl.cli reward --deploy "$root/serial.yaml" --case "$root/case/case.yaml" \
        --run-id serial --snapshot "$snapshot" --group-id g0 --m 4 --type "$kind" --n-mc 64
    done
  done
  for label in pooled serial; do
    python -m ldm_rl.cli rewards collect --deploy "$root/$label.yaml" --run-id "$label"
  done
  python - "$root/data" <<'PYCOMPARE'
import json, math, sys
from pathlib import Path
root = Path(sys.argv[1])
snapshots = sorted((root / 'snapshots/dev_d085/pooled').iterdir(), key=lambda p: int(p.name[1:]))
assert len(snapshots) == 19
for snap in snapshots:
    runs = []
    for run in ('pooled', 'serial'):
        snapshot_id = f'dev_d085/{run}/{snap.name}'
        episode_root = root / 'episodes' / run / snapshot_id / 'g0'
        assert len(list(episode_root.glob('p*-a0/record.json'))) == 4
        assert len(list(episode_root.glob('p*-a*/record.json'))) == 4
        if run == 'pooled':
            assert not any('.interrupted-' in path.name for path in episode_root.iterdir())
        records = []
        for path_index in range(4):
            candidates = sorted(episode_root.glob(f'p{path_index}-a*/record.json'))
            assert candidates, (snapshot_id, path_index)
            record = json.loads(candidates[-1].read_text())
            submission_dir = candidates[-1].parent / 'raw/agent/submission'
            manifest = submission_dir / 'submission.json'
            submitted = []
            if manifest.exists():
                for item in json.loads(manifest.read_text()):
                    submitted.append((item['relative_path'], (submission_dir / item['file']).read_bytes().hex()))
            records.append((record['status'], record['failure'], record['submission'], record['admission'], submitted))
        group = root / 'groups' / run / snapshot_id / 'g0'
        closed = json.loads((group / 'close.json').read_text())
        assert closed['status'] == 'complete'
        rows = [json.loads(line) for line in (group / 'rewards.jsonl').read_text().splitlines()]
        assert len(rows) == 12
        rewards = sorted((Path(row['episode_id']).name.split('-')[0], row['type'], row['status'], row['value'])
                         for row in rows)
        measured = [row for row in rows if row['type'] == 'measured_attribution'
                    and row['status'] in ('ok', 'no_measurement')]
        incumbent = measured[0]['incumbent'] if measured else None
        expected = sum(max(value - incumbent, 0) for value in closed['Y_t'].values()) if incumbent is not None else 0
        difference = math.fsum(row['value'] for row in measured) - expected
        assert math.isclose(difference, 0.0, rel_tol=1e-9, abs_tol=1e-12)
        runs.append((records, rewards, closed['C_t'], closed['X_t'], closed['Y_t'], difference))
    assert runs[0] == runs[1], (snap.name, runs)
print('EQUIVALENCE_OK snapshots=19 paths=76 reward_types=3')
PYCOMPARE
fi

if [[ ${SMOKE_EQUIVALENCE:-0} == 1 || ${SMOKE_RETRY_ONLY:-0} == 1 ]]; then
  if [[ ${SMOKE_EQUIVALENCE:-0} == 1 ]]; then
    inject_deploy="$root/pooled.yaml"
    inject_snapshot=dev_d085/pooled/r1
  else
    inject_deploy="$root/deploy.yaml"
    inject_snapshot=dev_d085/pipeline/r1
  fi
  for model in retry-provider retry-throttled no-retry-long; do
    set +e
    python -m ldm_rl.cli sample --deploy "$inject_deploy" --case "$root/case/case.yaml" \
      --run-id inject --snapshot "$inject_snapshot" --group-id "$model" --m 1 --model-ref "fake/$model"
    result=$?
    set -e
    if [[ $model == no-retry-long ]]; then
      (( result != 0 )) || { echo 'context overflow unexpectedly succeeded' >&2; exit 1; }
    else
      (( result == 0 )) || exit "$result"
    fi
  done
  python - "$root/data" "$inject_snapshot" <<'PYRETRY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1]) / 'episodes/inject' / sys.argv[2]
for model, failure in [('retry-provider', 'provider_error'), ('retry-throttled', 'throttled'),
                       ('no-retry-long', 'prompt_too_long')]:
    folder = root / model
    first = folder / 'p0-a0/record.json'
    record = json.loads(first.read_text())
    assert (record['status'], record['failure']) == ('infra_failure', failure), (model, record)
    retries = list(folder.glob('p0-a*/record.json'))
    if model == 'no-retry-long':
        assert len(retries) == 1
    else:
        retry = folder / 'p0-a1/record.json'
        assert len(retries) == 2 and retry.is_file()
        assert json.loads(retry.read_text())['status'] != 'infra_failure'
        assert retry.stat().st_mtime - first.stat().st_mtime >= 0.9
print('RETRY_OK provider_error=1 throttled=1 prompt_too_long=0')
PYRETRY
fi
