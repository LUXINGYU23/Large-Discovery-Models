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
  kill "$fake_pid" ${gateway_pid:+"$gateway_pid"} 2>/dev/null || true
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
      fake:
        context_window: 262144
        max_output_tokens: 32768
        thinking: off
        reasoning_visibility: plaintext
        capabilities: {tools: true, streaming: true}
        pi: {reasoning: true, input: [text]}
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
