#!/usr/bin/env bash
set -euo pipefail
root=$(mktemp -d "${TMPDIR:-/tmp}/d31-clean-XXXXXX")
echo "SMOKE_DATA=$root"
export LDM_TTS_SIDECAR_IMAGE=${LDM_TTS_SIDECAR_IMAGE:-ldm-pi-harness:ldmrl-c077f5a6}
export LDM_TTS_GUEST_TASK_ID=dev_d085
export LDM_TTS_GUEST_DIR=${LDM_TTS_GUEST_DIR:-src/ldm_rl/cases/dev_d085/guest}
export LDM_TTS_GUEST_CACHE=${LDM_TTS_GUEST_CACHE:-/Aidata/shared/xingyulu/ldm-rl/cache/gondolin}
export LDM_TTS_KEY_FILE="$root/fake-key"
printf 'fake-key\n' > "$LDM_TTS_KEY_FILE"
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
        start = 2.0 if 'Round 1 of 2' in content else 1.0
        if not any(tool.get('name') == 'submit_research' for tool in body['tools']) and 'Round 1 of 2' not in content:
            # The snapshot for group sampling already contains observations.
            if 'history' in content.lower() and 'Round 0 of 2' not in content:
                start = 3.0
        base = {'model_weights': [1, 1, 1], 'memory': 1, 'penetration': 1, 'surface_share': 0,
                'mix': 1, 'wind_power': 1, 'strat': 1, 'mix_depth': 1, 'weather': 0}
        calls = [{'name': 'write', 'arguments': {'path': f'c{i}.json',
                  'content': json.dumps({**base, 'model_share': start + i * 0.5})}} for i in range(2)]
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
proxy_pid=''
trap 'kill "$fake_pid" ${proxy_pid:+"$proxy_pid"} 2>/dev/null || true; wait 2>/dev/null || true' EXIT
for _ in {1..100}; do [[ -s "$root/port" ]] && break; sleep .1; done
port=$(cat "$root/port")
gateway=$(docker network inspect bridge --format '{{range .IPAM.Config}}{{.Gateway}}{{end}}')
proxy_port=$(python -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')
python -m ldm_rl.proxy.record_proxy --listen "0.0.0.0:$proxy_port" --upstream "http://127.0.0.1:$port" --key-file "$LDM_TTS_KEY_FILE" > "$root/proxy.log" 2>&1 &
proxy_pid=$!
python - "$proxy_port" <<'PY'
import socket, sys, time
for _ in range(100):
    try:
        with socket.create_connection(('127.0.0.1', int(sys.argv[1])), timeout=.2):
            break
    except OSError:
        time.sleep(.1)
else:
    raise SystemExit('proxy did not start')
PY
common=(--cases "$root/case/case.yaml" --sampling tts --teacher-endpoint "http://localhost:$port/v1" --student-endpoint "http://$gateway:$proxy_port/v1" --teacher-model fake --student-model fake --data-root "$root/data" --gpus '' --m 2 --through-stage reward)
python -m ldm_rl.cli pipeline "${common[@]}" --from-stage campaign --reward qei_single
python -m ldm_rl.cli pipeline "${common[@]}" --from-stage reward --reward qei_marginal
python -m ldm_rl.cli pipeline "${common[@]}" --from-stage reward --reward measured
python - "$root/data" <<'PY'
import json, math, sys
from pathlib import Path
root = Path(sys.argv[1])
run = root / 'campaigns/dev_d085/pipeline'
assert json.loads((run / 'checkpoint.json').read_text())['state']['next_round'] == 2
for name in ('nodes', 'calls', 'leaves', 'rounds'):
    assert (root / f'tts_export/dev_d085/pipeline/{name}.jsonl').is_file()
index = [json.loads(line) for line in (root / 'snapshots/index.jsonl').read_text().splitlines()]
assert index
for row in index:
    records = list((root / 'episodes/pipeline' / row['snapshot_id'] / 'g0').glob('p*-a*/record.json'))
    assert len(records) == 2 and all(json.loads(p.read_text())['status'] == 'ok' for p in records)
    closed = json.loads((root / 'groups/pipeline' / row['snapshot_id'] / 'g0/close.json').read_text())
    assert closed['status'] == 'complete' and len(closed['X_t']) == 2 and len(closed['Y_t']) == 2
    rewards = [json.loads(line) for line in (root / 'rewards/pipeline.jsonl').read_text().splitlines()]
    for kind in ('qei_single', 'qei_marginal', 'measured_attribution'):
        selected = [r for r in rewards if r['type'] == kind and r['snapshot_id'] == row['snapshot_id']]
        assert len(selected) == 2 and all(r['value'] is not None and math.isfinite(r['value']) for r in selected)
print('SMOKE_OK')
PY
