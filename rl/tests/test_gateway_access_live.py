"""Optional real-provider smoke test; invoke explicitly on the gateway host."""

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import ClientSession
from aiohttp.test_utils import TestServer

from ldm_rl.gateway import create_app


@pytest.mark.skipif(os.environ.get('LDMRL_REAL_DEEPSEEK') != '1', reason='real provider smoke is opt-in')
def test_deepseek_stream_with_access_token(tmp_path, caplog):
    raw_key_file = os.environ.get('LDMRL_DEEPSEEK_KEY_FILE', '')
    key_file = Path(raw_key_file) if raw_key_file else None
    if key_file is None or not key_file.is_file():
        pytest.skip('DeepSeek key file unavailable (set LDMRL_DEEPSEEK_KEY_FILE)')
    model = os.environ['LDMRL_DEEPSEEK_MODEL']
    provider = SimpleNamespace(api='openai-completions', base_url='https://api.deepseek.com/v1',
                               auth_scheme='bearer', key_file=key_file, limits={}, retry={'max': 0},
                               output_cap_field='max_tokens',
                               models={model: SimpleNamespace(max_output_tokens=64)})

    token_file = tmp_path / 'access_token'
    token_file.write_text('temporary-gateway-credential')

    async def run():
        async with TestServer(create_app({'p': provider}, tmp_path, tmp_path / 'state', 'http://gateway',
                                         access_token_file=token_file)) as gw:
            base = str(gw.make_url('/')).rstrip('/') + '/k/temporary-gateway-credential'
            async with ClientSession() as client:
                route = {'route': 'live', 'provider': 'p', 'model': model, 'record_prefix': 'records',
                         'record': 'full', 'output_cap': None,
                         'tags': {'run_id': 'smoke', 'kind': 'episode', 'task_id': 'smoke'}}
                async with client.post(base + '/_routes', json=route) as response:
                    assert response.status == 201
                async with client.post(base + '/r/live/chat/completions', json={
                    'model': model, 'messages': [{'role': 'user', 'content': 'Reply with OK.'}],
                    'stream': True, 'stream_options': {'include_usage': True}, 'max_tokens': 16,
                }, headers={'Authorization': 'Bearer placeholder'}) as response:
                    status = response.status
                    data = await response.read()
                if status != 200:
                    pytest.fail(f'DeepSeek returned HTTP {status}; response body withheld')
                assert data == (tmp_path / 'records/1.response.bin').read_bytes()
                usage = None
                for line in data.splitlines():
                    if line.startswith(b'data:') and line[5:].strip() != b'[DONE]':
                        try:
                            event = json.loads(line[5:].strip())
                            usage = event.get('usage') or usage
                        except ValueError:
                            pass
                print(f'DeepSeek calls=1 usage={usage}')
                secret = key_file.read_bytes().strip()
                for path in (tmp_path / 'records', tmp_path / 'state'):
                    for file in path.rglob('*'):
                        if file.is_file():
                            contents = file.read_bytes()
                            assert secret not in contents
                            assert b'temporary-gateway-credential' not in contents
                assert secret.decode() not in caplog.text
                assert 'temporary-gateway-credential' not in caplog.text
                assert data.rstrip().endswith(b'data: [DONE]')
                assert usage is not None
    asyncio.run(run())
