"""Capture Pi 0.85.1 requests and fake-model responses on H20."""
import asyncio
import base64
import io
import json
import os
import tarfile
from pathlib import Path

from aiohttp import ClientSession, web

from ldm_rl.gateway.server import create_app as gateway_app
from ldm_rl.providers.config import ModelSpec, ProviderConfig
from ldm_rl.testing.fake_model import create_app as fake_app

PI = '/Aidata/shared/xingyulu/ldm-rl/cache/node/pi-0.85.1/node_modules/.bin/pi'


async def serve(app):
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, '127.0.0.1', 0)
    await site.start()
    return runner, site._server.sockets[0].getsockname()[1]


async def main():
    root = Path(os.environ['TMPDIR']) / 'calls-capture'
    root.mkdir()
    records = root / 'requests'
    out = root / 'out'
    config = root / 'config'
    config.mkdir()
    script = {'turns': [
        {'text': 'First turn complete.', 'usage': {'input': 50, 'output': 5}},
        {'function_calls': [{'name': 'bash', 'arguments': {'command': 'printf "a%.0s" {1..12000}'}}], 'usage': {'input': 50, 'output': 5}},
        {'function_calls': [{'name': 'bash', 'arguments': {'command': 'printf "b%.0s" {1..12000}'}}], 'usage': {'input': 50, 'output': 5}},
        {'text': 'Second turn complete.', 'usage': {'input': 95000, 'output': 5}},
        {'text': 'Third turn complete.', 'usage': {'input': 50, 'output': 5}},
    ], 'compaction': {'text': 'Summary of the conversation.'}}
    prompts = ('First turn.', 'Second turn.', 'Third turn.')
    if os.environ.get('CAPTURE_NORMAL'):
        script['turns'] = [
            {'text': 'First turn complete.', 'usage': {'input': 50, 'output': 5}},
            {'text': 'Second turn complete.', 'usage': {'input': 95000, 'output': 5}},
            {'text': 'Third turn complete.', 'usage': {'input': 50, 'output': 5}},
        ]
        prompts = ('First turn.', 'Second turn. ' + 'x' * 5000, 'Third turn.')
    fake, fake_port = await serve(fake_app(script, records))
    model = ModelSpec('fake', 100000, 4096, 'off', 'none', {}, {'input': ['text']})
    provider = ProviderConfig('fake', 'openai-responses', f'http://127.0.0.1:{fake_port}/v1',
                              'none', None, {}, {'max': 0}, 'max_output_tokens', {'fake': model})
    proxy, port = await serve(gateway_app({'fake': provider}, root, root / 'gateway', 'http://127.0.0.1'))
    try:
        async with (
            ClientSession() as session,
            session.post(f'http://127.0.0.1:{port}/_routes', json={'route': 'calls', 'provider': 'fake', 'model': 'fake', 'record_prefix': 'out',
                  'record': 'full', 'output_cap': None,
                  'tags': {'run_id': 'calls', 'kind': 'episode', 'task_id': 'calls'}}) as response,
        ):
            assert response.status == 201
        models = {'providers': {'fake': {'baseUrl': f'http://127.0.0.1:{port}/r/calls', 'api': 'openai-responses', 'apiKey': 'dummy', 'models': [{'id': 'fake', 'contextWindow': 100000, 'maxTokens': 4096}]}}}
        (config / 'models.json').write_text(json.dumps(models))
        (config / 'settings.json').write_text(json.dumps({'compaction': {'enabled': True, 'reserveTokens': 10000, 'keepRecentTokens': 1000}}))
        env = dict(os.environ, PI_CODING_AGENT_DIR=str(config))
        for prompt in prompts:
            process = await asyncio.create_subprocess_exec(PI, '--print', '--session', str(root / 'session.jsonl'), '--provider', 'fake', '--model', 'fake', '--tools', 'bash', prompt, env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            stdout, stderr = await process.communicate()
            print('PI_RC', process.returncode, 'OUT', stdout.decode()[-500:], 'ERR', stderr.decode()[-1000:])
            assert process.returncode == 0
        print('RECORDS', len(list(records.glob('*.request.bin'))))
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode='w:gz') as tar:
            for path in sorted(records.glob('*.request.bin')):
                tar.add(path, arcname='requests/' + path.name)
            for path in sorted(out.glob('*.response.bin')):
                tar.add(path, arcname='responses/' + path.name)
        print('CAPTURE_BASE64=' + base64.b64encode(archive.getvalue()).decode())
    finally:
        await proxy.cleanup()
        await fake.cleanup()


if __name__ == '__main__':
    asyncio.run(main())
