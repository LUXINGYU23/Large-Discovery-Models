"""Byte-preserving replay of native protocol requests and response samples."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer

from ldm_rl.gateway import create_app

SAMPLES = {
    'openai-responses': ('/responses', {'model': 'model', 'input': 'Hello'},
                         {'type': 'response.completed', 'response': {'id': 'r1', 'object': 'response',
                                                                    'status': 'completed', 'output': []}}),
    'openai-completions': ('/chat/completions', {'model': 'model', 'messages': [{'role': 'user', 'content': 'Hi'}]},
                           {'id': 'c1', 'object': 'chat.completion.chunk', 'created': 0, 'model': 'model',
                            'choices': [{'index': 0, 'delta': {'content': 'Hello'}, 'finish_reason': 'stop'}]}),
    'anthropic-messages': ('/v1/messages', {'model': 'model', 'max_tokens': 20,
                                           'messages': [{'role': 'user', 'content': 'Hi'}]},
                           {'type': 'message_start', 'message': {'id': 'm1', 'type': 'message', 'role': 'assistant',
                                                               'model': 'model', 'content': [], 'stop_reason': None,
                                                               'usage': {'input_tokens': 1, 'output_tokens': 0}}}),
    'google-generative-ai': ('/models/model:generateContent', {'contents': [{'role': 'user',
                                                                             'parts': [{'text': 'Hi'}]}]},
                             {'candidates': [{'index': 0, 'content': {'role': 'model', 'parts': [{'text': 'Hello'}]},
                                              'finishReason': 'STOP'}], 'modelVersion': 'model'}),
}


@pytest.mark.parametrize('api', SAMPLES)
@pytest.mark.parametrize('stream', [False, True])
def test_native_replay(tmp_path, api, stream):
    async def run():
        path, example, event = SAMPLES[api]
        if stream:
            path = path.replace(':generateContent', ':streamGenerateContent')
        request = dict(example)
        if api != 'google-generative-ai':
            request['stream'] = stream
        payload = json.dumps(request).encode()
        if stream:
            event_name = event.get('type') if api in ('openai-responses', 'anthropic-messages') else None
            response_body = ((f'event: {event_name}\n' if event_name else '') +
                             'data: ' + json.dumps(event) + '\n\n').encode()
            if api.startswith('openai-'):
                response_body += b'data: [DONE]\n\n'
        else:
            if api == 'openai-responses':
                result = event['response']
            elif api == 'openai-completions':
                result = {'id': 'c1', 'object': 'chat.completion', 'created': 0, 'model': 'model',
                          'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'Hello'},
                                       'finish_reason': 'stop'}]}
            elif api == 'anthropic-messages':
                result = {**event['message'], 'content': [{'type': 'text', 'text': 'Hello'}],
                          'stop_reason': 'end_turn', 'stop_sequence': None}
            else:
                result = event
            response_body = json.dumps(result).encode()
        received = []
        async def upstream(request):
            received.append((request.path, await request.read()))
            response = web.StreamResponse(headers={'Content-Type': 'text/event-stream' if stream else 'application/json'})
            await response.prepare(request)
            split = len(response_body) // 2
            await response.write(response_body[:split])
            await response.write(response_body[split:])
            await response.write_eof()
            return response
        upstream_app = web.Application()
        upstream_app.router.add_route('*', '/{tail:.*}', upstream)
        async with TestServer(upstream_app) as up:
            provider = SimpleNamespace(api=api, base_url=str(up.make_url('/')).rstrip('/'), auth_scheme='none',
                                       key_file=None, limits={}, retry={'max': 0}, output_cap_field=None,
                                       models={'model': SimpleNamespace(max_output_tokens=20)})
            app = create_app({'p': provider}, tmp_path, tmp_path / 'state', 'http://gateway')
            async with TestServer(app) as gw:
                base = str(gw.make_url('/')).rstrip('/')
                async with ClientSession() as client:
                    route = {'route': 'r1', 'provider': 'p', 'model': 'model', 'record_prefix': 'records',
                             'record': 'full', 'output_cap': None,
                             'tags': {'run_id': 'run', 'kind': 'episode', 'task_id': 'task'}}
                    async with client.post(base + '/_routes', json=route) as resp:
                        assert resp.status == 201
                    async with client.post(base + '/r/r1' + path, data=payload) as resp:
                        assert resp.status == 200
                        assert await resp.read() == response_body
        assert received == [(path, payload)]
        assert (tmp_path / 'records/1.request.json').read_bytes() == payload
        assert (tmp_path / 'records/1.response.bin').read_bytes() == response_body
    asyncio.run(run())
