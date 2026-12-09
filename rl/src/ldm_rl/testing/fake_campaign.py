"""Scripted Responses upstream for d085 campaigns and episode smoke tests."""
import argparse
import json
import socket
from pathlib import Path

from aiohttp import web

from ldm_rl.testing.fake_model import _events, _response


def d609_peptide(index):
    """Encode a unique counter as a hydrophilic synthetic peptide."""
    alphabet = 'GNQST'
    if not 0 <= index < len(alphabet) ** 11:
        raise ValueError('synthetic peptide counter exhausted')
    chars = []
    for _ in range(11):
        chars.append(alphabet[index % len(alphabet)])
        index //= len(alphabet)
    return ''.join(chars)


async def response(request):
    body = await request.json()
    model = body.get('model')
    episodes = Path(request.app['data_root']) / 'episodes/inject'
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
        if request.app['case'] == 'd609':
            # The counter is shared by all requests to produce distinct synthetic peptides.
            number = request.app['counter']
            request.app['counter'] += 1
            payloads = [{'peptide_11': d609_peptide(number * 2 + offset)} for offset in range(2)]
        else:
            payloads = [{**base, 'model_share': start + i * 0.25} for i in range(2)]
        calls = [{'name': 'write', 'arguments': {'path': f'c{i}.json',
                  'content': json.dumps(payloads[i])}} for i in range(2)]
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

def main():
    parser = argparse.ArgumentParser(description='Fake Responses upstream for campaigns')
    parser.add_argument('--port-file', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--case', choices=['d085', 'd609'], default='d085')
    parser.add_argument('--listen', default='0.0.0.0')
    args = parser.parse_args()
    app = web.Application()
    app['data_root'] = args.data_root
    app['case'] = args.case
    app['counter'] = 0
    app.router.add_post('/v1/responses', response)
    sock = socket.socket()
    sock.bind((args.listen, 0))
    sock.listen()
    args.port_file.write_text(str(sock.getsockname()[1]))
    web.run_app(app, sock=sock, print=None, access_log=None)


if __name__ == '__main__':
    main()
