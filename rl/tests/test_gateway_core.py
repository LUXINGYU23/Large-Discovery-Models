import asyncio
import json
from types import SimpleNamespace

import pytest
from aiohttp import ClientPayloadError, ClientSession, web
from aiohttp.test_utils import TestServer

from ldm_rl.gateway import create_app


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def provider(url, key_file, **kwargs):
    return SimpleNamespace(api=kwargs.get('api', 'openai-responses'), base_url=str(url).rstrip('/'),
                           auth_scheme=kwargs.get('scheme', 'bearer'), key_file=key_file,
                           limits=kwargs.get('limits', {}), retry=kwargs.get('retry', {'max': 0}),
                           output_cap_field=kwargs.get('field', 'max_output_tokens'),
                           models={'model': SimpleNamespace(max_output_tokens=20)})


def spec(**kwargs):
    return {'route': 'r1', 'provider': 'p', 'model': 'model', 'record_prefix': 'records/r1',
            'record': kwargs.get('record', 'full'), 'output_cap': kwargs.get('cap'),
            'tags': {'run_id': 'run', 'kind': 'episode', 'task_id': 'task'}}


async def register(client, base, data):
    resp = await client.post(base + '/_routes', json=data)
    assert resp.status == 201
    await resp.read()


@pytest.mark.parametrize('api,scheme,field', [
    ('openai-responses', 'bearer', 'max_output_tokens'),
    ('openai-completions', 'bearer', 'max_completion_tokens'),
    ('anthropic-messages', 'x-api-key', 'max_tokens'),
    ('google-generative-ai', 'x-goog-api-key', 'generationConfig.maxOutputTokens'),
])
@pytest.mark.parametrize('stream', [False, True])
def test_wire(tmp_path, api, scheme, field, stream):
    async def run():
        captured = []
        async def upstream(request):
            captured.append((await request.read(), dict(request.headers), request.query_string, request.path))
            response = web.StreamResponse(headers={'Content-Type': 'text/event-stream' if stream else 'application/json'})
            await response.prepare(request)
            await response.write(b'one\n')
            await response.write(b'two\n')
            await response.write_eof()
            return response
        app = web.Application()
        app.router.add_route('*', '/{tail:.*}', upstream)
        key = tmp_path / 'key'
        key.write_text('secret-value')
        async with TestServer(app) as up:
            p = provider(up.make_url('/v1'), key, api=api, scheme=scheme, field=field)
            async with TestServer(create_app({'p': p}, tmp_path, tmp_path / 'state', 'http://gateway')) as gw:
                base = str(gw.make_url('/')).rstrip('/')
                async with ClientSession() as client:
                    await register(client, base, spec())
                    payload = b'{ "message": "unchanged" }'
                    async with client.post(base + '/r/r1/test?key=fake&x=1', data=payload,
                                           headers={'Authorization': 'Bearer fake', 'x-api-key': 'fake',
                                                    'x-goog-api-key': 'fake', 'x-ldm-request-id': 'id'}) as resp:
                        assert resp.status == 200
                        body = await resp.read()
                    assert body == b'one\ntwo\n'
                    directory = tmp_path / 'records/r1'
                    assert captured[0][0] == payload == (directory / '1.request.json').read_bytes()
                    assert body == (directory / '1.response.bin').read_bytes()
                    assert captured[0][2:] == ('x=1', '/v1/test')
                    assert 'fake' not in str(captured[0][1])
                    assert 'secret-value' in str(captured[0][1])
                    assert rows(directory / 'index.jsonl')[0]['client_request_id'] == 'id'
                    assert 'secret-value' not in ''.join(p.read_text(errors='ignore') for p in directory.iterdir())
                    assert (await client.delete(base + '/_routes/r1')).status == 200
    asyncio.run(run())


def test_retry_restart_and_index(tmp_path):
    async def run():
        calls = []
        async def upstream(request):
            calls.append(await request.read())
            if len(calls) == 1:
                return web.Response(status=429, body=b'busy', headers={'retry-after': '2'})
            return web.Response(body=b'ok')
        app = web.Application()
        app.router.add_post('/path', upstream)
        key = tmp_path / 'key'
        key.write_text('secret')
        async with TestServer(app) as up:
            p = provider(up.make_url('/'), key, retry={'max': 1, 'base_delay_sec': 0, 'max_delay_sec': 3})
            settings = ({'p': p}, tmp_path, tmp_path / 'state', 'http://gateway')
            async with ClientSession() as client:
                async with TestServer(create_app(*settings)) as gw:
                    base = str(gw.make_url('/')).rstrip('/')
                    await register(client, base, spec(record='index', cap=7))
                    async with client.post(base + '/r/r1/path', json={'other': 1}) as resp:
                        assert await resp.read() == b'ok'
                    directory = tmp_path / 'records/r1'
                    assert json.loads(calls[0])['max_output_tokens'] == 7
                    assert calls[0] == calls[1]
                    assert (directory / '1.a1.response.bin').read_bytes() == b'busy'
                    assert not (directory / '1.request.json').exists()
                    assert not (directory / '1.response.bin').exists()
                    assert len(rows(directory / 'attempts.jsonl')) == 2
                    record = rows(directory / 'index.jsonl')[0]
                    assert record['attempts'] == 2 and record['queue_wait_sec'] >= 2
                    assert (await (await client.get(base + '/_status')).json())['providers']['p']['inflight'] == 0
                    stats = await (await client.get(base + '/_routes/r1')).json()
                    assert stats['calls'] == 1 and stats['attempts'] == 2
                    assert stats['inflight'] == stats['queued'] == 0 and stats['queue_wait_sec'] >= 2
                    metrics = await (await client.get(base + '/metrics')).text()
                    labels = 'provider="p",model="model",run_id="run",kind="episode"'
                    assert f'ldmrl_gateway_retries_total{{{labels}}} 1.0' in metrics
                    assert f'ldmrl_gateway_calls_total{{{labels},outcome="ok"}} 1.0' in metrics
                    assert f'ldmrl_gateway_attempts_total{{{labels},status="429"}} 1.0' in metrics
                    assert f'ldmrl_gateway_attempts_total{{{labels},status="200"}} 1.0' in metrics
                    assert f'ldmrl_gateway_cooldown_seconds_total{{{labels}}} 2.0' in metrics
                    assert f'ldmrl_gateway_queue_wait_seconds_count{{{labels}}} 1' in metrics
                async with TestServer(create_app(*settings)) as gw:
                    base = str(gw.make_url('/')).rstrip('/')
                    resp = await client.post(base + '/_routes', json=spec(record='index', cap=7))
                    assert resp.status == 200
                    async with client.post(base + '/r/r1/path', json={}) as resp:
                        assert await resp.read() == b'ok'
                    assert [r['seq'] for r in rows(directory / 'index.jsonl')] == [1, 2]
    asyncio.run(run())


def test_concurrency_and_broken_stream(tmp_path):
    async def run():
        active = peak = count = 0
        async def upstream(request):
            nonlocal active, peak, count
            count += 1
            if request.path == '/broken':
                response = web.StreamResponse(headers={'Content-Length': '100'})
                await response.prepare(request)
                await response.write(b'partial')
                request.transport.close()
                return response
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(.03)
            active -= 1
            return web.Response(body=b'ok')
        app = web.Application()
        app.router.add_post('/{tail}', upstream)
        key = tmp_path / 'key'
        key.write_text('secret')
        async with TestServer(app) as up:
            p = provider(up.make_url('/'), key, limits={'max_inflight': 4}, retry={'max': 1, 'base_delay_sec': 0})
            async with TestServer(create_app({'p': p}, tmp_path, tmp_path / 'state', 'http://gateway')) as gw:
                base = str(gw.make_url('/')).rstrip('/')
                async with ClientSession() as client:
                    await register(client, base, spec())
                    async def send():
                        async with client.post(base + '/r/r1/ok', data=b'{}') as resp:
                            assert await resp.read() == b'ok'
                    await asyncio.gather(*(send() for _ in range(64)))
                    assert peak <= 4 and count == 64
                    with pytest.raises(ClientPayloadError):
                        async with client.post(base + '/r/r1/broken', data=b'{}') as resp:
                            await resp.read()
                    records = rows(tmp_path / 'records/r1/index.jsonl')
                    assert len(records) == 65
                    assert records[-1]['outcome'] == 'stream_broken' and records[-1]['attempts'] == 1
                    assert count == 65
    asyncio.run(run())


def test_session_and_nested_cap(tmp_path):
    async def run():
        received = []
        async def upstream(request):
            received.append((await request.read(), request.headers.get('Authorization')))
            return web.Response(body=b'{}')
        app = web.Application()
        app.router.add_post('/test', upstream)
        async with TestServer(app) as up:
            session = provider(up.make_url('/'), None, scheme='session')
            async with TestServer(create_app({'p': session}, tmp_path, tmp_path / 'state', 'http://gateway')) as gw:
                base = str(gw.make_url('/')).rstrip('/')
                async with ClientSession() as client:
                    rejected = await client.post(base + '/_routes', json=spec(cap=7))
                    assert rejected.status == 400
                    await register(client, base, spec())
                    payload = b'{"keep":  42}'
                    async with client.post(base + '/r/r1/test', data=payload,
                                           headers={'Authorization': 'session-id'}) as resp:
                        await resp.read()
                    assert received == [(payload, 'session-id')]
                    assert (tmp_path / 'records/r1/1.request.json').read_bytes() == payload
                    assert (await client.delete(base + '/_routes/r1')).status == 200
            nested = provider(up.make_url('/'), None, scheme='none', field='generationConfig.maxOutputTokens')
            async with TestServer(create_app({'p': nested}, tmp_path, tmp_path / 'state', 'http://gateway')) as gw:
                base = str(gw.make_url('/')).rstrip('/')
                async with ClientSession() as client:
                    await register(client, base, spec(cap=9))
                    async with client.post(base + '/r/r1/test', json={'generationConfig': {'temperature': 1}}) as resp:
                        await resp.read()
                    assert json.loads(received[-1][0]) == {'generationConfig': {'temperature': 1, 'maxOutputTokens': 9}}
    asyncio.run(run())


def test_rpm_bucket(tmp_path):
    async def run():
        arrival = []
        async def upstream(request):
            arrival.append(asyncio.get_running_loop().time())
            return web.Response(body=b'ok')
        app = web.Application()
        app.router.add_post('/test', upstream)
        async with TestServer(app) as up:
            p = provider(up.make_url('/'), None, scheme='none', limits={'rpm': 60})
            async with TestServer(create_app({'p': p}, tmp_path, tmp_path / 'state', 'http://gateway')) as gw:
                base = str(gw.make_url('/')).rstrip('/')
                async with ClientSession() as client:
                    await register(client, base, spec(record='index'))
                    async def send():
                        async with client.post(base + '/r/r1/test', data=b'{}') as resp:
                            assert await resp.read() == b'ok'
                    await asyncio.gather(*(send() for _ in range(64)))
                    assert len(arrival) == 64
                    assert arrival[-1] - arrival[0] >= 3.8
                    assert len(rows(tmp_path / 'records/r1/index.jsonl')) == 64
    asyncio.run(run())


def test_encoded_path_and_query(tmp_path):
    from yarl import URL

    async def run():
        paths = []
        async def upstream(request):
            paths.append(request.raw_path)
            return web.Response(body=b'ok')
        app = web.Application()
        app.router.add_post('/{tail:.*}', upstream)
        async with TestServer(app) as up:
            p = provider(up.make_url('/v1'), None, scheme='none')
            async with TestServer(create_app({'p': p}, tmp_path, tmp_path / 'state', 'http://gateway')) as gw:
                base = str(gw.make_url('/')).rstrip('/')
                async with ClientSession() as client:
                    await register(client, base, spec())
                    url = URL(base + '/r/r1/a%2Fb?x=a%20b&%6bey=secret&z=%2F', encoded=True)
                    async with client.post(url, data=b'{}') as resp:
                        assert await resp.read() == b'ok'
                    assert paths == ['/v1/a%2Fb?x=a%20b&z=%2F']
                    assert rows(tmp_path / 'records/r1/index.jsonl')[0]['path'] == '/a%2Fb'
    asyncio.run(run())


def test_restarted_gateway_allows_takeover_of_idle_leased_route(tmp_path):
    async def run():
        async def upstream(request):
            return web.Response(body=b'ok')
        app = web.Application()
        app.router.add_post('/path', upstream)
        async with TestServer(app) as up:
            p = provider(up.make_url('/'), None, scheme='none')
            settings = ({'p': p}, tmp_path, tmp_path / 'state', 'http://gateway')
            base_spec = {
                'route': 'campaign-c1-r1', 'provider': 'p', 'model': 'model',
                'record_prefix': 'records/c1', 'record': 'index', 'output_cap': None,
                'lease_sec': 600.0, 'lease_token': 'tok-old',
                'tags': {'run_id': 'r1', 'kind': 'campaign', 'task_id': 'c1', 'lease_id': 'tok-old'},
            }
            async with ClientSession() as client:
                async with TestServer(create_app(*settings)) as gw:
                    base = str(gw.make_url('/')).rstrip('/')
                    await register(client, base, base_spec)
                    # While live and within lease_sec, a different lease_token is rejected with 409.
                    conflict = await client.post(base + '/_routes', json={
                        **base_spec, 'lease_token': 'tok-new',
                        'tags': {**base_spec['tags'], 'lease_id': 'tok-new'},
                    })
                    assert conflict.status == 409
                # After gateway restart, idle reloaded route must NOT block immediate resume takeover.
                async with TestServer(create_app(*settings)) as gw:
                    base = str(gw.make_url('/')).rstrip('/')
                    takeover = await client.post(base + '/_routes', json={
                        **base_spec, 'lease_token': 'tok-new',
                        'tags': {**base_spec['tags'], 'lease_id': 'tok-new'},
                    })
                    assert takeover.status == 201
                # If a reloaded route receives live traffic after restart, it becomes busy again.
                async with TestServer(create_app(*settings)) as gw:
                    base = str(gw.make_url('/')).rstrip('/')
                    async with client.post(base + '/r/campaign-c1-r1/path', data=b'{}',
                                           headers={'Authorization': 'Bearer tok-new'}) as resp:
                        assert resp.status == 200 and await resp.read() == b'ok'
                    conflict = await client.post(base + '/_routes', json={
                        **base_spec, 'lease_token': 'tok-third',
                        'tags': {**base_spec['tags'], 'lease_id': 'tok-third'},
                    })
                    assert conflict.status == 409
    asyncio.run(run())


def test_gateway_quota_and_auth_circuit_breaker(tmp_path):
    async def run():
        mode = {'status': 200, 'body': b'ok'}

        async def upstream(request):
            return web.Response(status=mode['status'], body=mode['body'])

        app = web.Application()
        app.router.add_post('/path', upstream)
        async with TestServer(app) as up:
            p = provider(up.make_url('/'), None, scheme='none', limits={'circuit_open_sec': 300})
            async with TestServer(create_app({'p': p}, tmp_path, tmp_path / 'state', 'http://gateway')) as gw:
                base = str(gw.make_url('/')).rstrip('/')
                async with ClientSession() as client:
                    await register(client, base, spec(record='index'))
                    # Non-quota 403 must NOT open circuit.
                    mode.update(status=403, body=b'{"error":"forbidden_model"}')
                    async with client.post(base + '/r/r1/path', data=b'{}') as resp:
                        assert resp.status == 403
                        await resp.read()
                    st = (await (await client.get(base + '/_status')).json())['providers']['p']
                    assert st['circuit_open'] is False

                    # Quota 403 opens circuit; /_providers/{p}/resume closes it.
                    mode.update(status=403, body='{"error":{"code":"insufficient_user_quota","message":"用户额度不足"}}'.encode())
                    async with client.post(base + '/r/r1/path', data=b'{}') as resp:
                        assert resp.status == 403
                        await resp.read()
                    st = (await (await client.get(base + '/_status')).json())['providers']['p']
                    assert st['circuit_open'] is True and 'insufficient_user_quota' in st['circuit_reason']
                    assert (await client.post(base + '/_providers/missing/resume')).status == 404
                    res = await client.post(base + '/_providers/p/resume')
                    assert res.status == 200
                    assert (await res.json())['status']['circuit_open'] is False

                    # 401 opens circuit; after resume, 200 succeeds and keeps circuit closed.
                    mode.update(status=401, body=b'unauthorized')
                    async with client.post(base + '/r/r1/path', data=b'{}') as resp:
                        assert resp.status == 401
                        await resp.read()
                    assert (await (await client.get(base + '/_status')).json())['providers']['p']['circuit_open'] is True
                    assert (await client.post(base + '/_providers/p/resume')).status == 200
                    mode.update(status=200, body=b'ok')
                    async with client.post(base + '/r/r1/path', data=b'{}') as resp:
                        assert resp.status == 200
                        await resp.read()
                    assert (await (await client.get(base + '/_status')).json())['providers']['p']['circuit_open'] is False

                    # 402 opens circuit.
                    mode.update(status=402, body=b'payment required')
                    async with client.post(base + '/r/r1/path', data=b'{}') as resp:
                        assert resp.status == 402
                        await resp.read()
                    assert (await (await client.get(base + '/_status')).json())['providers']['p']['circuit_open'] is True
    asyncio.run(run())


def test_gateway_circuit_breaker_holds_queued_requests(tmp_path):
    async def run():
        entered_first = asyncio.Event()
        release_first = asyncio.Event()
        hits = []

        async def upstream(request):
            hits.append(len(hits) + 1)
            if len(hits) == 1:
                entered_first.set()
                await release_first.wait()
                return web.Response(status=402, body=b'payment required')
            return web.Response(status=200, body=b'ok')

        app = web.Application()
        app.router.add_post('/path', upstream)
        async with TestServer(app) as up:
            p = provider(up.make_url('/'), None, scheme='none', limits={'max_inflight': 1, 'circuit_open_sec': 60})
            async with TestServer(create_app({'p': p}, tmp_path, tmp_path / 'state', 'http://gateway')) as gw:
                base = str(gw.make_url('/')).rstrip('/')
                async with ClientSession() as client:
                    await register(client, base, spec(record='index'))
                    t1 = asyncio.create_task(client.post(base + '/r/r1/path', data=b'{}'))
                    await entered_first.wait()
                    t2 = asyncio.create_task(client.post(base + '/r/r1/path', data=b'{}'))
                    # Wait until t2 is queued behind max_inflight=1.
                    for _ in range(50):
                        st = (await (await client.get(base + '/_status')).json())['providers']['p']
                        if st['queued'] == 1:
                            break
                        await asyncio.sleep(0.01)
                    assert st['queued'] == 1
                    release_first.set()
                    async with await t1 as r1:
                        assert r1.status == 402
                        await r1.read()
                    # t2 must stay held by circuit breaker and NOT reach upstream yet.
                    await asyncio.sleep(0.15)
                    assert len(hits) == 1 and not t2.done()
                    res = await client.post(base + '/_providers/p/resume')
                    assert res.status == 200
                    async with await t2 as r2:
                        assert r2.status == 200
                        assert await r2.read() == b'ok'
                    assert len(hits) == 2
    asyncio.run(run())


def test_gateway_inflight_200_cannot_close_newer_circuit(tmp_path):
    async def run():
        first_started = asyncio.Event()
        second_done = asyncio.Event()
        release_first = asyncio.Event()
        calls = 0

        async def upstream(request):
            nonlocal calls
            calls += 1
            n = calls
            if n == 1:
                first_started.set()
                await release_first.wait()
                return web.Response(status=200, body=b'old-ok')
            if n == 2:
                second_done.set()
                return web.Response(status=402, body=b'payment required')
            return web.Response(status=200, body=b'ok')

        app = web.Application()
        app.router.add_post('/path', upstream)
        async with TestServer(app) as up:
            p = provider(up.make_url('/'), None, scheme='none', limits={'max_inflight': 2, 'circuit_open_sec': 60})
            async with TestServer(create_app({'p': p}, tmp_path, tmp_path / 'state', 'http://gateway')) as gw:
                base = str(gw.make_url('/')).rstrip('/')
                async with ClientSession() as client:
                    await register(client, base, spec(record='index'))
                    t1 = asyncio.create_task(client.post(base + '/r/r1/path', data=b'{}'))
                    await first_started.wait()
                    async with client.post(base + '/r/r1/path', data=b'{}') as r2:
                        assert r2.status == 402
                        await r2.read()
                    await second_done.wait()
                    release_first.set()
                    async with await t1 as r1:
                        assert r1.status == 200
                        await r1.read()
                    st = (await (await client.get(base + '/_status')).json())['providers']['p']
                    assert st['circuit_open'] is True
    asyncio.run(run())
