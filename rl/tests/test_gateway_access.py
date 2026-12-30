import asyncio
import json
import threading
import time
from types import SimpleNamespace

import pytest
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer
from yarl import URL

from ldm_rl.gateway import create_app, read_access_token, resolve_gateway_url, resolve_local_gateway_url
from ldm_rl.gateway.advertise import serve


def provider(url, api='openai-completions', scheme='none'):
    return SimpleNamespace(api=api, base_url=str(url).rstrip('/'), auth_scheme=scheme,
                           key_file=None, limits={}, retry={'max': 0}, output_cap_field=None,
                           models={'m': SimpleNamespace(max_output_tokens=20)})


def route():
    return {'route': 'r1', 'provider': 'p', 'model': 'm', 'record_prefix': 'records',
            'record': 'full', 'output_cap': None, 'tags': {}}


@pytest.mark.parametrize('api,path', [
    ('openai-completions', '/chat/completions'), ('openai-responses', '/responses'),
    ('anthropic-messages', '/v1/messages'), ('google-generative-ai', '/models/m:streamGenerateContent'),
])
def test_token_native_replay_and_restart(tmp_path, api, path):
    async def run():
        seen = []
        payload = b'{"data":  42}'
        events = b'data: first\n\ndata: second\n\n'
        async def upstream(request):
            seen.append((request.raw_path, await request.read()))
            return web.Response(body=events, content_type='text/event-stream')
        upstream_app = web.Application()
        upstream_app.router.add_route('*', '/{tail:.*}', upstream)
        token_file = tmp_path / 'token'
        token_file.write_text('  token-secret  \n')
        async with TestServer(upstream_app) as up:
            p = provider(up.make_url('/v1'), api)
            def app():
                return create_app({'p': p}, tmp_path, tmp_path / 'state', 'http://gateway/',
                                  access_token_file=token_file)
            async with TestServer(app()) as gw:
                base = str(gw.make_url('/')).rstrip('/')
                async with ClientSession() as client:
                    for method, endpoint in [('post', '/_routes'), ('get', '/_routes/r1'),
                                             ('delete', '/_routes/r1'), ('get', '/_status'),
                                             ('get', '/metrics'), ('post', '/r/r1/test')]:
                        for prefix in ('', '/k/wrong'):
                            async with client.request(method, base + prefix + endpoint) as response:
                                assert response.status == 404
                                assert 'token-secret' not in await response.text()
                    auth = base + '/k/token-secret'
                    async with client.post(auth + '/_routes', json=route()) as response:
                        assert response.status == 201
                        r1_base = (await response.json())['base_url']
                        assert r1_base.startswith('http://gateway/k/') and r1_base.endswith('/r/r1')
                        assert 'token-secret' not in r1_base
                        r1_tok = r1_base.split('/k/', 1)[1].split('/r/', 1)[0]
                    # Per-route token MUST be rejected (403) on ALL real admin endpoints!
                    for method, endpoint in [('post', '/_routes'), ('get', '/_routes/r1'),
                                             ('delete', '/_routes/r1'), ('get', '/_status'),
                                             ('post', '/_providers/p/resume'), ('get', '/metrics')]:
                        async with client.request(method, f'{base}/k/{r1_tok}{endpoint}') as response:
                            assert response.status == 403, f'{method} {endpoint} returned {response.status}'
                    for endpoint in ('/_routes/r1', '/_status', '/metrics'):
                        async with client.get(auth + endpoint) as response:
                            assert response.status == 200
                            assert 'token-secret' not in await response.text()
                            assert r1_tok not in await response.text()
                    # Register r2 and verify r1_tok cannot call r2 (403)!
                    r2 = {**route(), 'route': 'r2', 'record_prefix': 'records2'}
                    async with client.post(auth + '/_routes', json=r2) as response:
                        assert response.status == 201
                    async with client.post(f'{base}/k/{r1_tok}/r/r2/test', data=payload) as response:
                        assert response.status == 403
                    url = URL(f'{base}/k/{r1_tok}/r/r1' + path + '/a%2Fb?x=a%20b&%6bey=credential&z=%2F', encoded=True)
                    async with client.post(url, data=payload) as response:
                        assert response.status == 200
                        assert await response.read() == events
            async with TestServer(app()) as gw:
                auth = str(gw.make_url('/')).rstrip('/') + '/k/token-secret'
                async with ClientSession() as client:
                    async with client.post(auth + '/_routes', json=route()) as response:
                        assert response.status == 200
                        # Idempotent re-registration preserves route token across restart!
                        assert (await response.json())['base_url'] == r1_base
                    async with client.post(f'{str(gw.make_url("/")).rstrip("/")}/k/{r1_tok}/r/r1/again', data=payload) as response:
                        assert await response.read() == events
                    async with client.delete(auth + '/_routes/r1') as response:
                        assert response.status == 200
        assert seen == [('/v1' + path + '/a%2Fb?x=a%20b&z=%2F', payload), ('/v1/again', payload)]
        assert (tmp_path / 'records/1.request.json').read_bytes() == payload
        assert (tmp_path / 'records/1.response.bin').read_bytes() == events
        index = [json.loads(line) for line in (tmp_path / 'records/index.jsonl').read_text().splitlines()]
        assert [row['path'] for row in index] == [path + '/a%2Fb', '/again']
        assert [row['seq'] for row in index] == [1, 2]
        for file in [tmp_path / 'records/index.jsonl', tmp_path / 'state/routes.jsonl']:
            txt = file.read_text()
            assert 'token-secret' not in txt
            assert r1_tok not in txt
        # route_secrets.json must be 0600 and drop revoked r1!
        rsec = tmp_path / 'state/route_secrets.json'
        assert (rsec.stat().st_mode & 0o777) == 0o600
        assert 'r1' not in json.loads(rsec.read_text())
    asyncio.run(run())


def test_token_session_authorization(tmp_path):
    async def run():
        seen = []
        async def upstream(request):
            seen.append((request.headers.get('Authorization'), await request.read()))
            return web.Response(body=b'ok')
        app = web.Application()
        app.router.add_post('/capture', upstream)
        token = tmp_path / 'token'
        token.write_text('session-token')
        async with TestServer(app) as up:
            gateway = create_app({'p': provider(up.make_url('/'), scheme='session')}, tmp_path,
                                 tmp_path / 'state', 'http://gateway', access_token_file=token)
            async with TestServer(gateway) as gw:
                url = str(gw.make_url('/')).rstrip('/') + '/k/session-token'
                async with ClientSession() as client:
                    assert (await client.post(url + '/_routes', json=route())).status == 201
                    async with client.post(url + '/r/r1/capture', data=b'{  "x":1}',
                                           headers={'Authorization': 'Bearer session-id'}) as response:
                        assert await response.read() == b'ok'
        assert seen == [('Bearer session-id', b'{  "x":1}')]
    asyncio.run(run())


def test_resolvers_and_empty_token(tmp_path):
    token = tmp_path / 'token'
    token.write_text(' access-token \n')
    file = tmp_path / 'gateway-url'
    deploy = {'gateway': {'url': 'http://fallback/', 'url_file': str(file),
                          'local_url': 'http://localhost:123/', 'access_token_file': str(token)}}
    assert read_access_token(deploy) == 'access-token'
    # Public gateway URL must NEVER embed administrative credentials (H01).
    assert resolve_gateway_url(deploy) == 'http://fallback'
    assert resolve_local_gateway_url(deploy) == 'http://localhost:123/k/access-token'
    def write():
        time.sleep(.1)
        file.write_text('\nhttp://published/\n')
    thread = threading.Thread(target=write)
    thread.start()
    assert resolve_gateway_url(deploy, wait_sec=2) == 'http://published'
    thread.join()
    del deploy['gateway']['local_url']
    assert resolve_local_gateway_url(deploy) == 'http://published/k/access-token'
    assert resolve_local_gateway_url({}, fallback='http://ctx-gw/k/tok') == 'http://ctx-gw/k/tok'
    assert resolve_local_gateway_url(deploy, fallback='http://ctx-gw') == 'http://ctx-gw/k/access-token'
    deploy['gateway']['local_url'] = 'http://localhost:123/'
    assert resolve_local_gateway_url(deploy, fallback='http://ctx-gw') == 'http://localhost:123/k/access-token'
    del deploy['gateway']['local_url']
    # Legacy credential-bearing published URLs are rejected fail-closed.
    file.write_text('http://published/k/leaked\n')
    with pytest.raises(ValueError, match='credential-bearing'):
        resolve_gateway_url(deploy)
    file.write_text('http://published/\n')
    token.write_text('  \n')
    with pytest.raises(ValueError, match='empty'):
        create_app({}, tmp_path, tmp_path / 'state', 'http://gateway', access_token_file=token)
    with pytest.raises(ValueError, match='empty'):
        resolve_local_gateway_url(deploy)


def test_restart_replay_open_close_open_preserves_route_token(tmp_path):
    """M01: open -> close -> open -> restart must keep the reopened route's token active."""
    async def run():
        async def upstream(request):
            return web.Response(body=b'reopened-ok')
        upstream_app = web.Application()
        upstream_app.router.add_route('*', '/{tail:.*}', upstream)
        token_file = tmp_path / 'token'
        token_file.write_text('admin-secret\n')
        async with TestServer(upstream_app) as up:
            p = provider(up.make_url('/v1'))
            def make_app():
                return create_app({'p': p}, tmp_path, tmp_path / 'state', 'http://gateway/',
                                  access_token_file=token_file)
            async with TestServer(make_app()) as gw:
                base = str(gw.make_url('/')).rstrip('/')
                auth = base + '/k/admin-secret'
                async with ClientSession() as client:
                    # First open
                    async with client.post(auth + '/_routes', json=route()) as resp:
                        assert resp.status == 201
                        tok1 = (await resp.json())['base_url'].split('/k/', 1)[1].split('/r/', 1)[0]
                    # Close
                    async with client.delete(auth + '/_routes/r1') as resp:
                        assert resp.status == 200
                    # Reopen same route name
                    async with client.post(auth + '/_routes', json=route()) as resp:
                        assert resp.status == 201
                        tok2 = (await resp.json())['base_url'].split('/k/', 1)[1].split('/r/', 1)[0]
                    assert tok2 != tok1
            # Restart gateway and replay routes.jsonl (open -> close -> open)
            async with TestServer(make_app()) as gw:
                base = str(gw.make_url('/')).rstrip('/')
                async with ClientSession() as client:
                    async with client.post(f'{base}/k/{tok2}/r/r1/ping', data=b'{}') as resp:
                        assert resp.status == 200
                        assert await resp.read() == b'reopened-ok'
                    async with client.post(f'{base}/k/{tok1}/r/r1/ping', data=b'{}') as resp:
                        assert resp.status == 404
    asyncio.run(run())


def test_credential_bearing_legacy_group_plan_rejected(tmp_path):
    """H01: save_group must reject legacy /k/<token> URLs in existing or new group.json."""
    from ldm_rl.index import SqliteIndex, SqliteQueue
    from ldm_rl.scheduler.planning import save_group

    idx = SqliteIndex(f'sqlite:///{tmp_path}/db.sqlite')
    queue = SqliteQueue(idx)
    p = SimpleNamespace(id='p', auth_scheme='bearer', models={'m': SimpleNamespace(id='m')})
    storage = SimpleNamespace(exists=lambda *_: False, get_tree=lambda *_: None, put_tree=lambda *a, **kw: None)
    ctx_bad = SimpleNamespace(data_root=tmp_path, providers={'p': p}, gateway_url='http://gw:9000/k/admin', storage=storage)
    with pytest.raises(ValueError, match='credential-bearing'):
        save_group(ctx_bad, queue, case_path=tmp_path / 'case.yaml', case=None, run_id='r', snapshot='s',
                   group_id='g1', model_ref='p/m', m=1, seed=0, profile=tmp_path / 'prof',
                   failure_reward=0.0, reward_types=[], n_mc=1, scorer_parallel=1)

    # Pre-seed legacy group.json with /k/<token> and verify fail-closed rejection on load.
    gdir = tmp_path / 'groups' / 'r' / 's' / 'g2'
    gdir.mkdir(parents=True)
    legacy_plan = {
        'm': 1,
        'failure_reward': 0.0,
        'tasks': [{
            'task_id': 'episode:r/s/g2/p0-a0',
            'kind': 'episode',
            'run_id': 'r',
            'provider': 'p',
            'payload': {
                'spec': {'seed': 0, 'endpoint': {'provider': 'p', 'model': 'm', 'gateway_url': 'http://gw:9000/k/old-admin'}},
                'case': str(tmp_path / 'case.yaml'),
                'profile': str(tmp_path / 'prof'),
                'm': 1,
            },
        }],
        'close_payload': {},
    }
    (gdir / 'group.json').write_text(json.dumps(legacy_plan), encoding='utf-8')
    ctx_clean = SimpleNamespace(data_root=tmp_path, providers={'p': p}, gateway_url='http://gw:9000', storage=storage)
    with pytest.raises(ValueError, match='credential-bearing'):
        save_group(ctx_clean, queue, case_path=tmp_path / 'case.yaml', case=None, run_id='r', snapshot='s',
                   group_id='g2', model_ref='p/m', m=1, seed=0, profile=tmp_path / 'prof',
                   failure_reward=0.0, reward_types=[], n_mc=1, scorer_parallel=1)


def test_legacy_gateway_url_rejected_in_cli_and_rebuild(tmp_path, monkeypatch):
    """H01: All four post-r2 guards must reject endpoint.gateway_url with /k/<token> before persistence."""
    from dataclasses import asdict

    from ldm_rl import cli
    from ldm_rl.index import SqliteIndex, SqliteQueue, Task
    from ldm_rl.index.rebuild import rebuild_queue
    from ldm_rl.scheduler import runtime
    from ldm_rl.storage import LocalStorage

    bad_url = 'http://gateway/k/secret'
    bad_task = Task(
        'episode:r/case/r1/g0/p0-a0',
        'episode',
        'r',
        'p',
        {'spec': {'seed': 0, 'endpoint': {'provider': 'p', 'model': 'm', 'gateway_url': bad_url}}},
    )
    bad_plan = {'m': 1, 'failure_reward': 0.0, 'tasks': [asdict(bad_task)], 'close_payload': {}}

    # 1. cli._sync_group()
    gdir = tmp_path / 'groups/r/case/r1/g0'
    gdir.mkdir(parents=True)
    (gdir / 'group.json').write_text(json.dumps(bad_plan), encoding='utf-8')
    persisted = []
    ctx_sync = SimpleNamespace(
        data_root=tmp_path,
        storage=SimpleNamespace(put_tree=lambda *a, **kw: persisted.append('put_tree')),
        index=SimpleNamespace(upsert=lambda *a, **kw: persisted.append('upsert')),
    )
    args_sync = SimpleNamespace(ctx=ctx_sync, data_root=tmp_path, run_id='r', snapshot='case/r1', group_id='g0')
    with pytest.raises(ValueError, match='credential-bearing'):
        cli._sync_group(args_sync)
    assert persisted == []

    # 2. cli.rebuild_tasks()
    idx = SqliteIndex(tmp_path / 'index/db.sqlite')
    queue = SqliteQueue(idx)
    storage = LocalStorage(tmp_path)
    queue.put([Task('keep-me', 'episode', 'r', 'p', {})])
    ctx_rt = SimpleNamespace(data_root=tmp_path, storage=storage, index=idx)
    with pytest.raises(ValueError, match='credential-bearing'):
        cli.rebuild_tasks(ctx_rt, queue, 'r')
    assert [t.task_id for t in queue.list('r')] == ['keep-me']

    # 3. index.rebuild.rebuild_queue()
    with pytest.raises(ValueError, match='credential-bearing'):
        rebuild_queue(storage, queue, 'r', [bad_task])
    assert [t.task_id for t in queue.list('r')] == ['keep-me']

    # 4. cli rebuild-calls
    ep_dir = tmp_path / 'episodes/r/case/r1/g0/p0-a0'
    ep_dir.mkdir(parents=True)
    (ep_dir / 'record.json').write_text(json.dumps({'episode_id': 'ep-bad', 'usage': {}}), encoding='utf-8')
    (ep_dir / 'spec.json').write_text(
        json.dumps({'endpoint': {'provider': 'p', 'model': 'm', 'gateway_url': bad_url}}),
        encoding='utf-8',
    )
    republished = []
    ctx_rc = SimpleNamespace(
        data_root=tmp_path,
        providers={},
        storage=SimpleNamespace(put_tree=lambda *a, **kw: republished.append('put_tree')),
    )
    monkeypatch.setattr(runtime, 'open_deployment', lambda path: (ctx_rc, queue))
    with pytest.raises(ValueError, match='credential-bearing'):
        cli.main(['rebuild-calls', '--deploy', str(tmp_path / 'deploy.yaml'), str(tmp_path / 'episodes')])
    assert not (ep_dir / 'calls.jsonl').exists()
    assert republished == []


def test_publish_after_binding(tmp_path, monkeypatch):
    async def run():
        token = tmp_path / 'token'
        token.write_text('publish-token')
        url_file = tmp_path / 'out/url'
        deploy = {'gateway': {'url': 'http://fallback', 'url_file': str(url_file),
                              'access_token_file': str(token),
                              'advertise': {'mode': 'sandbox_expose', 'provider': 'cloud', 'port': 8900}},
                  'sandbox': {'providers': {'cloud': {'cli_bin': '/fake/delta'}}}}
        monkeypatch.setenv('OPENSANDBOX_ID', 'sandbox-id')
        app = create_app({}, tmp_path, tmp_path / 'state', 'http://fallback', access_token_file=token)
        calls = []
        def expose(cli, sandbox_id, port):
            calls.append((cli, sandbox_id, port))
            return 'http://public/'
        ready = asyncio.Event()
        task = asyncio.create_task(serve(app, deploy, '127.0.0.1', 0, expose_callback=expose, ready=ready))
        try:
            await asyncio.wait_for(ready.wait(), 2)
            assert calls == [('/fake/delta', 'sandbox-id', 8900)]
            assert url_file.read_text() == 'http://public\n'
            assert app['gateway'].url == 'http://public'
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        deploy['gateway']['advertise'] = {'mode': 'static'}
        ready = asyncio.Event()
        app = create_app({}, tmp_path, tmp_path / 'state', 'http://fallback', access_token_file=token)
        task = asyncio.create_task(serve(app, deploy, '127.0.0.1', 0, ready=ready))
        try:
            await asyncio.wait_for(ready.wait(), 2)
            assert url_file.read_text() == 'http://fallback\n'
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    asyncio.run(run())


def test_expose_cli_arguments(tmp_path):
    from ldm_rl.gateway.advertise import expose

    cli = tmp_path / 'cli'
    cli.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$(dirname "$0")/args"\n'
                   'printf \'{"data":{"public_url":"http://public"}}\\n\'\n')
    cli.chmod(0o755)
    assert expose(str(cli), 'sandbox-id', 8900) == 'http://public'
    assert (tmp_path / 'args').read_text().splitlines() == [
        'sandbox', 'expose', 'sandbox-id', '--port', '8900',
    ]


@pytest.mark.parametrize('local_url', ['http://127.0.0.1:8900', None])
def test_main_exposes_without_static_url(tmp_path, monkeypatch, local_url):
    import sys

    from ldm_rl.gateway import __main__, advertise
    from ldm_rl.providers import config

    token_file = tmp_path / 'token'
    token_file.write_text('publish-token')
    url_file = tmp_path / 'out/url'
    gateway = {'listen': '127.0.0.1:0', 'state_dir': str(tmp_path / 'state'),
               'url_file': str(url_file), 'access_token_file': str(token_file),
               'advertise': {'mode': 'sandbox_expose', 'cli_bin': '/fake/delta', 'port': 8900}}
    if local_url is not None:
        gateway['local_url'] = local_url
    deploy = {'data_root': str(tmp_path), 'providers': 'providers.yaml',
              'storage': {'backend': 'local'}, 'gateway': gateway}
    monkeypatch.setattr(sys, 'argv', ['gateway', '--deploy', 'deploy.yaml'])
    monkeypatch.setattr(config, 'load_deploy', lambda path: deploy)
    monkeypatch.setattr(config, 'load_providers', lambda path: {})
    monkeypatch.setenv('OPENSANDBOX_ID', 'sandbox-id')
    calls = []

    def expose(cli, sandbox_id, port):
        calls.append((cli, sandbox_id, port))
        return 'http://public/'

    async def run_serve(app, actual_deploy, host, port):
        assert actual_deploy is deploy
        assert app['gateway'].url == (local_url or '')
        ready = asyncio.Event()
        task = asyncio.create_task(serve(app, actual_deploy, host, port, expose_callback=expose, ready=ready))
        try:
            await asyncio.wait_for(ready.wait(), 2)
            assert calls == [('/fake/delta', 'sandbox-id', 8900)]
            assert app['gateway'].url == 'http://public'
            assert url_file.read_text() == 'http://public\n'
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    monkeypatch.setattr(advertise, 'serve', run_serve)
    __main__.main()
