"""Deployment keeps browser forwarding separate from on-device CLI/session traffic."""
import json
from urllib.request import Request, build_opener, ProxyHandler
from urllib.error import HTTPError

import pytest

from ldm_tts.hub.client import HubClient
from ldm_tts.hub.server import running
from ldm_tts.hub.settings import access_token, public_origin


def test_forwarded_browser_and_device_client(tmp_path):
    with running(tmp_path/'hub', host='0.0.0.0', token='test-credential',
                 public_origin='https://dashboard.example:61706') as (_, server):
        assert server.url.startswith('http://127.0.0.1:')
        client = HubClient(server.url, 'test-credential')
        assert client.request('GET', '/api/v1/health')['name'] == 'LDM Hub'
        opener = build_opener(ProxyHandler({}))
        def call(path, origin, token='test-credential', method='GET', data=None):
            headers = {'Authorization': 'Bearer '+token, 'Origin': origin,
                       'Content-Type':'application/json'}
            return opener.open(Request(server.url+path, headers=headers, method=method,
                                       data=json.dumps(data).encode() if data is not None else None))
        for path in ['/api/v1/health', '/v1/kinds']:
            with call(path, server.public_origin) as response:
                assert response.status == 200
            with pytest.raises(HTTPError) as error:
                call(path, 'https://untrusted.example')
            assert error.value.code == 403
            with pytest.raises(HTTPError) as error:
                call(path, server.public_origin, token='wrong')
            assert error.value.code == 401
        body = {'id':'browser-created','run_dir':str(tmp_path)}
        with call('/api/v1/sessions/register', server.public_origin, method='POST', data=body) as r:
            assert json.load(r)['id'] == 'browser-created'
        assert client.request('GET', '/api/v1/sessions/browser-created')['run_dir'] == str(tmp_path.resolve())


def test_network_binding_requires_credential_before_writing(tmp_path):
    for config in [{'host':'0.0.0.0'}, {'public_origin':'https://dashboard.example'}]:
        with pytest.raises(ValueError, match='credential'):
            with running(tmp_path/'unused', **config):
                pass
    assert not (tmp_path/'unused').exists()


def test_credential_file_and_origin_validation(tmp_path, monkeypatch):
    file = tmp_path/'credential'
    file.write_text('  test-value\n', encoding='utf-8')
    monkeypatch.setenv('LDM_HUB_TOKEN_FILE', str(file))
    assert access_token() == 'test-value'
    assert HubClient('http://127.0.0.1').token == 'test-value'
    assert HubClient('http://127.0.0.1', 'explicit').token == 'explicit'
    assert public_origin('https://Example.com:443/') == 'https://example.com'
    for invalid in ['https://example.com/path','https://user:secret@example.com','file:///tmp/a','https://example.com:abc']:
        with pytest.raises(ValueError):
            public_origin(invalid)
    file.write_text('', encoding='utf-8')
    with pytest.raises(ValueError, match='empty'):
        access_token()


def test_loopback_access_and_strict_proxy_mode(tmp_path):
    for strict in [False, True]:
        with running(tmp_path/str(strict), token='configured', require_local_auth=strict) as (_, server):
            client = HubClient(server.url, '')
            for path in ['/api/v1/health', '/v1/kinds']:
                if strict:
                    with pytest.raises(ValueError, match='401'):
                        client.request('GET', path)
                else:
                    assert client.request('GET', path)


def test_forwarded_headers_cannot_grant_loopback_access():
    from types import SimpleNamespace
    from ldm_tts.hub.server import Handler
    handler = object.__new__(Handler)
    handler.server = SimpleNamespace(token='configured', require_local_auth=False)
    handler.client_address = ('198.51.100.20', 40000)
    handler.headers = {'X-Forwarded-For':'127.0.0.1','Forwarded':'for=127.0.0.1'}
    assert not handler._authorized()
    handler.headers['Authorization'] = 'Bearer configured'
    assert handler._authorized()


def test_startup_credential_argument_overrides_file(tmp_path, monkeypatch):
    from ldm_tts.hub.__main__ import main
    import ldm_tts.hub.server as server_module
    monkeypatch.setenv('LDM_HUB_TOKEN_FILE', str(tmp_path/'does-not-exist'))
    monkeypatch.setattr('ldm_tts.hub.__main__.signal.signal', lambda *_: None)
    class ConfigCaptured(Exception):
        pass
    def capture(*args, **kwargs):
        assert kwargs['token'] == 'explicit-startup-credential'
        raise ConfigCaptured
    monkeypatch.setattr(server_module, 'running', capture)
    with pytest.raises(ConfigCaptured):
        main(['serve','--data-dir',str(tmp_path/'data'),'--credential','explicit-startup-credential'])
    with pytest.raises(SystemExit) as empty:
        main(['serve','--data-dir',str(tmp_path/'data'),'--credential',''])
    assert empty.value.code == 2


def test_controller_uses_configured_ca_for_https_hub(tmp_path):
    import os
    import shutil
    import subprocess
    from ldm_tts.async_runtime.es_client import ESClient, ESUnavailable, UrllibTransport
    if os.name == 'nt' or not shutil.which('openssl'):
        pytest.skip('requires Linux openssl to create a test certificate')
    cert, key = tmp_path/'cert.pem', tmp_path/'key.pem'
    subprocess.run(['openssl','req','-x509','-newkey','rsa:2048','-nodes','-days','1',
                    '-subj','/CN=127.0.0.1','-addext','subjectAltName=IP:127.0.0.1',
                    '-keyout',str(key),'-out',str(cert)],check=True,capture_output=True)
    with running(tmp_path/'hub',token='fixture',cert=cert,key=key,require_local_auth=True) as (_,server):
        with pytest.raises(ESUnavailable):
            ESClient(server.url,token='fixture').kind('minibinder.assay')
        client=ESClient(server.url,token='fixture',transport=UrllibTransport(ca_file=str(cert)))
        assert client.kind('minibinder.assay')
