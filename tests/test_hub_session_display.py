import json
import time
import shutil
import subprocess

import pytest

from ldm_tts.hub import monitor
from ldm_tts.hub.__main__ import main
from ldm_tts.hub.client import HubClient
from ldm_tts.hub.server import running
from tests.test_hub import register, submit


def test_display_ui_identity_and_form():
    if not shutil.which('node'):
        pytest.skip('Node required for dashboard JavaScript checks')
    subprocess.run(['node', 'tests/hub_session_display_ui.cjs'], check=True)


def test_alias_visibility_persistence_and_cli(tmp_path, capsys):
    with running(tmp_path/'hub') as (hub, server):
        c = HubClient(server.url)
        register(c, tmp_path)
        submit(c, 'a')
        original = hub.session('s1')
        main(['--url', server.url, 'sessions', 'display', 's1', '--alias', 'BO｜Rollout',
              '--note', '脚本选点', '--hidden'])
        capsys.readouterr()
        assert hub.session('s1')['display_name'] == 'BO｜Rollout'
        assert not c.request('GET', '/api/v1/sessions?view=summary')['items']
        assert not c.request('GET', '/api/v1/comparisons?view=summary')['groups']
        assert c.request('GET', '/api/v1/comparisons?include_hidden=1')['groups']
        assert c.request('GET', '/api/v1/sessions?view=summary&include_hidden=1')['items'][0]['hidden']
        register(c, tmp_path)
        assert hub.session('s1')['alias'] == 'BO｜Rollout'
        assert hub.session('s1')['config'] == original['config']
        for bad in ({'hidden':'false'}, {'alias':123}, {'alias':'x'*121}, {'config':{}}):
            with pytest.raises(ValueError):
                c.request('PUT', '/api/v1/sessions/s1/display', bad)
        with pytest.raises(ValueError):
            c.request('PUT', '/api/v1/sessions/missing/display', {'alias':'x'})
    with running(tmp_path/'hub') as (hub, server):
        c = HubClient(server.url)
        assert hub.session('s1')['alias'] == 'BO｜Rollout'
        c.request('POST', '/api/v1/sessions/s1/display', {'hidden':False})
        assert c.request('GET', '/api/v1/sessions?view=summary')['items'][0]['display_note'] == '脚本选点'


def test_terminal_summary_refreshes_only_on_new_heartbeat(tmp_path):
    with running(tmp_path/'hub') as (hub, server):
        root = register(HubClient(server.url), tmp_path)
        path = root/'hub-status.json'
        now = time.time()
        path.write_text(json.dumps({'state':'failed', 'updated_at':now}))
        monitor.collect(hub)
        path.unlink()
        monitor.collect(hub)
        assert hub.session('s1')['summary']['hub-status.json']['state'] == 'failed'
        path.write_text(json.dumps({'state':'running', 'updated_at':now+1, 'round':2}))
        monitor.collect(hub)
        assert hub.session('s1')['summary']['hub-status.json']['state'] == 'running'
