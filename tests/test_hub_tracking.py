import json

import pytest

from ldm_tts.hub import monitor
from ldm_tts.hub.client import HubClient
from ldm_tts.hub.server import running
from ldm_tts.hub.tracking import normalize
from tests.test_hub import register, submit


def test_startup_scope_limits_collection_and_queries_without_hiding(tmp_path):
    data = tmp_path/'hub'
    with running(data, tracked_sessions=['current']) as (hub, server):
        c = HubClient(server.url)
        for sid in ('old', 'current'):
            root = register(c, tmp_path, sid)
            (root/'hub-status.json').write_text(json.dumps({'state':'running','round':2}))
            submit(c, sid+'-request', sid=sid)
        monitor.collect(hub)
        assert hub.session('old')['summary'] == {}
        assert hub.session('current')['summary']['hub-status.json']['round'] == 2
        assert not hub.session('old')['hidden']
        for query in ('', '?view=summary', '?view=summary&include_hidden=1'):
            assert [s['id'] for s in c.request('GET','/api/v1/sessions'+query)['items']] == ['current']
        assert c.request('GET','/api/v1/health')['tracking'] == {'mode':'selected','session_ids':['current']}
        for query in ('', '?view=summary'):
            rows = c.request('GET','/api/v1/requests'+query)['items']
            assert [r['session_id'] for r in rows] == ['current']
        assert c.request('GET','/api/v1/requests?view=summary&session_id=old')['total'] == 0
        overview = c.request('GET','/api/v1/overview')
        assert sum(overview['states'].values()) == 1
        assert c.request('GET','/api/v1/batches?view=summary')['total'] == 0
        assert c.request('GET','/api/v1/tool-requests')['total'] == 0
        for sid in ('old','current'):
            c.request('POST','/api/v1/export',{'batch_id':sid+'-batch',
                      'experiment_ids':[sid+'-request'],'dedup':False,'plate96':True})
        for query in ('','?view=summary'):
            assert [b['id'] for b in c.request('GET','/api/v1/batches'+query)['items']] == ['current-batch']
        assert c.request('GET','/api/v1/overview')['batches'] == 1
        assert c.request('GET','/api/v1/admin/todos')['pending_send_count'] == 1
        groups = c.request('GET','/api/v1/comparisons?include_hidden=1')['groups']
        assert all(g['session_id'] == 'current' for g in groups)
        # Tracking is not a scheduling/access restriction: old requests remain addressable.
        assert c.request('GET','/api/v1/requests/old-request')['session_id'] == 'old'
    with running(data) as (hub, server):
        assert {s['id'] for s in hub.sessions()} == {'old','current'}
        assert not hub.session('old')['hidden']
    with running(data, tracked_sessions=[]) as (hub, server):
        assert hub.sessions() == []


@pytest.mark.parametrize('value', ['s1', [''], [None]])
def test_invalid_startup_scope(value):
    with pytest.raises(ValueError):
        normalize(value)


def test_linked_scope(tmp_path):
    with running(tmp_path/'source') as (hub, server):
        c = HubClient(server.url)
        for sid in ('keep','skip'):
            register(c,tmp_path,sid)
            submit(c,sid+'-request',sid=sid)
    with running(tmp_path/'reader', tracked_sessions=['history::keep']) as (hub, server):
        c = HubClient(server.url)
        c.request('PUT','/api/v1/sources/history',{'db':str(tmp_path/'source'/'hub.sqlite3')})
        assert [s['id'] for s in hub.sessions()] == ['history::keep']
        assert hub.session('history::skip')['id'] == 'history::skip'
        for query in ('','?view=summary'):
            assert [r['session_id'] for r in c.request('GET','/api/v1/requests'+query)['items']] == ['history::keep']


def test_tool_scope_and_shared_execution(tmp_path):
    from tests.test_hub_tool_requests import configure_routes, register as tool_register, body, candidate, finished
    with running(tmp_path/'hub', tracked_sessions=['current']) as (_, server):
        c = HubClient(server.url)
        configure_routes(c, tmp_path/'old')  # Registers the untracked session "test".
        tool_register(c, tmp_path/'current', 'current')
        for sid in ('test','current'):
            for index in range(2):
                rid = f'{sid}-{index}'
                c.request('PUT','/api/v1/tool-requests/'+rid,
                          body('predict_complex',{'candidates':[candidate()]},sid=sid))
                assert finished(c,rid)['jobs'][0]['status'] == 'completed'
        page = c.request('GET','/api/v1/tool-requests?limit=1')
        assert page['total'] == 2 and page['items'][0]['session_id'] == 'current'
        second = c.request('GET','/api/v1/tool-requests?limit=1&cursor='+page['next_cursor'])
        assert second['items'][0]['session_id'] == 'current'
        assert c.request('GET','/api/v1/tool-requests?session_id=test')['total'] == 0
