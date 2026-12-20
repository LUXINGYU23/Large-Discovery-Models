"""Historical results remain queryable without a live runner or writable source."""
import hashlib
import json
from pathlib import Path

import pytest

from ldm_tts.hub import comparison, monitor, sources
from ldm_tts.hub.__main__ import main
from ldm_tts.hub.client import HubClient
from ldm_tts.hub.server import running
from ldm_tts.hub.service import preset
from tests.test_hub import register, submit, settled


def make_history(root):
    with running(root/'history', token='test') as (hub,server):
        c=HubClient(server.url,'test')
        run=register(c,root,'s1')
        c.request('POST','/api/v1/routes/apply',{**preset('mock'),'mock_enabled':True})
        submit(c,'a');submit(c,'c',compute=True)
        settled(c,'a');settled(c,'c')
        (run/'hub-status.json').write_text(json.dumps(dict(state='completed',updated_at=1)))
        monitor.collect(hub)
    (run/'hub-status.json').unlink();run.rmdir()
    return root/'history/hub.sqlite3'


def test_cli_federation_readonly_restart_and_missing_source(tmp_path,capsys):
    path=make_history(tmp_path)
    before=hashlib.sha256(path.read_bytes()).hexdigest()
    with running(tmp_path/'main',token='test') as (hub,server):
        c=HubClient(server.url,'test')
        assert main(['--url',server.url,'sources','link','history','--db',str(path),'--session','s1'])==0
        assert main(['--url',server.url,'sources','link','history','--db',str(path),'--session','s1'])==0
        assert len(sources.records(hub))==1
        register(c,tmp_path,'s1')  # same session ID in two DBs is safe
        sessions=c.request('GET','/api/v1/sessions?view=summary')['items']
        linked=next(s for s in sessions if s['id']=='history::s1')
        assert linked['state']=='completed' and not linked['stale'] and linked['consumed'] is None
        c.request('PUT','/api/v1/sessions/history%3A%3As1/display',{'alias':'Historical control'})
        assert hub.session('history::s1')['display_name']=='Historical control'
        assert next(s for s in hub.sessions() if s['id']=='history::s1')['alias']=='Historical control'
        monitor.collect(hub)
        records=c.request('GET','/api/v1/requests')['items']
        assert len(records)==2 and all(r['read_only'] for r in records)
        assert all(r['workflow']['consumption']=='unknown' for r in records)
        paged=c.request('GET','/api/v1/requests?view=summary&session_id=history%3A%3As1&limit=1')
        assert paged['total']==2 and len(paged['items'])==1
        rest=c.request('GET','/api/v1/requests?view=summary&session_id=history%3A%3As1&limit=1&cursor='+paged['next_cursor'])
        assert rest['items'][0]['experiment_id']!=paged['items'][0]['experiment_id']
        assert c.request('GET','/api/v1/requests/history%3A%3Aa')['state']=='SUCCEEDED'
        assert len(comparison.rounds(hub,['history::s1'])['groups'][0]['measurements'])==1
        assert hub.store.row('SELECT count(*) AS n FROM experiments')['n']==0
        assert hub.store.row('SELECT count(*) AS n FROM hub_jobs')['n']==0
        with pytest.raises(ValueError,match='read-only'):
            submit(c,'new','history::s1')
        with pytest.raises(ValueError):
            c.request('PUT','/api/v1/sources/alias',{'db':str(path)})
    assert hashlib.sha256(path.read_bytes()).hexdigest()==before
    with running(tmp_path/'main',token='test') as (hub,server):
        c=HubClient(server.url,'test')
        assert c.request('GET','/api/v1/sources/history')['available']
        absent=path.with_suffix('.moved');path.rename(absent)
        assert not c.request('GET','/api/v1/sources/history')['available']
        assert hub.session('history::s1')['summary']['hub-status.json']['state']=='source_unavailable'
        with pytest.raises(ValueError,match='503'):
            c.request('GET','/api/v1/comparisons')
        c.request('POST','/api/v1/sources/history/unlink',{})
        assert sources.records(hub)==[] and absent.exists()


def test_validation_and_all_sessions(tmp_path):
    path=make_history(tmp_path)
    with running(tmp_path/'main',token='test') as (hub,server):
        with pytest.raises(ValueError,match='absolute'):
            sources.link(hub,'bad',{'db':'relative.db'})
        with pytest.raises(ValueError,match='itself'):
            sources.link(hub,'bad',{'db':str(hub.data_dir/'hub.sqlite3')})
        with pytest.raises(Exception,match='Session not found'):
            sources.link(hub,'bad',{'db':str(path),'sessions':['wrong']})
        sources.link(hub,'all',{'db':str(path),'state':'completed'})
        assert len(sources.sessions(hub))==1
        assert sources.sessions(hub)[0]['summary']['hub-status.json']['state_evidence']=='operator-declared'
        sources.unlink(hub,'all')


def test_terminal_evidence_survives_removed_run_dir(tmp_path):
    with running(tmp_path/'main',token='test') as (hub,server):
        c=HubClient(server.url,'test');root=register(c,tmp_path)
        (root/'hub-status.json').write_text(json.dumps(dict(state='completed',ingested_ids=['a'],method='sequence_bo')))
        monitor.collect(hub)
        (root/'hub-status.json').unlink();root.rmdir()
        monitor.collect(hub)
        assert hub.session('s1')['summary']['hub-status.json']['state']=='completed'
        assert hub.session('s1')['summary']['ingested_ids']==['a']


def test_comparison_uses_protocol_fingerprint_not_location():
    from tests.test_hub_comparison import row,query
    a=row('a',config={'profile':'/old/x.json','fingerprint':'sha256:same','threshold':1})
    b=row('b',session='agent',config={'profile':'/new/y.json','fingerprint':'sha256:same','threshold':1})
    assert query([a,b])['groups'][0]['facet_id']==query([a,b])['groups'][1]['facet_id']
    b['provenance']['config']['threshold']=2
    assert query([a,b])['groups'][0]['facet_id']!=query([a,b])['groups'][1]['facet_id']
