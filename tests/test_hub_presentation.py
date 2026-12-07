import gzip
import json
from unittest.mock import patch
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import pytest

from test_hub import hub, register, submit, spec


def test_metadata_does_not_load_resources_and_pages(hub):
    service,c,root=hub
    register(c,root)
    for n in range(6):
        submit(c,f'x{n}',candidate=spec(n+1))
    with patch.object(service,'get',side_effect=AssertionError('full resource read')):
        page=c.request('GET','/api/v1/requests?view=summary&limit=2')
        assert page['total']==6 and len(page['items'])==2
        assert not {'spec','sequence','result','attempts','provenance'} & page['items'][0].keys()
        second=c.request('GET','/api/v1/requests?view=summary&limit=2&cursor='+page['next_cursor'])
        assert not {r['experiment_id'] for r in page['items']} & {r['experiment_id'] for r in second['items']}
        overview=c.request('GET','/api/v1/overview')
        assert overview['pending_selection']==6
        todos=c.request('GET','/api/v1/admin/todos?view=summary')
        assert todos['request_count']==6 and 'items' not in todos['groups'][0]
    assert c.request('GET','/api/v1/requests/x0')['spec']['sequence']


def test_group_preview_freezes_membership_and_replays(hub):
    service,c,root=hub
    register(c,root)
    submit(c,'first')
    groups=c.request('GET','/api/v1/admin/todos?view=summary')['groups']
    body={'batch_id':'fixed','groups':[groups[0]['key']],'dedup':False,'plate96':True}
    preview=c.request('POST','/api/v1/handoffs/preview-summary',body)
    assert preview['items'][0]['sample_count']==1
    assert 'manifest' not in preview['items'][0]
    submit(c,'later')
    committed=c.request('POST','/api/v1/handoffs/export-summary',{**body,'preview_token':preview['preview_token']})
    assert committed['items'][0]['sample_count']==1
    assert c.request('GET','/api/v1/admin/todos?view=summary')['request_count']==1
    assert c.request('POST','/api/v1/handoffs/export-summary',{**body,'preview_token':preview['preview_token']})==committed
    with pytest.raises(ValueError,match='selection changed'):
        c.request('POST','/api/v1/handoffs/export-summary',{**body,'dedup':True,'preview_token':preview['preview_token']})
    batch=c.request('GET','/api/v1/batches?view=summary')['items'][0]
    assert batch['sample_count']==1 and 'manifest' not in batch


def test_compression_and_authenticated_conditionals(hub):
    _,c,root=hub
    register(c,root)
    with urlopen(Request(c.url+'/app.js',headers={'Accept-Encoding':'gzip'})) as r:
        assert r.headers['Content-Encoding']=='gzip'
        assert b'view=summary' in gzip.decompress(r.read())
    with urlopen(c.url+'/api/v1/overview') as r:
        etag=r.headers['ETag']
    with pytest.raises(HTTPError) as err:
        urlopen(Request(c.url+'/api/v1/overview',headers={'If-None-Match':etag}))
    assert err.value.code==304


def test_ten_thousand_requests_have_bounded_metadata(hub):
    service,c,root=hub
    register(c,root)
    submit(c,'template')
    # Synthetic scale fixture only: no bypass of the live administrator workflow.
    with service.store.tx() as db:
        base=dict(db.execute('SELECT * FROM experiments WHERE experiment_id=?',('template',)).fetchone())
        binding=dict(db.execute('SELECT * FROM hub_bindings WHERE experiment_id=?',('template',)).fetchone())
        columns=list(base)
        records=[]
        links=[]
        for i in range(1,10001):
            record={**base,'experiment_id':f'fixture-{i}','seq':base['seq']+i,'state':'SUCCEEDED'}
            records.append(tuple(record[k] for k in columns))
            links.append((record['experiment_id'],binding['session_id'],binding['body_digest'],binding['route']))
        db.executemany('INSERT INTO experiments('+','.join(columns)+') VALUES('+','.join('?' for _ in columns)+')',records)
        db.executemany('INSERT INTO hub_bindings(experiment_id,session_id,body_digest,route) VALUES(?,?,?,?)',links)
    with patch.object(service,'get',side_effect=AssertionError('full resource read')):
        data=c.request('GET','/api/v1/requests?view=summary')
        assert data['total']==10001 and len(data['items'])==50
        assert len(json.dumps(data).encode())<50000
        assert len(json.dumps(c.request('GET','/api/v1/overview')).encode())<20000
