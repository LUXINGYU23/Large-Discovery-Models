"""Read-only federation of compatible Hub databases. Never starts an executor."""
from .tracking import includes, restrict
import json
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from experiment_service.service import Problem, canonical
from experiment_service.store import Store, SCHEMA_VERSION

TERMINAL = {'completed', 'stopped', 'failed'}


class Reader:
    def __init__(self, path, adapter):
        path = Path(path)
        if not path.is_file():
            raise ValueError(f'Source database unavailable: {path}')
        self.db = sqlite3.connect(path.as_uri()+'?mode=ro', uri=True, timeout=2)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        self.store, self.adapter = self, adapter
        try:
            self.db.execute('BEGIN')  # coherent public snapshot, including WAL
            version = self.row("SELECT value FROM meta WHERE key='schema_version'")
            if not version or version['value'] != SCHEMA_VERSION:
                raise ValueError('Unsupported Experiment Service schema version')
            for table in ('experiments', 'hub_sessions', 'hub_bindings', 'hub_receipts',
                          'hub_links', 'hub_samples', 'hub_batches', 'attempts', 'artifacts'):
                self.db.execute(f'SELECT * FROM {table} LIMIT 0')
        except Exception:
            self.db.close()
            raise

    def rows(self, sql, args=()):
        return [dict(r) for r in self.db.execute(sql, args)]

    def row(self, sql, args=()):
        rows = self.rows(sql, args)
        return rows[0] if rows else None

    def session(self, sid):
        row = self.row('SELECT * FROM hub_sessions WHERE id=?', (sid,))
        if row is None:
            raise ValueError(f'Session not found in source: {sid}')
        return {**row, 'config': json.loads(row['config']), 'summary': json.loads(row['summary'])}

    def request(self, eid):
        from .workflow import describe
        row = self.row('SELECT * FROM experiments WHERE experiment_id=?', (eid,))
        binding = self.row('SELECT * FROM hub_bindings WHERE experiment_id=?', (eid,))
        if not row or not binding:
            raise ValueError(f'Request not found in source: {eid}')
        item = Store.resource(self, row)
        route = {**json.loads(binding['route']), 'execution_id': binding['job_id'],
                 'cache_hit': bool(binding['cache_hit'])}
        result = item.get('result') or {}
        item.update(session_id=binding['session_id'], provenance=(result.get('receipt') or {}).get(
            'details', {}).get('hub', result.get('provenance', route)))
        item['workflow'] = describe(self, item)
        # Artifact file routes belong to the source service, never the active executor.
        item['artifacts'] = [{k:v for k,v in a.items() if k != 'href'} for a in item['artifacts']]
        return item


@contextmanager
def reader(hub, source):
    try:
        r = Reader(source['db_path'], hub.adapter)
    except (sqlite3.Error, OSError, ValueError) as exc:
        raise Problem(503, f"Source {source['id']} unavailable: {exc}") from exc
    try:
        yield r
    except (sqlite3.Error, OSError, ValueError) as exc:
        raise Problem(503, f"Source {source['id']} unavailable: {exc}") from exc
    finally:
        r.db.close()


def records(hub):
    return [{**r, 'sessions': json.loads(r['sessions']), 'snapshot': json.loads(r['snapshot'])}
            for r in hub.store.rows('SELECT * FROM hub_sources ORDER BY id')]


def get(hub, name):
    for r in records(hub):
        if r['id'] == name:
            return r
    raise Problem(404, 'Source not found')


def selected(r, source):
    ids = source['sessions'] or [row['id'] for row in r.rows('SELECT id FROM hub_sessions ORDER BY created_at')]
    return [r.session(sid) for sid in ids]


def link(hub, name, body):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', name):
        raise ValueError('Source name must contain letters, digits, _ or -')
    path = Path(body['db']).expanduser()
    if not path.is_absolute():
        raise ValueError('Use an absolute database path on the Hub server')
    path = path.resolve()
    if path == (hub.data_dir/'hub.sqlite3').resolve():
        raise ValueError('Cannot link this Hub to itself')
    ids = body.get('sessions', [])
    if not isinstance(ids, list) or any(not isinstance(s, str) for s in ids):
        raise ValueError('sessions must be a list of IDs')
    state = body.get('state')
    if state is not None and state not in TERMINAL:
        raise ValueError('Declared historical state must be completed, stopped or failed')
    source = dict(id=name, db_path=str(path), sessions=sorted(set(ids)), state=state)
    with reader(hub, source) as r:
        snapshot = selected(r, source)
    with hub.store.tx() as db:
        old = db.execute('SELECT * FROM hub_sources WHERE id=? OR db_path=?', (name, str(path))).fetchone()
        if old:
            if any(old[k] != v for k,v in dict(id=name,db_path=str(path),sessions=canonical(source['sessions']),state=state).items()):
                raise Problem(409, 'Source identity already registered; unlink before changing it')
        else:
            db.execute('INSERT INTO hub_sources(id,db_path,sessions,state,created_at,snapshot) VALUES(?,?,?,?,?,?)',
                       (name,str(path),canonical(source['sessions']),state,time.time(),canonical(snapshot)))
    return show(hub, name)


def show(hub, name):
    source = get(hub, name)
    out = {k:v for k,v in source.items() if k != 'snapshot'}
    try:
        with reader(hub, source) as r:
            out.update(available=True, session_ids=[s['id'] for s in selected(r,source)])
    except Problem as exc:
        out.update(available=False,error=str(exc),session_ids=[s['id'] for s in source['snapshot']])
    return out


def unlink(hub, name):
    get(hub,name)
    with hub.store.tx() as db:
        db.execute('DELETE FROM hub_sources WHERE id=?',(name,))
    return dict(id=name,unlinked=True,source_unchanged=True)


def qualify(source, value):
    return source['id']+'::'+value


def sessions(hub, *, tracked_only=True):
    items=[]
    for source in records(hub):
        tracked = getattr(hub, "tracked_sessions", None)
        if tracked_only and tracked is not None and not any(s.startswith(source["id"]+"::") for s in tracked):
            continue
        error=None
        try:
            with reader(hub,source) as r:
                rows=selected(r,source)
        except Problem as exc:
            rows=source['snapshot'];error=str(exc)
        for row in rows:
            if tracked_only and not includes(hub, qualify(source, row["id"])):
                continue
            summary=dict(row['summary'])
            heart=dict(summary.get('hub-status.json',{}))
            if source['state']:
                heart.update(state=source['state'],state_evidence='operator-declared')
            if heart.get('state') in TERMINAL:
                summary['stale']=False
            elif not heart.get('state'):
                heart['state']='history_unknown'
            if error:
                heart['state']='source_unavailable'
                summary.update(source_error=error,stale=False)
            summary['hub-status.json']=heart
            if 'ingested_ids' in summary:
                summary['ingested_ids']=[qualify(source,e) for e in summary['ingested_ids']]
            items.append({**row,'id':qualify(source,row['id']),'origin_session_id':row['id'],
                          'source_id':source['id'],'read_only':True,'summary':summary,
                          'config':{**row['config'],'managed':False,'read_only':True}})
    return items


def requests(hub, session_id=None):
    items=[]
    for source in records(hub):
        tracked = getattr(hub, "tracked_sessions", None)
        if tracked is not None and not any(s.startswith(source["id"]+"::") for s in tracked):
            continue
        if session_id is not None and not session_id.startswith(source['id']+'::'):
            continue
        with reader(hub,source) as r:
            ids=[s['id'] for s in selected(r,source)]
            for sid in ids:
                if not includes(hub, qualify(source,sid)):
                    continue
                if session_id is not None and qualify(source,sid)!=session_id:
                    continue
                for row in r.rows('SELECT e.experiment_id FROM experiments e JOIN hub_bindings b USING(experiment_id) WHERE b.session_id=? ORDER BY e.seq',(sid,)):
                    items.append(namespaced(source,r.request(row['experiment_id'])))
    return items


def namespaced(source,item):
    return {**item,'experiment_id':qualify(source,item['experiment_id']),
            'session_id':qualify(source,item['session_id']),'origin_experiment_id':item['experiment_id'],
            'source_id':source['id'],'read_only':True}


def detail(hub,eid):
    name,original=eid.split('::',1)
    source=get(hub,name)
    with reader(hub,source) as r:
        item=r.request(original)
        if source['sessions'] and item['session_id'] not in source['sessions']:
            raise Problem(404,'Request outside linked sessions')
        return namespaced(source,item)


def summary_requests(hub,q):
    """Union bounded SQL metadata, not full receipts, then paginate across sources."""
    from .presentation import BASE,COLUMNS,filters
    all_rows=[]
    local_q={k:v for k,v in q.items() if k not in {'limit','cursor'}}
    where,args=filters(local_q)
    where,args=restrict(hub,where,args)
    all_rows.extend(hub.store.rows(BASE+f'SELECT {COLUMNS} FROM listing WHERE {where}',args))
    for source in records(hub):
        tracked = getattr(hub, "tracked_sessions", None)
        if tracked is not None and not any(s.startswith(source["id"]+"::") for s in tracked):
            continue
        sid=q.get('session_id')
        if sid and not sid.startswith(source['id']+'::'):
            continue
        with reader(hub,source) as r:
            sq=dict(local_q)
            if sid:sq['session_id']=sid.split('::',1)[1]
            where,args=filters(sq)
            where,args=restrict(hub,where,args,prefix=source["id"]+"::")
            allowed=[s['id'] for s in selected(r,source)]
            for row in r.rows(BASE+f'SELECT {COLUMNS} FROM listing WHERE {where}',args):
                if row['session_id'] in allowed:
                    all_rows.append(namespaced(source,row))
    all_rows.sort(key=lambda r:(r['accepted_at'],r['experiment_id']))
    start=max(0,int(q.get('cursor') or 0));limit=min(100,max(1,int(q.get('limit',50))))
    return {'items':all_rows[start:start+limit],'total':len(all_rows),
            'next_cursor':str(start+limit) if start+limit<len(all_rows) else None}
