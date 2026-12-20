"""Bounded dashboard projections. Full experiment resources are never list payloads."""
import json
import secrets
from .tracking import restrict, batch_scope

from experiment_service.service import Problem, canonical, digest

# Extract only displayed metadata; do not deserialize sequences, results or attempts.
BASE = """WITH metadata AS (
 SELECT e.seq,e.experiment_id,b.session_id,e.kind,e.state AS engine_state,e.accepted_at,
 json_extract(e.spec,'$.candidate_id') AS candidate_id,
 json_extract(e.spec,'$.round') AS round,
 json_extract(e.spec,'$.target_construct_id') AS target,
 json_extract(e.spec,'$.conditions') AS conditions,
 coalesce(json_extract(e.spec,'$.assay'),json_extract(e.spec,'$.evaluation'),'compute.score') AS evaluation,
 coalesce(json_extract(b.route,'$.delivery'),CASE WHEN json_extract(b.route,'$.provider') LIKE 'manual.%' THEN 'manual' ELSE 'automatic' END) AS delivery,
 coalesce(json_extract(b.route,'$.destination'),json_extract(b.route,'$.provider')) AS destination,
 json_extract(b.route,'$.is_mock') AS is_mock,
 ba.id AS batch_id,ba.sent_at,b.job_id,r.received_at,
 CASE WHEN EXISTS(SELECT 1 FROM json_each(s.summary,'$.ingested_ids') WHERE value=e.experiment_id) THEN 'consumed'
 WHEN (e.state='SUCCEEDED' OR r.received_at IS NOT NULL) AND e.kind!='minibinder.compute'
 AND json_extract(s.summary,'$.stale')=0 AND json_type(s.summary,'$.ingested_ids')='array' THEN 'not_consumed' ELSE 'unknown' END AS consumption
 FROM experiments e JOIN hub_bindings b USING(experiment_id)
 JOIN hub_sessions s ON s.id=b.session_id
 LEFT JOIN hub_links l ON l.experiment_id=e.experiment_id
 LEFT JOIN hub_samples sa ON sa.id=l.sample_id
 LEFT JOIN hub_batches ba ON ba.id=sa.batch_id
 LEFT JOIN hub_receipts r ON r.experiment_id=e.experiment_id
), states AS (
 SELECT *,CASE WHEN engine_state='SUCCEEDED' OR received_at IS NOT NULL THEN 'feedback_received'
 WHEN engine_state='FAILED' THEN 'failed' WHEN engine_state='CANCELED' THEN 'canceled'
 WHEN delivery='manual' THEN CASE WHEN sent_at IS NOT NULL THEN 'awaiting_feedback' ELSE 'pending_handoff' END
 WHEN engine_state='RUNNING' THEN CASE WHEN job_id IS NOT NULL THEN 'awaiting_feedback' ELSE 'dispatching' END
 ELSE 'pending_handoff' END AS state FROM metadata
), listing AS (
 SELECT *,CASE WHEN state IN ('feedback_received','failed','canceled') THEN NULL
 WHEN delivery='manual' THEN CASE WHEN sent_at IS NOT NULL THEN 'downstream_return' WHEN batch_id IS NOT NULL THEN 'administrator_send' ELSE 'administrator_selection' END
 WHEN state='awaiting_feedback' THEN 'downstream_return' WHEN state='dispatching' THEN 'dispatch_confirmation' ELSE 'automatic_dispatch' END AS waiting_for
 FROM states
) """
COLUMNS = 'seq,experiment_id,session_id,candidate_id,round,target,evaluation,delivery,destination,state,waiting_for,batch_id,consumption,is_mock,accepted_at'
GROUP_COLUMNS = 'session_id,round,evaluation,target,conditions,destination'


def filters(q):
    clauses, params = [], []
    for key in ('session_id', 'state', 'delivery', 'evaluation', 'destination', 'waiting_for'):
        if q.get(key):
            clauses.append(f'{key}=?')
            params.append(q[key])
    if q.get('search'):
        clauses.append("instr(lower(session_id||' '||candidate_id||' '||destination||' '||evaluation),lower(?))>0")
        params.append(q['search'])
    if q.get('group'):
        try:
            group = json.loads(q['group'])
        except (ValueError, TypeError):
            raise ValueError('invalid group') from None
        if not isinstance(group, list) or len(group) != 6:
            raise ValueError('invalid group')
        for key, value in zip(GROUP_COLUMNS.split(','), group):
            clauses.append(f'{key} IS ?')
            params.append(value)
    return (' AND '.join(clauses) or '1'), params


def requests(hub, q):
    from . import sources
    if sources.records(hub):
        return sources.summary_requests(hub,q)
    where, args = filters(q)
    where, args = restrict(hub, where, args)
    limit = min(100, max(1, int(q.get('limit', 50))))
    cursor = max(0, int(q.get('cursor') or 0))
    with hub.store.lock:
        total = hub.store.row(BASE+f'SELECT count(*) AS n FROM listing WHERE {where}', args)['n']
        rows = hub.store.rows(BASE+f'SELECT {COLUMNS} FROM listing WHERE {where} AND seq>? ORDER BY seq LIMIT ?', (*args, cursor, limit+1))
    more = len(rows) > limit
    return {'items': rows[:limit], 'total': total, 'next_cursor': str(rows[limit-1]['seq']) if more else None}


def sessions(hub, *, include_hidden=False):
    items = []
    for row in hub.sessions():
        if row.get('hidden') and not include_hidden:
            continue
        summary, config = row['summary'], row['config']
        heart = summary.get('hub-status.json', {})
        items.append({**{k:row.get(k) for k in ('alias','display_name','display_note','hidden')}, 'id': row['id'], 'method': row['method'], 'managed': bool(config.get('managed')),
                      'state': heart.get('state', config.get('launch_state', 'registered')),
                      'round': heart.get('round'), 'pending': heart.get('pending'),
                      'budget': heart.get('budget'), 'stale': summary.get('stale', True),
                      'read_only':row.get('read_only',False),'source_id':row.get('source_id'),
                        'source_error':summary.get('source_error'), 'lineage': config.get('lineage'),
                        'assay_backend':config.get('assay_backend'),
                      'consumed': len(summary['ingested_ids']) if 'ingested_ids' in summary else None})
    return items


def batches(hub, q=None):
    q = q or {}
    limit, cursor = min(100, max(1, int(q.get('limit', 50)))), max(0, int(q.get('cursor') or 0))
    scope, args = batch_scope(hub)
    where = 'WHERE '+scope+(' AND b.sent_at IS NULL' if q.get('pending') else '')
    rows = hub.store.rows(f'''SELECT b.id,b.created_at,b.sent_at,
      json_extract(b.manifest,'$.destination') AS destination,
      count(s.id) AS sample_count,count(s.receipt) AS received,sum(s.is_mock) AS mock_returns
      FROM hub_batches b LEFT JOIN hub_samples s ON s.batch_id=b.id {where}
      GROUP BY b.id ORDER BY b.created_at DESC,b.id LIMIT ? OFFSET ?''', (*args,limit+1,cursor))
    total = hub.store.row('SELECT count(*) AS n FROM hub_batches b '+where,args)['n']
    return {'items': rows[:limit], 'total': total, 'next_cursor': str(cursor+limit) if len(rows)>limit else None}


def todos(hub, q=None):
    q = q or {}
    cursor, limit = max(0,int(q.get('cursor') or 0)), min(100,max(1,int(q.get('limit',50))))
    where = "waiting_for='administrator_selection'"
    args = []
    if q.get('search'):
        where += " AND instr(lower(session_id||' '||evaluation||' '||target||' '||destination),lower(?))>0"
        args.append(q['search'])
    where, args = restrict(hub, where, args)
    grouped = f'SELECT {GROUP_COLUMNS},count(*) AS count FROM listing WHERE {where} GROUP BY {GROUP_COLUMNS}'
    with hub.store.lock:
        total = hub.store.row(BASE+f'SELECT count(*) AS n,coalesce(sum(count),0) AS requests FROM ({grouped})',args)
        groups = hub.store.rows(BASE+grouped+' ORDER BY session_id,round,evaluation,target,conditions,destination LIMIT ? OFFSET ?',(*args,limit+1,cursor))
    for group in groups:
        group['key'] = canonical([group[k] for k in GROUP_COLUMNS.split(',')])
        group['id'] = digest(group['key'])
        group['conditions'] = json.loads(group['conditions']) if group['conditions'] else None
    return {'groups': groups[:limit], 'total':total['n'], 'request_count':total['requests'],
            'next_cursor':str(cursor+limit) if len(groups)>limit else None}


def overview(hub):
    scope, args = restrict(hub, '1', ())
    counts = hub.store.rows(BASE+f'SELECT state,count(*) AS n FROM listing WHERE {scope} GROUP BY state', args)
    bs, ba = batch_scope(hub)
    return {'sessions': sessions(hub), 'tracking': hub.health()['tracking'], 'states': {r['state']:r['n'] for r in counts},
            'batches':hub.store.row(f'SELECT count(*) AS n FROM hub_batches b WHERE {bs}',ba)['n'],
            'pending_send':hub.store.row(f'SELECT count(*) AS n FROM hub_batches b WHERE {bs} AND sent_at IS NULL',ba)['n'],
            'pending_selection':hub.store.row(BASE+f"SELECT count(*) AS n FROM listing WHERE {scope} AND waiting_for='administrator_selection'",args)['n']}



def handoff(hub, body, *, commit=False):
    """Freeze group membership at preview; returning only counts never transfers sequences."""
    from .handoff import export_grouped
    from ldm_tts.engine.run_store import atomic_json_write
    with hub.admission_lock:
        if commit:
            token = body.get('preview_token','')
            if not isinstance(token,str) or len(token)!=48 or any(c not in '0123456789abcdef' for c in token):
                raise ValueError('preview required')
            path = hub.data_dir/'previews'/f'{token}.json'
            if not path.is_file():
                raise ValueError('preview not found; preview again')
            frozen = json.loads(path.read_text())
            if frozen['selection'] != {k:v for k,v in body.items() if k!='preview_token'}:
                raise ValueError('selection changed; preview again')
            result = export_grouped(hub, frozen['resolved'])
        else:
            ids = set(body.get('experiment_ids',[]))
            for group in body.get('groups',[]):
                where,args = filters({'group':group,'waiting_for':'administrator_selection'})
                ids.update(r['experiment_id'] for r in hub.store.rows(BASE+f'SELECT experiment_id FROM listing WHERE {where}',args))
            ids.difference_update(body.get('excluded_ids',[]))
            resolved = {k:body[k] for k in ('batch_id','dedup','plate96') if k in body}
            resolved['experiment_ids'] = sorted(ids)
            result = export_grouped(hub,resolved,preview=True)
            token = secrets.token_hex(24)
            atomic_json_write(hub.data_dir/'previews'/f'{token}.json',{'selection':body,'resolved':resolved})
        return {'preview_token':token,'items':[{'id':b['id'],'destination':b['manifest']['destination'],
            'request_count':b['manifest']['request_count'],'sample_count':b['sample_count'],
            'warning_count':len(b['manifest'].get('warnings',[])),
            'plate_count':len({s['plate_id'] for s in b['manifest']['samples'] if s.get('plate_id')})} for b in result['items']]}
