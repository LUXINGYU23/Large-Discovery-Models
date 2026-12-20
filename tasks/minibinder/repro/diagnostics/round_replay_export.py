"""Read-only public checkpoint exporter. Never reads oracle files or agent text.

Run on the data host; output is an allowlisted, standalone replay inventory.
"""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import sqlite3

TARGET='il7ra-7opb-public-benchmark-v1'
ASSAYS={'compute.score':0,'supernatant_binding':1,'purified_affinity':2}


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def protocol(provider, conditions=None):
    config={k:v for k,v in (provider.get('config') or {}).items() if k!='profile'}
    return dict(provider=provider.get('provider'),version=provider.get('provider_version'),
                config=config,conditions=conditions)


def scan_dirs(root):
    for folder,dirs,files in os.walk(root):
        depth=len(Path(folder).relative_to(root).parts)
        dirs[:]=[d for d in dirs if depth<4 and d not in {
            'oracle','artifacts','cache','checkpoints','research','research-agent','research-decisions',
            'workspace','provider','.git','code','node_modules','test-fix-tmp'}
            and not d.startswith(('test-','tmp-','.'))]
        yield Path(folder),set(files)


def load_hub(db):
    con=sqlite3.connect('file:'+str(db)+'?mode=ro',uri=True)
    try:
        for eid,spec,result,sid,route,state in con.execute(
            'select e.experiment_id,e.spec,e.result,b.session_id,b.route,e.state '
            'from experiments e join hub_bindings b using(experiment_id)'):
            s=json.loads(spec);r=json.loads(result or '{}');pv=json.loads(route)
            if s.get('target_construct_id')!=TARGET or not s.get('sequence'):continue
            assay=s.get('assay') or s.get('evaluation') or ('compute.score' if r.get('compute_score') is not None else None)
            if assay not in ASSAYS:continue
            receipt=r.get('receipt') or {};pv=(receipt.get('details') or {}).get('hub',pv)
            yield dict(id=eid,session=sid,sequence=s['sequence'],round=s.get('round',0),
                candidate_id=s.get('candidate_id'),channel=ASSAYS[assay],
                outcome=receipt.get('outcome','valid' if state=='SUCCEEDED' and r.get('compute_score') is not None else 'unavailable'),
                measurement=receipt.get('measurement'),compute_score=r.get('compute_score'),
                protocol=protocol(pv,s.get('conditions')),state=state,
                repeat_id=s.get('repeat_id',s.get('replicate_id',0)),
                measurement_id=r.get('measurement_id') or receipt.get('measurement_id'))
    finally:con.close()


def object_json(root,node,name):
    sha=node['files'].get(name)
    if not sha:return None
    p=root/'checkpoints/objects'/sha;raw=p.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=sha:raise ValueError('checkpoint integrity mismatch')
    return json.loads(raw)


def public_observation(o):
    c=o.get('candidate',{}).get('payload',{});ev=o.get('evaluation',{});receipt=ev.get('metadata',{}).get('receipt',{})
    if c.get('target_construct_id')!=TARGET or receipt.get('assay') not in ASSAYS:return None
    return dict(id=o.get('experiment_id'),sequence=c['sequence'],round=c['round'],channel=ASSAYS[receipt['assay']],
                candidate_id=c.get('candidate_id'),outcome=receipt.get('outcome'),measurement=receipt.get('measurement'),
                compute_score=None,state='SUCCEEDED' if ev.get('status')=='succeeded' else 'FAILED',
                protocol=protocol(receipt.get('details',{}).get('hub',{}),c.get('conditions')))


def attach(rows,hub,session):
    result=[]
    for order,item in enumerate(rows):
        if not item.get('id') or item['id'] not in hub:raise ValueError('missing request/protocol provenance: '+str(item.get('id')))
        source=hub[item['id']]
        if item.get('sequence') and source['sequence']!=item['sequence']:raise ValueError('request sequence mismatch')
        result.append(dict(source,order=order,visible_to_session=session))
    return result


def checkpoint_episode(root,node,hub):
    sid=node['session_id'];number=node['round'];state=node.get('state',{})
    progress=object_json(root,node,'research-progress.json')
    if progress is not None:
        raw=[]
        for rr in progress['completed_rounds']+[progress['current']]:
            if not rr:continue
            raw.extend(dict(id=x['request_id'],sequence=x['sequence']) for x in rr.get('calls',[]))
            raw.extend(dict(id=x['request_id'],sequence=x['sequence']) for x in rr.get('wet',[]))
        train=attach(raw,hub,sid)
        frozen=progress['current']['pending_wet']['sequences']
        known=list(dict.fromkeys([*progress['sequences'],*[c['sequence'] for c in progress['current'].get('candidates',[])],*frozen]))
    else:
        train=[]
        for o in state.get('observations',[]):
            row=public_observation(o)
            if row is not None:
                row.update(order=len(train),visible_to_session=sid);train.append(row)
        tools=object_json(root,node,'hub-tools.json') or {}
        public=tools.get('public_job_results',{})
        sha=node['files'].get('agent-tools.jsonl');ordered=[]
        if sha:
            raw=(root/'checkpoints/objects'/sha).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=sha:raise ValueError('tool log integrity mismatch')
            for line in raw.decode().splitlines():
                call=json.loads(line)
                if call.get('tool') not in ('simulate_binding','simulation_status'):continue
                for j in call.get('result',{}).get('jobs',[]):
                    eid=j.get('job_id')
                    if j.get('compute_score') is not None and eid in public and eid not in ordered:ordered.append(eid)
        missing=[i for i,r in public.items() if r.get('compute_score') is not None and i not in ordered]
        train.extend(attach([dict(id=i) for i in ordered],hub,sid))
        # freeze_proposals drains accepted jobs into this immutable public cache.
        # The host knows these results, but their exact insertion order was not
        # retained by older sorted JSON writers. Do not invent a C32 prefix.
        for row in attach([dict(id=i) for i in missing],hub,sid):
            row['unordered_at_freeze']=True
            train.append(row)
        frozen=[x['sequence'] for x in state['frozen_candidates']]
        known=list(dict.fromkeys([x['sequence'] for x in tools.get('candidates',{}).values()]+frozen+[r['sequence'] for r in train]))
    channel=1 if number<=3 else 2
    eligible=[r for r in hub.values() if r['session']==sid and r['round']==number and r['channel']==channel]
    byseq=collections.defaultdict(list)
    for r in eligible:byseq[r['sequence']].append(r)
    test=[]
    for seq in frozen:
        matches=byseq.get(seq,[])
        if len(matches)!=1:raise ValueError('frozen sequence does not match exactly one public request')
        test.append(matches[0])
    return dict(session=sid,round=number,target_channel=channel,cutoff=node['created_at'],
                visibility_basis='immutable_wet_frozen_checkpoint',evidence=str(root/'checkpoints/nodes'/(node['id']+'.json')),
                frozen_sequences=frozen,known_sequences=known,train=train,test=test)


def event_episodes(root,hub):
    path=root/'bo-events.jsonl'
    if not path.exists():return []
    events=[json.loads(l) for l in path.read_text().splitlines()]
    freezes=[e for e in events if e.get('event')=='wet_submitted']
    state=json.loads((root/'sequence-bo-progress.json').read_text())
    completed={r['round']:r for r in state.get('completed_rounds',[])}
    result=[]
    for e in freezes:
        number=e['round'];rr=completed.get(number)
        if not rr or len(rr['wet'])!=e['count']:continue
        test=attach([dict(id=w['request_id'],sequence=w['sequence']) for w in rr['wet']],hub,'')
        sessions={r['session'] for r in test}
        if len(sessions)!=1:raise ValueError('ambiguous event session')
        sid=sessions.pop()
        prior=[x for x in events if x.get('event')=='request_completed' and x['time']<e['time']]
        train=attach([dict(id=x.get('id',x.get('request_id')),sequence=x['sequence']) for x in prior],hub,sid)
        # A later refit is explicit evidence that returned data entered the model.
        refits=[x for x in events if x.get('event')=='refit' and x['time']<e['time']]
        counts=collections.Counter(str(r['channel']) for r in train if r['outcome']=='valid')
        if not refits or any(refits[-1]['training_counts'].get(str(c),0)!=counts[str(c)] for c in range(3)):
            raise ValueError('completed requests not confirmed by pre-freeze refit')
        result.append(dict(session=sid,round=number,target_channel=1 if number<=3 else 2,cutoff=e['time'],
            visibility_basis='durable_wet_submitted_and_refit_log',evidence=str(path),
            frozen_sequences=[r['sequence'] for r in test],
            known_sequences=list(dict.fromkeys([r['sequence'] for r in train]+rr.get('support',[])+[r['sequence'] for r in test])),
            train=train,test=test))
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',required=True);p.add_argument('--hub',required=True);p.add_argument('--output',required=True)
    p.add_argument('--pool-only',action='store_true',help='Collect public records; sessions are provenance, not temporal evaluation cases.')
    args=p.parse_args();folders=list(scan_dirs(Path(args.runs)));hub={};audit=[]
    for db in [Path(args.hub)]+[r/'hub.sqlite3' for r,files in folders if 'hub.sqlite3' in files]:
        try:
            for row in load_hub(db):hub.setdefault(row['id'],row)
        except (sqlite3.Error,ValueError) as e:audit.append(dict(source=str(db),reason=str(e)))
    if args.pool_only:
        out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
        out.write_text(json.dumps(dict(version='public-measurement-pool-v1',measurements=list(hub.values()),exclusions=audit),indent=2))
        print(json.dumps(dict(public_records=len(hub),sessions=len({r['session'] for r in hub.values()}))))
        return
    sessions={r['session'] for r in hub.values()};episodes={}
    for root,files in folders:
        nodes=sorted((root/'checkpoints/nodes').glob('*wet_frozen*.json'))
        for path in nodes:
            try:
                node=json.loads(path.read_text())
                if node.get('session_id') not in sessions or not 1<=node.get('round',0)<=6:continue
                ep=checkpoint_episode(root,node,hub);key=(ep['session'],ep['round'])
                # Multiple revisions of a freeze are not silently combined.
                if key in episodes and digest(episodes[key]['frozen_sequences'])!=digest(ep['frozen_sequences']):
                    raise ValueError('multiple distinct frozen lists')
                episodes.setdefault(key,ep)
            except (KeyError,ValueError,OSError) as e:audit.append(dict(source=str(path),reason=str(e)))
        if not nodes and 'sequence-bo-progress.json' in files:
            try:
                for ep in event_episodes(root,hub):episodes.setdefault((ep['session'],ep['round']),ep)
            except (KeyError,ValueError,OSError) as e:audit.append(dict(source=str(root),reason=str(e)))
    covered={s for s,_ in episodes}
    for s in sorted(sessions-covered):audit.append(dict(session=s,reason='no reconstructable pre-assay public snapshot'))
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(dict(version='round-public-export-v1',episodes=list(episodes.values()),exclusions=audit),indent=2))
    print(json.dumps(dict(episodes=len(episodes),sessions=len(covered),excluded=len(audit),rounds=collections.Counter(s for s,_ in episodes))))


if __name__=='__main__':main()
