"""Read-only post-trial validation and hidden scoring; never imported by BO."""
import argparse
import json
import math
from pathlib import Path
import sqlite3


def audit(manifest_path):
    from tasks.minibinder.prodigy_oracle import read_reference
    from tasks.minibinder.core.adaptive_sequence_bo import assay_history_row
    from tasks.minibinder.core.protocol import canonical_sequence
    root=manifest_path.parent
    manifest=json.loads(manifest_path.read_text())
    run=Path(manifest['runner']['out-dir'])
    result=json.loads((run/'sequence-bo-result.json').read_text())
    assert len(result['rounds'])==6, 'Hidden grading only after all six rounds complete'
    assert json.loads((run/'hub-status.json').read_text())['state']=='completed'
    public=json.loads((run/'sequence-bo-progress.json').read_text())
    assert public['target_value_scale']=='absolute_pKd'
    events=[json.loads(s) for s in (run/'bo-events.jsonl').read_text().splitlines()]
    first=next(e for e in events if e['event']=='refit')
    assert first['training_counts']=={'0':0,'1':0,'2':0}, 'Unexpected old observations in fresh trial'
    hub=Path(manifest['hub_data'])
    connection=sqlite3.connect('file:'+str(hub/'hub.sqlite3')+'?mode=ro',uri=True)
    data=connection.execute('SELECT e.experiment_id,e.spec,e.state,e.result,b.route,b.cache_hit FROM experiments e '
                            'JOIN hub_bindings b ON e.experiment_id=b.experiment_id WHERE e.campaign_id=?',
                            (result['campaign'],)).fetchall()
    assert len(data)==192
    seen=set();records=[]
    for eid,spec,state,raw,route,cached in data:
        spec,raw,route=json.loads(spec),json.loads(raw),json.loads(route)
        sequence=canonical_sequence(spec['sequence'])
        assert state=='SUCCEEDED'
        receipt=raw['receipt'];measurement=receipt['measurement'];assay=spec['assay']
        assert receipt['outcome']=='valid'
        assert (assay,sequence) not in seen
        seen.add((assay,sequence))
        index=public['sequences'].index(sequence)
        expected=assay_history_row(index,sequence,assay,measurement)
        actual=[h for h in public['history'] if h[:2]==expected[:2]]
        assert len(actual)==1
        assert all(a==b or math.isnan(a) and math.isnan(b) for a,b in zip(actual[0],expected))
        # Passing the derived structure ID in read_reference enforces cached-only
        # structure lookup. Missing artifacts raise instead of launching a model.
        kd=read_reference(hub/'compute/artifacts',hub/'oracle-private/artifacts',spec,route,None)
        records.append({'experiment_id':eid,'sequence':sequence,'round':spec['round'],
                        'assay':assay,'measurement':measurement,'reference_kd_nm':kd*1e9})
    assert all(sum(r['round']==n for r in records)==32 for n in range(1,7))
    summary=[]
    for number in range(1,7):
        group=[r for r in records if r['round']==number]
        summary.append({'round':number,'count':len(group),'hidden_kd_le_100nm':sum(r['reference_kd_nm']<=100 for r in group),
                        'min_hidden_kd_nm':min(r['reference_kd_nm'] for r in group)})
    cids=[e['request_id'] for e in events if e['event']=='request_submitted' and e['evaluation']=='compute.score']
    assert len(cids)==len(set(cids))==result['compute_attempts']
    compute_details=[];executions={}
    for eid in cids:
        row=connection.execute('SELECT e.result,b.cache_hit FROM experiments e JOIN hub_bindings b '
                               'ON e.experiment_id=b.experiment_id WHERE e.experiment_id=?',(eid,)).fetchone()
        payload=json.loads(row[0]);reused=payload.get('reused_stages',[])
        stages=payload.get('physical_executions',[])
        compute_details.append({'experiment_id':eid,'cache_hit':bool(row[1]),'reused_stages':reused,
                                'execution_elapsed_s':payload.get('elapsed_s'),'stages':stages})
        for stage in stages:
            if not row[1] and stage['stage'] not in reused:executions[stage['id']]=stage
    fast={r['sequence'] for r in records if r['round']<=3}
    quantitative={r['sequence'] for r in records if r['round']>3}
    output={'posthoc_only':True,'public_training_matches_receipts':True,'fresh_training':True,
            'assays':len(records),'compute_requests':len(cids),'cross_assay_shared_sequences':len(fast&quantitative),
            'new_public_computation_stages':list(executions.values()),'compute_details':compute_details,
            'rounds':summary,'records':records}
    directory=root/'evaluation-audit';directory.mkdir(exist_ok=True)
    (directory/'hidden-prodigy.json').write_text(json.dumps(output,indent=2))
    print(json.dumps({k:v for k,v in output.items() if k not in {'records','compute_details','new_public_computation_stages'}}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('manifest',type=Path)
    audit(parser.parse_args().manifest.resolve())
