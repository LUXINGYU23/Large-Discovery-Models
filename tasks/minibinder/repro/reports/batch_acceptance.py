"""Small real-Hub preflight, isolated from formal C32 training history."""
import argparse
import json
from pathlib import Path
import time

from ldm_tts.engine.run_store import atomic_json_write
from tasks.minibinder.bo.runtime.feedback import StructureFeedback
from tasks.minibinder.core.schedule import Schedule, FAST, AFFINITY
from tasks.minibinder.ldm_task.procedure import parse_args


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('manifest', type=Path)
    path = parser.parse_args().manifest
    manifest = json.loads(path.read_text())
    cfg = manifest['runner']
    argv = ['--method','sequence_bo','--backend','prodigy']
    for key in ('hub-url','target-construct','candidates','features','simulation-wait-seconds'):
        if key in cfg:
            argv += ['--'+key,str(cfg[key])]
    argv += ['--campaign-id',cfg['campaign-id']+'-preflight','--out-dir',str(path.parent/'preflight')]
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    schedule = Schedule.load(None,32)
    oracle = StructureFeedback(args,schedule)
    oracle.register({'purpose':'real Hub transport preflight; excluded from formal training','seed':42},schedule)
    a,b = [r.sequence for r in oracle.rows[:2]]
    results=[]
    for number, evaluation, seq in [(1,'compute.score',a),(1,'compute.score',b),(1,FAST,a),(4,AFFINITY,b)]:
        oracle.begin_round(number)
        eid=oracle.submit(seq,evaluation)
        value=oracle.collect(eid,seq,evaluation)
        if value is None:
            raise RuntimeError(f'preflight failed: {eid}')
        results.append(dict(id=eid,evaluation=evaluation,value=value))
    atomic_json_write(args.out_dir/'acceptance.json',dict(results=results,formal_training_rows=0,passed=True))
    atomic_json_write(args.out_dir/'hub-status.json',dict(state='completed',updated_at=time.time(),
                                                        ingested_ids=[r['id'] for r in results]))
    print(json.dumps({'passed':True,'requests':len(results),'directory':str(args.out_dir)}),flush=True)


if __name__=='__main__':
    main()
