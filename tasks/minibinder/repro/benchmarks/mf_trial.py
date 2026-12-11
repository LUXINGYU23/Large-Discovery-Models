"""H20 shared-service/trial helpers. BO always enters through the standard runner.

The manifest contains existing Hub/profile/cache locations, CPU allocations,
and runner overrides; it contains no model credentials or hidden labels.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import threading
import time

from ldm_tts.engine.run_store import atomic_json_write


def hub(manifest, root):
    from ldm_tts.hub.server import running
    from ldm_tts.hub.local_compute import ResidentFoldPool
    stopped = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *args: stopped.set())
    os.sched_setaffinity(0, set(manifest['hub_cpus']))
    pool = ResidentFoldPool(root/'worker-logs', manifest['python'], manifest['gpu'], manifest['fold_cpu_sets'])
    try:
        with running(Path(manifest['hub_data']), port=manifest['port'], compute_workers=6, external_workers=6) as (service, server):
            service.local_compute.fold_pool = pool
            service.local_oracle.fold_pool = pool
            atomic_json_write(root/'hub-ready.json', {'url':server.url,'pid':os.getpid(),'started_at':time.time()})
            print(server.url, flush=True)
            while not stopped.wait(2):
                pass
    finally:
        pool.close()


def trial(manifest, root, smoke=False):
    from ldm_tts.cli.runner import main
    os.sched_setaffinity(0, set(manifest['gp_cpus']))
    settings = dict(manifest['runner'])
    if smoke:
        settings.update({'campaign-id':'gp-mfkg-real-smoke', 'out-dir':str(root/'smoke'),
                         'schedule':str(root/'smoke-schedule.json'), 'compute-ceiling':1,
                         'bo-restarts':2,'bo-maxiter':3,'bo-fit-steps':8})
    argv=[manifest.get('runner_config', 'config/minibinder/mfkg.yaml')]
    for key,value in settings.items():
        argv += ['--set', 'args.'+key+'='+json.dumps(value)]
    code=main(argv)
    atomic_json_write(root/('smoke-exit.json' if smoke else 'trial-exit.json'),
                      {'exit_code':code,'finished_at':time.time(),'settings':settings})
    return code


def diagnose(manifest, root):
    """Existing PUBLIC snapshot only; never submits an evaluation request."""
    import torch
    from tasks.minibinder.bo.modeling.features import SequenceFeatures
    from tasks.minibinder.bo.modeling.representations import SequenceRepresentation, SequenceCovariance
    from tasks.minibinder.bo.search.sequences import search
    from tasks.minibinder.bo.policies.multi_fidelity import MultiFidelityValue, cost_decision
    from tasks.minibinder.repro.synthetic_mf.numeric_information import Information
    from tasks.minibinder.bo.modeling.gp import fit, COMPUTE, TARGET
    torch.set_num_threads(1)
    os.sched_setaffinity(0,set(manifest['gp_cpus']))
    data=json.loads(Path(manifest['diagnostic_snapshot']).read_text())
    if data.get('target_value_scale') != 'absolute_pKd':
        from tasks.minibinder.bo.modeling.observations import PKD_CENTER
        for row in data['history']:
            if row[1] == TARGET:
                row[2:]=[v+PKD_CENTER for v in row[2:]]
    rep=SequenceRepresentation('kmer_tk',{s:SequenceFeatures(**f) for s,f in data['features'].items()})
    sequences=data['sequences']
    vectors=torch.stack([rep.hard(s) for s in sequences])
    torch.manual_seed(42)
    started=time.monotonic()
    gp=fit(data['history'],1,80,initial_corr=.05,base_kernels=[SequenceCovariance(rep)],
           inducing_sites=vectors[torch.linspace(0,len(vectors)-1,12).long()],input_values=vectors,
           channel_means=[.5,0.,6.],target_sd=.2)
    posterior=Information(gp,'local',42,vector_inputs=True)
    sites=vectors[torch.linspace(0,len(vectors)-1,32).long()]
    results=[]
    for strategy in ('mfkg','mfmes'):
        values=[]
        for channel in (COMPUTE,TARGET):
            acq=MultiFidelityValue(posterior,strategy,channel,sites,integration=64,samples=256)
            ranking,_=search(acq,rep,sequences[-32:],seed=42,restarts=2,maxiter=4)
            value,error=acq.estimate(rep.hard(ranking[0][0])[None,None])
            values.append((float(value),float(error)))
        results.append({'method':strategy,**cost_decision(values[0][0],values[1][0],values[0][1],values[1][1])})
    record={'diagnostic_only':True,'target_value_scale':'absolute_pKd','new_evaluation_requests':0,'source':manifest['diagnostic_snapshot'],
            'correlations':gp.correlations(),'training_count':len(data['history']),
            'elapsed_s':time.monotonic()-started,'results':results}
    atomic_json_write(root/'diagnosis.json',record)
    print(json.dumps(record),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['hub','diagnose','smoke','run'])
    parser.add_argument('manifest',type=Path)
    args=parser.parse_args()
    manifest=json.loads(args.manifest.read_text())
    root=args.manifest.resolve().parent
    if args.command=='hub':return hub(manifest,root)
    if args.command=='diagnose':return diagnose(manifest,root)
    return trial(manifest,root,args.command=='smoke')


if __name__=='__main__':
    raise SystemExit(main())
