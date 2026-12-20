"""Small-data round replay CLI. No Hub client or hidden-oracle import."""
import argparse
import concurrent.futures
import json
import math
import os
from pathlib import Path
import time
import traceback


def worker_init():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def run_job(root, job):
    import numpy as np
    import torch
    from scipy.special import ndtr
    from tasks.minibinder.repro.diagnostics.kernel_benchmark import kernels_for, save
    from tasks.minibinder.repro.diagnostics.round_replay_model import dense_fit
    root = Path(root); dest = root/'results'/(job['id']+'.json')
    if dest.exists():
        return json.loads(dest.read_text())['status']
    started = time.perf_counter()
    try:
        directory = root/'features'/job['context_hash']
        feats = np.load(directory/'features.npz'); bert = np.load(directory/'protbert.npy')
        # Context fixed by snapshot, never selected from the current ablation.
        base = kernels_for(job['kernel']+'_icm',feats,bert,range(len(bert)),directory)[0]
        rows = [[r[0],r[1],math.nan if r[2] is None else r[2],
                 -math.inf if r[3] is None else r[3],math.inf if r[4] is None else r[4]] for r in job['train']]
        gp, fit = dense_fit(rows,base,job['model'],job['target'],job['seed'],job['settings'])
        if hasattr(base, 'weights'):
            fit['sequence_gates_or_weights'] = base.weights()
        state_dir=root/'fitted-parameters';state_dir.mkdir(exist_ok=True)
        state_path=state_dir/(job['id']+'.pt')
        state_tmp=state_path.with_suffix('.tmp')
        torch.save({n:p.detach().cpu() for n,p in gp.named_parameters()},state_tmp)
        state_tmp.replace(state_path)
        fit['best_parameters_file']=str(state_path.relative_to(root))
        predictions = []
        if fit['status'] != 'timeout':
            channel = 0 if job['model']=='independent' else job['target']
            with torch.no_grad():
                x = torch.tensor([[i,channel] for i in job['predict_indices']],dtype=torch.float64)
                posterior = gp(x); mu = posterior.mean.numpy(); var = posterior.variance.numpy()
            if not np.isfinite(mu).all() or not np.isfinite(var).all() or (var<=0).any():
                raise ArithmeticError('invalid posterior')
            predictions = [dict(index=i, mean=float(m), variance=float(v)) for i,m,v in zip(job['predict_indices'],mu,var)]
        record = dict(id=job['id'],status=fit['status'],fit=fit,predictions=predictions,
                      elapsed_seconds=time.perf_counter()-started)
    except Exception as error:
        record = dict(id=job['id'],status='numerical_failure' if isinstance(error,ArithmeticError) else 'error',
                      error=str(error),traceback=traceback.format_exc(),elapsed_seconds=time.perf_counter()-started)
    save(dest,record)
    return record['status']


def run(root, workers=32, pilot=False):
    import collections
    from tasks.minibinder.repro.diagnostics.kernel_benchmark import save
    root = Path(root); manifest = json.loads((root/'manifest.json').read_text())
    cpus = len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count()
    available_gb = None
    if Path('/proc/meminfo').exists():
        available_gb = int(next(l for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')).split()[1])/1024**2
    load = os.getloadavg()[0] if hasattr(os,'getloadavg') else 0
    if workers > cpus//2 or load + workers > cpus*.8 or available_gb is not None and available_gb < workers*2:
        raise RuntimeError(f'resource guard: CPUs={cpus}, load={load}, RAM={available_gb}, workers={workers}')
    jobs = manifest['jobs']
    if pilot:
        # Largest real small-data fit for every channel configuration, light and
        # heavy kernel. This tests realistic convergence, not a 10-step shortcut.
        selected = {}
        available_kernels = {j['kernel'] for j in jobs}
        from tasks.minibinder.repro.diagnostics.kernel_benchmark import GATED_SUBSETS
        pilot_kernels = available_kernels & ({'kmer', 'product'} | set(GATED_SUBSETS)) or available_kernels
        for j in jobs:
            if j['kernel'] not in pilot_kernels or not j['train'] or j['seed']!=manifest['seeds'][0]:
                continue
            key = (j['model'], j['kernel'], j['target'])
            if key not in selected or len(j['train'])>len(selected[key]['train']):
                selected[key] = j
        jobs = list(selected.values())
        save(root/'pilot-jobs.json',[j['id'] for j in jobs])
    else:
        ids = json.loads((root/'pilot-jobs.json').read_text())
        states = [json.loads((root/'results'/(i+'.json')).read_text()) for i in ids]
        if any(r['status'] not in ('converged','max_steps','prior_only') for r in states):
            raise RuntimeError('pilot failed; inspect numerical/performance diagnostics before full run')
    (root/'results').mkdir(exist_ok=True)
    pending = [j for j in jobs if not (root/'results'/(j['id']+'.json')).exists()]
    status_path = root/('pilot-status.json' if pilot else 'run-status.json')
    start = time.time(); counts = collections.Counter()
    def status(done):
        save(status_path,dict(started_at=start,updated_at=time.time(),workers=workers,logical_cells=len(manifest['cells']),
             unique_jobs=len(jobs),cached=len(jobs)-len(pending),new_completed=done,states=dict(counts),
             resource_check=dict(cpus=cpus,load=load,available_gb=available_gb),complete=done==len(pending)))
    status(0)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers,initializer=worker_init) as pool:
        futures = {pool.submit(run_job,str(root),j):j['id'] for j in pending}
        for n,f in enumerate(concurrent.futures.as_completed(futures),1):
            counts[f.result()] += 1; status(n)
            if pilot or n%25==0:
                print(json.dumps(dict(done=n,total=len(pending),seconds=time.time()-start,states=dict(counts))),flush=True)
    return dict(counts)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('design','manifest','features','pilot','run','report'))
    p.add_argument('--output',required=True); p.add_argument('--source')
    p.add_argument('--feature-cache'); p.add_argument('--model-cache')
    p.add_argument('--workers',type=int,default=32); p.add_argument('--threads',type=int,default=4)
    p.add_argument('--fit-seeds',nargs='+',type=int,default=[42,43])
    p.add_argument('--sampling-seeds',nargs='+',type=int,default=[42,43,44,45,46])
    p.add_argument('--sequence-kernels',nargs='+',default=None)
    p.add_argument('--channel-models',nargs='+',default=None)
    p.add_argument('--min-steps',type=int,default=200); p.add_argument('--max-steps',type=int,default=2000)
    p.add_argument('--check-every',type=int,default=50); p.add_argument('--patience',type=int,default=3)
    p.add_argument('--relative-tolerance',type=float,default=1e-5); p.add_argument('--learning-rate',type=float,default=.03)
    p.add_argument('--timeout-seconds',type=float,default=1800.)
    p.add_argument('--hit-thresholds-nm',nargs='+',type=float,default=[10.,100.])
    args = p.parse_args(argv)
    if any(not math.isfinite(t) or t<=0 for t in args.hit_thresholds_nm):
        p.error('hit thresholds must be finite and positive')
    if args.action=='design':
        from tasks.minibinder.repro.diagnostics.small_data_design import make_cases
        from tasks.minibinder.repro.diagnostics.round_replay_data import build_manifest
        folder=Path(args.output);folder.mkdir(parents=True,exist_ok=True)
        source=folder/'design-source.json'
        d=make_cases(args.source,source,args.sampling_seeds)
        settings = {k:getattr(args,k) for k in ('min_steps','max_steps','check_every','patience','relative_tolerance','learning_rate','timeout_seconds')}
        m=build_manifest(source,folder,seeds=args.fit_seeds,settings=settings,thresholds=args.hit_thresholds_nm,
                         sequence_kernels=args.sequence_kernels,channel_models=args.channel_models)
        print(json.dumps(dict(cohorts=d['cohorts'],stages=len(m['episodes']),logical_cells=len(m['cells']),unique_fits=len(m['jobs']))),flush=True)
    elif args.action=='manifest':
        from tasks.minibinder.repro.diagnostics.round_replay_data import build_manifest
        settings = {k:getattr(args,k) for k in ('min_steps','max_steps','check_every','patience','relative_tolerance','learning_rate','timeout_seconds')}
        m = build_manifest(args.source,args.output,seeds=args.fit_seeds,settings=settings,thresholds=args.hit_thresholds_nm,
                           sequence_kernels=args.sequence_kernels,channel_models=args.channel_models)
        print(json.dumps(dict(episodes=len(m['episodes']),sessions=m['sessions'],cells=len(m['cells']),fits=len(m['jobs']),exclusions=len(m['exclusions']))))
    elif args.action=='features':
        from tasks.minibinder.repro.diagnostics.round_replay_features import prepare_features
        prepare_features(args.output,args.feature_cache,args.model_cache,args.threads)
    elif args.action in ('pilot','run'):
        run(args.output,args.workers,args.action=='pilot')
    else:
        from tasks.minibinder.repro.reports.round_replay import report
        report(args.output)


if __name__=='__main__':
    main()
