"""CPU-only, bounded process pool for independent offline kernel fits."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from tasks.minibinder.repro.diagnostics.kernel_benchmark import METHODS
from tasks.minibinder.repro.diagnostics.kernel_factorial import CHANNEL_MODELS, SEQUENCE_KERNELS


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=6)
    p.add_argument('--threads',type=int,default=2);p.add_argument('--steps',type=int,default=200)
    p.add_argument('--splits',nargs='+',default=['cluster_dev_42','cluster_dev_43'])
    p.add_argument('--methods',nargs='+',default=list(METHODS),choices=METHODS)
    p.add_argument('--design',choices=['legacy','factorial'],default='legacy')
    p.add_argument('--channel-models',nargs='+',choices=CHANNEL_MODELS,default=list(CHANNEL_MODELS))
    p.add_argument('--sequence-kernels',nargs='+',choices=SEQUENCE_KERNELS,default=list(SEQUENCE_KERNELS))
    p.add_argument('--inducing',type=int,default=48)
    p.add_argument('--fit-seed',type=int,default=42)
    p.add_argument('--hit-threshold-nm',type=float,default=10.)
    p.add_argument('--job-timeout',type=int,default=3600)
    args=p.parse_args();root=Path(args.output);logs=root/'worker-logs';logs.mkdir(exist_ok=True)
    capacity=os.cpu_count() or 1
    if args.workers<1 or args.threads<1 or args.workers*args.threads>capacity//2:
        raise ValueError('worker thread reservation exceeds half of logical CPUs')
    load=os.getloadavg() if hasattr(os,'getloadavg') else None
    if load and load[0]>capacity*.75:raise RuntimeError('CPU load too high; postpone benchmark')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS=str(args.threads),
             MKL_NUM_THREADS=str(args.threads),OPENBLAS_NUM_THREADS=str(args.threads))
    jobs=([(s,m,k) for s in args.splits for m in args.channel_models for k in args.sequence_kernels]
          if args.design=='factorial' else [(s,m,None) for s in args.splits for m in args.methods])
    def run(job):
        s,m,k=job;start=time.time();name=f'steps{args.steps}-{s}-{m}'+(f'-{k}' if k else '')
        cmd=[sys.executable,'-m','tasks.minibinder.repro.diagnostics.kernel_benchmark','evaluate',
             '--output',str(root),'--split',s,'--methods',m,'--threads',str(args.threads),'--steps',str(args.steps)]
        if args.design=='factorial':
            cmd=[sys.executable,'-m','tasks.minibinder.repro.diagnostics.kernel_benchmark','factorial',
                 '--output',str(root),'--split',s,'--channel-model',m,'--sequence-kernels',k,
                 '--threads',str(args.threads),'--steps',str(args.steps),'--inducing',str(args.inducing),
                 '--fit-seed',str(args.fit_seed),'--hit-threshold-nm',str(args.hit_threshold_nm)]
        print('START',name,flush=True)
        with (logs/(name+'.log')).open('w') as f:
            try:
                result=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=args.job_timeout)
                status=result.returncode
            except subprocess.TimeoutExpired:status='timeout'
        print('END',name,status,round(time.time()-start,2),flush=True)
        record=dict(split=s,method=m,sequence_kernel=k,status=status,elapsed_s=time.time()-start)
        (logs/(name+'.status.json')).write_text(json.dumps(record,indent=2))
        return record
    with concurrent.futures.ThreadPoolExecutor(args.workers) as executor:
        results=list(executor.map(run,jobs))
    manifest=dict(workers=args.workers,threads=args.threads,logical_cpus=capacity,initial_load=load,
                  steps=args.steps,design=args.design,inducing=args.inducing,results=results)
    (root/f'workers-{args.design}-{args.steps}-{int(time.time())}.json').write_text(json.dumps(manifest,indent=2))
    if any(x['status']!=0 for x in results):sys.exit(1)


if __name__=='__main__':main()
