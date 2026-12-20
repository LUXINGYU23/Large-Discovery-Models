"""Isolated cold-cache hidden-worker resource probe; never submits Hub requests."""
import argparse
import collections
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
import urllib.request


def write(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def measurement(terminal):
    result = terminal.get('result', {})
    # Physical workers emit the receipt payload; Hub wraps it during ingestion.
    return result.get('receipt', result).get('measurement')


def processes():
    result = {}
    for p in Path('/proc').glob('[0-9]*'):
        try:
            fields = (p/'stat').read_text().rsplit(')', 1)[1].split()
            result[int(p.name)] = (int(fields[1]), int(fields[19]), int(fields[21])*os.sysconf('SC_PAGE_SIZE')/1048576)
        except (OSError, ValueError, IndexError):
            pass
    return result


def descendants(root, table):
    ids = {root}
    while True:
        new = ids | {pid for pid, (parent, _, _) in table.items() if parent in ids}
        if new == ids:
            return ids
        ids = new


def measure(gpu, workers):
    out = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=uuid,memory.used,memory.free,memory.total,utilization.gpu', '--format=csv,noheader,nounits'], text=True, timeout=5)
    uuid, used, free, total, util = [x.strip() for x in out.strip().split(',')]
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'], text=True, timeout=5)
    table = processes()
    attributed = {}
    for worker in workers:
        ids = descendants(worker.pid, table)
        memory = 0
        for line in apps.splitlines():
            u, pid, amount = [x.strip() for x in line.split(',')]
            if u == uuid and int(pid) in ids:
                memory += int(amount)
        attributed[str(worker.pid)] = dict(gpu_mib=memory, rss_mib=sum(table[i][2] for i in ids if i in table))
    mem = {line.split(':')[0]: int(line.split()[1])//1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemAvailable:', 'MemTotal:'))}
    return dict(time=time.time(), used_mib=int(used), free_mib=int(free), total_mib=int(total), utilization=int(util), host_available_mib=mem['MemAvailable'], workers=attributed)


def main():
    import signal
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'probe interrupted by signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    ap = argparse.ArgumentParser()
    ap.add_argument('--hub-dir', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--hub-url', default='http://127.0.0.1:52414')
    ap.add_argument('--gpu', type=int, default=7)
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=args.resume, mode=0o700)
    token = dict(owner='hidden-concurrency-probe', output=str(args.output), created=time.time())
    drain = args.hub_dir/'resource-drain.json'
    if drain.exists() and args.resume:
        previous=json.loads(drain.read_text())
        if previous.get('owner')!='hidden-concurrency-probe' or previous.get('output')!=str(args.output):
            raise RuntimeError('another operator owns the drain')
        write(drain,token)
    else:
        with drain.open('x') as handle:
            json.dump(token, handle)
    workers = []
    results = []
    try:
        deadline = time.monotonic()+900
        while True:
            d = json.load(urllib.request.urlopen(args.hub_url+'/api/v1/resources', timeout=10))
            if not d['leases']:
                break
            if time.monotonic() > deadline:
                raise TimeoutError('old physical jobs did not drain')
            time.sleep(2)
        db = sqlite3.connect('file:'+str(args.hub_dir/'hub.sqlite3')+'?mode=ro', uri=True)
        rows = db.execute("SELECT e.spec,b.route,e.result FROM experiments e JOIN hub_bindings b USING(experiment_id) WHERE e.kind='minibinder.assay' AND e.state='SUCCEEDED' AND b.session_id IN ('pure-deepseek-affinity075-seed42','ldm-deepseek-gated4-affinity075-sync-seed42','bo-gated4-affinity075-seed42') ORDER BY e.seq").fetchall()
        unique = {}
        for spec, route, result in rows:
            s = json.loads(spec)
            if s.get('assay') == 'supernatant_binding':
                unique.setdefault(s['sequence'], dict(spec=s, route=json.loads(route), result=json.loads(result)))
        cases = []
        if args.resume:
            cases=json.loads((args.output/'cases.json').read_text())
            if (args.output/'results.json').exists():
                results=json.loads((args.output/'results.json').read_text())
                for result in results:
                    d=args.output/f"workers-{result['concurrency']}"
                    for row in result['completed']:
                        term=json.loads((d/f"job-{row['case']}"/'terminal.json').read_text())
                        row['measurement_matches']=measurement(term)==cases[row['case']]['result']['receipt']['measurement']
                    result['safe']=all(x['code']==0 and not x['failure'] and x['measurement_matches'] for x in result['completed'])
                    write(d/'summary.json',result)
                write(args.output/'results.json',results)
                if not all(r['safe'] for r in results):
                    raise RuntimeError('resume cannot skip a failed resource level')
        else:
            for length in (40, 50, 60, 70, 80, 90, 100, 100):
                seq = min(unique, key=lambda s: (abs(len(s)-length), s))
                cases.append(unique.pop(seq))
            write(args.output/'cases.json', cases)
        print('CASES', [len(x['spec']['sequence']) for x in cases], flush=True)
        for concurrency in (1, 2, 4, 6, 8):
            if any(r['concurrency']==concurrency for r in results):
                continue
            directory = args.output/f'workers-{concurrency}'
            directory.mkdir()
            pending = list(enumerate(cases))
            active = {}; completed = []; samples = []
            started = time.monotonic()
            with (directory/'resources.jsonl').open('w') as telemetry:
                while pending or active:
                    for pid, (proc, case_id, log, launched) in list(active.items()):
                        if proc.poll() is None:
                            continue
                        log.close()
                        job = directory/f'job-{case_id}'
                        terminal = json.loads((job/'terminal.json').read_text()) if (job/'terminal.json').exists() else {'failure':'worker_missing_terminal'}
                        public = measurement(terminal)
                        expected = cases[case_id]['result'].get('receipt', {}).get('measurement')
                        completed.append(dict(case=case_id, seconds=time.monotonic()-launched, code=proc.returncode,
                                              failure=terminal.get('failure'), measurement_matches=public == expected))
                        del active[pid]
                    sample = measure(args.gpu, [v[0] for v in active.values()]); samples.append(sample)
                    telemetry.write(json.dumps(sample)+'\n'); telemetry.flush()
                    if sample['free_mib'] < max(8192, .1*sample['total_mib']) or sample['host_available_mib'] < 32768:
                        raise RuntimeError('resource safety margin breached')
                    while pending and len(active) < concurrency:
                        # Reserve 8 GiB for each concurrent process even before it loads a model.
                        if sample['free_mib'] < 8192*concurrency + max(8192, .1*sample['total_mib']):
                            break
                        i, case = pending.pop(0); job = directory/f'job-{i}';job.mkdir()
                        write(job/'request.json', dict(spec=case['spec'], route=case['route'], artifacts=str(directory/'public'), private_artifacts=str(directory/'private')))
                        log=(job/'worker.log').open('wb')
                        proc=subprocess.Popen([sys.executable, '-m', 'tasks.minibinder.structure_provider', str(job)],
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                            env={**os.environ, 'LDM_ASSIGNED_GPU':str(args.gpu), 'OMP_NUM_THREADS':'2', 'MKL_NUM_THREADS':'2', 'OPENBLAS_NUM_THREADS':'2'})
                        workers.append(proc);active[proc.pid]=(proc,i,log,time.monotonic())
                    if time.monotonic()-started > 2400:
                        raise TimeoutError('probe level exceeded 40 minutes')
                    time.sleep(1)
            elapsed=time.monotonic()-started
            result=dict(concurrency=concurrency, seconds=elapsed, throughput_per_hour=len(completed)*3600/elapsed,
                peak_gpu_mib=max(s['used_mib'] for s in samples), mean_utilization=sum(s['utilization'] for s in samples)/len(samples),
                peak_worker_gpu_mib=max((w['gpu_mib'] for s in samples for w in s['workers'].values()),default=0),
                peak_worker_rss_mib=max((w['rss_mib'] for s in samples for w in s['workers'].values()),default=0),
                completed=completed, safe=all(x['code']==0 and not x['failure'] and x['measurement_matches'] for x in completed))
            results.append(result);write(directory/'summary.json',result);write(args.output/'results.json',results)
            print('LEVEL',json.dumps({k:v for k,v in result.items() if k!='completed'}),flush=True)
            if not result['safe']:
                break
        safe = [r for r in results if r['safe']]
        if not safe:
            raise RuntimeError('no safe probe level')
        fastest=max(r['throughput_per_hour'] for r in safe)
        chosen=min((r for r in safe if r['throughput_per_hour'] >= .9*fastest), key=lambda r:r['concurrency'])
        selection=dict(concurrency=chosen['concurrency'], memory_mib_per_worker=max(8192,math.ceil(1.5*max(r['peak_worker_gpu_mib'] for r in safe))),
            host_memory_mib_per_worker=max(2048,math.ceil(1.5*max(r['peak_worker_rss_mib'] for r in safe))),results=results)
        write(args.output/'selection.json',selection)
        if (args.output/'error.json').exists():
            (args.output/'error.json').replace(args.output/'previous-error.json')
        print('SELECTED',selection['concurrency'],flush=True)
    except BaseException as exc:
        write(args.output/'error.json',dict(type=type(exc).__name__,message=str(exc)))
        raise
    finally:
        # Only our isolated process groups; formal session workers are untouched.
        import signal
        for proc in workers:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
        for proc in workers:
            try: proc.wait(timeout=30)
            except subprocess.TimeoutExpired: os.killpg(proc.pid,signal.SIGKILL);proc.wait()
        if drain.exists() and json.loads(drain.read_text()) == token:
            drain.unlink()


if __name__ == '__main__':
    main()
