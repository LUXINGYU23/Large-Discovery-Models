"""Read-only interim comparison on complete, matched kernel/model blocks."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import numpy as np

from tasks.minibinder.repro.diagnostics.round_replay_metrics import evaluate


def summarize(root, out):
    root, out = Path(root), Path(out)
    manifest = json.loads((root / 'manifest.json').read_text())
    episodes = {e['id']: e for e in manifest['episodes']}
    # Freeze file membership so all comparisons use the same completion cutoff.
    paths = sorted((root / 'results').glob('*.json'))
    results = {p.stem: json.loads(p.read_text()) for p in paths}
    metrics, cells = {}, []
    for cell in manifest['cells']:
        result = results.get(cell['job'])
        if not result or not result.get('predictions'):
            continue
        ep = episodes[cell['episode']]
        key = (cell['job'], cell['episode'])
        if key not in metrics:
            pred = result['predictions']
            assert [p['index'] for p in pred] == [r['index'] for r in ep['test']]
            score = evaluate(ep['test'], np.array([p['mean'] for p in pred]),
                             np.array([p['variance'] for p in pred]), [10., 100.])
            metrics[key] = {k: score[k] for k in ('log_loss', 'brier', 'auroc', 'nll', 'mae', 'rmse', 'spearman') if k in score}
            if 'hits' in score:
                metrics[key].update(brier10=score['hits']['10.0']['brier'],
                                    brier100=score['hits']['100.0']['brier'])
        cells.append(dict(**{k: cell[k] for k in ('episode', 'condition', 'kernel', 'model', 'seed')},
                          protocol=ep['session'].split('-split')[0], case=ep['session'],
                          stage=ep['round'], status=result['status'], metrics=metrics[key]))

    tables = []
    for axis, other in [('kernel', 'model'), ('model', 'kernel')]:
        expected = {c[axis] for c in manifest['cells']}
        for strict in (False, True):
            blocks = defaultdict(dict)
            for c in cells:
                if strict and c['status'] not in ('converged', 'prior_only'):
                    continue
                key = (c['protocol'], c['stage'], c['condition'], c['episode'], c[other], c['seed'])
                blocks[key][c[axis]] = c
            grouped = defaultdict(list)
            for key, block in blocks.items():
                if set(block) == expected:
                    grouped[key[:3]].append(block)
            for (protocol, stage, condition), blocks in sorted(grouped.items()):
                rows = []
                for name in sorted(expected):
                    selected = [b[name] for b in blocks]
                    keys = set.intersection(*(set(c['metrics']) for c in selected))
                    avg = {k: float(np.mean([c['metrics'][k] for c in selected if c['metrics'][k] is not None]))
                           for k in keys if any(c['metrics'][k] is not None for c in selected)}
                    rows.append(dict(name=name, metrics=avg,
                                     max_steps=sum(c['status']=='max_steps' for c in selected)))
                metric = 'log_loss' if stage <= 3 else 'nll'
                rows.sort(key=lambda r: r['metrics'][metric])
                tables.append(dict(axis=axis, converged_only=strict, protocol=protocol, stage=stage,
                                   condition=condition, blocks=len(blocks),
                                   cases=sorted({c['case'] for b in blocks for c in b.values()}), rows=rows))

    lookup={(c['episode'],c['kernel'],c['model'],c['seed'],c['condition']):c for c in cells}
    auxiliary=[]
    for strict in (False, True):
        groups=defaultdict(list)
        for key,left in lookup.items():
            for a,b in [('B','B+C32'),('B','B+C64'),('Q','Q+B'),('Q','Q+C64'),('Q+B','Q+B+C64')]:
                if left['condition']!=a: continue
                right=lookup.get((*key[:-1],b))
                if right is None:continue
                if strict and any(c['status'] not in ('converged','prior_only') for c in (left,right)):continue
                metric='log_loss' if left['stage']<=3 else 'nll'
                groups[(left['protocol'],left['stage'],b+' vs '+a)].append(
                    (left['metrics'][metric]-right['metrics'][metric],left['case'],left['kernel'],left['model']))
        for (protocol,stage,contrast), values in sorted(groups.items()):
            auxiliary.append(dict(converged_only=strict,protocol=protocol,stage=stage,contrast=contrast,
                                  pairs=len(values),cases=len({v[1] for v in values}),
                                  gain=float(np.mean([v[0] for v in values])),
                                  positive_fraction=float(np.mean([v[0]>1e-10 for v in values]))))
    design=json.loads((root/'design-source.json').read_text())
    payload=dict(created_at=time.time(), completed_fits=len(results), total_fits=len(manifest['jobs']),
                 statuses=dict(Counter(r['status'] for r in results.values())),
                 protocols=[dict(id='pooled-'+c['id'],provider=c['protocols']['Q']['provider']) for c in design['cohorts']],
                 comparisons=tables,auxiliary=auxiliary)
    out.mkdir(parents=True,exist_ok=True)
    (out/'comparison.json').write_text(json.dumps(payload,indent=2,allow_nan=False),encoding='utf8')
    (out/'cells.json').write_text(json.dumps(cells,allow_nan=False),encoding='utf8')
    print(json.dumps({k:v for k,v in payload.items() if k not in ('comparisons','auxiliary')},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();summarize(a.root,a.out)
