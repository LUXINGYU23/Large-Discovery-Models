"""Read-only refits of a PUBLIC history; never imports a Hub/oracle client.

Optional legacy Python is a trusted, archived project implementation, not data
from a remote tool. Both fits use identical public rows and random seeds.
"""
import argparse
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import torch

from tasks.minibinder.core.features import SequenceFeatures
from tasks.minibinder.core.sequence_search import SequenceRepresentation, SequenceCovariance
from tasks.minibinder.core.multi_fidelity import refine_comparison
from tasks.minibinder.repro.synthetic_mf.numeric_information import Information
from tasks.minibinder.repro.synthetic_mf.numeric_information_gp import fit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('snapshot', type=Path)
    p.add_argument('--events', type=Path, required=True)
    p.add_argument('--legacy-module', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    data = json.loads(args.snapshot.read_text())
    if data.get('target_value_scale') != 'absolute_pKd':
        raise ValueError('expected public absolute pKd history')
    events = [json.loads(s) for s in args.events.read_text().splitlines()]
    old_decision = next(e for e in reversed(events) if e['event'] == 'decision')
    features = {s: SequenceFeatures(**f) for s, f in data['features'].items()}
    rep = SequenceRepresentation('kmer_tk', features)
    sequences = data['sequences']
    vectors = torch.stack([rep.hard(s) for s in sequences])
    queries = [old_decision[k] for k in ('compute_sequence', 'reference_sequence')]
    points = [rep.hard(s)[None, None] for s in queries]
    indices = torch.linspace(0, len(vectors)-1, min(32, len(vectors))).long()
    sites = torch.cat((vectors[indices], torch.stack([v[0, 0] for v in points])))
    implementations = [('separated-schur-v2', fit)]
    if args.legacy_module:
        spec = importlib.util.spec_from_file_location('archived_legacy_gp', args.legacy_module)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        implementations.insert(0, ('legacy-fullrank-refit', module.fit))
    records = []
    for label, fitter in implementations:
        torch.manual_seed(42)
        started = time.monotonic()
        gp = fitter(data['history'], 1, 80, initial_corr=.1,
                    base_kernels=[SequenceCovariance(rep)], input_values=vectors,
                    inducing_sites=vectors[torch.linspace(0, len(vectors)-1, min(12, len(vectors))).long()],
                    channel_means=[.5, 0., 6.], target_sd=.2)
        posterior = Information(gp, 'local', 42, vector_inputs=True)
        decisions = {method: refine_comparison(posterior, method, sites, *points,
                     target_cost=4000., policy='midpoint') for method in ('mfkg', 'mfmes')}
        records.append(dict(implementation=label, correlations=gp.correlations(),
                            diagnostics=gp.covariance_diagnostics() if hasattr(gp, 'covariance_diagnostics') else None,
                            decisions=decisions, elapsed_s=time.monotonic()-started))
    output = dict(diagnostic_only=True, new_evaluation_requests=0,
                  snapshot_sha256=hashlib.sha256(args.snapshot.read_bytes()).hexdigest(),
                  public_training_counts={str(i): sum(r[1] == i for r in data['history']) for i in range(3)},
                  comparison='same public history, hard queries, representers and fit seed; no global search certificate',
                  original_logged_decision=old_decision, queries=queries, records=records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(json.dumps({**output, 'original_logged_decision': None}, ensure_ascii=False))


if __name__ == '__main__':
    main()
