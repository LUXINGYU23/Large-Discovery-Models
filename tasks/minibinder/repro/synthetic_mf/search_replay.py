"""Compare kernels and batch policies on identical saved wet decision inputs."""

import argparse
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np
from scipy.special import expit

from ldm_tts.engine.run_store import atomic_json_write
from tasks.minibinder.bo.modeling.features import SequenceFeatures
from tasks.minibinder.bo.modeling.kernels import SequenceKernel
from tasks.minibinder.repro.legacy.models import MixedSequenceGP
from tasks.minibinder.bo.modeling.observations import measurement_datum
from tasks.minibinder.core.schedule import FAST

from tasks.minibinder.repro.synthetic_mf.search import ARMS, rank_batch
from tasks.minibinder.bo.contracts import Row
from tasks.minibinder.simulation.world import oracle_from_config


METHODS = ('hill', 'hill-tk', 'hill-subsequence', 'hill-topk', 'hill-grouped')


def replay(root, result):
    scenario, seed = result['scenario'], result['seed']
    sid = f'{scenario}-{seed}-{result["method"]}'
    compute = defaultdict(list)
    with closing(sqlite3.connect((root / 'hub' / 'hub.sqlite3').as_uri() + '?mode=ro', uri=True)) as db:
        for payload, output in db.execute('''SELECT e.spec, e.result FROM experiments e
                JOIN hub_bindings b USING (experiment_id) WHERE b.session_id = ?
                AND e.kind = 'minibinder.compute' ORDER BY e.seq''', (sid,)):
            spec = json.loads(payload)
            row = Row(spec['candidate_id'], spec['sequence'], spec['round'], f'family-length-{len(spec["sequence"])}')
            compute[row.round].append((row, (json.loads(output) if output else {}).get('compute_score')))

    # In this mock landscape each of the twelve synthetic families has a unique length.
    features = {row.sequence: SequenceFeatures(scaffold_id=row.family, alignment=row.sequence)
                for items in compute.values() for row, _ in items}
    oracle = oracle_from_config(seed, scenario, result["calibration"].get("mock_world"))
    history, scored, scores, seen, records = [], {}, {}, set(), []
    for saved in result['rounds']:
        number, assay, quota = saved['round'], saved['assay'], len(saved['wet'])
        for design, value in compute[number]:
            scored[design.sequence] = design
            if value is not None:
                scores[design.sequence] = value
        if len(scored) != saved['cumulative_compute']:
            raise ValueError(f'incomplete compute snapshot for {sid} round {number}')
        eligible = [design for seq, design in scored.items() if seq not in seen]
        policy = 'positivity' if assay == FAST else 'mean' if number == 6 else 'ucb'
        for name in METHODS:
            arm = ARMS[name]
            model = MixedSequenceGP('shared', SequenceKernel(arm.kernel, features), scores).fit(history)
            chosen = rank_batch(model, eligible, assay, quota, policy, arm.batch)
            row = {'seed': seed, 'scenario': scenario, 'round': number, 'assay': assay, 'method': name,
                   'pool_size': len(eligible), 'observations': len(history), 'candidate_ids': [design.candidate_id for design in chosen]}
            if assay == FAST:
                offset = result['calibration']['fast_logit_offset']
                row['expected_positive_rate'] = float(np.mean([expit(oracle.fast_logit(design.sequence) + offset) for design in chosen]))
            else:
                refs = [oracle.reference(design.sequence) for design in chosen]
                row.update(hidden_hits=sum(x >= 7 for x in refs), best_reference_pkd=max(refs))
            records.append(row)
        for item in saved['wet']:
            seen.add(item['sequence'])
            if item['measurement'] is not None:
                history.append(measurement_datum(item['sequence'], assay, item['measurement']))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding='utf-8'))
    reference = [row for row in report['results'] if row['method'] == 'hill']
    if not reference:
        parser.error('the report must contain hill-climbing runs')
    rows = [row for trial in reference for row in replay(args.report.parent.resolve(), trial)]
    atomic_json_write(args.out, rows)


if __name__ == '__main__':
    main()
