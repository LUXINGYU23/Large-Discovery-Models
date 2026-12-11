"""Same-pool portfolio/exchange comparison, using public snapshots only."""
import json
import socket
import time
from unittest.mock import patch

import torch

from ldm_tts.engine.run_store import atomic_json_write
from tasks.minibinder.bo.contracts import DecisionContext
from tasks.minibinder.bo.modeling.features import SequenceFeatures
from tasks.minibinder.bo.modeling.representations import SequenceRepresentation
from tasks.minibinder.bo.policies import portfolio, batch_search
from tasks.minibinder.bo.runtime.batch import fit_posterior
from tasks.minibinder.repro.diagnostics.rollout_diagnostic import public_snapshot


def run(args):
    started = time.monotonic()
    torch.set_num_threads(1)
    result = dict(offline=True, evaluator_requests=0, network_attempts=0, hidden_oracle_read=False, comparisons=[])
    def forbid(*a, **kw):
        result['network_attempts'] += 1
        raise AssertionError('offline research diagnostic forbids evaluation/network')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with patch.object(socket.socket, 'connect', forbid), patch.object(socket, 'create_connection', forbid):
        for file in args.rollout_snapshot:
            data = public_snapshot(file)
            rep = SequenceRepresentation(args.bo_kernel, {s:SequenceFeatures(**f) for s,f in data['features'].items()})
            posterior = fit_posterior(data['sequences'], data['history'], rep, args)
            seen = {c:{data['sequences'][int(r[0])] for r in data['history'] if r[1] == c} for c in range(3)}
            for channel in (0, 1 if data['round'] <= 3 else 2):
                seed = args.seed+data['round']*100+channel
                _, support, _, _, _ = portfolio.prepare(posterior, rep, data['sequences'], seen,
                                                        data['round'], channel, args, seed)
                context = DecisionContext(posterior, rep, tuple(data['sequences']), tuple(data['history']),
                    data['round'], channel, seen, seed, tuple(support), tuple(support))
                row = dict(snapshot_sha256=data['sha256'], round=data['round'], channel=channel, pool_size=len(support))
                for method in ('portfolio', 'local_search'):
                    args.bo_batch_optimizer = method
                    t = time.monotonic()
                    record = batch_search.decide(context, args, deadline_seconds=60)
                    row[method] = dict(record, wall_seconds=time.monotonic()-t)
                # Actual old policy as an additional reference: its original 100-world
                # screening differs from the new 16-world search budget.
                row['original_portfolio'] = portfolio.decide(posterior, rep, data['sequences'], seen,
                    data['round'], channel, args, seed, support=support)
                result['comparisons'].append(row)
                atomic_json_write(args.out_dir/'diagnostic.json', result)
                print(json.dumps(dict(round=data['round'], channel=channel,
                    exchange_gain=row['local_search']['mean_gain_hits'],
                    seconds=row['local_search']['wall_seconds'])), flush=True)
            if time.monotonic()-started >= 3500:
                raise TimeoutError('offline acceptance exceeds wall budget')
    result.update(elapsed_s=time.monotonic()-started, passed=all(
        row[m]['wall_seconds'] < 60 for row in result['comparisons'] for m in ('portfolio','local_search')))
    atomic_json_write(args.out_dir/'diagnostic.json', result)
    return 0 if result['passed'] else 1
