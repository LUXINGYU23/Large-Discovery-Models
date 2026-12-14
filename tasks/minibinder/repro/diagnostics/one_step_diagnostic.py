"""Paired same-pool acquisition comparison; public snapshots, zero evaluation IO."""
import json
import socket
import time
from unittest.mock import patch

import torch

from ldm_tts.engine.run_store import atomic_json_write
from tasks.minibinder.bo.contracts import DecisionContext
from tasks.minibinder.bo.modeling.features import SequenceFeatures
from tasks.minibinder.bo.modeling.representations import SequenceRepresentation
from tasks.minibinder.bo.policies import batch_search
from tasks.minibinder.bo.runtime.batch import fit_posterior
from tasks.minibinder.bo.settings import resolve
from tasks.minibinder.repro.diagnostics.rollout_diagnostic import public_snapshot


def run(args):
    torch.set_num_threads(1)
    started=time.monotonic()
    settings=resolve(args)
    output=dict(evaluator_requests=0, network_attempts=0, hidden_oracle_read=False, comparisons=[])
    def forbid(*a,**kw):
        output['network_attempts']+=1
        raise AssertionError('offline one-step diagnostic forbids network access')
    args.out_dir.mkdir(parents=True,exist_ok=True)
    with patch.object(socket.socket,'connect',forbid), patch.object(socket,'create_connection',forbid):
        for path in args.rollout_snapshot:
            data=public_snapshot(path)
            # Explicit candidate list; no discovery from artifacts or evaluator files.
            candidates=tuple(json.loads(path.read_text(encoding='utf-8'))['candidates'])
            rep=SequenceRepresentation(args.bo_kernel,{s:SequenceFeatures(**v) for s,v in data['features'].items()})
            posterior=fit_posterior(data['sequences'],data['history'],rep,args)
            seen={c:{data['sequences'][int(r[0])] for r in data['history'] if r[1]==c} for c in range(3)}
            for channel in (0,1 if data['round']<=3 else 2):
                ctx=DecisionContext(posterior,rep,tuple(data['sequences']),tuple(data['history']),
                    data['round'],channel,seen,args.seed+data['round']*100+channel,
                    candidates=candidates,representers=candidates,settings=settings)
                row=dict(snapshot_sha256=data['sha256'],round=data['round'],channel=channel,pool_size=len(candidates))
                for horizon in ('one_step','remaining_rounds'):
                    args.bo_acquisition_horizon=horizon
                    latest=[]
                    before=time.monotonic()
                    try:
                        record=batch_search.decide(ctx,args,deadline_seconds=60,publish=latest.append)
                    except TimeoutError:
                        if not latest:raise
                        record=dict(latest[-1],time_protection=True)
                    row[horizon]=dict(record,wall_seconds=time.monotonic()-before)
                row['overlap']=len(set(row['one_step']['selected_sequences']) & set(row['remaining_rounds']['selected_sequences']))
                output['comparisons'].append(row)
                atomic_json_write(args.out_dir/'diagnostic.json',output)
                print(json.dumps({k:row[k] for k in ('round','channel','pool_size','overlap')}),flush=True)
            if time.monotonic()-started>3500:
                raise TimeoutError('offline comparison exceeded wall budget')
    args.bo_acquisition_horizon='one_step'
    output.update(elapsed_s=time.monotonic()-started,completed=True)
    atomic_json_write(args.out_dir/'diagnostic.json',output)
    return 0
