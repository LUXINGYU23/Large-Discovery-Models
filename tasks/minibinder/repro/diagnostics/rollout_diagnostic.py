"""Public-snapshot-only rollout diagnostic behind the standard task entrypoint."""
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from tasks.minibinder.bo.modeling.features import SequenceFeatures
from tasks.minibinder.bo.policies.rollout import RolloutProblem
from tasks.minibinder.bo.modeling.priors import sequence_prior_means, sequence_prior_metadata
from tasks.minibinder.bo.modeling.representations import SequenceRepresentation, SequenceCovariance, ALPHABET
from tasks.minibinder.bo.search.acquisition import WetAcquisition
from tasks.minibinder.bo.search.sequences import search
from tasks.minibinder.bo.policies.multi_fidelity import MultiFidelityValue
from tasks.minibinder.repro.synthetic_mf.numeric_information import Information
from tasks.minibinder.bo.modeling.gp import fit, inputs


def public_snapshot(path):
    source = json.loads(Path(path).read_text(encoding='utf-8'))
    if source.get('target_value_scale') != 'absolute_pKd':
        raise ValueError('snapshot must contain public absolute pKd history')
    # Explicit allowlist. No oracle scores, private files, evaluator references.
    sequences = source['sequences']
    history = source['history']
    for row in history:
        if len(row) != 5 or int(row[0]) != row[0] or not 0 <= int(row[0]) < len(sequences) or row[1] not in (0, 1, 2):
            raise ValueError('invalid public history row')
    current = source.get('current') or {}
    number = source.get('round', current.get('round', len(source.get('completed_rounds', []))+1))
    if int(number) != number or not 1 <= number <= 6:
        raise ValueError('snapshot must precede a remaining assay round')
    return dict(sequences=sequences,history=history,features=source.get('features',{}),round=int(number),
                provenance=source.get('provenance',{}),
                source=str(path),sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())


def prepare(data, args):
    rep = SequenceRepresentation(args.bo_kernel, {s:SequenceFeatures(**v) for s,v in data['features'].items()},
                                 args.model_cache, args.encoder_device)
    sequences = list(dict.fromkeys(data['sequences']))
    if len(sequences) != len(data['sequences']):
        raise ValueError('snapshot sequence index must be unique')
    vectors = torch.stack([rep.hard(s) for s in sequences])
    torch.manual_seed(args.seed)
    started = time.monotonic()
    gp = fit(data['history'],args.bo_components,args.bo_fit_steps,initial_corr=args.bo_prior_correlation,
             base_kernels=[SequenceCovariance(rep,2**q) for q in range(args.bo_components)],
             inducing_sites=vectors[torch.linspace(0,len(vectors)-1,min(12,len(vectors))).long()],
             input_values=vectors,channel_means=sequence_prior_means(args),target_sd=.2,
             prior_matrix=args.bo_prior_matrix)
    posterior = Information(gp,'local',args.seed,vector_inputs=True)
    rng = np.random.default_rng(args.seed)
    randoms = [''.join(rng.choice(list(ALPHABET),length)) for length in args.bo_search_lengths for _ in range(2)]
    optimizers = []
    for final in (True,False):
        ranking,_ = search(WetAcquisition(posterior,2,final=final),rep,sequences+randoms,
                           seed=args.seed,restarts=args.bo_restarts,maxiter=args.bo_maxiter,lengths=args.bo_search_lengths)
        optimizers.append([s for s,_ in ranking])
    references = list(dict.fromkeys(optimizers[0][:16]+randoms+sequences[:16]))
    sites = torch.stack([rep.hard(s) for s in references])
    kg = MultiFidelityValue(posterior,'mfkg',0,sites,integration=args.bo_mf_quadrature)
    ranking,_ = search(kg,rep,sequences+randoms,seed=args.seed,restarts=args.bo_restarts,
                       maxiter=args.bo_maxiter,lengths=args.bo_search_lengths,
                       blocked={sequences[int(r[0])] for r in data['history'] if r[1]==0})
    roots, sources = [], []
    computed = {sequences[int(r[0])] for r in data['history'] if r[1]==0}
    for origin, candidates, quota in [('kg', [s for s,_ in ranking],4),('mean',optimizers[0],2),('new',randoms,2)]:
        accepted = 0
        for s in candidates:
            if s not in roots and s not in computed:
                roots.append(s);sources.append(origin);accepted+=1
                if accepted==quota:break
        while accepted<quota:
            s=''.join(rng.choice(list(ALPHABET),int(rng.choice(args.bo_search_lengths))))
            if s not in roots and s not in computed:
                roots.append(s);sources.append(origin+'_random_fill');accepted+=1
    # Nested supports, with exactly the same query candidates in both arms.
    support = list(dict.fromkeys(roots+optimizers[0][:16]+optimizers[1][:16]+sequences))
    if len(support)>min(args.rollout_sizes):
        head=support[:40]
        rest=support[40:]
        order=rng.permutation(len(rest))
        support=head+[rest[i] for i in order]
    while len(support)<max(args.rollout_sizes):
        if len(support)%2:
            parent=sequences[int(rng.integers(len(sequences)))];v=list(parent)
            for i in rng.choice(len(v),size=int(rng.integers(1,3)),replace=False):
                v[i]=str(rng.choice(list(ALPHABET.replace(v[i],''))))
            s=''.join(v);rep.hard(s,parent=parent)
        else:
            s=''.join(rng.choice(list(ALPHABET),int(rng.choice(args.bo_search_lengths))))
        if s not in support:support.append(s)
    return rep,posterior,roots,sources,support,dict(fit_and_search_seconds=time.monotonic()-started,
        covariance=gp.covariance_diagnostics(),training_counts={str(c):sum(r[1]==c for r in data['history']) for c in (0,1,2)},
        model='public history refit, not a replay of live optimizer state')


def run_diagnostic(args):
    torch.set_num_threads(1)
    if args.dry_run:
        print(json.dumps(dict(diagnostic='rollout',snapshots=[str(p) for p in args.rollout_snapshot],
                              sizes=args.rollout_sizes,paths=args.rollout_paths,new_evaluation_requests=0)))
        return 0
    if args.rollout_utility == 'purified_hit_fraction':
        from tasks.minibinder.repro.diagnostics.rollout_hit_diagnostic import run
        return run(args)
    args.out_dir.mkdir(parents=True,exist_ok=True)
    all_records=[]; snapshots=[]
    for snapshot_index,path in enumerate(args.rollout_snapshot):
        data=public_snapshot(path)
        print('rollout snapshot',path,flush=True)
        rep,posterior,roots,sources,support,diagnostics=prepare(data,args)
        entry={**diagnostics,'source':data['source'],'sha256':data['sha256'],'round':data['round'],
               'provenance':data['provenance'],
               'roots':[dict(sequence=s,origin=o) for s,o in zip(roots,sources)],'sizes':[]}
        snapshots.append(entry)
        for size in sorted(set(args.rollout_sizes)):
            sequences=support[:size]; vectors=torch.stack([rep.hard(s) for s in sequences])
            root_vectors=torch.stack([rep.hard(s) for s in roots])
            query=torch.cat((inputs(vectors,1,vector=True),inputs(vectors,2,vector=True),inputs(root_vectors,0,vector=True)))
            with torch.no_grad():mu,cov=posterior.joint(query)
            lookup={s:i for i,s in enumerate(sequences)}
            seen={c:{lookup[data['sequences'][int(r[0])]] for r in data['history']
                     if r[1]==c and data['sequences'][int(r[0])] in lookup} for c in (1,2)}
            problem=RolloutProblem(mu.numpy(),cov.numpy(),size,len(roots),data['round'],seen=seen,
                final_policy=args.bo_final_policy, hit_pkd=9-math.log10(args.bo_hit_kd_nm),
                pessimistic_quantile=args.bo_pessimistic_quantile,
                target_sd=getattr(posterior.model, 'target_sd', .2))
            kg=MultiFidelityValue(posterior,'mfkg',0,vectors,integration=args.bo_mf_quadrature)
            with torch.no_grad():kg_values=[float(kg(v[None,None])) for v in root_vectors]
            entry['sizes'].append(dict(size=size,sequences=sequences,kg_values=kg_values,jitter=problem.jitter))
            selected=None
            for stage,paths in zip(('pilot','screen','confirm'),args.rollout_paths):
                seed=args.seed+snapshot_index*100000+{'pilot':1000,'screen':2000,'confirm':3000}[stage]
                records=problem.evaluate(paths,seed,roots=selected,horizons=tuple(args.rollout_horizons))
                for row in records:
                    row.update(snapshot=snapshot_index,size=size,stage=stage,sequence=roots[row['root']],
                               kg=kg_values[row['root']],compute_cost=args.compute_cost,quantitative_cost=args.quantitative_cost)
                all_records.extend(records)
                if stage=='screen':
                    selected=sorted({r['root'] for h in args.rollout_horizons for r in
                                     sorted([r for r in records if r['horizon']==h],key=lambda r:-r['gain'])[:2]})
                record=dict(diagnostic_only=True,new_evaluation_requests=0,hidden_oracle_read=False,
                    settings=dict(kernel=args.bo_kernel,components=args.bo_components,fit_steps=args.bo_fit_steps,
                        seed=args.seed,prior_pkd=args.bo_prior_pkd,prior_correlation=args.bo_prior_correlation,
                        prior_matrix=args.bo_prior_matrix,**sequence_prior_metadata(args),compute_noise_sd=.2,quantitative_noise_sd=.2,
                        pkd_bounds=[5.5,8.5],root_restarts=args.bo_restarts,root_iterations=args.bo_maxiter,
                        fixed_policy='binary positivity; Q UCB rounds 4-5; configured final policy',
                        final_policy=args.bo_final_policy,hit_kd_nm=args.bo_hit_kd_nm,
                        pessimistic_quantile=args.bo_pessimistic_quantile,
                        future_computations=0,refit_during_rollout=False),
                    posterior_update='Gaussian exact; probit/censored sequential moment matching',
                    terminal_utility='maximum sampled latent pKd over future delivered sequences',
                    search_approximation='nested finite supports; no global root optimum claim',
                    snapshots=snapshots,records=all_records)
                (args.out_dir/'rollout-results.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
                print(f'snapshot {snapshot_index} sites {size} {stage} paths {paths} seconds {records[0]["elapsed_stage_s"]:.2f}',flush=True)
    from tasks.minibinder.repro.reports.rollout_report import render
    render(record,args.out_dir)
    return 0
