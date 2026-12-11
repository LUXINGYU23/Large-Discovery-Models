"""Compare utility definitions on identical public-posterior rollout paths."""
import json
import math
import time

import torch

from tasks.minibinder.bo.policies.rollout import RolloutProblem, UTILITY_VERSION, UTILITIES
from tasks.minibinder.bo.modeling.priors import sequence_prior_metadata
from tasks.minibinder.bo.modeling.gp import inputs


def screen_union(records):
    return sorted({r['root'] for u in UTILITIES for r in
                   sorted((r for r in records if r['utility']==u),key=lambda r:(-r['gain'],r['root']))[:2]})


def run(args):
    from tasks.minibinder.repro.diagnostics.rollout_diagnostic import public_snapshot, prepare
    args.out_dir.mkdir(parents=True,exist_ok=True)
    result=dict(diagnostic_only=True,new_evaluation_requests=0,hidden_oracle_read=False,
        utility_version=UTILITY_VERSION,denominator=96,
        legacy_definition='maximum latent pKd across all future assay lists, including supernatant',
        new_definition='future unfrozen purified hits / 96; fixed earlier contribution cancels',
        settings=dict(seed=args.seed,kernel=args.bo_kernel,components=args.bo_components,
            fit_steps=args.bo_fit_steps,prior_pkd=args.bo_prior_pkd,prior_correlation=args.bo_prior_correlation,
            **sequence_prior_metadata(args),
            prior_matrix=args.bo_prior_matrix,final_policy=args.bo_final_policy,
            hit_kd_nm=args.bo_hit_kd_nm,pessimistic_quantile=args.bo_pessimistic_quantile,
            root_restarts=args.bo_restarts,root_iterations=args.bo_maxiter,
            root_lengths=args.bo_search_lengths,root_quadrature=args.bo_mf_quadrature,
            compute_noise_sd=.2,quantitative_noise_sd=.2,pkd_bounds=[5.5,8.5],
            sizes=args.rollout_sizes,paths=args.rollout_paths,compute_cost=args.compute_cost,
            threshold_hits_per_cost=[0,.05,.1,.25,.5],online_threshold_selected=False,
            future_computations=0,refit_during_rollout=False),
        posterior_update='Gaussian exact; probit/censored sequential moment matching',
        search_approximation='nested finite supports; no global root optimum claim',snapshots=[],records=[])
    def save():
        from ldm_tts.engine.run_store import atomic_json_write
        atomic_json_write(args.out_dir/'rollout-results.json',result)
    for si,path in enumerate(args.rollout_snapshot):
        data=public_snapshot(path)
        rep,posterior,roots,origins,support,diagnostics=prepare(data,args)
        snap={**diagnostics,'source':data['source'],'sha256':data['sha256'],'round':data['round'],
              'aligned_sequences':sum(bool(v.get('alignment')) for v in data['features'].values()),
              'provenance':data['provenance'],'roots':[dict(sequence=s,origin=o) for s,o in zip(roots,origins)],'sizes':[]}
        result['snapshots'].append(snap)
        for size in sorted(set(args.rollout_sizes)):
            seqs=support[:size];vectors=torch.stack([rep.hard(s) for s in seqs])
            query=torch.cat((inputs(vectors,1,vector=True),inputs(vectors,2,vector=True),
                             inputs(torch.stack([rep.hard(s) for s in roots]),0,vector=True)))
            with torch.no_grad():mu,cov=posterior.joint(query)
            lookup={s:i for i,s in enumerate(seqs)}
            seen={c:{lookup[data['sequences'][int(r[0])]] for r in data['history']
                     if r[1]==c and data['sequences'][int(r[0])] in lookup} for c in (1,2)}
            p=RolloutProblem(mu.numpy(),cov.numpy(),size,len(roots),data['round'],seen=seen,
                final_policy=args.bo_final_policy,hit_pkd=9-math.log10(args.bo_hit_kd_nm),
                pessimistic_quantile=args.bo_pessimistic_quantile,target_sd=posterior.model.target_sd,
                utility='purified_hit_fraction')
            details={'size':size,'sequences':seqs,'jitter':p.jitter}
            snap['sizes'].append(details)
            stages=[('pilot',args.rollout_paths[0],1000),('screen',args.rollout_paths[1],2000),
                    ('confirm',args.rollout_paths[2],3000)]
            if size==max(args.rollout_sizes):
                stages += [('dense',512,4000),('replicate',512,5000)]
            selected=None
            for stage,paths,offset in stages:
                started=time.monotonic()
                rows=p.evaluate(paths,args.seed+offset,roots=selected,horizons=('remaining_rounds',),utilities=UTILITIES)
                for r in rows:
                    r.update(snapshot=si,size=size,stage=stage,sequence=roots[r['root']],compute_cost=args.compute_cost)
                    if r['utility']=='purified_hit_fraction':
                        r.update(gain_hits=96*r['gain'],gain_percentage_points=100*r['gain'])
                        r['threshold_diagnostics']=[dict(required_hits_per_cost=h,
                            fraction_per_cost=h/96,decision='compute' if r['gain']>h/96*args.compute_cost else 'stop',
                            uncertain=r['interval95'][0]<=h/96*args.compute_cost<=r['interval95'][1])
                            for h in result['settings']['threshold_hits_per_cost']]
                result['records'].extend(rows)
                if stage=='screen':
                    selected=screen_union(rows)
                    details['frozen_confirm_roots']=selected
                    details['screen_winners']={u:max((r for r in rows if r['utility']==u),key=lambda r:r['gain'])['root'] for u in UTILITIES}
                save()
                print(json.dumps(dict(snapshot=si,round=data['round'],size=size,stage=stage,paths=paths,
                                      seconds=time.monotonic()-started,roots=len(rows)//2)),flush=True)
    from tasks.minibinder.repro.reports.rollout_hit_report import render
    render(result,args.out_dir)
    return 0
