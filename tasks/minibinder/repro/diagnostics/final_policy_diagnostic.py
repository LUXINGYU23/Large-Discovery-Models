"""Compare final recommendation rules from public history, without Hub calls."""
import json
import math
from statistics import NormalDist
import time

import numpy as np
from scipy.special import ndtr
import torch

from tasks.minibinder.repro.diagnostics.rollout_diagnostic import public_snapshot
from tasks.minibinder.repro.synthetic_mf.numeric_information import Information
from tasks.minibinder.bo.modeling.gp import fit, inputs
from tasks.minibinder.bo.modeling.features import SequenceFeatures
from tasks.minibinder.bo.modeling.representations import SequenceRepresentation, SequenceCovariance, ALPHABET
from tasks.minibinder.bo.search.acquisition import WetAcquisition
from tasks.minibinder.bo.search.sequences import search
from tasks.minibinder.bo.modeling.conditioning import GaussianState
from tasks.minibinder.bo.policies.rollout import select_batch
from tasks.minibinder.bo.modeling.priors import sequence_prior_means, sequence_prior_metadata


def identity(a, b):
    """Normalized edit similarity; not biological homology or structural identity."""
    previous = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1]+1, previous[j]+1, previous[j-1]+(x!=y)))
        previous = current
    return 1-previous[-1]/max(len(a),len(b))


def compare(mean, cov, sequences, excluded, hit_pkd, quantile, target_sd):
    n=len(sequences);out=[]
    # Rollout uses [B sites, Q sites]. Only Q is accessed for this final round.
    full_cov=np.zeros((2*n,2*n));full_cov[:n,:n]=np.eye(n);full_cov[n:,n:]=cov
    full_mean=np.r_[np.zeros(n),mean]
    for policy in ('mean','hit_probability','pessimistic_hit'):
        state=GaussianState(full_mean,full_cov)
        chosen=select_batch(state,n,2,32,excluded,final=True,final_policy=policy,
                            hit_pkd=hit_pkd,pessimistic_quantile=quantile,target_sd=target_sd)
        rows=[]
        for order,i in enumerate(chosen,1):
            mu=state.mean[n+i];var=state.variance[n+i]
            value=mu+NormalDist().inv_cdf(quantile)*math.sqrt(var+target_sd**2) if policy=='pessimistic_hit' else None
            rows.append(dict(order=order,sequence=sequences[i],mean=float(mu),sd=float(math.sqrt(var)),
                hit_probability=float(ndtr((mu-hit_pkd)/math.sqrt(max(var,1e-12)))),
                original_mean=float(mean[i]),original_sd=float(math.sqrt(max(cov[i,i],0))),
                original_hit_probability=float(ndtr((mean[i]-hit_pkd)/math.sqrt(max(cov[i,i],1e-12)))),
                fantasy_value=value))
            if value is not None:state.condition(n+i,value=value,noise=target_sd)
            elif policy=='mean' and order%4==0:
                for j in chosen[order-4:order]:
                    state.condition(n+j,value=state.mean[n+j],noise=.25)
        sub=cov[np.ix_(chosen,chosen)]
        scale=np.sqrt(np.diag(sub).clip(1e-12));corr=sub/np.outer(scale,scale)
        off=corr[np.triu_indices(32,1)]
        sim=np.eye(32)
        for i in range(32):
            for j in range(i):sim[i,j]=sim[j,i]=identity(sequences[chosen[i]],sequences[chosen[j]])
        pairs=sim[np.triu_indices(32,1)];np.fill_diagonal(sim,-np.inf)
        out.append(dict(policy=policy,selections=rows,
            expected_hits=sum(r['original_hit_probability'] for r in rows),
            mean_pairwise_posterior_correlation=float(off.mean()),
            max_pairwise_posterior_correlation=float(off.max()),
            mean_edit_similarity=float(pairs.mean()),mean_nearest_edit_similarity=float(sim.max(axis=1).mean()),
            pairs_above_90pct=int((pairs>=.9).sum()),total_pairs=496))
    return out


def run_diagnostic(args):
    if args.dry_run:
        print(json.dumps(dict(diagnostic='final_policy',new_evaluation_requests=0)))
        return 0
    torch.set_num_threads(1)
    start=time.monotonic();data=public_snapshot(args.rollout_snapshot[0])
    if data['round']!=6:raise ValueError('provide a snapshot before round six')
    rep=SequenceRepresentation(args.bo_kernel,{s:SequenceFeatures(**f) for s,f in data['features'].items()},
                               args.model_cache,args.encoder_device)
    historical=data['sequences'];vectors=torch.stack([rep.hard(s) for s in historical])
    torch.manual_seed(args.seed)
    gp=fit(data['history'],args.bo_components,args.bo_fit_steps,initial_corr=args.bo_prior_correlation,
           base_kernels=[SequenceCovariance(rep,2**q) for q in range(args.bo_components)],
           inducing_sites=vectors[torch.linspace(0,len(vectors)-1,min(12,len(vectors))).long()],
           input_values=vectors,channel_means=sequence_prior_means(args),target_sd=.2,
           prior_matrix=args.bo_prior_matrix)
    posterior=Information(gp,'local',args.seed,vector_inputs=True)
    blocked={historical[int(r[0])] for r in data['history'] if r[1]==2}
    hit_pkd=9-math.log10(args.bo_hit_kd_nm)
    seeds=[]
    for policy in ('mean','hit_probability'):
        acquisition=WetAcquisition(posterior,2,final=True,final_policy=policy,hit_pkd=hit_pkd)
        ranking,_=search(acquisition,rep,historical,seed=args.seed,restarts=args.bo_restarts,
                         maxiter=args.bo_maxiter,blocked=blocked,lengths=args.bo_search_lengths)
        seeds.extend(s for s,_ in ranking[:32])
    rng=np.random.default_rng(args.seed);size=max(args.rollout_sizes)
    support=list(dict.fromkeys(seeds+[s for s in historical if s not in blocked]))[:size]
    while len(support)<size:
        if len(support)%2:
            parent=historical[int(rng.integers(len(historical)))];v=list(parent)
            for i in rng.choice(len(v),2,replace=False):v[i]=str(rng.choice(list(ALPHABET.replace(v[i],''))))
            s=''.join(v);rep.hard(s,parent=parent)
        else:s=''.join(rng.choice(list(ALPHABET),int(rng.choice(args.bo_search_lengths))))
        if s not in blocked and s not in support:support.append(s)
    with torch.no_grad():mean,cov=posterior.joint(inputs(torch.stack([rep.hard(s) for s in support]),2,vector=True))
    result=compare(mean.numpy(),cov.numpy(),support,(),hit_pkd,args.bo_pessimistic_quantile,gp.target_sd)
    record=dict(diagnostic_only=True,new_evaluation_requests=0,hidden_oracle_read=False,
        source=data['source'],source_sha256=data['sha256'],provenance=data['provenance'],
        model='refit from public rounds 1-5; not original warm-start optimizer state',
        kernel=args.bo_kernel,seed=args.seed,fit_steps=args.bo_fit_steps,
        prior_correlation=args.bo_prior_correlation,prior_pkd=args.bo_prior_pkd,**sequence_prior_metadata(args),
        target_sd=gp.target_sd,hit_kd_nm=args.bo_hit_kd_nm,quantile=args.bo_pessimistic_quantile,
        support=support,common_candidate_count=len(support),training_counts={str(c):sum(r[1]==c for r in data['history']) for c in (0,1,2)},
        methods=result,elapsed_s=time.monotonic()-start)
    args.out_dir.mkdir(parents=True,exist_ok=True)
    (args.out_dir/'final-policy-comparison.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    labels={'mean':'后验均值','hit_probability':'达标概率','pessimistic_hit':'达标概率＋悲观 fantasy'}
    lines=['# 第六轮推荐策略：公开快照离线对照','',
        f'同一个公开历史重拟合后验、同一组 {len(support)} 条合法备选；每组推荐 32 条。未使用第六轮回执或隐藏评分。',
        '结果是离线预测诊断，不是实际命中率，也不是重放原运行的优化器状态。', '',
        '| 策略 | 原始后验期望命中数 | 平均预测相关性 | 平均最近邻编辑相似度 | 相似度≥90%的序列对 |',
        '|---|---:|---:|---:|---:|']
    for r in result:
        lines.append(f"| {labels[r['policy']]} | {r['expected_hits']:.2f}/32 | {r['mean_pairwise_posterior_correlation']:.3f} | {r['mean_nearest_edit_similarity']:.1%} | {r['pairs_above_90pct']}/496 |")
    lines += ['', '相似度定义为 1−编辑距离/较长序列长度，不表示结构同源性。所有期望命中数和相关性均由加入 fantasy 前的后验计算。',
              '悲观方案可能牺牲期望命中数来分散相关失败风险；仅靠本表不能证明实际命中改善。',
              '逐条名单及选择时／原始预测见同目录 final-policy-comparison.json。']
    (args.out_dir/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(diagnostic='final_policy', report=str(args.out_dir/'report.md'),
                          new_evaluation_requests=0, elapsed_s=record['elapsed_s'])))
    return 0
