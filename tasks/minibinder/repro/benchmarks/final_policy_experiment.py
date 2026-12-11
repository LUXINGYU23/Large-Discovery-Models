"""Freeze final-round recommendations, then score them through the shared Hub."""
import hashlib
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ldm_tts.engine.run_store import atomic_json_write
from tasks.minibinder.repro.diagnostics.rollout_diagnostic import public_snapshot
from tasks.minibinder.repro.synthetic_mf.numeric_information import Information
from tasks.minibinder.bo.modeling.gp import fit, inputs
from tasks.minibinder.bo.modeling.features import SequenceFeatures
from tasks.minibinder.bo.modeling.representations import SequenceRepresentation, SequenceCovariance
from tasks.minibinder.repro.legacy.policy_simulation import wet_batch
from tasks.minibinder.bo.modeling.priors import sequence_prior_means, sequence_prior_metadata


def manifest_hash(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def freeze(args):
    if args.dry_run:
        print(json.dumps(dict(mode='final_policy_freeze',policies=3,per_policy=32,new_evaluation_requests=0)))
        return 0
    torch.set_num_threads(1)
    path = args.out_dir/'frozen-final-lists.json'
    if path.exists():
        raise ValueError('frozen final lists already exist; choose a new output directory')
    data = public_snapshot(args.rollout_snapshot[0])
    if data['round'] != 6:
        raise ValueError('only public observations before round six may be used')
    rep = SequenceRepresentation(args.bo_kernel, {s:SequenceFeatures(**f) for s,f in data['features'].items()},
                                 args.model_cache, args.encoder_device)
    seqs = data['sequences']; vectors = torch.stack([rep.hard(s) for s in seqs])
    torch.manual_seed(args.seed)
    gp = fit(data['history'], args.bo_components, args.bo_fit_steps, initial_corr=args.bo_prior_correlation,
        base_kernels=[SequenceCovariance(rep, 2**q) for q in range(args.bo_components)],
        inducing_sites=vectors[torch.linspace(0,len(vectors)-1,min(12,len(vectors))).long()],
        input_values=vectors, channel_means=sequence_prior_means(args), target_sd=.2, prior_matrix=args.bo_prior_matrix)
    posterior = Information(gp, 'local', args.seed, vector_inputs=True)
    blocked = {seqs[int(r[0])] for r in data['history'] if r[1]==2}
    methods = []
    for policy in ('mean', 'hit_probability', 'pessimistic_hit'):
        chosen, records = wet_batch(posterior, rep, seqs, blocked, 6, args, seed=args.seed, policy=policy)
        assert len(chosen)==len(set(chosen))==32 and not set(chosen)&blocked
        methods.append(dict(policy=policy, selections=records,
                            expected_hits=sum(r['original_hit_probability'] for r in records)))
        print(json.dumps(dict(policy=policy, frozen_count=len(chosen))), flush=True)
    record = dict(version='final-round-frozen-v1', source=data['source'], source_sha256=data['sha256'],
        provenance=data['provenance'], seed=args.seed, target=args.target_construct,
        training_counts={str(c):sum(r[1]==c for r in data['history']) for c in range(3)},
        kernel=args.bo_kernel, components=args.bo_components, fit_steps=args.bo_fit_steps,
        prior_matrix=args.bo_prior_matrix, **sequence_prior_metadata(args),
        covariance=gp.covariance_diagnostics(), methods=methods, excluded_purified=sorted(blocked),
        search=dict(restarts=args.bo_restarts,maxiter=args.bo_maxiter,lengths=args.bo_search_lengths,
                    group=args.bo_wet_group,quantile=args.bo_pessimistic_quantile),
        new_evaluation_requests=0, hidden_oracle_read=False,
        model='one common refit from public pre-round-six data; not original optimizer replay')
    args.out_dir.mkdir(parents=True,exist_ok=True)
    atomic_json_write(path, dict(payload=record, sha256=manifest_hash(record)))
    print(str(path), flush=True)
    return 0


def validate_manifest(envelope):
    record = envelope['payload']
    if envelope['sha256'] != manifest_hash(record):
        raise ValueError('frozen manifest hash mismatch')
    if {m['policy'] for m in record['methods']} != {'mean','hit_probability','pessimistic_hit'}:
        raise ValueError('expected three frozen final policies')
    for method in record['methods']:
        sequences = [r['sequence'] for r in method['selections']]
        if len(sequences)!=32 or len(set(sequences))!=32 or set(sequences)&set(record['excluded_purified']):
            raise ValueError('invalid final recommendation list')
    return record


def score(args):
    from tasks.minibinder.bo.runtime.feedback import StructureFeedback
    from tasks.minibinder.core.schedule import Schedule, AFFINITY, FAST
    from tasks.minibinder.prodigy_oracle import read_reference
    envelope = json.loads(args.final_policy_manifest.read_text(encoding='utf-8'))
    record = validate_manifest(envelope)
    if args.target_construct != record['target'] or args.seed != record['seed']:
        raise ValueError('score settings must match frozen recommendations')
    if args.dry_run:
        print(json.dumps(dict(mode='final_policy_score',manifest_sha256=envelope['sha256'],
                              planned_requests=96,new_evaluation_requests=0)))
        return 0
    schedule = Schedule(tuple([(FAST,32)]*3+[(AFFINITY,32)]*3))
    args.out_dir.mkdir(parents=True,exist_ok=True)
    binding=args.out_dir/'frozen-manifest.json'
    if binding.exists() and json.loads(binding.read_text(encoding='utf-8'))['sha256'] != envelope['sha256']:
        raise ValueError('output directory belongs to another frozen manifest')
    atomic_json_write(binding,envelope)
    summary = dict(version='final-policy-prodigy-v1', manifest_sha256=envelope['sha256'],
                   target=record['target'], seed=record['seed'], started_at=time.time(), methods=[])
    sources=[]
    # Register and submit all methods before waiting. No model/selection after this point.
    for method in record['methods']:
        root=args.out_dir/method['policy']; root.mkdir(exist_ok=True)
        rows=[dict(candidate_id=f'final-{i:02d}',sequence=r['sequence'],round=6)
              for i,r in enumerate(method['selections'])]
        atomic_json_write(root/'candidates.json',rows)
        settings=SimpleNamespace(**vars(args))
        settings.candidates=root/'candidates.json';settings.out_dir=root;settings.features=None
        settings.simulation_wait_seconds=args.simulation_wait_seconds or 21600
        settings.campaign_id=args.campaign_id+'-'+method['policy']
        feedback=StructureFeedback(settings,schedule)
        feedback.register(dict(experiment='final_policy_comparison',policy=method['policy'],
                               manifest_sha256=envelope['sha256'],prior_rounds=5),schedule)
        feedback.begin_round(6)
        jobs=[(r,feedback.submit(r['sequence'],AFFINITY)) for r in rows]
        atomic_json_write(root/'submitted.json',dict(manifest_sha256=envelope['sha256'],jobs=jobs))
        sources.append((method,root,feedback,jobs))
    for method,root,feedback,jobs in sources:
        results=[]
        for row,eid in jobs:
            feedback.collect(eid,row['sequence'],AFFINITY)
            detail=feedback.detail(eid)
            result=dict(sequence=row['sequence'],request_id=eid,state=detail['state'],
                        failure=detail.get('failure'),provenance=detail['provenance'],receipt=detail.get('result'))
            if detail['state']=='SUCCEEDED':
                # Only the evaluation/reporting process reads the private reference.
                kd=read_reference(args.final_reference_root/'compute'/'artifacts',
                                  args.final_reference_root/'oracle-private'/'artifacts',
                                  detail['spec'],detail['provenance'],None)
                result.update(kd_molar=kd,kd_nm=kd*1e9,hit=kd<=1e-7)
            results.append(result);atomic_json_write(root/'scores.json',results)
            print(json.dumps(dict(policy=method['policy'],completed=len(results),state=detail['state'])),flush=True)
        valid=[r for r in results if 'kd_nm' in r]
        summary['methods'].append(dict(policy=method['policy'],results=results,submitted=32,
            valid=len(valid),hits=sum(r['hit'] for r in valid),
            median_kd_nm=float(np.median([r['kd_nm'] for r in valid])) if valid else None,
            predicted_hits=method['expected_hits']))
        atomic_json_write(root/'hub-status.json',dict(state='completed',updated_at=time.time(),round=6))
        atomic_json_write(args.out_dir/'final-scores.json',summary)
    summary['finished_at']=time.time()
    atomic_json_write(args.out_dir/'final-scores.json',summary)
    render(summary,args.out_dir)
    return 0


def render(data,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from tasks.minibinder.repro.diagnostics.final_policy_diagnostic import identity
    available={font.name for font in font_manager.fontManager.ttflist}
    for name in ('Microsoft YaHei','Noto Sans CJK SC','SimHei'):
        if name in available:
            plt.rcParams['font.family']=name
            break
    labels={'mean':'后验均值','hit_probability':'达标概率','pessimistic_hit':'达标概率＋悲观 fantasy'}
    fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
    colors=['#1670b5','#d24a2f','#15805c'];rng=np.random.default_rng(42)
    lines=['# 第六轮推荐策略：真实 PRODIGY 结构评分','',
           '名单全部冻结后才评分。数值为原始预测 Kd，不是湿实验实测或带噪模拟回执。','',
           '|策略|预测命中|PRODIGY 达标/送测|成功评分|中位数 nM|平均最近邻编辑相似度|',
           '|---|---:|---:|---:|---:|---:|']
    similarities=[]
    for i,m in enumerate(data['methods']):
        values=[r['kd_nm'] for r in m['results'] if 'kd_nm' in r]
        ax.scatter(i+rng.uniform(-.16,.16,len(values)),values,color=colors[i],alpha=.75)
        if values:ax.plot([i-.18,i+.18],[np.median(values)]*2,color='black',lw=2)
        sequences=[r['sequence'] for r in m['results']]
        matrix=np.eye(len(sequences))
        for a in range(len(sequences)):
            for b in range(a):matrix[a,b]=matrix[b,a]=identity(sequences[a],sequences[b])
        pairs=matrix[np.triu_indices(len(sequences),1)];np.fill_diagonal(matrix,-np.inf)
        nearest=float(matrix.max(1).mean())
        similarities.append(dict(policy=m['policy'],mean_pairwise_edit_similarity=float(pairs.mean()),
                                 mean_nearest_edit_similarity=nearest,pairs_at_least_90pct=int((pairs>=.9).sum())))
        lines.append(f"|{labels[m['policy']]}|{m['predicted_hits']:.2f}/32|{m['hits']}/32|{m['valid']}|{m['median_kd_nm']}|{nearest:.1%}|")
    ax.axhline(100,ls='--',color='gray',label='100 nM');ax.set_yscale('log')
    ax.set_xticks(range(3),[labels[m['policy']]+f"\n达标 {m['hits']}/32" for m in data['methods']])
    ax.set_ylabel('原始 PRODIGY 预测 Kd（nM，越低越好）');ax.legend();ax.grid(axis='y',alpha=.2)
    ax.set_title('固定前五轮历史：第六轮推荐策略对照')
    fig.savefig(out/'final-policy-prodigy.png',dpi=170);plt.close(fig)
    atomic_json_write(out/'sequence-similarity.json',similarities)
    (out/'report.md').write_text('\n'.join(lines)+'\n\n![Kd](final-policy-prodigy.png)\n',encoding='utf-8')
