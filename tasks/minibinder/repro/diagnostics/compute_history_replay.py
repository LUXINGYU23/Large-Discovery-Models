"""Real public C-prefix replay; fixed B/Q histories, no new evaluation service calls."""
import hashlib
import json
import math
import time

import numpy as np
import torch

from ldm_tts.engine.run_store import atomic_json_write
from tasks.minibinder.bo.modeling.features import SequenceFeatures
from tasks.minibinder.bo.modeling.representations import SequenceRepresentation, SequenceCovariance
from tasks.minibinder.bo.modeling.posterior import FrozenPosterior
from tasks.minibinder.bo.modeling.priors import sequence_prior_means, sequence_prior_metadata
from tasks.minibinder.bo.modeling.gp import fit, inputs
from tasks.minibinder.repro.diagnostics.rollout_diagnostic import public_snapshot
from tasks.minibinder.repro.diagnostics.lightweight_batch_diagnostic import kg_batch, representatives, build_problem, bounded_evaluate
from tasks.minibinder.repro.diagnostics.batch_compute_diagnostic import summarize

STAGES=(('before_B',1,0,0,'无湿实验反馈'),('after_B',4,96,0,'上清完成'),
        ('after_Q1',5,96,32,'已有一轮定量'),('after_Q2',6,96,64,'已有两轮定量'))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=True).encode()).hexdigest()


def select_history(initial,source,count,b_count,q_count):
    if initial['history']:raise ValueError('initial snapshot must have zero observations')
    channels={c:[r for r in source['history'] if r[1]==c] for c in (0,1,2)}
    if any(n>len(channels[c]) for c,n in ((0,count),(1,b_count),(2,q_count))):
        raise ValueError('requested observations exceed available public history')
    selected=channels[0][:count]+channels[1][:b_count]+channels[2][:q_count]
    sequences=list(initial['sequences']);rows=[];identities=[]
    for r in selected:
        sequence=source['sequences'][int(r[0])]
        if sequence not in sequences:sequences.append(sequence)
        value=math.nan if r[2] is None else r[2]
        lower=-math.inf if r[3] is None else r[3];upper=math.inf if r[4] is None else r[4]
        rows.append([sequences.index(sequence),r[1],value,lower,upper])
        identities.append([sequence,r[1],r[2],r[3],r[4]])
    return sequences,rows,identities


def fit_replay(sequences,history,rep,initial,args):
    # Keep inducing anchors fixed across prefixes; no future sequence used to choose them.
    vectors=torch.stack([rep.hard(s) for s in sequences])
    anchors=torch.stack([rep.hard(s) for s in initial])
    torch.manual_seed(args.seed)
    gp=fit(history,args.bo_components,args.bo_fit_steps,initial_corr=args.bo_prior_correlation,
        base_kernels=[SequenceCovariance(rep,2**q) for q in range(args.bo_components)],
        inducing_sites=anchors[torch.linspace(0,len(anchors)-1,min(12,len(anchors))).long()],
        input_values=vectors,channel_means=sequence_prior_means(args),target_sd=.2,prior_matrix=args.bo_prior_matrix)
    with torch.no_grad():gp(inputs(vectors[:1],0,vector=True))
    return FrozenPosterior(gp)


def stop_summary(rows):
    rows=sorted(rows,key=lambda r:r['c_count'])
    def qualifies(r,robust=False):
        return all((x['interval95_hits'][1] if robust else x['mean_gain_hits'])<=0 for x in r['replicates'])
    first=next((r['c_count'] for r in rows if qualifies(r)),None)
    persistent=next((r['c_count'] for i,r in enumerate(rows) if len(rows)-i>=2 and all(qualifies(x) for x in rows[i:])),None)
    robust=next((r['c_count'] for i,r in enumerate(rows) if len(rows)-i>=2 and all(qualifies(x,True) for x in rows[i:])),None)
    return dict(first_both_replicates_stop=first,persistent_observed_tail_stop=persistent,
                persistent_upper_bound_stop=robust,maximum_observed_c=max(r['c_count'] for r in rows),
                global_convergence_proven=False)


def run(args):
    if args.bo_acquisition_optimizer!='discrete_local' or args.compute_acquisition!='mfkg':
        raise ValueError('historical replay uses the current discrete MF-KG proposal')
    if args.dry_run:return 0
    torch.set_num_threads(1)
    initial,source=map(public_snapshot,args.rollout_snapshot)
    a=initial['provenance'].get('source');b=source['provenance'].get('source')
    if not a or a!=b:raise ValueError('initial/history provenance must identify the same campaign')
    crows=[r for r in source['history'] if r[1]==0]
    if len({source['sequences'][int(r[0])] for r in crows})!=len(crows):
        raise ValueError('prefix requires unique C measurement sequences')
    counts=args.replay_compute_counts or list(range(0,len(crows)+1,32))
    counts=sorted(set(counts))
    out=args.out_dir;out.mkdir(parents=True,exist_ok=True)
    destination=out/'compute-history-replay.json'
    if destination.exists():raise ValueError('use a new replay directory')
    started=time.time()
    data=dict(version='real-C-prefix-fixed-BQ-v1',started_at=started,records=[],summaries={},
        source=dict(path=source['source'],sha256=source['sha256'],provenance=source['provenance']),
        initial=dict(path=initial['source'],sha256=initial['sha256']),
        settings=dict(counts=counts,replicates=args.replay_replicates,paths_per_replicate=args.batch_oracle_count,
                      kernel=args.bo_kernel,prior_matrix=args.bo_prior_matrix,binding_probability=args.bo_prior_binding_probability,
                      prior_pkd=args.bo_prior_pkd,**sequence_prior_metadata(args),
                      seed=args.seed,fit_steps=args.bo_fit_steps,representatives=512,threshold_hits=0,
                      inducing_anchors='12 fixed sequences from initial snapshot'),
        new_evaluation_requests=0,hidden_oracle_read=False,
        interpretation='retrospective C masking with B/Q fixed; not a chronological policy rerun')
    def save():
        data['elapsed_s']=time.time()-started
        atomic_json_write(destination,data)
    try:
        for si,(name,number,b_count,q_count,label) in enumerate(STAGES):
            for count in counts:
                if time.time()-started>3300:raise TimeoutError('replay diagnostic exceeded performance budget')
                t=time.monotonic();seqs,history,identities=select_history(initial,source,count,b_count,q_count)
                features={s:SequenceFeatures(**v) for s,v in source['features'].items() if s in seqs}
                rep=SequenceRepresentation(args.bo_kernel,features,args.model_cache,args.encoder_device)
                posterior=fit_replay(seqs,history,rep,initial['sequences'],args);fit_s=time.monotonic()-t
                seen={c:{seqs[int(r[0])] for r in history if r[1]==c} for c in (0,1,2)}
                t=time.monotonic()
                batch,selections,searchlog,proposals=kg_batch(posterior,rep,seqs,seen[0],args,args.seed+si*1000)
                search_s=time.monotonic()-t
                t=time.monotonic()
                support=representatives(posterior,rep,seqs,batch,proposals,args,args.seed+si*2000,size=512)
                problem=build_problem(posterior,rep,support,batch,seen,number,args)
                prepare_s=time.monotonic()-t
                trial=out/name/f'C-{count:03d}';trial.mkdir(parents=True)
                atomic_json_write(trial/'input.json',dict(sequences=seqs,history=identities,representatives=support,
                    batch=batch,selections=selections,search=searchlog,starting_assay_round=number))
                record=dict(stage=name,label=label,round=number,c_count=count,b_count=b_count,q_count=q_count,
                    fixed_wet_sha256=fingerprint([r for r in identities if r[1]!=0]),
                    compute_prefix_sha256=fingerprint([r for r in identities if r[1]==0]),
                    trial_dir=str(trial.relative_to(out)),replicates=[],fit_s=fit_s,search_s=search_s,
                    prepare_s=prepare_s,covariance=posterior.model.covariance_diagnostics())
                for repeat in range(args.replay_replicates):
                    seed=args.seed+si*10000+repeat*1000000
                    paths,elapsed=bounded_evaluate(problem,args.batch_oracle_count,seed,
                                                  deadline_seconds=60-prepare_s)
                    summary=summarize(paths,0.,compute_cost=args.compute_cost)
                    summary.update(seed=seed,estimate_s=prepare_s+elapsed)
                    record['replicates'].append(summary)
                    atomic_json_write(trial/f'paired-{repeat}.json',paths)
                data['records'].append(record)
                data['summaries'][name]=stop_summary([r for r in data['records'] if r['stage']==name])
                save()
                print(json.dumps(dict(stage=label,C=count,gains=[r['mean_gain_hits'] for r in record['replicates']],
                                      estimate_s=[r['estimate_s'] for r in record['replicates']])),flush=True)
        data['finished_at']=time.time();save();render(data,out);annotate_path_diagnostics(data,out);save()
        return 0
    except BaseException as exc:
        data['failure']=str(exc);save();raise


def render(data,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for (name,number,b,q,label),ax in zip(STAGES,axes.flat):
        rows=[r for r in data['records'] if r['stage']==name]
        for repeat,color in enumerate(('#146da6','#ce6326')):
            ax.errorbar([r['c_count'] for r in rows],[r['replicates'][repeat]['mean_gain_hits'] for r in rows],
                yerr=[1.96*r['replicates'][repeat]['paired_se_hits'] for r in rows],fmt='o-',capsize=2,
                color=color,label=f'独立估计 {repeat+1}',alpha=.85)
        ax.axhline(0,c='black',ls='--',lw=1);ax.set_title(f'{label}（固定 B={b}，Q={q}）')
        ax.set_xlabel('已揭示的历史真实 ipSAE 条数');ax.set_ylabel('追加 C32 的预计新增纯化命中数')
        ax.set_xticks(data['settings']['counts']);ax.grid(alpha=.15);ax.legend(fontsize=9)
    fig.suptitle('历史真实 C 前缀回放 · 新 C 的收益由后验前瞻估计 · 误差条 ±1.96 SE',fontsize=14)
    fig.savefig(out/'real-C-stopping-curves.png',dpi=170);plt.close(fig)


def annotate_path_diagnostics(data,out):
    """Expose posterior utility saturation without accessing external reference scores."""
    for row in data['records']:
        for i,summary in enumerate(row['replicates']):
            paths=json.loads((out/row['trial_dir']/f'paired-{i}.json').read_text(encoding='utf-8'))
            summary['direct_expected_remaining_hits']=float(np.mean([
                sum(p['direct']['purified_hits_by_round'].values()) for p in paths]))
            summary['computed_expected_remaining_hits']=float(np.mean([
                sum(p['computed']['purified_hits_by_round'].values()) for p in paths]))
            summary['remaining_purified_slots']=32*(7-max(4,row['round']))
            summary['mean_list_replacements']=float(np.mean([
                sum(len(set(a)^set(b))/2 for a,b in zip(p['direct']['lists'],p['computed']['lists'])) for p in paths]))
            summary['zero_gain_paths']=sum(p['gain_hits']==0 for p in paths)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for (name,number,b,q,label),ax in zip(STAGES,axes.flat):
        rows=[r for r in data['records'] if r['stage']==name]
        for repeat,color in enumerate(('#146da6','#ce6326')):
            ax.plot([r['c_count'] for r in rows],[100*r['replicates'][repeat]['direct_expected_remaining_hits']/
                r['replicates'][repeat]['remaining_purified_slots'] for r in rows],'o-',c=color,label=f'估计 {repeat+1}')
        ax.set_ylim(0,105);ax.axhline(100,c='gray',ls='--');ax.set_title(label)
        ax.set_xlabel('已揭示的历史真实 ipSAE 条数');ax.set_ylabel('模型预计后续名单达标比例（%）');ax.legend(fontsize=8)
    fig.suptitle('直接继续送测的后验预测：接近100%时，模型内追加信息的提升空间很小')
    fig.savefig(out/'predicted-hit-saturation.png',dpi=160);plt.close(fig)
