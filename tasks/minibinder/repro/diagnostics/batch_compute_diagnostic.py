from tasks.minibinder.bo.settings import resolve
"""Zero-data, six-round mock environment with a 32-C paired rollout decision.

This entrypoint has no Hub/evaluator imports. The outer sampled environment is
independent of the 100 posterior worlds used at each decision.
"""
import copy
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

from ldm_tts.engine.run_store import atomic_json_write
from tasks.minibinder.bo.modeling.posterior import ConditionalPosterior, FrozenPosterior
from tasks.minibinder.repro.legacy.policy_simulation import SampledOracle, apply_report, compute_batch, wet_batch, simulate_future
from tasks.minibinder.bo.modeling.representations import ALPHABET, SequenceRepresentation, SequenceCovariance
from tasks.minibinder.bo.modeling.priors import sequence_prior_means, sequence_prior_metadata
from tasks.minibinder.repro.synthetic_mf.numeric_information import Information
from tasks.minibinder.bo.modeling.gp import fit, inputs

VERSION = 'batch32-paired-oracles-v1'
_PAYLOAD = None


def _worker_init(payload):
    global _PAYLOAD
    torch.set_num_threads(1)
    _PAYLOAD = payload


def paired_world(payload, index):
    # Copy the representation/model together: each world has its own lazy caches.
    posterior, rep, starts, seen, number, batch, args = copy.deepcopy(payload)
    seed = args.seed*1000000+number*10000+index
    oracle = SampledOracle(posterior, rep, seed)
    after = ConditionalPosterior(posterior)
    receipts = [oracle.report(s,0,number) for s in batch]
    for sequence,receipt in zip(batch,receipts):
        apply_report(after,rep,sequence,0,receipt)
    # Both arms see identical available sequences, including root batch members.
    starts = list(dict.fromkeys(starts+batch))
    direct = simulate_future(posterior,oracle,rep,starts,seen,number,args,seed=seed)
    computed = simulate_future(after,oracle,rep,starts,seen,number,args,seed=seed)
    delta = computed['hits']-direct['hits']
    return dict(index=index,seed=seed,direct=direct,computed=computed,gain_hits=delta,
                gain_fraction=delta/96,oracle_sites=len(oracle.cache))


def _worker(index):
    return paired_world(_PAYLOAD,index)


def summarize(paths, threshold, batch_size=32, compute_cost=1.):
    values=np.asarray([p['gain_hits'] for p in paths],dtype=float)
    if len(values)<2 or not np.isfinite(values).all():
        raise ValueError('finite paired estimates from at least two oracles required')
    mean=float(values.mean());se=float(values.std(ddof=1)/math.sqrt(len(values)))
    return dict(mean_gain_hits=mean,paired_se_hits=se,interval95_hits=[mean-1.96*se,mean+1.96*se],
                gain_fraction=mean/96,denominator=96,threshold_hits=threshold,
                execute=mean>threshold,uncertain=mean-1.96*se<=threshold<=mean+1.96*se,
                decision_rule='paired mean > whole-batch threshold; overlap does not halt',
                batch_size=batch_size,batch_cost=batch_size*compute_cost,oracles=len(paths))


def fit_model(sequences,history,rep,args):
    torch.manual_seed(args.seed)
    vectors=torch.stack([rep.hard(s) for s in sequences])
    gp=fit(history,args.bo_components,args.bo_fit_steps,initial_corr=args.bo_prior_correlation,
        base_kernels=[SequenceCovariance(rep,2**q) for q in range(args.bo_components)],
        inducing_sites=vectors[torch.linspace(0,len(vectors)-1,min(12,len(vectors))).long()],
        input_values=vectors,channel_means=sequence_prior_means(args),target_sd=.2,
        prior_matrix=args.bo_prior_matrix)
    # Initialize the standard variational strategy before extracting its moments.
    with torch.no_grad():gp(inputs(vectors[:1],0,vector=True))
    return FrozenPosterior(gp)


def save_oracle(oracle):
    return dict(seed=oracle.seed,latent=[dict(sequence=s,channel=c,value=v) for (s,c),v in oracle.cache.items()],
                rng=oracle.rng.bit_generator.state)


def restore_oracle(record,posterior,rep):
    oracle=SampledOracle(posterior,rep,record['seed'])
    for row in record['latent']:
        s,c,value=row['sequence'],row['channel'],row['value']
        oracle.cache[s,c]=value
        oracle.state.condition(inputs(rep.hard(s),c,vector=True),value=value,noise=0.)
    oracle.rng.bit_generator.state=record['rng']
    return oracle


def legacy_run(args):
    if args.compute_acquisition not in ('mfkg','mfmes'):
        raise ValueError('batch proposal must use an existing MF-KG/MF-MES acquisition')
    if args.dry_run:
        print(json.dumps(dict(mode=VERSION,oracles=args.batch_oracle_count,new_evaluation_requests=0)))
        return 0
    torch.set_num_threads(1)
    args.out_dir.mkdir(parents=True,exist_ok=True)
    path=args.out_dir/'batch-diagnostic.json'
    settings=dict(seed=args.seed,kernel=args.bo_kernel,components=args.bo_components,
        prior_matrix=args.bo_prior_matrix,**sequence_prior_metadata(args),
        acquisition=args.compute_acquisition,oracles=args.batch_oracle_count,
        threshold_hits=args.batch_gain_threshold_hits,restarts=args.bo_restarts,maxiter=args.bo_maxiter,
        fit_steps=args.bo_fit_steps,final_policy=args.bo_final_policy,compute_cost=args.compute_cost,
        wet_group=args.bo_wet_group,lengths=args.bo_search_lengths,quadrature=args.bo_mf_quadrature,
        samples=args.bo_mf_samples,quantile=args.bo_pessimistic_quantile,hit_kd_nm=args.bo_hit_kd_nm)
    rng=np.random.default_rng(args.seed)
    initial=[''.join(rng.choice(list(ALPHABET),length)) for length in args.bo_search_lengths for _ in range(16)]
    rep=SequenceRepresentation(args.bo_kernel,{},args.model_cache,args.encoder_device)
    prior=fit_model(initial,[],rep,args)
    if path.exists():
        state=json.loads(path.read_text(encoding='utf-8'))
        if state['settings']!=settings:raise ValueError('resume settings differ')
        sequences=state['sequences'];history=state['history']
        # Nulls stand for the NaN/Infinity fields of public observation rows.
        history=[[i,c,math.nan if v is None else v,-math.inf if lo is None else lo,
                  math.inf if hi is None else hi] for i,c,v,lo,hi in history]
        oracle=restore_oracle(state['outer_oracle'],prior,rep)
    else:
        sequences=initial.copy();history=[]
        oracle=SampledOracle(prior,rep,args.seed+90000000)
        state=dict(version=VERSION,settings=settings,initial_observations=0,rounds=[],
                   new_evaluation_requests=0,hidden_prodigy_read=False,started_at=time.time())
    def save():
        state.update(sequences=sequences,history=[[v if not isinstance(v,float) or math.isfinite(v) else None
                                                for v in row] for row in history],outer_oracle=save_oracle(oracle))
        atomic_json_write(path,state)
    save()
    for number in range(len(state['rounds'])+1,7):
        current=args.out_dir/f'round-{number}';current.mkdir(exist_ok=True)
        posterior=fit_model(sequences,history,rep,args)
        seen={c:{sequences[int(r[0])] for r in history if r[1]==c} for c in range(3)}
        batch_path=current/'compute-batch.json'
        if batch_path.exists():
            frozen=json.loads(batch_path.read_text(encoding='utf-8'));batch=frozen['sequences']
        else:
            print(f'round {number}: selecting 32 C locations',flush=True)
            batch,records=compute_batch(posterior,rep,sequences,seen[0],args,seed=args.seed+number*1000)
            atomic_json_write(batch_path,dict(sequences=batch,selections=records))
        if len(batch)!=32 or len(set(batch))!=32 or set(batch)&seen[0]:raise ValueError('invalid frozen C batch')
        payload=(posterior,rep,sequences,seen,number,batch,args)
        results=[];missing=[]
        for j in range(args.batch_oracle_count):
            result_path=current/f'oracle-{j:03d}.json'
            if result_path.exists():results.append(json.loads(result_path.read_text(encoding='utf-8')))
            else:missing.append(j)
        if args.batch_oracle_workers>1 and missing:
            with ProcessPoolExecutor(max_workers=args.batch_oracle_workers,initializer=_worker_init,initargs=(payload,)) as pool:
                futures={pool.submit(_worker,j):j for j in missing}
                for future in as_completed(futures):
                    try:
                        result=future.result()
                    except BaseException:
                        import traceback
                        traceback.print_exc()
                        for waiting in futures:waiting.cancel()
                        raise
                    results.append(result)
                    atomic_json_write(current/f"oracle-{result['index']:03d}.json",result)
                    print(f'round {number}: {len(results)}/{args.batch_oracle_count} paired oracles',flush=True)
        else:
            for j in missing:
                result=paired_world(payload,j);results.append(result)
                atomic_json_write(current/f'oracle-{j:03d}.json',result)
                print(f'round {number}: {len(results)}/{args.batch_oracle_count} paired oracles',flush=True)
        results.sort(key=lambda r:r['index'])
        decision=summarize(results,args.batch_gain_threshold_hits,compute_cost=args.compute_cost)
        temporary=ConditionalPosterior(posterior)
        new_rows=[]
        def observe(sequence,channel):
            receipt=oracle.report(sequence,channel,number)
            if sequence not in sequences:sequences.append(sequence)
            kind,value,lo,hi=receipt
            new_rows.append([sequences.index(sequence),channel,math.nan if value is None else value,lo,hi])
            apply_report(temporary,rep,sequence,channel,receipt)
        if decision['execute']:
            for sequence in batch:observe(sequence,0)
        # Providing candidates is not itself a computation: both choices see the batch.
        starts=list(dict.fromkeys(sequences+batch))
        chosen,_=wet_batch(temporary,rep,starts,seen[1 if number<=3 else 2],number,args,
                           seed=args.seed+number*10000)
        channel=1 if number<=3 else 2
        for sequence in chosen:observe(sequence,channel)
        history.extend(new_rows)
        actual_hits=sum(oracle.latent(s,2)>=resolve(args).hit_pkd for s in chosen) if channel==2 else None
        state['rounds'].append(dict(round=number,decision=decision,compute_sequences=batch,
            executed_compute_count=32 if decision['execute'] else 0,wet_sequences=chosen,
            outer_purified_hits=actual_hits,covariance=posterior.model.covariance_diagnostics()))
        save();render(state,args.out_dir)
        print(json.dumps(dict(round=number,**decision,outer_purified_hits=actual_hits)),flush=True)
    state['finished_at']=time.time();save();render(state,args.out_dir)
    return 0


def render(data,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=data['rounds'];x=[r['round'] for r in rows]
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    axes[0].errorbar(x,[r['decision']['mean_gain_hits'] for r in rows],
        yerr=[1.96*r['decision']['paired_se_hits'] for r in rows],fmt='o-',color='#1670b5')
    axes[0].axhline(data['settings']['threshold_hits'],ls='--',color='gray')
    axes[0].set_ylabel('Expected additional purified hits / 32 C batch')
    axes[1].step(x,np.cumsum([r['executed_compute_count'] for r in rows]),where='post')
    axes[1].set_ylabel('C observations executed in outer mock world')
    for ax in axes:ax.set_xlabel('Assay round');ax.set_xticks(range(1,7));ax.grid(alpha=.2)
    fig.savefig(out/'batch-decisions.png',dpi=160);plt.close(fig)
    lines=['# 32 条计算批次的前瞻决策','',
        f"从无观测开始；每轮{data['settings']['oracles']}组联合后验临时 oracle。全部为 GP 后验模拟，不是 PRODIGY 评分。",
        '采集函数负责组批，配对前瞻负责执行或跳过。误差跨零仍按点估计判断，不能据此声称稳定正收益。','',
        '|轮次|预计新增命中 ± 1.96 SE|执行 C 数|外层模拟纯化命中|','|---|---:|---:|---:|']
    for r in rows:
        d=r['decision'];lines.append(f"|{r['round']}|{d['mean_gain_hits']:.3f} ± {1.96*d['paired_se_hits']:.3f}|{r['executed_compute_count']}|{r['outer_purified_hits']}|")
    (out/'report.md').write_text('\n'.join(lines)+'\n\n![Decisions](batch-decisions.png)\n',encoding='utf-8')


def run(args):
    if getattr(args, 'bo_acquisition_optimizer', 'discrete_local') == 'discrete_local':
        from tasks.minibinder.repro.diagnostics.lightweight_batch_diagnostic import run as lightweight_run
        return lightweight_run(args)
    return legacy_run(args)
