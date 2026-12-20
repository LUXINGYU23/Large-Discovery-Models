from tasks.minibinder.bo.settings import resolve
"""Finite-support paired C32 rollout; no optimizer or model fitting inside paths."""
import hashlib
import json
import math
import time

import numpy as np
import torch
from scipy.special import ndtri

from ldm_tts.engine.run_store import atomic_json_write
from tasks.minibinder.bo.modeling.conditioning import GaussianState
from tasks.minibinder.bo.policies.rollout import trajectory, select_batch
from tasks.minibinder.bo.modeling.representations import ALPHABET, SequenceRepresentation
from tasks.minibinder.bo.search.acquisition import WetAcquisition
from tasks.minibinder.bo.search.sequences import search
from tasks.minibinder.bo.policies.multi_fidelity import MultiFidelityValue
from tasks.minibinder.bo.modeling.gp import inputs
from tasks.minibinder.bo.modeling.priors import sequence_prior_metadata

VERSION = 'batch32-discrete-finite-rollout-v2'


from tasks.minibinder.bo.policies.batch_rollout import joint, factor, kg_batch, representatives, build_problem, evaluate, bounded_evaluate, nested_problem


class OuterOracle:
    """Independent persistent joint prior draw, extended in batches; never used by policy."""
    def __init__(self,prior,rep,seed):
        self.prior,self.rep,self.seed=prior,rep,seed
        self.rng=np.random.default_rng(seed);self.keys=[];self.values=[];self.cache={}
    def extend(self,keys):
        keys=[key for key in dict.fromkeys(keys) if key not in self.cache]
        if not keys:return
        allkeys=self.keys+keys
        mu,cov=joint(self.prior,self.rep,[s for s,c in allkeys],[c for s,c in allkeys])
        n=len(self.keys);mean=mu[n:];sub=cov[n:,n:]
        if n:
            chol,_=factor(cov[:n,:n]);cross=np.linalg.solve(chol,cov[:n,n:])
            mean=mean+cross.T@np.linalg.solve(chol,np.asarray(self.values)-mu[:n])
            sub=sub-cross.T@cross
        chol,_=factor((sub+sub.T)*.5)
        values=mean+chol@self.rng.standard_normal(len(keys))
        for key,val in zip(keys,values):self.cache[key]=float(val)
        self.keys.extend(keys);self.values.extend(values.tolist())
    def report(self,sequence,channel,number):
        value=self.cache[sequence,channel]
        seed=int.from_bytes(hashlib.sha256(f'{self.seed}:{sequence}:{channel}:{number}'.encode()).digest()[:8],'little')
        z=np.random.default_rng(seed).normal()
        if channel==1:return 'binary',float(value+z>0),-math.inf,math.inf
        value+=.2*z
        if channel==2 and value<5.5:return 'interval',None,-math.inf,5.5
        if channel==2 and value>8.5:return 'interval',None,8.5,math.inf
        return 'exact',value,-math.inf,math.inf


def run(args):
    from tasks.minibinder.repro.diagnostics.batch_compute_diagnostic import fit_model, summarize, render
    if args.bo_acquisition_optimizer!='discrete_local':raise ValueError('lightweight acceptance requires discrete_local')
    if args.compute_acquisition!='mfkg':raise ValueError('this diagnostic preserves MF-KG C proposals')
    if args.batch_oracle_count!=100:raise ValueError('formal lightweight diagnostic requires 100 oracle paths')
    if args.dry_run:return 0
    torch.set_num_threads(1)
    started=time.time();out=args.out_dir;out.mkdir(parents=True,exist_ok=True)
    if (out/'batch-diagnostic.json').exists():raise ValueError('use a new directory; never mix implementations')
    rng=np.random.default_rng(args.seed)
    from tasks.minibinder.bo.search.domain import random_sequences
    sequences=random_sequences(rng,64)
    initial=sequences.copy();history=[];rep=SequenceRepresentation(args.bo_kernel,{},args.model_cache,args.encoder_device)
    prior=fit_model(initial,[],rep,args);oracle=OuterOracle(prior,rep,args.seed+90000000)
    data=dict(version=VERSION,started_at=started,settings=dict(seed=args.seed,oracles=100,threshold_hits=args.batch_gain_threshold_hits,
              prior_matrix=args.bo_prior_matrix,binding_probability=args.bo_prior_binding_probability,kernel=args.bo_kernel,
              prior_pkd=args.bo_prior_pkd,**sequence_prior_metadata(args),
              optimizer=args.bo_acquisition_optimizer,fit_steps=args.bo_fit_steps,
              repeat_compute=getattr(args,'batch_compute_until_stop',False)),rounds=[],sensitivity=[],compute_decisions=[],
              new_evaluation_requests=0,hidden_prodigy_read=False,initial_observations=0)
    def save():
        data['elapsed_s']=time.time()-started
        data['history']=[[v if not isinstance(v,float) or math.isfinite(v) else None for v in row] for row in history]
        data['sequences']=sequences
        atomic_json_write(out/'batch-diagnostic.json',data)
    def deadline():
        if time.time()-started>3300:raise TimeoutError('diagnostic performance failure; reserved report budget exhausted')
    try:
        for number in range(1,7):
            round_start=time.monotonic();round_compute=0
            for attempt in range(1,1+max(1,args.compute_ceiling//32)):
                deadline();stage={};t=time.monotonic()
                posterior=fit_model(sequences,history,rep,args);stage['fit_s']=time.monotonic()-t
                seen={c:{sequences[int(row[0])] for row in history if row[1]==c} for c in (0,1,2)}
                print(f'Round {number}: discrete MF-KG proposal',flush=True);t=time.monotonic()
                batch,records,searchlog,proposals=kg_batch(posterior,rep,sequences,seen[0],args,args.seed+number*1000+(attempt-1)*100000)
                stage['candidate_search_s']=time.monotonic()-t
                assert len(set(batch))==32 and not set(batch)&seen[0]
                t=time.monotonic();support=representatives(posterior,rep,sequences,batch,proposals,args,args.seed+number*2000+(attempt-1)*100000)
                stage['representation_support_s']=time.monotonic()-t
                current=out/f'round-{number}'/f'compute-{attempt:03d}';current.mkdir(parents=True)
                atomic_json_write(current/'input.json',dict(support=support,batch=batch,selections=records,search=searchlog,
                    history=[[v if not isinstance(v,float) or math.isfinite(v) else None for v in row] for row in history],sequences=sequences.copy()))
                t=time.monotonic()
                master=build_problem(posterior,rep,support if number in (1,6) and attempt==1 else support[:512],batch,seen,number,args)
                drng=np.random.default_rng(args.seed+number*10000+(attempt-1)*100000)
                draws=(master['mean']+drng.standard_normal((100,len(master['mean'])))@master['factor'].T,
                       drng.standard_normal((100,6,master['size'])),drng.standard_normal((100,32)))
                problem,main_draws=nested_problem(master,512,draws)
                stage['joint_posterior_s']=time.monotonic()-t
                paths,elapsed=bounded_evaluate(problem,100,args.seed+number*10000+(attempt-1)*100000,
                                              deadline_seconds=60-stage['joint_posterior_s'],draws=main_draws)
                stage['rollout_s']=elapsed;stage['estimate_total_s']=stage['joint_posterior_s']+elapsed
                decision=summarize(paths,args.batch_gain_threshold_hits,compute_cost=args.compute_cost)
                atomic_json_write(current/'paired-paths.json',paths)
                print(f'Round {number} / C batch {attempt}: gain={decision["mean_gain_hits"]:.3f}, execute={decision["execute"]}, estimate={stage["estimate_total_s"]:.2f}s',flush=True)
                if number in (1,6) and attempt==1:
                    for size in (256,512,1024):
                        deadline();ts=time.monotonic()
                        p,d=nested_problem(master,size,draws)
                        other=paths if size==512 else bounded_evaluate(p,100,args.seed+number*10000+(attempt-1)*100000,draws=d)[0]
                        data['sensitivity'].append(dict(round=number,size=size,**summarize(other,args.batch_gain_threshold_hits),
                                                       elapsed_s=time.monotonic()-ts,shared_oracle_draws=True))
                    atomic_json_write(current/'sensitivity.json',data['sensitivity'])
                t=time.monotonic();outer=GaussianState(problem['mean'],problem['covariance']);n=512
                new_rows=[]
                def add(sequence,channel,receipt):
                    if sequence not in sequences:sequences.append(sequence)
                    kind,v,lo,hi=receipt
                    new_rows.append([sequences.index(sequence),channel,math.nan if v is None else v,lo,hi])
                if decision['execute']:
                    oracle.extend([(s,0) for s in batch])
                    for j,s in enumerate(batch):
                        receipt=oracle.report(s,0,number);add(s,0,receipt)
                        outer.condition(2*n+j,*receipt)
                history.extend(new_rows)
                executed=32 if decision['execute'] else 0
                round_compute+=executed
                stage['outer_compute_feedback_s']=time.monotonic()-t
                data['compute_decisions'].append(dict(round=number,attempt=attempt,decision=decision,
                    executed_compute_count=executed,cumulative_compute=sum(row[1]==0 for row in history),
                    compute_sequences=batch,timing=stage,trial_dir=str(current.relative_to(out)),
                    covariance=posterior.model.covariance_diagnostics()))
                save()
                stop_reason='nonpositive_estimated_gain' if not decision['execute'] else 'one_batch_limit'
                if not decision['execute'] or not getattr(args,'batch_compute_until_stop',False):break
                if sum(row[1]==0 for row in history)+32>args.compute_ceiling:
                    stop_reason='compute_safety_ceiling';break
                rep.cache={s:v for s,v in rep.cache.items() if s in set(sequences)}
            new_rows=[];t=time.monotonic()
            channel=1 if number<=3 else 2
            chosen_ids=select_batch(outer,n,channel,32,problem['seen'][channel],final=number==6,
                group=args.bo_wet_group,final_policy=args.bo_final_policy,pessimistic_quantile=args.bo_pessimistic_quantile)
            chosen=[support[i] for i in chosen_ids]
            assert len(set(chosen))==32 and not set(chosen)&seen[channel]
            oracle.extend([(s,channel) for s in chosen])
            for s in chosen:add(s,channel,oracle.report(s,channel,number))
            history.extend(new_rows)
            actual_hits=sum(oracle.cache[s,2]>=resolve(args).hit_pkd for s in chosen) if channel==2 else None
            stage['outer_feedback_s']=time.monotonic()-t;stage['round_total_s']=time.monotonic()-round_start
            data['rounds'].append(dict(round=number,decision=decision,compute_sequences=batch,
                executed_compute_count=round_compute,compute_decision_count=attempt,stop_reason=stop_reason,wet_sequences=chosen,
                outer_purified_hits=actual_hits,timing=stage,covariance=posterior.model.covariance_diagnostics()))
            save();print(json.dumps(dict(round=number,timing=stage)),flush=True)
        data['finished_at']=time.time();data['performance_passed']=time.time()-started<3600 and all(r['timing']['estimate_total_s']<60 for r in data['rounds'])
        save();render(data,out);render_sensitivity(data,out);render_overview(data,out)
        if getattr(args,'batch_compute_until_stop',False):render_convergence(data,out)
        data['finished_at']=time.time();save()
        print('COMPLETE '+str(data['elapsed_s']),flush=True)
        return 0
    except BaseException as exc:
        data['failure']=str(exc);data['performance_passed']=False;save();raise


def render_sensitivity(data,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans']
    plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,number in zip(axes,(1,6)):
        rows=[r for r in data['sensitivity'] if r['round']==number]
        ax.errorbar([r['size'] for r in rows],[r['mean_gain_hits'] for r in rows],
                    yerr=[1.96*r['paired_se_hits'] for r in rows],fmt='o-')
        ax.axhline(0,c='gray',ls='--');ax.set_title(f'第 {number} 轮决策前：同一批 32 条 C')
        ax.set_xlabel('嵌套代表序列数量');ax.set_ylabel('预计新增纯化命中数（±1.96 SE）')
    fig.savefig(out/'support-sensitivity.png',dpi=160);plt.close(fig)


def render_overview(data,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans']
    plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(1,3,figsize=(14,4.6),layout='constrained')
    rows=data['rounds'];x=np.arange(1,7)
    axes[0].errorbar(x,[r['decision']['mean_gain_hits'] for r in rows],
        yerr=[1.96*r['decision']['paired_se_hits'] for r in rows],fmt='o-',color='#156da9',capsize=4)
    axes[0].axhline(0,color='#9b412e',ls='--');axes[0].set_title('32 条 C 对后续纯化名单的收益')
    axes[0].set_ylabel('预计新增命中数（±1.96 SE）')
    bottom=np.zeros(6)
    for key,label,color in [('fit_s','GP 拟合','#8064a2'),('candidate_search_s','离散提案','#d88a24'),
                            ('representation_support_s','表征与代表集','#72a6ac'),('estimate_total_s','联合后验与100组前瞻','#247a59')]:
        y=np.array([r['timing'][key] for r in rows]);axes[1].bar(x,y,bottom=bottom,label=label,color=color);bottom+=y
    axes[1].set_title('决策耗时（不含额外敏感性诊断）');axes[1].set_ylabel('秒');axes[1].legend(fontsize=8)
    axes[2].step(x,np.cumsum([r['executed_compute_count'] for r in rows]),where='mid',lw=2,c='#156da9')
    axes[2].scatter(x,np.cumsum([r['executed_compute_count'] for r in rows]),c='#156da9')
    axes[2].set_title('实际执行的外层模拟计算');axes[2].set_ylabel('累计 C 观测条数')
    for ax in axes:ax.set_xlabel('外部指定实验轮次');ax.set_xticks(x);ax.grid(axis='y',alpha=.2)
    fig.suptitle('轻量六轮前瞻验收 · seed 42 · 纯 GP 后验模拟（非 PRODIGY 评分）',fontsize=14)
    fig.savefig(out/'lightweight-overview.png',dpi=180);plt.close(fig)


def render_convergence(data,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans']
    plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for number,ax in enumerate(axes.flat,1):
        rows=[r for r in data['compute_decisions'] if r['round']==number]
        ax.errorbar([r['attempt'] for r in rows],[r['decision']['mean_gain_hits'] for r in rows],
            yerr=[1.96*r['decision']['paired_se_hits'] for r in rows],fmt='o-',capsize=3)
        ax.axhline(0,color='gray',ls='--');ax.set_title(f'湿实验第 {number} 轮之前')
        ax.set_xlabel('第几次 C32 决策');ax.set_ylabel('预计新增纯化命中数')
        ax.set_xticks([r['attempt'] for r in rows])
    fig.suptitle('同一湿实验轮内反复计算至停止 · GP 后验模拟，非 PRODIGY')
    fig.savefig(out/'compute-convergence.png',dpi=160);plt.close(fig)
