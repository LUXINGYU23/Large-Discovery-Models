"""Public-only offline portfolio acceptance; zero evaluator imports or requests."""
import json
import socket
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from ldm_tts.engine.run_store import atomic_json_write
from tasks.minibinder.bo.policies import batch_rollout as light, portfolio
from tasks.minibinder.bo.runtime.batch import fit_posterior
from tasks.minibinder.bo.modeling.features import SequenceFeatures
from tasks.minibinder.bo.modeling.representations import SequenceRepresentation, ALPHABET
from tasks.minibinder.repro.diagnostics.rollout_diagnostic import public_snapshot


def run(args):
    started = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    result = dict(version=portfolio.VERSION, offline=True, evaluator_requests=0, network_attempts=0,
                  hidden_oracle_read=False, snapshots=[], sensitivity=[], passed=False)
    torch.set_num_threads(1)
    def forbid(*a, **k):
        result['network_attempts'] += 1
        raise AssertionError('offline diagnostic forbids network access')
    with patch.object(socket.socket, 'connect', forbid), patch.object(socket, 'create_connection', forbid):
        for si, path in enumerate(args.rollout_snapshot):
            data = public_snapshot(path)
            rep = SequenceRepresentation(args.bo_kernel, {s:SequenceFeatures(**f) for s,f in data['features'].items()},
                                         args.model_cache,args.encoder_device)
            t = time.monotonic()
            posterior = fit_posterior(data['sequences'],data['history'],rep,args)
            seen = {c:{data['sequences'][int(r[0])] for r in data['history'] if r[1]==c} for c in range(3)}
            snapshot = dict(source=str(path),sha256=data['sha256'],round=data['round'],fit_s=time.monotonic()-t,
                            training_counts={str(c):sum(r[1]==c for r in data['history']) for c in range(3)},decisions=[])
            result['snapshots'].append(snapshot)
            for channel in (0, 1 if data['round']<=3 else 2):
                record = portfolio.decide(posterior,rep,data['sequences'],seen,data['round'],channel,args,args.seed+si*1000+channel)
                snapshot['decisions'].append(record)
                atomic_json_write(args.out_dir/'diagnostic.json',result)
                print(json.dumps(dict(snapshot=si,channel=channel,seconds=record['elapsed_s'],
                                      policy=record['selected_policy'],gain=record['mean_gain_hits'])),flush=True)
                # Disable only this action's portfolio on exactly the same support and posterior.
                # C reverts to MF-KG plus the same no-compute gate, not forced no-compute.
                baseline = 'mfkg' if channel == 0 else ('positivity' if channel == 1 else
                                                       'hit_probability' if data['round'] == 6 else 'ucb')
                if data['round'] == 6 and channel == 2:
                    record['portfolio_disabled'] = dict(selected_policy=baseline, terminal=True,
                                                        selected_sequences=record['selected_sequences'])
                else:
                    ablation_started = time.monotonic()
                    problem, support, actions, _, _ = portfolio.prepare(
                        posterior,rep,data['sequences'],seen,data['round'],channel,args,
                        args.seed+si*1000+channel,support=record['support'])
                    ablation = portfolio.compare(problem,{baseline:actions[baseline]},args.batch_oracle_count,
                        record['screen_seed'],args.batch_gain_threshold_hits if channel == 0 else 0.,
                        ablation_started+60)
                    ablation['selected_sequences'] = ([] if ablation['selected_indices'] is None else
                                                       [support[i] for i in ablation['selected_indices']])
                    ablation['elapsed_s'] = time.monotonic()-ablation_started
                    record['portfolio_disabled'] = ablation
                atomic_json_write(args.out_dir/'diagnostic.json',result)
            # Fixed C lists, nested support sizes; no retuning after seeing results.
            if si in (0,len(args.rollout_snapshot)-1):
                root = snapshot['decisions'][0]
                all_roots = list(dict.fromkeys(s for row in root['proposals'].values() for s in row['sequences']))
                support = all_roots + [s for s in root['support'] if s not in all_roots]
                rng=np.random.default_rng(args.seed+999)
                while len(support)<1024:
                    s=''.join(rng.choice(list(ALPHABET),int(rng.choice(args.bo_search_lengths))))
                    if s not in support:support.append(s)
                # Draw once at 1024; restrict coherent worlds to nested sets.
                n=1024
                mu,cov=light.joint(posterior,rep,support*3,[1]*n+[2]*n+[0]*n)
                chol,jitter=light.factor(cov)
                master=dict(size=n,mean=mu,covariance=cov,factor=chol)
                draws=portfolio.worlds(master,100,args.seed+12345)
                for size in (256,512,1024):
                    ids=np.r_[np.arange(size),n+np.arange(size),2*n+np.arange(size)]
                    lookup={s:i for i,s in enumerate(support[:size])}
                    actions={'no_compute':None,**{k:[lookup[s] for s in row['sequences']] for k,row in root['proposals'].items()}}
                    p=dict(size=size,mean=mu[ids],covariance=cov[np.ix_(ids,ids)],channel=0,number=data['round'],
                           seen={c:{lookup[s] for s in seen[c] if s in lookup} for c in (1,2)})
                    t=time.monotonic()
                    v=portfolio.values(p,actions,(draws[0][:,ids],draws[1][:,:,:size],draws[2][:,:size]),t+60)
                    gains={k:portfolio.summary(np.asarray(x)-v['no_compute']) for k,x in v.items()}
                    result['sensitivity'].append(dict(snapshot=si,size=size,gains=gains,seconds=time.monotonic()-t,jitter=jitter))
                    atomic_json_write(args.out_dir/'diagnostic.json',result)
            if time.monotonic()-started>3500:
                raise TimeoutError('offline acceptance time budget exceeded')
    result.update(elapsed_s=time.monotonic()-started,passed=True)
    atomic_json_write(args.out_dir/'diagnostic.json',result)
    render(result,args.out_dir)
    result['elapsed_s']=time.monotonic()-started
    result['passed']=result['elapsed_s']<3600 and result['network_attempts']==0
    atomic_json_write(args.out_dir/'diagnostic.json',result)
    return 0 if result['passed'] else 1


def render(data,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[]
    for s in data['snapshots']:
        for r in s['decisions']:
            for policy,score in r.get('screen',{}).items():
                rows.append((f"R{s['round']} {'CBQ'[r['channel']]} {policy}",score['mean_gain_hits'],score['paired_se_hits']))
    fig,ax=plt.subplots(figsize=(10,max(5,len(rows)*.24)))
    ax.errorbar([r[1] for r in rows],np.arange(len(rows)),xerr=[1.96*r[2] for r in rows],fmt='o',capsize=2)
    ax.set_yticks(np.arange(len(rows)),[r[0] for r in rows]);ax.invert_yaxis();ax.axvline(0,color='grey',lw=1)
    ax.set_xlabel('Additional purified hits vs baseline (paired sampling 95% interval)')
    fig.tight_layout();fig.savefig(out/'portfolio-diagnostic.png',dpi=150);plt.close(fig)
    lines=['# C／B／Q 名单前瞻离线验收','',
           '仅使用公开观测；不读取隐藏 PRODIGY，不提交评分请求。筛选与确认使用独立随机样本。','',
           '|快照轮次|动作|筛选赢家|最终策略|独立复核新增命中|决策秒数|',
           '|---|---|---|---|---:|---:|']
    for s in data['snapshots']:
        for r in s['decisions']:
            lines.append(f"|{s['round']}|{'CBQ'[r['channel']]}|{r.get('screened_winner','—')}|{r['selected_policy']}|{r['mean_gain_hits']}|{r['elapsed_s']:.2f}|")
    lines += ['', '## 同快照关闭单个组件', '',
              '只关闭当前动作的名单比较，模型、代表集、随机样本和后续策略保持一致。',
              '关闭C比较仍用单份MF-KG名单和0.1门槛；关闭湿实验比较恢复原策略。', '',
              '|轮次|动作|开启时采用|关闭时采用|名单是否改变|',
              '|---|---|---|---|---|']
    for s in data['snapshots']:
        for r in s['decisions']:
            a=r['portfolio_disabled']
            changed=set(r['selected_sequences'])!=set(a['selected_sequences'])
            lines.append(f"|{s['round']}|{'CBQ'[r['channel']]}|{r['selected_policy']}|{a['selected_policy']}|{'是' if changed else '否'}|")
    lines += ['',f"累计诊断耗时（报告生成前）：{data['elapsed_s']:.2f} 秒。",'',
              '![各备选名单的配对收益](portfolio-diagnostic.png)','',
              '完整名单、复核误差及256／512／1024代表集敏感性见 `diagnostic.json`。',
              '这是固定后续策略下的模型内部估计，不是实际结构评分成绩。']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
