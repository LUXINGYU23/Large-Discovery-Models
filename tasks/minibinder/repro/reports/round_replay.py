"""Incremental Chinese report for paired small-data predictive experiments."""
import collections
import csv
import json
from pathlib import Path
import time

import numpy as np

from tasks.minibinder.repro.diagnostics.kernel_benchmark import save
from tasks.minibinder.repro.diagnostics.round_replay_metrics import evaluate

CONTRASTS = [('B','B+C32'),('B','B+C64'),('Q','Q+B'),('Q','Q+C32'),('Q','Q+C64'),
             ('Q+B','Q+B+C32'),('Q+B','Q+B+C64'),('Q+C32','Q+B+C32'),('Q+C64','Q+B+C64')]


def gated_factorial_effects(cells):
    """Paired loss reductions; average fit seeds before pooling data splits."""
    names = ('product', 'gated_no_full_ssk', 'gated_no_hamming',
             'gated_kmer_splitssk_protbert')
    blocks = collections.defaultdict(dict)
    for c in cells:
        if c['kernel'] in names:
            key = (c['protocol_signature'], c['round'], c['condition'], c['model'], c['case'], c['seed'])
            blocks[key][c['kernel']] = c
    grouped = collections.defaultdict(lambda: collections.defaultdict(list))
    for key, block in blocks.items():
        if not set(names) <= set(block):
            continue
        metric = 'log_loss' if key[1] <= 3 else 'nll'
        full, no_s, no_h, neither = [block[n]['metrics'][metric] for n in names]
        values = dict(full_ssk_with_hamming=no_s-full, full_ssk_without_hamming=neither-no_h,
                      hamming_with_full_ssk=no_h-full, hamming_without_full_ssk=neither-no_s,
                      interaction=no_s+no_h-full-neither)
        strict = all(block[n]['fit_status'] in ('converged', 'prior_only') for n in names)
        for mode in ('budget', 'converged_only') if strict else ('budget',):
            for effect, value in values.items():
                grouped[(*key[:4], mode, metric, effect)][key[4]].append(value)
    output=[]
    for key, by_case in sorted(grouped.items()):
        per_case={case:float(np.mean(values)) for case,values in sorted(by_case.items())}
        values=list(per_case.values())
        output.append(dict(zip(('protocol','round','condition','model','fit_filter','metric','effect'),key),
                           cases=len(values),paired_initializations=sum(map(len,by_case.values())),
                           mean_gain=float(np.mean(values)),positive_cases=sum(v>0 for v in values),
                           per_case=per_case))
    return output


def report(directory):
    root=Path(directory); out=root/'report';out.mkdir(exist_ok=True)
    m=json.loads((root/'manifest.json').read_text());eps={e['id']:e for e in m['episodes']}
    sequence_kernels = sorted({c['kernel'] for c in m['cells']})
    channel_models = sorted({c['model'] for c in m['cells']})
    results={p.stem:json.loads(p.read_text()) for p in (root/'results').glob('*.json')}
    states=collections.Counter(r['status'] for r in results.values())
    cells=[]; lookup={}
    for cell in m['cells']:
        r=results.get(cell['job']); ep=eps[cell['episode']]
        if not r or not r.get('predictions'):continue
        mu=np.array([v['mean'] for v in r['predictions']]);var=np.array([v['variance'] for v in r['predictions']])
        if [p['index'] for p in r['predictions']] != [t['index'] for t in ep['test']]:
            raise ValueError('prediction/test index mismatch')
        metrics=evaluate(ep['test'],mu,var,m['thresholds_nm'])
        strata={}
        cs={t['sequence'] for t in ep['train'] if t['channel']==0}
        bs={t['sequence'] for t in ep['train'] if t['channel']==1}
        for name,s in [('available_self_C',cs),('available_self_B',bs),('no_self_auxiliary',None)]:
            ix=[i for i,t in enumerate(ep['test']) if (t['sequence'] in s if s is not None else t['sequence'] not in cs|bs)]
            strata[name]=evaluate([ep['test'][i] for i in ix],mu[ix],var[ix],m['thresholds_nm'])
        item=dict(**cell,case=ep['session'],round=ep['round'],protocol=ep['scoring_family'],
                  protocol_signature=ep['session'].split('-split')[0] if ep['visibility_basis'].startswith('random_') else
                  json.dumps(ep['channel_protocols'],sort_keys=True),
                  fit_status=r['status'],metrics=metrics,strata=strata)
        cells.append(item)
        lookup[(cell['episode'],cell['kernel'],cell['model'],cell['seed'],cell['condition'])]=item
    paired=[]
    for key,left in lookup.items():
        if left['fit_status'] not in ('converged','prior_only'):continue
        for a,b in CONTRASTS:
            if key[-1]!=a:continue
            right=lookup.get((*key[:-1],b))
            if not right or right['fit_status'] not in ('converged','prior_only'):continue
            if all(left['counts'][c]==right['counts'][c] for c in ('0','1')):continue
            metric='log_loss' if left['round']<=3 else 'nll'
            paired.append(dict(case=left['case'],round=left['round'],protocol=left['protocol_signature'],
                kernel=left['kernel'],model=left['model'],seed=left['seed'],contrast=b+' minus '+a,
                metric=metric,gain=left['metrics'][metric]-right['metrics'][metric]))
    grouped=collections.defaultdict(lambda:collections.defaultdict(list))
    for p in paired:
        grouped[(p['protocol'],p['round'],p['kernel'],p['model'],p['contrast'],p['metric'])][p['case']].append(p['gain'])
    effects=[]
    for key,bycase in sorted(grouped.items()):
        values=np.array([np.mean(v) for v in bycase.values()]);rng=np.random.default_rng(42)
        samples=rng.choice(values,(2000,len(values))).mean(1)
        effects.append(dict(zip(('protocol','round','kernel','model','contrast','metric'),key),
            n_cases=len(values),gain=float(values.mean()),resampling_low=float(np.quantile(samples,.025)),
            resampling_high=float(np.quantile(samples,.975))))
    summary=dict(updated_at=time.time(),design=m['source_design_version'],manifest_sha256=m['manifest_sha256'],
         logical_cells=len(m['cells']),unique_fits=len(m['jobs']),completed_fits=len(results),states=dict(states),
         complete=len(results)==len(m['jobs']),scored_cells=len(cells),paired_converged=len(paired),
         effects=effects,exclusions=m['exclusions'])
    save(out/'summary.json',summary);save(out/'cell-metrics.json',cells);save(out/'paired-effects.json',paired)
    factorial = gated_factorial_effects(cells)
    if factorial:
        save(out/'gated-factorial-effects.json',factorial)
    with (out/'training.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['job','status','steps','best_step','best_negative_elbo','seconds','observed_sites'])
        for r in results.values():
            fit=r.get('fit',{});w.writerow([r['id'],r['status'],fit.get('steps'),fit.get('best_step'),fit.get('best_negative_elbo'),r['elapsed_seconds'],fit.get('observed_positions')])
    lines=['# 六轮小数据规模下的多保真 GP 预测对照','',
        '## 1. 实验问题和数据边界','',
        '本实验评价 C 能否改善 B/Q 预测、B 能否改善 Q 预测，以及跨通道模型和序列核各自的作用。'
        '历史 session 仅提供数据与来源，不作为训练划分或时间顺序约束。所有拟合保持六轮对应的小样本规模，不进行大样本合并拟合。','',
        '随机抽取历史候选不等于随机生成序列。原数据池含Agent/BO的选择偏差；本实验评价该分布内预测，允许近邻序列，不能直接解读为新骨架外推能力。','',
        '按公开评分协议分池，在每个池内用固定种子构造五个配对划分。B1/B2/B3 使用 0/32/64 条 B；'
        'Q4/Q5/Q6 使用 0/32/64 条 Q，并可加入 96 条 B 和 32/64 条 C。C32 是同一随机 C64 的子集。'
        '相同通道的训练与测试序列不重叠，测试批固定为32条。跨通道同序列信息可用，并另列有自身辅助观测与跨序列迁移的结果。','',
        '不同种子可能重复抽到同一历史序列。重采样范围表达划分敏感性，不是独立前瞻实验的置信区间。'
        '这些预测结果不能直接证明在线替换 GP 后优化成绩会改善。','',
        '## 2. 模型与拟合','',
        f"本次序列核：{', '.join(sequence_kernels)}；跨通道配置：{', '.join(channel_models)}。"
        '配对多尺度ICM/LMC使用同一基础核的 k、k²、k⁴，初始联合协方差一致。'
        '核包括归一化2/3-mer、k-mer RBF、有界间隔、BOSS SSK两种gap、四段SSK两种gap、同长度位置Hamming、'
        '冻结ProtBERT的RBF/Matérn、可学习加权和与门控乘积。Hamming不称为有骨架对齐证据的TK。','',
        '采用全观测位置的全协方差变分后验；不压缩为48个诱导点，也不生成序列与通道的笛卡尔积。'
        '混合似然使其属于近似后验推断，而非解析精确GP。独立模型仅拟合目标通道，辅助标签不会改变预测。','',
        'C/B/Q均值分别为0.5、对应边际阳性率5%的probit潜变量均值、5.5 pKd；先验相关性CQ=0.25、CB=0.15、BQ=0.7。'
        '无观测通道的实际相关性和尺度保持先验。Q4不能从本例学习尚未观测的Q关系。','',
        '双精度、全批ELBO、Adam学习率0.03；最少200步、最多2000步，每50步检查最佳损失，连续三次相对改善小于1e-5停止。'
        '初始化42/43分别保存，不按测试分数择优。未收敛、超时和数值失败单列，主要配对结论仅使用已收敛或先验预测。','',
        '## 3. 指标和当前执行状态','',
        'B报告log loss、Brier、校准及适用时AUROC。Q报告包含删失值的预测NLL、精确值MAE/RMSE/Spearman，以及10/100 nM达标Brier。'
        '回执达标概率包含测量噪声；不能判定的界限不强行赋标签。top-8/16先在完整测试批排名，再报告可判定数量。','',
        f"当前 {len(results)}/{len(m['jobs'])} 个去重拟合单元有结果；逻辑单元 {len(m['cells'])}。状态：`{dict(states)}`。",
        '全量尚未完成，本报告为执行记录，不发布核或模型优胜结论。' if not summary['complete'] else '全部任务已有终态；是否收敛仍按状态分别评估。','',
        '## 4. 配对辅助通道效果','',
        '增益定义为基准预测损失减去加入辅助数据后的损失，正数表示改善。Q4、Q5、Q6分别汇总。'
        '主结果保持协议、轮次、核、通道模型、初始化和测试批一致；允许负迁移。','']
    if effects:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
        for contrast in sorted({e['contrast'] for e in effects}):
            selected=[e for e in effects if e['contrast']==contrast]
            ax.scatter([e['round'] for e in selected],[e['gain'] for e in selected],s=12,alpha=.4,label=contrast)
        ax.axhline(0,color='black',linewidth=.8);ax.set(xlabel='Data stage',ylabel='Paired loss reduction',xticks=range(1,7))
        ax.legend(fontsize=7,ncol=2);fig.savefig(out/'auxiliary-gains.png',dpi=160);plt.close(fig)
        lines+=['![辅助通道配对增益](auxiliary-gains.png)','',
                '上图为已收敛配对的过程检查；不同协议与损失不可直接混为总体排名。完整分组见 paired-effects.json。','']
    if cells:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for protocol in sorted({c['protocol_signature'] for c in cells}):
            fig,axes=plt.subplots(2,3,figsize=(16,11),layout='constrained')
            for round_,ax in enumerate(axes.flat,1):
                condition='B+C64' if round_<=3 else 'Q+B+C64'
                metric='log_loss' if round_<=3 else 'nll'
                data=np.full((len(sequence_kernels),len(channel_models)),np.nan)
                for i,kernel in enumerate(sequence_kernels):
                    for j,model in enumerate(channel_models):
                        vals=[c['metrics'][metric] for c in cells if c['protocol_signature']==protocol and
                              c['round']==round_ and c['condition']==condition and c['kernel']==kernel and c['model']==model
                              and c['fit_status'] in ('converged','prior_only')]
                        if vals:data[i,j]=np.mean(vals)
                im=ax.imshow(np.ma.masked_invalid(data),aspect='auto',cmap='YlGnBu')
                ax.set(title=f'Stage {round_}: {metric}',xticks=range(len(channel_models)),yticks=range(len(sequence_kernels)))
                ax.set_xticklabels(channel_models,rotation=55,ha='right',fontsize=7)
                ax.set_yticklabels(sequence_kernels,fontsize=7)
                if np.isfinite(data).any():fig.colorbar(im,ax=ax,shrink=.7)
            fig.suptitle('Converged predictive cells only; incomplete grids are diagnostic, not rankings\n'+protocol,fontsize=11)
            filename='kernel-model-'+str(protocol).replace('/','_').replace(':','_')[:65]+'.png'
            fig.savefig(out/filename,dpi=140);plt.close(fig)
            lines+=['!['+protocol+' 核与模型矩阵]('+filename+')','',
                    '空格表示缺少收敛结果；未配齐所有方法和划分前，不据此发布排名。','']
        fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
        times=[r['elapsed_seconds'] for r in results.values()]
        steps=[r['fit']['steps'] for r in results.values() if 'fit' in r]
        axes[0].hist(times,bins=20);axes[0].set(xlabel='Fit wall time (s)',ylabel='Tasks')
        axes[1].hist(steps,bins=20);axes[1].set(xlabel='Optimizer steps',ylabel='Tasks')
        fig.savefig(out/'training-diagnostics.png',dpi=150);plt.close(fig)
        lines+=['![拟合步数与耗时](training-diagnostics.png)','']
    if factorial:
        lines += ['## 完整SSK与Hamming的条件收益','',
                  '四组固定其它分量与拟合条件。损失降低量为正表示有益；交互量为 L(去SSK)+L(去Hamming)−L(五核)−L(同时去两者)，正数表示共同加入比两项单独收益之和更大。'
                  '先在同一数据划分内平均初始化，再对划分平均；不把门控系数当作收益。预算结果与全四组均收敛的子集分开，详见 gated-factorial-effects.json。','']
    lines+=['## 5. 复现与审计','',
        f"清单 SHA-256：`{m['manifest_sha256']}`。",
        '入口：`python -m tasks.minibinder.repro.diagnostics.kernel_benchmark small_data`。'
        '依次执行 design、features、pilot、run、report。run必须有成功的轻/重核先导验收；每任务结果持久化，恢复跳过已有终态。','',
        '数据和参数索引：manifest.json、design-source.json、features/、results/、training.csv、cell-metrics.json、paired-effects.json。'
        '排除列表保留不可用回执、协议不兼容和数据不足的原因。来源仅为公开回执，不读取隐藏原始分，不发起Hub评分请求。','',
        '## 附录：此前大数据实验','',
        '此前约2000条观测的研究仅作补充，不再作为六轮小数据在线GP选型的主要证据。'
        '参见 minibinder-kernel-study-20261218.md；其固定步数和稀疏位置设置与本实验不可混作同一个对照。','']
    (out/'minibinder-small-data-gp-report.md').write_text('\n'.join(lines),encoding='utf8')
    return summary
