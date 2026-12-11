"""Offline hit-fraction diagnostics; never reads an oracle or creates a client."""
import json
from pathlib import Path


def summarize(data):
    summary=[]
    for i,snapshot in enumerate(data['snapshots']):
        rows=[r for r in data['records'] if r['snapshot']==i]
        size=max(r['size'] for r in rows)
        winners=next(s for s in snapshot['sizes'] if s['size']==size)['screen_winners']
        for objective,root in winners.items():
            rr=[r for r in rows if r['root']==root and r['utility']=='purified_hit_fraction']
            dense=next((r for r in rr if r['stage']=='dense' and r['size']==size),None)
            repeat=next((r for r in rr if r['stage']=='replicate' and r['size']==size),None)
            confirm=next(r for r in rr if r['stage']=='confirm' and r['size']==size)
            primary=dense or confirm
            sizes=[r for r in rr if r['stage']=='confirm']
            separated=any(abs(a['gain']-b['gain'])>1.96*(a['paired_se']+b['paired_se'])
                          for a in sizes for b in sizes if a['size']<b['size'])
            uncertainty=primary['sign']=='unresolved' or (repeat is not None and
                         (repeat['sign']=='unresolved' or repeat['sign']!=primary['sign']))
            diagnosis=('代表集近似不稳定' if separated else '采样尚不能判定' if uncertainty
                       else '收益稳定（正向）' if primary['gain']>0 else '收益稳定（负向）')
            summary.append(dict(snapshot=i,selected_by=objective,root=root,size=size,
                primary=primary,replicate=repeat,confirmation=confirm,
                support_confirmations=sizes,diagnosis=diagnosis))
    return summary


def render(data, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    available={f.name for f in font_manager.fontManager.ttflist}
    cjk=next((f for f in ('Microsoft YaHei','Noto Sans CJK SC','SimHei') if f in available),None)
    if cjk:plt.rcParams['font.family']=[cjk,'DejaVu Sans']
    plt.rcParams['axes.unicode_minus']=False
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    summary=summarize(data)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    colors={'best_pkd':'#D55E00','purified_hit_fraction':'#0072B2'}
    titles={'best_pkd':'旧目标选中的计算位置','purified_hit_fraction':'累计达标占比选中的计算位置'}
    labels=[]
    for i,s in enumerate(data['snapshots']):
        c=s['training_counts'];labels.append(f'S{i+1}\nC={c["0"]}, B={c["1"]}, Q={c["2"]}')
    fig,axes=plt.subplots(1,2,figsize=(14,5),sharey=True,constrained_layout=True)
    for u,color in colors.items():
        ss=[r for r in summary if r['selected_by']==u]
        for ax,field in zip(axes,('primary','replicate')):
            ss1=[r for r in ss if r[field]];offset=-.12 if u=='best_pkd' else .12
            ax.errorbar([r['snapshot']+offset for r in ss1],[96*r[field]['gain'] for r in ss1],
                yerr=[96*1.96*r[field]['paired_se'] for r in ss1],fmt='o',capsize=4,color=color,
                label=titles[u] if cjk else u)
            ax.set_xticks(range(len(labels)),labels,fontsize=8);ax.axhline(0,color='#657786',lw=1)
            ax.grid(axis='y',alpha=.2);ax.set_ylabel('预期新增达标数（条）' if cjk else 'Expected additional hits')
    axes[0].set_title('512 路径确认' if cjk else '512-path confirmation')
    axes[1].set_title('第二个独立种子 · 512 路径' if cjk else 'Independent 512-path replication')
    axes[0].legend(fontsize=9)
    fig.supxlabel('C：计算观测；B：上清二元回执；Q：纯化定量回执。五个独立快照，不是一条连续轨迹。' if cjk
                  else 'C: compute; B: binary; Q: quantitative. Separate snapshots, not one trajectory.',fontsize=10)
    fig.suptitle('剩余纯化轮次前瞻：一次额外计算能增加多少达标样本' if cjk else 'Additional computation: expected gain across remaining purified batches')
    fig.savefig(out/'hit-gain.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(len(labels),2,figsize=(12,3*len(labels)),squeeze=False,constrained_layout=True)
    for i in range(len(labels)):
        for u,color in colors.items():
            item=next(s for s in summary if s['snapshot']==i and s['selected_by']==u)
            rr=item['support_confirmations']
            axes[i,0].errorbar([r['size'] for r in rr],[96*r['gain'] for r in rr],
                yerr=[96*1.96*r['paired_se'] for r in rr],fmt='o-',capsize=3,color=color,
                label=(titles[u] if cjk else u)+f' / x{item["root"]+1}')
            r=item['primary'];rounds=sorted(r['direct_hits_by_round'])
            axes[i,1].plot([int(n) for n in rounds],
                [r['compute_hits_by_round'][n]-r['direct_hits_by_round'][n] for n in rounds],
                'o-',color=color,label=titles[u] if cjk else u)
        axes[i,0].set_title(labels[i].replace('\n',' · '));axes[i,0].legend(fontsize=8)
        axes[i,0].set_xlabel('代表集大小（128 路径独立确认）' if cjk else 'Support size (128-path confirmation)')
        axes[i,0].set_xticks(sorted(data['settings']['sizes']))
        axes[i,1].set_xlabel('纯化轮次' if cjk else 'Purified round');axes[i,1].set_xticks([4,5,6])
        for ax in axes[i]:
            ax.axhline(0,color='gray',lw=1);ax.grid(alpha=.2)
            ax.set_ylabel('预期新增达标数' if cjk else 'Expected additional hits')
    fig.savefig(out/'sensitivity.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(len(labels),2,figsize=(12,3*len(labels)),squeeze=False,constrained_layout=True)
    for i in range(len(labels)):
        for column,(u,color) in enumerate(colors.items()):
            rows=sorted([r for r in data['records'] if r['snapshot']==i and r['stage']=='screen'
                         and r['size']==max(data['settings']['sizes']) and r['utility']==u],key=lambda r:r['root'])
            scale=96 if u=='purified_hit_fraction' else 1
            ax=axes[i,column]
            ax.errorbar([r['root']+1 for r in rows],[scale*r['gain'] for r in rows],
                yerr=[scale*1.96*r['paired_se'] for r in rows],fmt='o',color=color,capsize=3)
            ax.axhline(0,color='gray',lw=1);ax.grid(alpha=.2);ax.set_xticks(range(1,9))
            ax.set_title(labels[i].replace('\n',' · '))
            ax.set_xlabel('根计算位置（32 路径筛选）' if cjk else 'Root query (32-path screening)')
            ax.set_ylabel(('新增达标数（条）' if u=='purified_hit_fraction' else '最佳 pKD 增益') if cjk
                          else ('Additional hits' if u=='purified_hit_fraction' else 'Best pKd gain'))
    fig.savefig(out/'root-objectives.png',dpi=150);plt.close(fig)
    lines=['# 三轮纯化累计达标占比：离线前瞻诊断','',
        '**这份报告是固定 GP 后验内的反事实计算，不是新增实验的实测收益。线上 session 未更改。**',
        '公开快照仅含当时已回流的计算分、上清标签及纯化回执。诊断不创建评估客户端、不提交 Hub 请求、不读取隐藏 PRODIGY。','',
        f'本次 B 边际先验阳性率为 {100*data["settings"].get("prior_binding_probability",.5):g}%；'
        f'C/B/Q 先验均值为 {data["settings"].get("prior_channel_means",[.5,0.,data["settings"]["prior_pkd"]])}。'
        '初始潜变量方差仍为 1，先验相关性沿用配置。','',
        '新目标累计第 4–6 轮潜在 pKD ≥ 7 的样本数，统一除以 96。上清样本不直接计入；已冻结纯化名单的贡献在配对差中抵消。因此后期表中的绝对收益只描述尚可改变的名单，不能误读为完整 96 条的总命中率。',
        '旧目标保留原语义：所有未来送测名单（包括上清）中最佳潜在 pKD。两种目标在完全相同的路径和根动作上统计。','',
        '每个快照拟合一次模型，冻结超参数；前三轮按上清阳性概率、第 4–5 轮按定量 UCB、第六轮按 100 nM 阈值和 0.1 分位悲观 fantasy 逐条组批。上清序列允许后续纯化，纯化跨轮不重复。','',
        '根动作先用 32 路径筛选，分别保留两个目标的前两名并取并集。128 路径确认；最大代表集再用两个独立种子的 512 路径复核。图中两个根动作分别来自筛选阶段，不根据确认结果重新挑选赢家。',
        '误差条为配对蒙特卡洛均值 ±1.96 标准误差，不涵盖模型失准、矩匹配、代表集与全空间搜索近似误差。','',
        '![额外计算的命中收益](hit-gain.png)','',
        '|快照|筛选目标|根动作|新增命中数 ± 1.96 SE|占比增益（百分点）|第二种子新增命中数|诊断|',
        '|---|---|---:|---:|---:|---:|---|']
    for s in summary:
        r=s['primary'];repeat=s['replicate'];rep='—' if repeat is None else f'{96*repeat["gain"]:.3f} ± {96*1.96*repeat["paired_se"]:.3f}'
        lines.append(f'|S{s["snapshot"]+1}|{titles[s["selected_by"]]}|{s["root"]+1}|{96*r["gain"]:.3f} ± {96*1.96*r["paired_se"]:.3f}|{100*r["gain"]:.4f}|{rep}|{s["diagnosis"]}|')
    lines+=['','## 阈值敏感性','',
        '下表使用新目标预先选定的根动作。阈值是每单位计算成本要求增加的预期命中数，换成比例阈值统一除以 96。这只是诊断网格，没有选择或修改线上阈值。',
        '每格按“第一次 512 路径 / 第二次独立 512 路径”列出判定。“不确定”表示误差区间覆盖阈值，括号记录点估计的判定；不能只采用较有利的一次。','',
        '|快照|0 条|0.05 条|0.1 条|0.25 条|0.5 条|','|---|---|---|---|---|---|']
    for s in summary:
        if s['selected_by']!='purified_hit_fraction':continue
        cells=[]
        for j,d in enumerate(s['primary']['threshold_diagnostics']):
            def label(item):
                decision='继续' if item['decision']=='compute' else '停止'
                return f'不确定（{decision}）' if item['uncertain'] else decision
            repeat=s['replicate']
            cells.append(label(d)+(' / '+label(repeat['threshold_diagnostics'][j]) if repeat else ''))
        lines.append('|S'+str(s['snapshot']+1)+'|'+'|'.join(cells)+'|')
    lines+=['','## 代表集与逐轮收益','',
        '![代表集敏感性与各轮贡献](sensitivity.png)','',
        '“代表集近似不稳定”：同一根动作在不同规模的确认误差区间分离；“采样尚不能判定”：最大规模的两次复核至少一次跨零，或符号不一致；否则标为“收益稳定”。这是对本次数值结果的描述，不是模型正确性的证明。若某个规模未入围，该根动作缺少该规模确认值，不补选赢家。','',
        '## 根动作偏好','',
        '以下两个纵轴分别使用旧目标的 pKD 增益和新目标的新增达标数，不能直接比较数值大小。图上为筛选值，最终结论使用独立确认；所有 8 个根动作的逐路径配对差保存在机器可读结果中。',
        '', '![两个目标对根动作的评分](root-objectives.png)', '',
        '|快照|旧目标前两名|新目标前两名|', '|---|---|---|']
    for i in range(len(labels)):
        tops=[]
        for u in colors:
            rr=[r for r in data['records'] if r['snapshot']==i and r['stage']=='screen' and
                r['size']==max(data['settings']['sizes']) and r['utility']==u]
            tops.append('、'.join(str(r['root']+1) for r in sorted(rr,key=lambda r:(-r['gain'],r['root']))[:2]))
        lines.append(f'|S{i+1}|{tops[0]}|{tops[1]}|')
    from scipy.stats import spearmanr
    lines+=['','### 代表集改变时的根动作排名','',
        '在三个规模下均对同样的 8 个根动作计算筛选值。以下是新目标的 Spearman 排名相关；32 路径噪声也会改变排名，不能仅凭低相关认定模型有错。',
        '', '|快照|256→512|512→1024|最大规模赢家在几个规模获独立确认|','|---|---:|---:|---:|']
    for i in range(len(labels)):
        rr=[r for r in data['records'] if r['snapshot']==i and r['stage']=='screen' and r['utility']=='purified_hit_fraction']
        sizes=sorted({r['size'] for r in rr});values=[]
        for a,b in zip(sizes,sizes[1:]):
            left=sorted((r for r in rr if r['size']==a),key=lambda r:r['root'])
            right=sorted((r for r in rr if r['size']==b),key=lambda r:r['root'])
            x=[r['gain'] for r in left];y=[r['gain'] for r in right]
            values.append('不可判定（全同分）' if len(set(x))<2 or len(set(y))<2 else f'{float(spearmanr(x,y).statistic):.3f}')
        count=len(next(s for s in summary if s['snapshot']==i and s['selected_by']=='purified_hit_fraction')['support_confirmations'])
        lines.append(f'|S{i+1}|'+ '|'.join(values)+f'|{count}/{len(sizes)}|')
    lines+=['','## 来源、成本与可复算结果','',
        '各快照来源独立，不拼接为一次实验轨迹。所有阶段的根动作值、配对差数组、逐轮期望命中、名单变化和耗时见 [rollout-results.json](rollout-results.json)，确认摘要见 [summary.json](summary.json)。']
    for i,s in enumerate(data['snapshots']):
        rr=[r for r in data['records'] if r['snapshot']==i]
        costs={ (r['size'],r['stage']):r['elapsed_stage_s'] for r in rr }
        lines+=['',f'- S{i+1}：第 {s["round"]} 轮决策前，训练量 C/B/Q={s["training_counts"]}。来源 `{s["source"]}`，SHA256 `{s["sha256"]}`。',
                f'  截断规则：{json.dumps(s["provenance"],ensure_ascii=False)}。拟合及根搜索 {s["fit_and_search_seconds"]:.1f} 秒；前瞻合计 {sum(costs.values()):.1f} 秒。']
    lines+=['', '本诊断不将采样不确定解释为零收益，不把负收益裁成零，也不自动采用新的在线阈值。']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def compare_priors(before, after, out, *, change='binding_probability'):
    """Compare independently screened actions; no reselection on confirmation."""
    import matplotlib.pyplot as plt
    out=Path(out)
    invariant=('seed','kernel','components','fit_steps','prior_pkd','prior_correlation','prior_matrix',
               'final_policy','hit_kd_nm','pessimistic_quantile','sizes','paths','compute_cost')
    if change not in ('binding_probability','correlation'):
        raise ValueError('unknown prior comparison')
    correlation=change=='correlation'
    if correlation:
        invariant=tuple(k for k in invariant if k not in ('prior_correlation','prior_matrix'))+(
            'prior_binding_probability','prior_binding_latent_variance','prior_channel_means')
    for k in invariant:
        if before['settings'][k]!=after['settings'][k]:raise ValueError(f'prior comparison changed {k}')
    if [s['sha256'] for s in before['snapshots']]!=[s['sha256'] for s in after['snapshots']]:
        raise ValueError('prior comparison requires identical public snapshots')
    groups=[summarize(d) for d in (before,after)]
    p=[d['settings'].get('prior_binding_probability',.5) for d in (before,after)]
    matrices=[d['settings'].get('prior_matrix') or
              [[1. if a==b else d['settings']['prior_correlation'] for b in range(3)] for a in range(3)]
              for d in (before,after)]
    names=([f'CQ={m[0][2]:g}，CB={m[0][1]:g}，BQ={m[1][2]:g}' for m in matrices] if correlation else
           [f'B 先验阳性率 {v:.0%}' for v in p])
    stem='correlation-comparison' if correlation else 'prior-comparison'
    fig,axes=plt.subplots(1,2,figsize=(14,5),sharey=True,constrained_layout=True)
    comparisons=[]
    for gi,group in enumerate(groups):
        color=('#D55E00','#0072B2')[gi]
        selected=[s for s in group if s['selected_by']=='purified_hit_fraction']
        for ax,stage in zip(axes,('primary','replicate')):
            ax.errorbar([s['snapshot']+(-.12 if gi==0 else .12) for s in selected],
                [96*s[stage]['gain'] for s in selected],
                yerr=[96*1.96*s[stage]['paired_se'] for s in selected],fmt='o',capsize=4,
                color=color,label=names[gi])
        comparisons.extend(dict(prior_probability=p[gi],group=gi,label=names[gi],prior_matrix=matrices[gi],
            snapshot=s['snapshot'],root=s['root'],
            gain_hits=96*s['primary']['gain'],error95_hits=96*1.96*s['primary']['paired_se'],
            replicate_gain_hits=96*s['replicate']['gain'],replicate_error95_hits=96*1.96*s['replicate']['paired_se'],
            diagnosis=s['diagnosis']) for s in selected)
    labels=['无观测','仅计算观测','三轮上清后','一轮纯化后','两轮纯化后']
    for ax,title in zip(axes,('512 路径确认','第二个独立种子 · 512 路径')):
        ax.set_title(title);ax.set_xticks(range(len(labels)),labels,fontsize=9)
        ax.axhline(0,color='gray',lw=1);ax.grid(axis='y',alpha=.2)
        ax.set_ylabel('一次额外计算：预期新增达标数（条）')
    axes[0].legend();fig.suptitle('只调整先验相关矩阵：三轮纯化累计达标收益' if correlation
                                else '只纠正上清先验：三轮纯化累计达标收益')
    fig.supxlabel('各配置都使用筛选阶段确定的计算位置；确认阶段不重新挑选。五份独立快照。',fontsize=10)
    fig.savefig(out/f'{stem}.png',dpi=170);plt.close(fig)
    (out/f'{stem}.json').write_text(json.dumps(dict(comparisons=comparisons,
        changed='prior correlation matrix only' if correlation else 'B prior mean only',
        recomputed='posterior, roots and support',
        uncertainty='each policy paired gain uncertainty; not uncertainty of difference between priors'),
        ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['','## 先验相关矩阵对照' if correlation else '## B 先验纠正前后','',
        ('仅改变先验相关矩阵，B 先验阳性率、各通道均值与初始方差保持不变。' if correlation else
         f'仅将 B 的边际先验阳性率由 {p[0]:.0%} 改为 {p[1]:.0%}。')+
        '五份快照、核、拟合设置、轮次策略和随机种子相同。新先验下重新拟合并搜索根动作与代表集，因此这里比较的是两套完整诊断的结果，不是固定根动作的参数平移。',
        '各配置各自的根动作在筛选阶段冻结；没有按确认结果重新挑选。误差条属于各自的配对前瞻增益，不是两个先验之间差值的置信区间。',
        '', f'![先验对照]({stem}.png)','',
        '|快照|先验配置|新增命中 ± 1.96 SE|第二次新增命中 ± 1.96 SE|诊断|',
        '|---|---:|---:|---:|---|']
    for c in sorted(comparisons,key=lambda c:(c['snapshot'],c['group'])):
        lines.append(f'|{labels[c["snapshot"]]}|{c["label"]}|{c["gain_hits"]:.3f} ± {c["error95_hits"]:.3f}|'
                     f'{c["replicate_gain_hits"]:.3f} ± {c["replicate_error95_hits"]:.3f}|{c["diagnosis"]}|')
    with (out/'report.md').open('a',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('results',type=Path,nargs='+');parser.add_argument('--out',type=Path,required=True)
    compare=parser.add_mutually_exclusive_group()
    compare.add_argument('--compare-prior-report',type=Path,help='prior mean baseline rollout-results.json')
    compare.add_argument('--compare-correlation-report',type=Path,help='prior correlation baseline rollout-results.json')
    args=parser.parse_args();combined=None
    for path in args.results:
        data=json.loads(path.read_text(encoding='utf-8'))
        if combined is None:combined={**data,'snapshots':[],'records':[]}
        offset=len(combined['snapshots']);combined['snapshots'].extend(data['snapshots'])
        combined['records'].extend({**r,'snapshot':r['snapshot']+offset} for r in data['records'])
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'rollout-results.json').write_text(json.dumps(combined,ensure_ascii=False,indent=2),encoding='utf-8')
    render(combined,args.out)
    if args.compare_prior_report:
        compare_priors(json.loads(args.compare_prior_report.read_text(encoding='utf-8')),combined,args.out)
    if args.compare_correlation_report:
        compare_priors(json.loads(args.compare_correlation_report.read_text(encoding='utf-8')),combined,args.out,
                       change='correlation')
