"""Render offline posterior diagnostics (not measured biological improvement)."""
import json
from pathlib import Path

def render(data, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager, ticker
    available={f.name for f in font_manager.fontManager.ttflist}
    cjk=next((f for f in ('Microsoft YaHei','Noto Sans CJK SC','SimHei') if f in available),None)
    if cjk:plt.rcParams['font.family']=[cjk,'DejaVu Sans']
    plt.rcParams['axes.unicode_minus']=False
    out=Path(out)
    snapshots=data['snapshots'];records=data['records']
    fig,axes=plt.subplots(len(snapshots),3,figsize=(15,3.5*len(snapshots)),squeeze=False,constrained_layout=True)
    colors={'next_batch':'#0072B2','remaining_rounds':'#D55E00'}
    names={'next_batch':'只看下一批','remaining_rounds':'走完剩余轮次'} if cjk else {h:h for h in colors}
    lines=['# 两种前瞻策略：公开快照离线诊断','',
           '这是 GP 后验内的假想观测实验，不是新增结构计算或湿实验效果。没有调用 Hub，没有读取隐藏 PRODIGY。',
           '所有收益为先计算一次相对直接送测的最佳潜在 pKD 差；误差条为配对蒙特卡洛 ±1.96 标准误差，不包括模型、矩匹配或搜索近似误差。',
           '每个快照独立重拟合，不等同于恢复线上模型状态。代表集是数值近似，初始候选文件不是合法空间边界。','',
           '|快照|代表点|前瞻|确认根动作|收益差|标准误差|符号判断|确认阶段秒数|',
           '|---|---:|---|---:|---:|---:|---|---:|']
    for idx,snap in enumerate(snapshots):
        rows=[r for r in records if r['snapshot']==idx]
        largest=max(r['size'] for r in rows)
        for h,color in colors.items():
            screen=[r for r in rows if r['stage']=='screen' and r['size']==largest and r['horizon']==h]
            if screen:
                axes[idx,0].errorbar([r['root']+1 for r in screen],[r['gain'] for r in screen],
                    yerr=[1.96*r['paired_se'] for r in screen],fmt='o',color=color,label=names[h],capsize=2)
                axes[idx,1].scatter([r['kg'] for r in screen],[r['gain'] for r in screen],color=color,label=h)
            confirm=[r for r in rows if r['stage']=='confirm' and r['horizon']==h]
            for root in sorted({r['root'] for r in confirm}):
                rr=sorted([r for r in confirm if r['root']==root],key=lambda r:r['size'])
                axes[idx,2].errorbar([r['size'] for r in rr],[r['gain'] for r in rr],
                    yerr=[1.96*r['paired_se'] for r in rr],fmt='o-',color=color,alpha=.75,capsize=2)
            for r in confirm:
                lines.append(f'|{idx} / R{snap["round"]}|{r["size"]}|{h}|{r["root"]+1}|{r["gain"]:.5f}|{r["paired_se"]:.5f}|{r["sign"]}|{r["elapsed_stage_s"]:.1f}|')
        for ax in axes[idx]:ax.axhline(0,color='gray',lw=1);ax.grid(alpha=.2);ax.set_ylabel('Paired gain (pKd)')
        counts=snap['training_counts']
        axes[idx,0].set_title(f'快照 {idx}：计算 {counts["0"]} / 上清 {counts["1"]} / 定量 {counts["2"]}' if cjk else f'Snapshot {idx}: round {snap["round"]}, counts {counts}')
        axes[idx,0].set_xlabel('Root compute candidate');axes[idx,0].legend(fontsize=8)
        axes[idx,1].set_xlabel('Current KG (same posterior)')
        axes[idx,1].xaxis.set_major_locator(ticker.MaxNLocator(4))
        axes[idx,1].xaxis.set_major_formatter(ticker.FormatStrFormatter('%.4g'))
        axes[idx,2].set_xlabel('Representative set size (confirmation)')
        axes[idx,2].set_xticks(sorted({r['size'] for r in rows}))
    fig.savefig(out/'rollout-diagnostic.png',dpi=150);plt.close(fig)
    lines += ['','`unresolved` 表示配对误差区间跨零；不能自动解释为收益为零。跨代表集收益符号或排序变化须视为搜索近似敏感。',
              '确认阶段使用独立随机数；根动作来自筛选阶段，确认结果不重新用于挑选最优根动作。',
              '计算费用 1、定量费用 4000 仅记录，本报告不产生在线继续／停止决定。','',
              '![诊断图](rollout-diagnostic.png)','', '## 数据来源']
    for i,s in enumerate(snapshots):lines.extend(['',f'- 快照 {i}: `{s["source"]}`；SHA256 `{s["sha256"]}`。'])
    summary=[]
    lines += ['','## 筛选后独立确认','',
              '下表在最大代表集上，先用 32 路径筛选选择根动作，再读取其独立 128 路径确认值；不按确认结果重新挑选赢家。',
              '“接近零”的描述性容差为 ±0.01 pKd，要求整个误差区间落在该范围内；这不是在线停止阈值。','',
              '|快照|前瞻|预先选定根动作|确认收益|95% 配对误差区间|诊断|',
              '|---|---|---:|---:|---|---|']
    for idx in range(len(snapshots)):
        rows=[r for r in records if r['snapshot']==idx];size=max(r['size'] for r in rows)
        for h in colors:
            screen=[r for r in rows if r['stage']=='screen' and r['size']==size and r['horizon']==h]
            if not screen:continue
            winner=max(screen,key=lambda r:r['gain'])
            confirmed=next(r for r in rows if r['stage']=='confirm' and r['size']==size and r['horizon']==h and r['root']==winner['root'])
            lo,hi=confirmed['interval95']
            diagnosis='收益接近零' if lo>=-.01 and hi<=.01 else '采样无法判定符号' if lo<=0<=hi else '正收益' if lo>0 else '负收益'
            summary.append(dict(snapshot=idx,horizon=h,root=winner['root'],gain=confirmed['gain'],
                                interval95=[lo,hi],diagnosis=diagnosis))
            lines.append(f'|{idx}|{h}|{winner["root"]+1}|{confirmed["gain"]:.5f}|[{lo:.5f}, {hi:.5f}]|{diagnosis}|')
    from scipy.stats import spearmanr
    sensitivity=[]
    lines += ['','## 代表集敏感性','',
              '对同一组 8 个根动作比较筛选阶段的收益排名；低相关说明有限代表集或采样噪声影响较大，不能解释为确定的全空间排序。']
    for idx in range(len(snapshots)):
        for h in colors:
            rows=[r for r in records if r['snapshot']==idx and r['horizon']==h and r['stage']=='screen']
            sizes=sorted({r['size'] for r in rows})
            for small,large in zip(sizes,sizes[1:]):
                left={r['root']:r for r in rows if r['size']==small};right={r['root']:r for r in rows if r['size']==large}
                keys=sorted(left.keys()&right.keys())
                rank=float(spearmanr([left[k]['gain'] for k in keys],[right[k]['gain'] for k in keys]).statistic)
                sensitive=[k for k in keys if abs(left[k]['gain']-right[k]['gain'])>1.96*(left[k]['paired_se']+right[k]['paired_se'])]
                sensitivity.append(dict(snapshot=idx,horizon=h,sizes=[small,large],rank_correlation=rank,
                                        separated_intervals_roots=sensitive))
                lines.append(f'- 快照 {idx}，{h}，{small}→{large}：排名相关 {rank:.3f}；误差区间分离的根动作数 {len(sensitive)}。')
    (out/'summary.json').write_text(json.dumps(dict(confirmation=summary,sensitivity=sensitivity),indent=2),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(12,4.6),constrained_layout=True)
    labels=[]
    for idx,snap in enumerate(snapshots):
        c=snap['training_counts']
        labels.append((f'计算 {c["0"]} 条' if not c['1'] and not c['2'] else f'旧 GP：{c["0"]} C\n{c["1"]} B / {c["2"]} Q') if cjk else f'C={c["0"]}\nB={c["1"]}, Q={c["2"]}')
    for h,color in colors.items():
        rr=[r for r in summary if r['horizon']==h]
        offset=-.12 if h=='next_batch' else .12
        ax.errorbar([r['snapshot']+offset for r in rr],[r['gain'] for r in rr],
                    yerr=[[r['gain']-r['interval95'][0] for r in rr],[r['interval95'][1]-r['gain'] for r in rr]],
                    fmt='o',color=color,capsize=4,label=names[h])
    ax.axhline(0,color='gray',lw=1);ax.grid(axis='y',alpha=.25)
    ax.set_xticks(range(len(labels)),labels);ax.legend()
    ax.set_ylabel('额外计算一次的预期收益差（pKd）' if cjk else 'Expected gain from one computation (pKd)')
    largest=max(r['size'] for r in records)
    confirm_paths=max(r['paths'] for r in records if r['stage']=='confirm')
    ax.set_title(f'前瞻收益的独立确认：{largest} 个代表点，{confirm_paths} 条配对路径\n误差区间跨零表示暂不能判定；并非真实实验改善' if cjk else f'Independent confirmation: largest support, {confirm_paths} paired paths\nPosterior diagnostic, not experimental improvement')
    fig.savefig(out/'rollout-summary.png',dpi=160);plt.close(fig)
    lines[2:2]=['![独立确认概览](rollout-summary.png)','']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

if __name__=='__main__':
    import sys
    path=Path(sys.argv[1]);render(json.loads(path.read_text()),path.parent)
