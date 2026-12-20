"""Report factorial scores on the same complete held-out sessions only."""
import argparse
import collections
import csv
import json
from pathlib import Path
import statistics

MODELS=('independent','icm','icm_ms2','lmc2','icm_ms3','lmc3')
LABELS=('Independent','ICM','ICM 2-scale','LMC 2','ICM 3-scale','LMC 3')
KERNELS=('kmer','kmer_radial','gap','ssk05','ssk09','splitssk05','splitssk09',
         'hamming','protbert','protbert_matern','mixture','product')
METRICS=(('q_nll','2','negative_log_predictive','Q predictive NLL'),
         ('q_brier','2','hit_brier','Q hit probability Brier'),
         ('b_brier','1','brier','B positive probability Brier'),
         ('c_nll','0','negative_log_predictive','C predictive NLL'))


def summarize(root,steps=200):
    groups=collections.defaultdict(dict)
    for path in sorted(Path(root).glob('*.json')):
        d=json.loads(path.read_text(encoding='utf8'));c=d['config']
        if c['steps']!=steps:continue
        key=(c['channel_model'],c['sequence_kernel'])
        if key in groups[c['split']]:raise ValueError('multiple runs/configurations in the same cell')
        groups[c['split']][key]=d
    expected={(m,k) for m in MODELS for k in KERNELS}
    complete=sorted(s for s,g in groups.items() if s.startswith('session_') and set(g)==expected)
    if not complete:raise ValueError('no fully paired held-out session completed')
    cells=[]
    for model,kernel in sorted(expected):
        rr=[groups[s][model,kernel] for s in complete]
        item=dict(channel_model=model,sequence_kernel=kernel,session_count=len(complete))
        for field,ch,metric,_ in METRICS:
            vals=[r['scores'].get(ch,{}).get(metric) for r in rr]
            valid=[v for v in vals if v is not None]
            item[field]=statistics.mean(valid) if valid else None
            item[field+'_sessions']=len(valid)
        cells.append(item)
    return dict(steps=steps,successful_fits=sum(map(len,groups.values())),
                expected_fits=648,complete_sessions=complete,
                split_counts={s:len(g) for s,g in sorted(groups.items())},
                missing=[dict(split=s,channel_model=m,sequence_kernel=k)
                         for s,g in sorted(groups.items()) for m,k in sorted(expected-set(g))],cells=cells)


def main():
    p=argparse.ArgumentParser();p.add_argument('--results',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    result=summarize(args.results)
    (out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    with (out/'scores.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(result['cells'][0]));writer.writeheader();writer.writerows(result['cells'])
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lookup={(r['channel_model'],r['sequence_kernel']):r for r in result['cells']}
    fig,axes=plt.subplots(2,2,figsize=(17,14),layout='constrained')
    for ax,(field,_,_,title) in zip(axes.flat,METRICS):
        array=np.array([[lookup[m,k][field] for m in MODELS] for k in KERNELS],dtype=float)
        im=ax.imshow(array,cmap='YlGnBu',aspect='auto')
        ax.set_xticks(range(6),LABELS,rotation=25,ha='right');ax.set_yticks(range(12),KERNELS)
        ax.set_title(title+' (lower is better)',weight='bold')
        for i in range(12):
            for j in range(6):
                color='white' if im.norm(array[i,j])>.65 else '#182a38'
                ax.text(j,i,f'{array[i,j]:.3f}',ha='center',va='center',color=color,fontsize=9)
        fig.colorbar(im,ax=ax,shrink=.75)
    fig.suptitle(f"GP channel model x sequence kernel: {len(result['complete_sessions'])} common held-out sessions\n"
                 f"200-step preliminary fits | {result['successful_fits']}/648 successful | bounds retained",fontsize=16)
    fig.savefig(out/'factorial-scores.png',dpi=160);plt.close(fig)
    lines=['# GP 跨通道模型 × 序列核：配对初筛分数','',
           f"成功 {result['successful_fits']}/648 次。以下各单元均在相同的 {len(result['complete_sessions'])} 个完整留出会话上等权平均。",
           '', '共同划分：'+', '.join(result['complete_sessions'])+'。',
           '', '200 步初筛；未完成的会话对所有配置一律排除。不能与先前七会话统计直接比较。',
           '', '![交叉矩阵](factorial-scores.png)','']
    for field,_,_,title in METRICS:
        lines.extend(['## '+title+'（越低越好）','',
                      '| 序列核 | '+' | '.join(LABELS)+' |',
                      '|---|'+'---:|'*6])
        for k in KERNELS:
            lines.append('| '+k+' | '+' | '.join(f"{lookup[m,k][field]:.3f}" for m in MODELS)+' |')
        lines.append('')
    lines.extend(['Brier 是概率误差，不是达标率；NLL 包括删失读数的概率。各通道单位与似然不同，NLL 不跨通道比较。',
                  '', 'ICM 2/3-scale 与 LMC 2/3 使用相同基础核和幂次；与单尺度 ICM 的比较需同时考虑尺度变化。',
                  '', '还需检查拟合收敛、各会话差异及辅助观测带来的预测变化，不能由此直接断言多输出结构普遍有效或无效。'])
    (out/'scores.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='cells'},indent=2))


if __name__=='__main__':main()
