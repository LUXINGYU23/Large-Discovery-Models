"""Render a public-receipt comparison; never read an oracle's private outputs."""
import argparse
import hashlib
import json
from pathlib import Path


UNITS = {'M': 1e9, 'mM': 1e6, 'uM': 1e3, 'µM': 1e3, 'nM': 1., 'pM': .001}


def summary(data, hit_kd_nm=100.):
    from tasks.minibinder.bo.settings import hit_objective
    hit_objective(hit_kd_nm)
    output = []
    for method in data:
        records = method['records']
        if len({r['id'] for r in records}) != len(records):
            raise ValueError('duplicate measurement IDs in export')
        rounds = []; best = None
        for n in range(1, 7):
            rows = [r for r in records if r['kind'] == 'minibinder.assay' and r['round'] == n]
            valid = [r for r in rows if r['state'] == 'SUCCEEDED' and r['outcome'] == 'valid']
            entry = dict(round=n, submitted=len(rows), valid=len(valid),
                         unique_sequences=len({r['sequence'] for r in rows}))
            if n < 4:
                labels = [r['measurement']['binding_detected'] for r in valid]
                if not all(type(v) is bool for v in labels):
                    raise ValueError('invalid binary label')
                entry['positive'] = sum(labels)
            else:
                exact = []; lower = upper = intervals = hits = 0
                for row in valid:
                    kd = row['measurement']['kd']; factor = UNITS[kd['unit']]; rel = kd['relation']
                    if rel == 'interval':
                        intervals += 1; hits += kd['upper']*factor <= hit_kd_nm
                    else:
                        value = kd['value']*factor
                        if rel == 'eq': exact.append(value)
                        elif rel in ('lt', 'le'): lower += 1
                        elif rel in ('gt', 'ge'): upper += 1
                        else: raise ValueError('unknown relation '+rel)
                        hits += rel in ('eq', 'lt', 'le') and value <= hit_kd_nm
                best = min([*exact, *([best] if best is not None else [])], default=None)
                entry.update(exact=len(exact), below_range=lower, above_range=upper, intervals=intervals,
                             confirmed_hits=hits,hit_kd_nm=hit_kd_nm, min_exact_nm=min(exact, default=None), best_exact_nm=best)
            if n >= 4 and hit_kd_nm == 100.:
                entry['confirmed_le100'] = entry['confirmed_hits']  # Historical export compatibility.
            rounds.append(entry)
        output.append(dict(method=method['method'], session=method['session'], source=method['source'],
                           elapsed_s=method['elapsed_s'],
                           hit_kd_nm=hit_kd_nm,compute_requests=sum(r['kind']=='minibinder.compute' for r in records),
                           rounds=rounds))
    return output


def render(data, destination, hit_kd_nm=100.):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.family':'Microsoft YaHei', 'axes.unicode_minus':False,
                         'font.size':11, 'axes.spines.top':False, 'axes.spines.right':False})
    destination.mkdir(parents=True, exist_ok=True)
    totals = summary(data, hit_kd_nm)
    colors = ['#1467AD', '#C34824', '#177F69']
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.7))
    fig.subplots_adjust(left=.075, right=.98, bottom=.23, top=.76, wspace=.24)
    for i, (method, total) in enumerate(zip(data, totals)):
        color = colors[i % len(colors)]; offset = (i-(len(data)-1)/2)*.30
        for row in total['rounds'][:3]:
            if not row['valid']: continue
            x = row['round']+offset; y = 100*row['positive']/row['valid']
            axes[0].bar(x, y, width=.27, color=color, label=total['method'] if row['round']==1 else None)
            axes[0].text(x, y+1.8, f"{row['positive']}/{row['valid']}", color=color, ha='center', fontsize=10)
        for record in method['records']:
            if record['kind']!='minibinder.assay' or record['round']<4 or record['outcome']!='valid': continue
            kd=record['measurement']['kd']; factor=UNITS[kd['unit']]; rel=kd['relation']
            jitter=int(hashlib.sha256(record['id'].encode()).hexdigest()[:8],16)/0xffffffff-.5
            x=record['round']+offset+jitter*.23
            if rel=='interval':
                axes[1].plot([x,x],[kd['lower']*factor,kd['upper']*factor],color=color,alpha=.6)
            else:
                marker='o' if rel=='eq' else 'v' if rel in ('lt','le') else '^'
                axes[1].scatter(x,kd['value']*factor,s=22 if rel=='eq' else 36,marker=marker,
                                c=color,alpha=.62,edgecolors='none')
        best=[r['best_exact_nm'] if r['best_exact_nm'] is not None else np.nan for r in total['rounds'][3:]]
        axes[1].step([3.5,4.5,5.5,6.5],[*best,best[-1]],where='post',color=color,
                     lw=2,ls='-' if i==0 else '--',label=total['method'])
    axes[0].set(title='A  逐轮模拟上清阳性率',xlabel='上清轮次',ylabel='阳性 / 有效二元回执（%）',
                xticks=[1,2,3],ylim=(0,100))
    axes[1].set(title='B  纯化回执与批末累计最低精确 Kd',xlabel='纯化轮次',ylabel='模拟回执 Kd（nM；越低越好）',
                xticks=[4,5,6],yscale='log',xlim=(3.5,6.5),ylim=(2,6000))
    axes[1].axhline(hit_kd_nm,color='#67818C',ls=':',lw=1)
    for v in [10**.5,10**3.5]:axes[1].axhline(v,color='#A0B1BE',ls=':',lw=.8)
    axes[1].set_yticks([10**.5,10,100,1000,10**3.5],['3.16','10','100','1000','3162'])
    for ax in axes:
        ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper right',bbox_to_anchor=(.98,.94),frameon=False,ncol=len(data))
    fig.text(.075,.95,'KG BO 与 Pure DeepSeek：六轮结构评分模拟',fontsize=19,weight='bold')
    fig.text(.075,.88,'IL-7Rα · seed 42 · 每组每轮 32 条 · 公开 ipSAE / 隐藏 PRODIGY 生成模拟实验回执',fontsize=11,color='#506778')
    fig.text(.075,.11,'圆点：精确值；下 / 上三角：低于 / 高于检测量程。阶梯线只累计精确值，不把界限当实测值。',fontsize=10)
    fig.text(.075,.065,'KG 主动计算 256 次，DeepSeek 32 次；湿实验配额相同，计算消耗不同。结果来自单个种子，不是实际湿实验。',fontsize=10)
    fig.savefig(destination/'kg-deepseek-comparison.png',dpi=180)
    plt.close(fig)
    (destination/'summary.json').write_text(json.dumps(totals,indent=2,ensure_ascii=False),encoding='utf-8')
    return totals


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--hit-kd-nm',type=float,default=100.)
    p.add_argument('data',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(render(json.loads(a.data.read_text(encoding='utf-8')),a.output,a.hit_kd_nm),ensure_ascii=False))
