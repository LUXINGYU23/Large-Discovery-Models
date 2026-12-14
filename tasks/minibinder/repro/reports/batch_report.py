"""C32 decision audit and public assay comparison, including partial live progress."""
import argparse
import json
from pathlib import Path

import numpy as np


def export_session(hub_url, session_id, label):
    """Read only public Hub records, including linked completed sessions."""
    from urllib.parse import urlencode
    from urllib.request import urlopen
    from datetime import datetime
    def timestamp(value):
        return datetime.fromisoformat(value.replace('Z','+00:00')).timestamp() if isinstance(value,str) else value
    url=hub_url.rstrip('/')+'/api/v1/requests?'+urlencode({'session_id':session_id})
    with urlopen(url,timeout=60) as response:
        rows=json.load(response)['items']
    records=[]
    for row in rows:
        spec=row['spec'];result=row.get('result') or {};receipt=result.get('receipt') or {}
        records.append(dict(id=row['experiment_id'],kind=row['kind'],state=row['state'],
                            round=spec['round'],sequence=spec['sequence'],assay=spec.get('assay'),
                            outcome=receipt.get('outcome'),measurement=receipt.get('measurement'),
                            compute_score=result.get('compute_score'),accepted_at=timestamp(row.get('accepted_at')),
                            finished_at=timestamp(row.get('finished_at')),cache_hit=row.get('provenance',{}).get('cache_hit')))
    times=[r['finished_at'] or r['accepted_at'] for r in records]
    starts=[r['accepted_at'] for r in records]
    return dict(method=label,session=session_id,source=hub_url+' (public receipts)',
                elapsed_s=max(times)-min(starts) if times else 0,records=records)


def render(events, methods, out, hit_kd_nm=100.):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from tasks.minibinder.repro.reports.assay_comparison import summary, UNITS
    import hashlib
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11,
                         'axes.spines.top':False,'axes.spines.right':False})
    out.mkdir(parents=True,exist_ok=True)
    decisions=[r for r in events if r['event']=='batch_compute_decision']
    fig,axes=plt.subplots(2,1,figsize=(11,7),constrained_layout=True)
    for j,row in enumerate(decisions):
        mean=row.get('mean_gain_hits')
        if mean is None:continue
        err=1.96*row['paired_se_hits']
        axes[0].errorbar(j+1,mean,yerr=err,fmt='o',color='#147B69',capsize=4)
        axes[0].annotate(f"{mean:+.2f}",(j+1,mean),
                         xytext=(0,10 if j%2==0 else -19),ha='center',textcoords='offset points',fontsize=9)
    axes[0].axhline(.1,color='#BE4826',ls='--',label='执行门槛：新增命中 > 0.1 条')
    axes[0].set(xlabel='逐次整批决策（实验轮次 / 累计已收 C 数）',ylabel='追加 C32 的预计新增纯化命中数',
                title='A  整批收益与配对采样 95% 区间')
    axes[0].legend()
    if decisions:
        axes[0].set_xticks(range(1,len(decisions)+1),[f"R{r['round']}\n{r['compute_attempts']}" for r in decisions])
        axes[0].set_xlim(.5,len(decisions)+.5)
    submit=[e for e in events if e['event']=='request_submitted' and e['evaluation']=='compute.score']
    seen=set();times=[]
    for e in submit:
        if e['request_id'] not in seen:seen.add(e['request_id']);times.append(e['time'])
    start=events[0]['time'] if events else 0
    end=max([e['time'] for e in events],default=start)
    axes[1].step([0]+[(t-start)/60 for t in times]+[(end-start)/60],
                 list(range(len(times)+1))+[len(times)],where='post',color='#1767AC')
    for e in events:
        if e['event']=='wet_submitted':
            x=(e['time']-start)/60
            axes[1].axvline(x,color='#9AAFB6',lw=.7)
            axes[1].text(x,0,f" R{e['round']}",rotation=90,va='bottom')
    axes[1].set(xlabel='运行时间（分钟）',ylabel='累计真实 C 请求数（去重）',title='B  实际提交；竖线标记湿实验交接')
    for a in axes:a.grid(alpha=.18)
    fig.savefig(out/'c32-gain-and-compute.png',dpi=180);plt.close(fig)
    totals=summary(methods, hit_kd_nm)
    fig,axes=plt.subplots(1,3,figsize=(17,5.7),constrained_layout=True)
    colors=['#1467AD','#C34824','#177F69']
    for i,(data,total) in enumerate(zip(methods,totals)):
        color=colors[i%len(colors)];shift=(i-(len(methods)-1)/2)*.3
        for r in total['rounds'][:3]:
            if r['valid']:
                y=r['positive']/r['valid']*100;x=r['round']+shift
                axes[0].bar(x,y,width=.27,color=color,label=total['method'] if r['round']==1 else None)
                axes[0].text(x,y+2,f"{r['positive']}/{r['valid']}",ha='center',fontsize=9,color=color)
        for r in data['records']:
            if r['kind']!='minibinder.assay' or r['round']<4 or r['outcome']!='valid':continue
            kd=r['measurement']['kd'];unit=UNITS[kd['unit']];rel=kd['relation']
            jitter=(int(hashlib.sha256(r['id'].encode()).hexdigest()[:8],16)/0xffffffff-.5)*.21
            x=r['round']+shift+jitter
            if rel=='interval':axes[1].plot([x,x],[kd['lower']*unit,kd['upper']*unit],color=color,alpha=.5)
            else:axes[1].scatter(x,kd['value']*unit,color=color,alpha=.6,s=18,
                                marker='o' if rel=='eq' else 'v' if rel in ('le','lt') else '^')
        count=0;xs=[];ys=[]
        for r in total['rounds'][3:]:
            if not r['submitted']:continue
            count+=r['confirmed_hits'];xs.append(r['round']);ys.append(count)
        if xs:axes[2].plot(xs,ys,'o-',color=color,label=total['method'])
        vals=[r['best_exact_nm'] if r['submitted'] else np.nan for r in total['rounds'][3:]]
        vals=[v if v is not None else np.nan for v in vals]
        axes[1].step([3.5,4.5,5.5,6.5],[*vals,vals[-1]],where='post',color=color,lw=1.5)
    axes[0].set(title='A  逐轮模拟上清阳性率',xlabel='上清轮次',ylabel='阳性 / 有效回执（%）',xticks=[1,2,3],ylim=(0,100))
    axes[1].set(title='B  纯化回执与批末最低精确 Kd',xlabel='纯化轮次',ylabel='模拟 Kd（nM，对数轴）',xticks=[4,5,6],yscale='log',ylim=(2,6000))
    axes[1].axhline(hit_kd_nm,color='#69848D',ls=':',lw=1)
    axes[2].set(title=f'C  累计确认达标数（≤{hit_kd_nm:g} nM）',xlabel='纯化轮次',ylabel='三轮累计达标条数 / 96 名额',xticks=[4,5,6],ylim=(0,96))
    for a in axes:a.grid(axis='y',alpha=.2);a.set_axisbelow(True)
    from matplotlib.lines import Line2D
    axes[0].legend(handles=[Line2D([0],[0],color=colors[i%len(colors)],lw=5,label=t['method'])
                           for i,t in enumerate(totals)],loc='upper left',fontsize=9)
    axes[1].legend(handles=[Line2D([0],[0],marker=m,color='#526A7A',linestyle='none',label=label)
                           for m,label in [('o','精确值'),('v','低于量程'),('^','高于量程')]],
                   loc='upper center',ncol=3,fontsize=8)
    fig.suptitle('Minibinder 方法对照 · 结构评分模拟\n'
                 +'；'.join(f"{t['method']}：{t['compute_requests']} 次计算请求，"
                            f"{sum(r['valid'] for r in t['rounds'])}/192 条有效模拟回执" for t in totals),fontsize=12)
    fig.savefig(out/'c32-deepseek-comparison.png',dpi=180);plt.close(fig)
    (out/'summary.json').write_text(json.dumps(totals,ensure_ascii=False,indent=2),encoding='utf-8')
    return totals


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--events',type=Path,required=True)
    p.add_argument('--methods',type=Path)
    p.add_argument('--hub-url')
    p.add_argument('--session')
    p.add_argument('--baseline-session',default='deepseek::private_prodigy-42-pure')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--hit-kd-nm',type=float,default=100.)
    a=p.parse_args()
    if a.hub_url:
        if not a.session:p.error('--hub-url requires --session')
        methods=[export_session(a.hub_url,a.session,'C32 前瞻 BO'),
                 export_session(a.hub_url,a.baseline_session,'Pure DeepSeek')]
        a.out.mkdir(parents=True,exist_ok=True)
        (a.out/'public-methods.json').write_text(json.dumps(methods,ensure_ascii=False,indent=2),encoding='utf-8')
    elif a.methods:
        methods=json.loads(a.methods.read_text(encoding='utf-8'))
    else:p.error('provide --methods or --hub-url/--session')
    render([json.loads(l) for l in a.events.read_text(encoding='utf-8').splitlines()],
           methods,a.out,a.hit_kd_nm)
