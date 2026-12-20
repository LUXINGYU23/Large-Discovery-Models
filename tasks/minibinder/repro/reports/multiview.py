"""Descriptive multiview comparison of a frozen, public Hub receipt snapshot."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from numba import njit
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

THRESHOLDS = [3.1622776601683795, 10, 30, 100, 300, 1000]
QUANTILES = [.10, .25, .50, .75, .90]
ORDER = ['pure-deepseek-boltz-prodigy-weighted-seed42',
         'ldm-research-boltz-prodigy-weighted-seed42',
         'pure-gpt63-astra-max-weighted-seed42',
         'ldm-gpt63-astra-max-weighted-seed42',
         'ldm-gpt63-astra-max-overrideq32-weighted-seed42-r2', 'bo-portfolio-weighted-seed42']
LABELS = ['Pure DeepSeek', 'LDM DeepSeek', 'Pure Astra', 'LDM Astra', 'LDM Astra（覆盖）', 'BO Rollout']
COLORS = ['#cc6335', '#008971', '#9255b8', '#1769aa', '#c23c76', '#ae8500']


def bounds(kd):
    """Closed outer bounds; strict inequalities retained for threshold counts."""
    r = kd['relation']
    if r == 'interval': return float(kd['lower']), float(kd['upper'])
    v = float(kd['value'])
    if r == 'eq': return v, v
    if r in ('lt', 'le'): return 0., v
    if r in ('gt', 'ge'): return v, math.inf
    raise ValueError(r)


def hits(kd, threshold):
    lo, hi = bounds(kd)
    confirmed = hi <= threshold
    possible = lo <= threshold
    if kd['relation'] == 'gt' and lo == threshold: possible = False
    return int(confirmed), int(possible)


def quantile(values, q):
    v = sorted(values)
    if not v: return None
    pos = (len(v)-1)*q; a = int(pos); w = pos-a
    if w == 0 or a == len(v)-1: return v[a]
    if math.isinf(v[a+1]): return math.inf
    return (1-w)*v[a]+w*v[a+1]


def quality(rows):
    intervals = [bounds(r['kd_nm']) for r in rows]
    return dict(n=len(rows), exact=sum(r['kd_nm']['relation']=='eq' for r in rows),
        quantiles={str(q):[quantile([a for a,b in intervals],q),
                              quantile([b for a,b in intervals],q)] for q in QUANTILES},
        hits={str(t):[sum(hits(r['kd_nm'],t)[0] for r in rows),
                     sum(hits(r['kd_nm'],t)[1] for r in rows)] for t in THRESHOLDS})


@njit(cache=True)
def edit(a, b):
    prev = np.arange(len(b)+1)
    for i in range(len(a)):
        cur = np.empty(len(b)+1, dtype=np.int64); cur[0] = i+1
        for j in range(len(b)):
            cur[j+1] = min(cur[j]+1,prev[j+1]+1,prev[j]+(a[i]!=b[j]))
        prev = cur
    return prev[-1]


def distances(sequences):
    encoded = [np.frombuffer(s.encode(),dtype=np.uint8) for s in sequences]
    d = np.zeros((len(sequences),len(sequences)))
    for i,a in enumerate(encoded):
        for j in range(i):
            d[i,j] = d[j,i] = edit(a,encoded[j])/max(len(a),len(encoded[j]))
    return d


def diversity(sequences):
    ss = sorted(set(sequences)); n = len(ss)
    if n == 0: return dict(n=0, unique=0, clusters={})
    d = distances(ss)
    nn = 1-np.min(d+np.eye(n)*2,axis=1) if n>1 else np.array([np.nan])
    pair = 1-d[np.triu_indices(n,1)]
    clusters = {}
    for similarity in [.8,.9,.95]:
        labels = fcluster(linkage(squareform(d,checks=False),method='complete'),
                          t=1-similarity+1e-12,criterion='distance') if n>1 else [1]
        counts = Counter(labels)
        sizes = sorted(counts.values(),reverse=True)
        # Expected occupied clusters in a uniformly drawn subset, not a run-level CI.
        sample = min(25,n)
        rarefied = sum(1-(math.comb(n-c,sample)/math.comb(n,sample) if n-c>=sample else 0) for c in sizes)
        clusters[str(similarity)] = dict(count=len(counts),largest=max(counts.values()),sizes=sizes,
                                        sample_size=sample,expected_clusters_sample=rarefied)
    return dict(n=len(sequences),unique=n,duplicates=len(sequences)-n,
        length_range=[min(map(len,ss)),max(map(len,ss))],
        nearest_similarity_median=float(np.median(nn)) if n>1 else None,
        pair_similarity_median=float(np.median(pair)) if n>1 else None,
        nearest_similarity_values=nn.tolist() if n>1 else [], clusters=clusters)


def analyze(snapshot):
    groups = snapshot['rounds']['groups']; methods = []
    complete = {s['id'] for s in snapshot['sessions'] if s['state']=='completed'}
    for assay in ['supernatant_binding','purified_affinity']:
        protocols = {g['facet_id'] for g in groups if g['session_id'] in complete and g['evaluation']==assay}
        if len(protocols)!=1: raise ValueError(f'Incompatible {assay} protocols: {protocols}')
    for sid,label,color in zip(ORDER,LABELS,COLORS):
        if sid not in complete: continue
        gs=[g for g in groups if g['session_id']==sid]
        qg=next(g for g in gs if g['evaluation']=='purified_affinity')
        bg=next(g for g in gs if g['evaluation']=='supernatant_binding')
        q=qg['measurements']; b=bg['measurements']
        if sum(v['requests'] for v in qg['rounds'].values())!=96:
            raise ValueError('Completed campaign must have 96 purified submissions')
        if len({r['measurement_id'] for r in q})!=len(q): raise ValueError('Duplicate measurements')
        item=dict(session=sid,label=label,color=color,quality=quality(q),
            batch_quality={str(r):quality([v for v in q if v['round']==r]) for r in [4,5,6]},
            binary=bg['rounds'],quantitative_counts=qg['rounds'],
            diversity=diversity([v['sequence'] for v in q]),
            hit_diversity={str(t):diversity([v['sequence'] for v in q if hits(v['kd_nm'],t)[0]]) for t in [10,100]},
            b_to_q_reused=len({v['sequence'] for v in q}&{v['sequence'] for v in b}))
        item['batch_diversity']={str(r):diversity([v['sequence'] for v in q if v['round']==r]) for r in [4,5,6]}
        seqs=sorted({v['sequence'] for v in q}); dm=distances(seqs); index={s:i for i,s in enumerate(seqs)}
        item['novelty']={}
        for r in [5,6]:
            now=[v['sequence'] for v in q if v['round']==r];prev=[v['sequence'] for v in q if v['round']<r]
            vals=[1-min(dm[index[s],index[t]] for t in prev) for s in now]
            item['novelty'][str(r)]=dict(nearest_previous_median=float(np.median(vals)),new_below90=sum(v<.9 for v in vals))
        item['costs']={}
        for provider in ['local.ipsae','local.protein_design']:
            cs=[g for g in snapshot['summary']['groups'] if g['session_id']==sid and g['provider']==provider]
            item['costs'][provider]={k:sum(g.get(k,0) for g in cs) for k in ['requests','failed','cache_hits']}
        inherited=snapshot['accounting'][sid].get('lineage') or {}
        item['inherited_costs']=inherited.get('inherited_costs')
        methods.append(item)
    return dict(captured_at=snapshot['captured_at'],methods=methods,
        incomplete=[s for s in snapshot['sessions'] if s['id'] not in complete],
        thresholds_nm=THRESHOLDS,quantile_definition='linear interpolation of order statistics; interval outer bounds',
        diversity_definition='1 - unit-cost Levenshtein distance / max length; complete linkage; exact duplicates removed for clustering')


def interval_text(pair):
    lo,hi=pair
    if lo is None:return '—'
    if lo==hi:return f'{lo:.3g}'
    if lo==0:return f'≤{hi:.3g}'
    if math.isinf(hi):return f'≥{lo:.3g}'
    return f'[{lo:.3g}, {hi:.3g}]'


def plots(snapshot, result, out, *, portrait=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']='Microsoft YaHei'
    plt.rcParams.update({'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    methods=result['methods']; groups=snapshot['rounds']['groups']
    def qrows(m):return next(g['measurements'] for g in groups if g['session_id']==m['session'] and g['evaluation']=='purified_affinity')
    def save(fig,name):
        fig.savefig(out/(name+'.png'),dpi=180,bbox_inches='tight');fig.savefig(out/(name+'.svg'),bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(*( (2,1) if portrait else (1,2) ),figsize=(7,8.4) if portrait else (14,5.5),layout='constrained')
    ts=np.geomspace(THRESHOLDS[0],3162.27766017,240)
    for m in methods:
        q=qrows(m);a=[sum(hits(v['kd_nm'],t)[0] for v in q)/96*100 for t in ts];b=[sum(hits(v['kd_nm'],t)[1] for v in q)/96*100 for t in ts]
        ax[0].plot(ts,a,color=m['color'],label=m['label']);ax[0].fill_between(ts,a,b,color=m['color'],alpha=.12)
    ax[0].set(xscale='log',ylim=(0,102),xlabel='Kd 达标阈值（nM）',ylabel='96 条纯化样本累计达标率（%）',title='A  全阈值曲线：越高越好')
    ax[0].set_xticks([3.1623,10,30,100,300,1000],["3.16","10","30","100","300","1000"]);ax[0].legend(fontsize=8)
    matrix=np.array([[m['quality']['hits'][str(t)][0] for t in THRESHOLDS] for m in methods])
    ax[1].imshow(matrix,vmin=0,vmax=96,cmap='YlGnBu',aspect='auto')
    ax[1].set_xticks(range(len(THRESHOLDS)),['≤3.16','≤10','≤30','≤100','≤300','≤1000']);ax[1].set_yticks(range(len(methods)),[m['label'] for m in methods]);ax[1].set(title='B  不同水平的确认达标数 / 96',xlabel='Kd 阈值（nM）')
    for i in range(len(methods)):
        for j in range(len(THRESHOLDS)):ax[1].text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]>55 else '#152b37')
    save(fig,'01-thresholds')
    fig,ax=plt.subplots(figsize=(7,4.2) if portrait else (12,4.7),layout='constrained');ax.axis('off')
    rows=[[m['label']]+[interval_text(m['quality']['quantiles'][str(q)]) for q in QUANTILES]+[f"{m['quality']['n']-m['quality']['exact']}/96"] for m in methods]
    tb=ax.table(cellText=rows,colLabels=['方法','P10','P25','P50 中位数','P75','P90','界限回执'],loc='center',cellLoc='center');tb.auto_set_font_size(False);tb.set_fontsize(8 if portrait else 11);tb.scale(1,2.1)
    ax.set_title('纯化 Kd 分位数（nM）：越低越好；≤ 表示检测下限限制',fontsize=14)
    save(fig,'02-quantiles')
    fig,axs=plt.subplots(*( (math.ceil(len(methods)/2),2) if portrait else (1,len(methods)) ),
                         figsize=(7,9.6) if portrait else (17,4.8),sharey=True,layout='constrained')
    axs=np.atleast_1d(axs).ravel()
    for unused in axs[len(methods):]:unused.set_visible(False)
    for ax,m in zip(axs,methods):
        for v in qrows(m):
            kd=v['kd_nm'];r=kd['relation'];j=(int(hashlib.sha256(v['measurement_id'].encode()).hexdigest()[:8],16)/0xffffffff-.5)*.5;x=v['round']+j
            if r=='interval':ax.plot([x,x],[kd['lower'],kd['upper']],color=m['color'],alpha=.5)
            else:ax.scatter(x,kd['value'],s=17,alpha=.55,color=m['color'],marker='o' if r=='eq' else 'v' if r in ('lt','le') else '^')
        for r in [4,5,6]:
            med=m['batch_quality'][str(r)]['quantiles']['0.5'];y=med[1] if math.isfinite(med[1]) else med[0]
            ax.plot([r-.32,r+.32],[y,y],color='#1d303d',lw=2,ls='-' if med[0]==med[1] else '--');ax.text(r,4500,interval_text(med),ha='center',fontsize=9)
        for t in [10,100]:ax.axhline(t,color='#8699a6',ls=':',lw=.8)
        ax.set(title=m['label'],xticks=[4,5,6],xlabel='纯化轮次',yscale='log',ylim=(2,13000));ax.grid(alpha=.14)
    axs[0].set_ylabel('回执 Kd（nM）；圆点精确，三角检测界限')
    fig.suptitle('逐批纯化质量与中位数\n虚横线为中位数界限，顶部保留完整范围',fontsize=11)
    save(fig,'03-batch-scatter')
    fig,axs=plt.subplots(*( (3,1) if portrait else (1,3) ),figsize=(7,9.4) if portrait else (15,4.7),layout='constrained')
    for m in methods:
        b=m['binary'];axs[0].plot([1,2,3],[b[str(r)]['positive']/b[str(r)]['valid']*100 for r in [1,2,3]],'o-',color=m['color'],label=m['label'])
        for ax,t in zip(axs[1:],[10,100]):
            vals=[m['batch_quality'][str(r)]['hits'][str(t)][0] for r in [4,5,6]]
            ax.plot([4,5,6],np.cumsum(vals),'o-',color=m['color'],label=m['label'])
            ax.set(title=f'纯化累计 ≤{t} nM 数量',xticks=[4,5,6],ylim=(0,98),xlabel='纯化轮次',ylabel='累计确认达标数')
    axs[0].set(title='上清逐轮命中率',xticks=[1,2,3],ylim=(0,102),xlabel='上清轮次',ylabel='阳性 / 有效回执（%）');axs[0].legend(fontsize=8)
    for ax in axs:ax.grid(alpha=.2)
    save(fig,'04-round-progress')
    fig,axs=plt.subplots(*( (3,1) if portrait else (1,3) ),figsize=(7,9.6) if portrait else (16,5),layout='constrained');xs=np.arange(len(methods))
    labels=[m['label'] for m in methods]
    for i,m in enumerate(methods):
        vs=np.array(m['diversity']['nearest_similarity_values'])*100
        jitter=np.linspace(-.18,.18,len(vs));axs[0].scatter(i+jitter,vs,s=10,color=m['color'],alpha=.35);axs[0].plot([i-.23,i+.23],[np.median(vs)]*2,color=m['color'],lw=3)
    axs[0].set(xticks=xs,xticklabels=labels,ylim=(0,102),title='纯化序列最近邻相似度',ylabel='归一化编辑相似度（%）')
    for ax,t in zip(axs[1:],[10,100]):
        for j,sim in enumerate([.8,.9,.95]):
            values=[m['hit_diversity'][str(t)]['clusters'].get(str(sim),{}).get('count',0) for m in methods]
            ax.bar(xs+(j-1)*.23,values,width=.23,label=f'{sim:.0%} 相似度')
        ax.set(xticks=xs,xticklabels=labels,title=f'≤{t} nM 达标序列的簇数',ylabel='完整链接序列簇数（越多越多样）');ax.legend(fontsize=8)
    for ax in axs:ax.tick_params(axis='x',rotation=30);ax.grid(axis='y',alpha=.15)
    save(fig,'05-diversity')


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--portrait',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    snapshot=json.loads(a.snapshot.read_text(encoding='utf-8'));result=analyze(snapshot)
    def finite(x):
        if isinstance(x,np.generic): return finite(x.item())
        if isinstance(x,float) and not math.isfinite(x):return 'Infinity' if x>0 else None
        if isinstance(x,dict):return {k:finite(v) for k,v in x.items()}
        if isinstance(x,list):return [finite(v) for v in x]
        return x
    (a.out/'metrics.json').write_text(json.dumps(finite(result),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    with (a.out/'purified-receipts.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=['session','round','measurement_id','sequence','relation','value_nm','lower_nm','upper_nm']);w.writeheader()
        for g in snapshot['rounds']['groups']:
            if g['evaluation']!='purified_affinity':continue
            for r in g['measurements']:
                kd=r['kd_nm'];w.writerow(dict(session=g['session_id'],round=r['round'],measurement_id=r['measurement_id'],sequence=r['sequence'],relation=kd['relation'],value_nm=kd.get('value'),lower_nm=kd.get('lower'),upper_nm=kd.get('upper')))
    plots(snapshot,result,a.out,portrait=a.portrait)
    for m in result['methods']:
        print(m['label'],json.dumps(dict(hits=m['quality']['hits'],quantiles=m['quality']['quantiles'],diversity={k:v for k,v in m['diversity'].items() if not k.endswith('values')},hit_clusters={t:v['clusters'] for t,v in m['hit_diversity'].items()},costs=m['costs']),ensure_ascii=False))


if __name__=='__main__': main()
