"""Recompute a cost-gate audit plot from public append-only events."""
import argparse
import json
from pathlib import Path


def render(directory, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[json.loads(line) for line in (directory/'bo-events.jsonl').read_text().splitlines() if line.strip()]
    output.mkdir(parents=True,exist_ok=True)
    decisions=[r for r in rows if r['event']=='decision']
    rollouts=[r for r in rows if r['event']=='rollout_decision']
    calls=[r for r in rows if r['event']=='request_submitted' and r['evaluation']=='compute.score']
    completed=[r for r in rows if r['event']=='request_completed' and r['evaluation']=='compute.score']
    t0=rows[0]['time']
    fig,ax=plt.subplots(2,1,figsize=(12,7),layout='constrained')
    finite=[r for r in decisions if r['ratio'] is not None and r['ratio']>0]
    ax[0].plot([r['compute_attempts'] for r in finite],[r['ratio'] for r in finite],'.-',color='#147d92',ms=4,label='Cost-adjusted gain ratio')
    threshold=decisions[0].get('ratio_threshold',1.) if decisions else 1.
    ax[0].axhline(threshold,color='#b73523',ls='--',label=f'Continue above {threshold:g}')
    zeros=[r for r in decisions if r['ratio']==0]
    if zeros:
        ax[0].scatter([r['compute_attempts'] for r in zeros],[0]*len(zeros),marker='v',color='#b73523',label='Zero ratio')
    undefined=sum(r['ratio'] is None for r in decisions)
    if undefined:ax[0].text(.99,.95,f'{undefined} undefined ratios; see JSON log',ha='right',va='top',transform=ax[0].transAxes)
    ax[0].set(xlabel='Completed computation attempts',ylabel='Cost-adjusted gain ratio: (G(C)/C(C)) / (G(Q)/C(Q))')
    ax[0].set_yscale('symlog',linthresh=1)
    ax[0].set_ylim(bottom=-.05)
    ax[0].text(.99,.02,'Linear scale below 1; logarithmic above 1',ha='right',transform=ax[0].transAxes,fontsize=9)
    if rollouts:
        ax[0].clear()
        x=[r['compute_attempts']+r['pending_count'] for r in rollouts]
        ax[0].errorbar(x,[r['compute_gain'] for r in rollouts],
                       yerr=[1.96*r['paired_se'] for r in rollouts],fmt='o-',ms=3,
                       color='#147d92',alpha=.7,label='Expected best-pKd improvement (paired 95% MC interval)')
        ax[0].plot(x,[r['cost_penalty'] for r in rollouts],color='#b73523',ls='--',label='Compute cost penalty')
        ax[0].axhline(0,color='grey',lw=.7)
        ax[0].set(xlabel='Completed + pending computation attempts',ylabel='Expected best-pKd improvement')
    ax[1].step([0,*[(r['time']-t0)/3600 for r in calls]],range(len(calls)+1),where='post',label='Submitted ipSAE requests',color='#147d92')
    ax[1].step([0,*[(r['time']-t0)/3600 for r in completed]],range(len(completed)+1),where='post',label='Terminal ipSAE receipts',color='#b73523')
    marked=set()
    for row in rows:
        if row['event']=='refit':
            ax[0].axvline(row['compute_attempts'],color='grey',alpha=.35,lw=.8,label='Model refit' if 'refit' not in marked else None)
            marked.add('refit')
        elif row['event']=='wet_submitted':
            x=row['compute_attempts'];hour=(row['time']-t0)/3600
            ax[0].axvline(x,color='#7148a0',alpha=.7,ls=':',label='Wet-assay handoff' if 'wet' not in marked else None)
            marked.add('wet')
            ax[1].axvline(hour,color='#7148a0',alpha=.7,ls=':')
            ax[1].text(hour,.98,f" R{row['round']} wet",transform=ax[1].get_xaxis_transform(),va='top',rotation=90)
    ax[1].set(xlabel='Elapsed hours',ylabel='Actual Hub computation requests')
    for panel in ax:panel.grid(alpha=.15);panel.legend(loc='best')
    fig.suptitle(directory.name+' | public ipSAE / hidden PRODIGY simulated assays')
    fig.savefig(output/'mf-cost-gate.png',dpi=170)
    fig.savefig(output/'mf-cost-gate.pdf')
    plt.close(fig)
    summary={'decisions':len(decisions),'actual_compute_requests':len(calls),'terminal_compute_receipts':len(completed),
             'recorded_elapsed_s':rows[-1]['time']-t0,
             'acquisition_search_elapsed_s':sum(r['elapsed_s'] for r in decisions),
             'model_refit_elapsed_s':sum(r['elapsed_s'] for r in rows if r['event']=='refit'),
             'compute_execution_seconds_sum':sum(r.get('execution_elapsed_s') or 0 for r in completed),
             'compute_execution_seconds_note':'Sum of overlapping request execution times; not GPU-hours or total wall-clock.',
             'cache_hits':sum(bool(r.get('cache_hit')) for r in completed),
             'physical_execution_ids':len({r['execution_id'] for r in completed if r.get('execution_id') and not r.get('cache_hit')}),
             'last_decision':decisions[-1] if decisions else None,
             'wet_handoffs':[{'round':r['round'],'assay':r['assay'],'count':r['count']} for r in rows if r['event']=='wet_submitted']}
    if rollouts:
        summary.update(rollout_decisions=len(rollouts),last_decision=rollouts[-1],
                       acquisition_search_elapsed_s=sum(r['elapsed_s'] for r in rollouts if r['decision']=='compute' or r['refinement']==1),
                       mean_fallback_decisions=sum(r['used_mean_fallback'] for r in rollouts))
    summary['cost_sensitivity_same_snapshot']=[{
        'round':r['round'],'compute_attempts':r['compute_attempts'],'refinement':r['refinement'],
        'ratio_1000':None if r['ratio'] is None else 1000*r['ratio']*r['compute_cost']/r['target_cost'],
        'ratio_4000':None if r['ratio'] is None else 4000*r['ratio']*r['compute_cost']/r['target_cost'],
        'ratio_threshold':r.get('ratio_threshold',1.),
        'difference_4000':4000*r['compute_gain']-r.get('ratio_threshold',1.)*r['target_gain'],
        'error_4000':4000*r['compute_error']+r.get('ratio_threshold',1.)*r['target_error'],
        'counterfactual_not_a_rerun':True} for r in decisions if r['decision']!='compute']
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    result=directory/'sequence-bo-result.json'
    progress=directory/'sequence-bo-progress.json'
    if result.exists() or progress.exists():
        data=json.loads((result if result.exists() else progress).read_text())
        batches=data.get('rounds',data.get('completed_rounds',[]))
        summary['completed_assay_rounds']=assay_plot(batches,output,plt)
        (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary


def assay_plot(batches,output,plt):
    import math
    fig,ax=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    records=[];best=None;step_x=[];step_y=[]
    scale={'M':1e9,'mM':1e6,'uM':1e3,'nM':1.,'pM':.001}
    for batch in batches:
        number=batch['round']
        valid=[w['measurement'] for w in batch['wet'] if w['measurement'] is not None]
        record={'round':number,'assay':batch['assay'],'submitted':len(batch['wet']),'valid':len(valid)}
        if batch['assay']=='supernatant_binding':
            positive=sum(m['binding_detected'] for m in valid)
            record['positive']=positive
            if valid:
                rate=positive/len(valid)*100
                ax[0].bar(number,rate,width=.6,color='#147d92')
                ax[0].text(number,rate+2,f'{positive}/{len(valid)}',ha='center')
        else:
            exact=[];limits=0
            for i,m in enumerate(valid):
                kd=m['kd'];factor=scale[kd['unit']];rel=kd['relation']
                # Deterministic jitter by row number, independent of redraw.
                x=number+(((i*17)%37)/36-.5)*.55
                if rel=='interval':
                    ax[1].plot([x,x],[kd['lower']*factor,kd['upper']*factor],color='#147d92',alpha=.6)
                    limits+=1
                else:
                    y=kd['value']*factor
                    marker='o' if rel=='eq' else 'v' if rel in ('lt','le') else '^'
                    ax[1].scatter(x,y,marker=marker,color='#147d92',s=24,alpha=.65)
                    if rel=='eq':exact.append(y)
                    else:limits+=1
            if exact:best=min([*exact,*([best] if best is not None else [])])
            step_x.append(number-.5);step_y.append(best if best is not None else math.nan)
            record.update(exact=len(exact),bounds=limits,min_exact_nm=min(exact,default=None),best_exact_nm_so_far=best)
        records.append(record)
    if step_x:
        ax[1].step([*step_x,step_x[-1]+1],[*step_y,step_y[-1]],where='post',color='#b73523',lw=2,label='Best exact Kd after batch')
        ax[1].legend()
    else:ax[1].text(.5,.5,'Quantitative rounds not completed',ha='center',transform=ax[1].transAxes)
    ax[0].set(xlabel='Supernatant round',ylabel='Simulated positive receipts (%)',ylim=(0,105),xticks=[1,2,3])
    ax[1].set(xlabel='Quantitative round',ylabel='Simulated receipt Kd (nM, lower is better)',yscale='log',xticks=[4,5,6])
    for a in ax:a.grid(axis='y',alpha=.2)
    fig.suptitle('MF-KG | public assay receipts only | triangles denote detection bounds')
    fig.savefig(output/'mf-assays.png',dpi=170)
    fig.savefig(output/'mf-assays.pdf')
    plt.close(fig)
    return records


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(render(args.directory,args.output)))
