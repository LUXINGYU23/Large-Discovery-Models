"""Public-receipt research comparison; optional collection until this run terminates."""
import argparse
import json
import math
import subprocess
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from .batch_report import export_session
from .assay_comparison import summary, UNITS


def quantitative_summary(records, hit_kd_nm=100.):
    from tasks.minibinder.bo.settings import hit_objective
    hit_objective(hit_kd_nm)
    bounds=[];hits=0;exact=0;uncertain=0
    for r in records:
        if r['kind']!='minibinder.assay' or r['round'] not in (4,5,6) or r['state']!='SUCCEEDED' or r['outcome']!='valid':
            continue
        kd=r['measurement']['kd'];factor=UNITS[kd['unit']];rel=kd['relation']
        if rel=='interval':lo,hi=kd['lower']*factor,kd['upper']*factor
        elif rel=='eq':lo=hi=kd['value']*factor;exact+=1
        elif rel in ('lt','le'):lo,hi=0.,kd['value']*factor
        elif rel in ('gt','ge'):lo,hi=kd['value']*factor,math.inf
        else:raise ValueError('unknown Kd relation')
        bounds.append((lo,hi));hits+=hi<=hit_kd_nm;uncertain+=lo<=hit_kd_nm<hi
    if not bounds:return dict(valid=0,hits=0,median='待回',exact=0,bounded=0,uncertain_hits=0)
    lo,hi=np.median(np.array(bounds),axis=0)
    median=(f'{lo:.3g} nM' if lo==hi else f'≤{hi:.3g} nM' if lo==0 else
            f'≥{lo:.3g} nM' if math.isinf(hi) else f'[{lo:.3g}, {hi:.3g}] nM')
    return dict(valid=len(bounds),hits=int(hits),median=median,exact=exact,bounded=len(bounds)-exact,uncertain_hits=int(uncertain))


def write_report(out,methods,state,events,hit_kd_nm=100.):
    from .assay_comparison import render
    totals=summary(methods,hit_kd_nm)
    # Render each baseline beside the new method so bars and colours remain legible.
    for i in range(1,len(methods)):
        render([methods[0],methods[i]],out/f'comparison-{i}',hit_kd_nm)
    q=[quantitative_summary(m['records'],hit_kd_nm) for m in methods]
    current=state.get('current') or {}
    lines=['# LDM 一步多保真对照','',
        '更新时间：'+datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
        f"完成 {len(state['completed_rounds'])}/6 轮；当前 {current.get('phase','completed')}；公开计算回执 {state['compute_attempts']}。",'',
        '真实 DeepSeek 与 ipSAE；湿实验回执由隐藏 PRODIGY 生成。统计只读取公开回执。',
        '新方法的计算由 Agent 决定，没有收益执行门槛。C/B 用一步定量推荐收益，Q4–5 用 UCB，Q6 用达标概率。','',
        f'|方法|公开计算请求|纯化有效回执|确认达标（≤{hit_kd_nm:g} nM）|中位数界限|精确/界限|',
        '|---|---:|---:|---:|---|---:|']
    for m,t,a in zip(methods,totals,q):
        lines.append(f"|{m['method']}|{t['compute_requests']}|{a['valid']}/96|{a['hits']}/96|{a['median']}|{a['exact']}/{a['bounded']}|")
    lines+=['','未满96条的结果是进行中数据，不参与最终排名。中位数保留检测界限；跨阈值区间不计作确认达标。','',
            '|轮次|是否计算|理由|已收C|湿实验已回|','|---|---|---|---:|---:|']
    for r in state['completed_rounds']+([current] if current else []):
        choices=[d for d in r['decisions'] if d['phase']=='compute_review']
        decision=choices[-1] if choices else {}
        reason=decision.get('reason','待决定').replace('|','／').replace('\n',' ')
        lines.append(f"|{r['round']}|{decision.get('action','待决定')}|{reason}|{len(r['calls'])}|{len(r['wet'])}|")
    for i in range(1,len(methods)):
        lines+=['',f"与 {methods[i]['method']} 对照：",f'![逐轮公开回执](comparison-{i}/kg-deepseek-comparison.png)']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (out/'summary.json').write_text(json.dumps(dict(hit_kd_nm=hit_kd_nm,quantitative=q,methods=totals,events=events),ensure_ascii=False,indent=2),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--hub-url',required=True)
    parser.add_argument('--session',required=True)
    parser.add_argument('--remote-run',required=True)
    parser.add_argument('--ssh-host',required=True)
    parser.add_argument('--ssh-port',type=int,default=10522)
    parser.add_argument('--comparison',action='append',default=[],help='SESSION=LABEL')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--hit-kd-nm',type=float,default=100.,help='Explicit evaluation threshold; historical reports default to 100 nM')
    a=parser.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    while True:
        try:
            for name in ('research-progress.json','hub-status.json','bo-events.jsonl'):
                subprocess.run(['scp','-q','-o','BatchMode=yes','-o','ConnectTimeout=10','-P',str(a.ssh_port),
                    a.ssh_host+':'+a.remote_run.rstrip('/')+'/'+name,str(a.out/name)],check=True,capture_output=True,timeout=30)
            state=json.loads((a.out/'research-progress.json').read_text(encoding='utf-8'))
            status=json.loads((a.out/'hub-status.json').read_text(encoding='utf-8'))
            events=[json.loads(l) for l in (a.out/'bo-events.jsonl').read_text(encoding='utf-8').splitlines()]
            methods=[export_session(a.hub_url,a.session,'LDM 一步多保真')]
            for entry in a.comparison:
                sid,label=entry.split('=',1);methods.append(export_session(a.hub_url,sid,label))
            (a.out/'public-methods.json').write_text(json.dumps(methods,ensure_ascii=False,indent=2),encoding='utf-8')
            write_report(a.out,methods,state,events,a.hit_kd_nm)
            completed=len(state['completed_rounds'])==6
            print(json.dumps(dict(completed_rounds=len(state['completed_rounds']),phase=(state.get('current') or {}).get('phase'),
                                  calls=state['compute_attempts'],updated_at=time.time())),flush=True)
            if completed or status.get('state') in ('failed','stopped'):
                (a.out/'terminal.json').write_text(json.dumps(dict(completed=completed,status=status)),encoding='utf-8')
                return 0 if completed else 1
            if not a.watch:return 0
        except Exception as exc:
            print(type(exc).__name__+': '+str(exc),flush=True)
            if not a.watch:raise
        time.sleep(60)


if __name__=='__main__':
    raise SystemExit(main())
