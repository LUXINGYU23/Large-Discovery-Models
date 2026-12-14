"""Collect a running C32 trial and update its public-receipt report until terminal."""
import argparse
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

from tasks.minibinder.repro.reports.batch_report import export_session, render


def write_progress(out, state, summaries, events, hit_kd_nm=100.):
    completed=len(state['completed_rounds'])
    current=state.get('current') or {}
    names={'positivity':'上清阳性概率','entropy':'二元熵','balanced':'阳性概率与熵各半',
           'ucb':'UCB','variance':'最大方差','ucb_then_variance':'首组UCB后最大方差',
           'hit_probability':'达标概率','mfkg':'MF-KG','no_compute':'不计算'}
    def number(value):
        return f'{value:.2f}' if isinstance(value,(int,float)) else '—'
    title = 'C／B／Q 名单前瞻 BO' if state.get('version') == 'cbq-portfolio-hits-v1' else 'C32 前瞻 BO'
    lines=['# '+title+'：正式运行进度', '',
           f"更新时间：{datetime.now().astimezone().isoformat(timespec='seconds')}。",
           f"已完成 {completed}/6 轮；当前阶段：{current.get('phase','completed')}。",
           f"累计已收计算回执：{state['compute_attempts']}。所有湿实验结果均为隐藏 PRODIGY 产生的模拟回执。", '',
           '整批追加计算的预计新增纯化命中 > 0.1 条才执行；第六轮按达标概率，无悲观 fantasy。', '',
           '![C32收益和实际计算](c32-gain-and-compute.png)', '',
           '![与已有DeepSeek比较](c32-deepseek-comparison.png)', '',
           '|方法|计算请求|上清 R1|上清 R2|上清 R3|纯化 R4|纯化 R5|纯化 R6|',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for s in summaries:
        counts=[]
        for r in s['rounds']:
            count=r.get('positive') if r['round']<=3 else r.get('confirmed_hits')
            counts.append(f"{count}/{r['valid']}" if r['valid'] else '待回')
        lines.append('|'+ '|'.join([s['method'],str(s['compute_requests']),*counts])+'|')
    lines += ['', f'上清统计阳性/有效二元回执；纯化统计确认 Kd≤{hit_kd_nm:g} nM / 有效定量或界限回执。',
              '未满32条的单元格是进行中结果，不能与完整批次作最终比较。', '',
              '|轮次|已收C|初选名单|复核新增命中|配对标准误差|决定|估计秒数|',
              '|---:|---:|---|---:|---:|---|---:|']
    for e in events:
        if e['event']=='batch_compute_decision':
            winner=e.get('screened_winner',e.get('selected_policy','—'))
            decision={'execute':'执行','gain_not_above_threshold':'停止追加计算'}.get(e.get('decision'),e.get('decision','—'))
            lines.append(f"|{e['round']}|{e['compute_attempts']}|{names.get(winner,winner)}|"
                         f"{number(e.get('mean_gain_hits'))}|{number(e.get('paired_se_hits'))}|{decision}|{number(e.get('estimate_s'))}|")
    if state.get('version') == 'cbq-portfolio-hits-v1':
        lines += ['', '|轮次|湿实验初选赢家|实际采用|独立复核新增命中|配对标准误差|',
                  '|---|---|---|---:|---:|']
        for r in state['completed_rounds']+([current] if current else []):
            w=r.get('wet_selection') or {}
            if w:
                lines.append(f"|{r['round']}|{names.get(w.get('screened_winner'),w.get('screened_winner','—'))}|"
                             f"{names.get(w.get('selected_policy'),w.get('decision','—'))}|{number(w.get('mean_gain_hits'))}|{number(w.get('paired_se_hits'))}|")
            elif r.get('round')==6 and r.get('final_policy')=='hit_probability':
                lines.append('|6|不做前瞻竞争|达标概率|—|—|')
    (out/'progress.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--ssh-host',required=True)
    p.add_argument('--ssh-port',type=int,default=10522)
    p.add_argument('--remote-run',required=True,help='absolute session output directory')
    p.add_argument('--hub-url',required=True)
    p.add_argument('--session',required=True)
    p.add_argument('--baseline-session',default='deepseek::private_prodigy-42-pure')
    p.add_argument('--label',default='C32 前瞻 BO')
    p.add_argument('--comparison-session',action='append',default=[],help='additional SESSION=DISPLAY LABEL')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--interval',type=float,default=60)
    p.add_argument('--hit-kd-nm',type=float,default=100.)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    last=None
    while True:
        try:
            for name in ('sequence-bo-progress.json','bo-events.jsonl','hub-status.json'):
                subprocess.run(['scp','-q','-o','BatchMode=yes','-o','ConnectTimeout=10','-P',str(a.ssh_port),
                                a.ssh_host+':'+a.remote_run.rstrip('/')+'/'+name,str(a.out/name)],
                               check=True,timeout=30,capture_output=True)
            state=json.loads((a.out/'sequence-bo-progress.json').read_text(encoding='utf-8'))
            status=json.loads((a.out/'hub-status.json').read_text(encoding='utf-8'))
            events=[json.loads(l) for l in (a.out/'bo-events.jsonl').read_text(encoding='utf-8').splitlines()]
            methods=[export_session(a.hub_url,a.session,a.label),
                     export_session(a.hub_url,a.baseline_session,'Pure DeepSeek')]
            for comparison in a.comparison_session:
                session,label=comparison.split('=',1)
                methods.append(export_session(a.hub_url,session,label))
            (a.out/'public-methods.json').write_text(json.dumps(methods,ensure_ascii=False,indent=2),encoding='utf-8')
            summaries=render(events,methods,a.out,a.hit_kd_nm)
            write_progress(a.out,state,summaries,events,a.hit_kd_nm)
            current=state.get('current') or {}
            key=(status['state'],len(state['completed_rounds']),current.get('round'),current.get('phase'),state['compute_attempts'])
            if key!=last:print(json.dumps(dict(state=key,updated_at=time.time())),flush=True);last=key
            if status['state'] in ('completed','failed','stopped'):
                (a.out/'terminal.json').write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
                return 0 if status['state']=='completed' else 1
        except Exception as exc:
            print(f'report collection retry: {type(exc).__name__}: {exc}',flush=True)
        time.sleep(max(5,a.interval))


if __name__=='__main__':
    raise SystemExit(main())
