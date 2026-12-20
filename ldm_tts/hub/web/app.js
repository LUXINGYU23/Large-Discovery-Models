let sessionCatalog=new Map(), showHiddenSessions=false;
function sessionName(id){return sessionCatalog.get(id)?.display_name||id;}
function sessionCell(x){return `<strong>${esc(x.display_name||x.id)}</strong><br><small>${esc(x.id)}</small>${x.display_note?'<br><small>'+esc(x.display_note)+'</small>':''}${x.hidden?'<br><span class="pill">已隐藏</span>':''}`;}
/* Receipt-only comparison. Selection and colors survive polling and navigation. */
const comparisonState={selected:new Set(),colors:new Map(),search:'',target:'',hidden:false,best:false,summary:[],groups:[],version:0};
const comparisonPalette=['#1769aa','#c44420','#00856a','#853fba','#b07a00','#bd337a','#007f99','#5c641c','#584baf','#70452e'];
function comparisonColor(id){const s=comparisonState;if(!s.colors.has(id)){const n=s.colors.size;s.colors.set(id,comparisonPalette[n]||`hsl(${(n*137.5)%360} 65% 36%)`);}return s.colors.get(id);}
function comparisonSessions(){return [...new Set(comparisonState.summary.map(g=>g.session_id))].sort();}
function visibleComparisonSessions(){const s=comparisonState;return comparisonSessions().filter(id=>(id+' '+sessionName(id)+' '+(sessionCatalog.get(id)?.display_note||'')).toLowerCase().includes(s.search.toLowerCase())&&(!s.target||s.summary.some(g=>g.session_id===id&&g.target===s.target)));}
async function openComparison(){
 const s=comparisonState;
 $('#content').innerHTML=`<div class="comparison-page">${panel('选择比较 Session',`<div class="row"><label>搜索 Session<input id="compare-search" value="${esc(s.search)}" placeholder="名称包含"></label><label>靶点<select id="compare-target"><option value="">全部靶点</option></select></label><button id="compare-all" class="secondary">全选筛选结果</button><button id="compare-clear" class="secondary">清空选择</button><button id="compare-refresh">立即刷新</button><small id="compare-updated" role="status">读取中</small></div><div id="compare-choices" class="compare-choices"></div><div class="row compare-options"><label><input type="checkbox" id="compare-best" ${s.best?'checked':''}> 显示批末累计最低精确 Kd</label><label><input type="checkbox" id="compare-hidden" ${s.hidden?'checked':''}> 显示隐藏历史</label><span id="compare-selected-count"></span></div>`)}<div id="compare-legend" class="compare-legend"></div><div id="compare-charts" class="comparison-grid"></div><div id="compare-table"></div></div>`;
 $('#compare-search').oninput=e=>{s.search=e.target.value;drawComparisonChoices();};
 $('#compare-target').onchange=e=>{s.target=e.target.value;drawComparisonChoices();drawComparison();};
 $('#compare-all').onclick=safe(async()=>{visibleComparisonSessions().forEach(id=>s.selected.add(id));drawComparisonChoices();await refreshComparison();});
 $('#compare-clear').onclick=safe(async()=>{s.selected.clear();drawComparisonChoices();await refreshComparison();});
 $('#compare-refresh').onclick=safe(refreshComparison);
 $('#compare-hidden').onchange=safe(async e=>{s.hidden=e.target.checked;await refreshComparison();});
 $('#compare-best').onchange=e=>{s.best=e.target.checked;drawComparison();};
 await refreshComparison();
}
async function refreshComparison(){
 const s=comparisonState,version=++s.version;
 const [catalog,registry]=await Promise.all([api('comparisons?view=summary&include_hidden='+(s.hidden?'1':'0')),api('sessions?view=summary&include_hidden=1')]);
 if(version!==s.version||page!=='compare'||!$('#compare-choices'))return;
 sessionCatalog=new Map(registry.items.map(x=>[x.id,x]));
 s.summary=catalog.groups;
 const available=new Set(comparisonSessions());for(const id of s.selected)if(!available.has(id))s.selected.delete(id);
 comparisonSessions().forEach(comparisonColor);
 const target=$('#compare-target'),targets=[...new Set(s.summary.map(g=>g.target))].sort();
 target.innerHTML='<option value="">全部靶点</option>'+targets.map(t=>`<option value="${esc(t)}">${esc(t)}</option>`).join('');target.value=s.target;
 drawComparisonChoices();
 let data=await api('comparisons?view=rounds&sessions='+encodeURIComponent(JSON.stringify([...s.selected])));
 // Older live Hubs can serve the new static UI without restarting active experiments.
 if(data.generated_at===undefined)data=await legacyComparisonRounds([...s.selected]);
 if(version!==s.version||page!=='compare'||!$('#compare-charts'))return;
 s.groups=data.groups;
 drawComparison();
 $('#compare-updated').textContent='更新于 '+new Date(data.generated_at*1000).toLocaleTimeString()+' · 每 5 秒刷新';
}
function drawComparisonChoices(){
 const s=comparisonState,node=$('#compare-choices');if(!node)return;
 const scroll=node.scrollTop;
 node.innerHTML=visibleComparisonSessions().map(id=>`<label class="compare-choice"><input type="checkbox" data-compare-session="${esc(id)}" ${s.selected.has(id)?'checked':''}><svg class="compare-swatch" width="12" height="12"><rect width="12" height="12" rx="3" fill="${comparisonColor(id)}"/></svg><span title="${esc(id)}">${esc(sessionName(id))}<small style="display:block">${esc(sessionCatalog.get(id)?.display_note||id)}</small></span></label>`).join('')||'<small>没有匹配的 Session。</small>';
 node.scrollTop=scroll;
 node.querySelectorAll('[data-compare-session]').forEach(input=>input.onchange=safe(async()=>{if(input.checked)s.selected.add(input.dataset.compareSession);else s.selected.delete(input.dataset.compareSession);await refreshComparison();}));
 $('#compare-selected-count').textContent=`已选择 ${s.selected.size} 个 Session`;
}
function drawComparison(){
 const expanded=new Set([...document.querySelectorAll('[data-compare-facet] details[open]')].map(n=>n.closest('[data-compare-facet]').dataset.compareFacet));
 const scrollY=window.scrollY, plotScroll=new Map([...document.querySelectorAll('[data-compare-facet]')].map(n=>[n.dataset.compareFacet,n.querySelector('.compare-plot').scrollLeft]));
 const s=comparisonState,groups=s.groups.filter(g=>s.selected.has(g.session_id)&&(!s.target||g.target===s.target));
 const ids=[...new Set(groups.map(g=>g.session_id))].sort();
 $('#compare-charts').classList.toggle('many-sessions',ids.length>2);
 $('#compare-legend').innerHTML=ids.map(id=>`<span><svg class="compare-swatch" width="12" height="12"><rect width="12" height="12" rx="3" fill="${comparisonColor(id)}"/></svg>${esc(sessionName(id))}</span>`).join('');
 const facets=new Map();for(const g of groups){if(!facets.has(g.facet_id))facets.set(g.facet_id,[]);facets.get(g.facet_id).push(g);}
 const ordered=[...facets.values()].sort((a,b)=>a[0].evaluation===b[0].evaluation?a[0].facet_id.localeCompare(b[0].facet_id):(a[0].evaluation==='supernatant_binding'?-1:1));
 $('#compare-charts').innerHTML=ordered.map(gs=>{gs.sort((a,b)=>a.session_id.localeCompare(b.session_id));const g=gs[0],fast=g.evaluation==='supernatant_binding';return `<section class="panel compare-panel" data-compare-facet="${esc(g.facet_id)}"><h2>${fast?'A · 逐轮上清命中率':'B · 逐轮纯化定量 Kd'}</h2><p class="muted compare-protocol">${esc(g.target)} · ${g.is_mock?'模拟回执':'外部回执'} · ${esc(g.provider)} ${esc(g.provider_version)} · 协议 ${g.facet_id.slice(-6)}</p><div class="compare-plot">${comparisonPlot(gs,fast)}</div><p class="compare-caption">${fast?'柱高为阳性数 / 有效二元回执数；待返回与失败不计入分母。':'圆点：精确值；▼ / ▲：低于 / 高于界限；竖线：区间。短横线为精确值中位数，悬停查看完整回执。'}</p><details ${expanded.has(g.facet_id)?'open':''}><summary>逐轮计数与检测条件</summary>${comparisonRoundTable(gs)}<pre>${esc(pretty({conditions:g.conditions,provider:g.provider,version:g.provider_version,source:g.measurement_source,protocol:g.facet_id}))}</pre></details></section>`;}).join('')||'<div class="panel compare-empty">'+(s.selected.size?'所选 Session 在当前靶点下尚无实验请求。':'请勾选需要比较的 Session。')+'</div>';
 document.querySelectorAll('[data-compare-facet]').forEach(n=>{n.querySelector('.compare-plot').scrollLeft=plotScroll.get(n.dataset.compareFacet)||0;});
 const summaries=s.summary.filter(g=>s.selected.has(g.session_id)&&(!s.target||g.target===s.target));
 $('#compare-table').innerHTML=summaries.length?panel('请求与测量汇总',table(['Session','评估 / 来源','已完成请求','有效独立测量','待返回','失败','缓存命中'],summaries.map(g=>tr([esc(sessionName(g.session_id)),esc(g.evaluation)+' '+source(g),g.requests-g.pending,g.valid,g.pending,g.failed,g.cache_hits])))):'';
 window.scrollTo({top:scrollY,behavior:'instant'});
}
function comparisonRoundTable(gs){return table(['Session','轮次','阳性 / 有效','精确 / 界限','待回 / 失败','重复引用'],gs.flatMap(g=>Object.entries(g.rounds).sort((a,b)=>+a[0]-b[0]).map(([r,v])=>tr([esc(sessionName(g.session_id)),r,g.evaluation==='supernatant_binding'?`${v.positive} / ${v.valid}`:v.valid,`${v.exact} / ${v.bounded}`,`${v.pending} / ${v.failed}`,v.duplicates]))));}
function comparisonHash(text){let h=2166136261;for(const c of String(text)){h^=c.charCodeAt(0);h=Math.imul(h,16777619);}return h>>>0;}
async function legacyComparisonRounds(ids){
 const responses=await Promise.all(ids.map(id=>api('requests?session_id='+encodeURIComponent(id))));
 return projectComparisonReceipts(responses.flatMap(r=>r.items));
}
function projectComparisonReceipts(rows){
 const stable=v=>Array.isArray(v)?v.map(stable):v&&typeof v==='object'?Object.fromEntries(Object.keys(v).sort().map(k=>[k,stable(v[k])])):v;
 const groups=new Map(),units={M:1e9,mM:1e6,uM:1e3,nM:1,pM:1e-3,fM:1e-6};
 for(const row of rows){
  const spec=row.spec,assay=spec.assay;if(!['supernatant_binding','purified_affinity'].includes(assay))continue;
  const receipt=row.result?.receipt||{},prov=receipt.details?.hub||row.provenance;
  const protocol=Object.fromEntries(['provider','provider_version','config','is_mock','measurement_source','destination','result_unit'].map(k=>[k,prov[k]??null]));
  const key=JSON.stringify(stable([spec.target_construct_id,spec.conditions??null,assay,protocol])),groupKey=key+'\n'+row.session_id;
  if(!groups.has(groupKey))groups.set(groupKey,{facet_id:'legacy-'+comparisonHash(key).toString(16),session_id:row.session_id,target:spec.target_construct_id,evaluation:assay,conditions:spec.conditions??null,provider:prov.provider,provider_version:prov.provider_version,is_mock:prov.is_mock||false,measurement_source:prov.measurement_source??null,rounds:{},measurements:[],seen:new Set()});
  const g=groups.get(groupKey),r=String(spec.round);
  const count=g.rounds[r]??={requests:0,valid:0,positive:0,pending:0,failed:0,duplicates:0,exact:0,bounded:0};count.requests++;
  if(['QUEUED','RUNNING'].includes(row.state)){count.pending++;continue;}
  if(row.state!=='SUCCEEDED'||receipt.outcome!=='valid'){count.failed++;continue;}
  const mid=prov.measurement_id||row.experiment_id;if(g.seen.has(mid)){count.duplicates++;continue;}g.seen.add(mid);count.valid++;
  const item={measurement_id:mid,experiment_id:row.experiment_id,candidate_id:spec.candidate_id,sample_id:receipt.sample_id,sequence:spec.sequence,round:spec.round,state:row.state,outcome:receipt.outcome};
  if(assay==='supernatant_binding'){item.binding_detected=receipt.measurement.binding_detected;count.positive+=Number(item.binding_detected);}
  else{const kd=receipt.measurement.kd;item.kd=kd;item.kd_nm={relation:kd.relation,unit:'nM'};for(const k of ['value','lower','upper'])if(k in kd)item.kd_nm[k]=kd[k]*units[kd.unit];count[kd.relation==='eq'?'exact':'bounded']++;}
  g.measurements.push(item);
 }
 return {groups:[...groups.values()].map(({seen,...g})=>g),generated_at:Date.now()/1000};
}
function comparisonMedian(values){const v=[...values].sort((a,b)=>a-b),i=Math.floor(v.length/2);return v.length%2?v[i]:(v[i-1]+v[i])/2;}
function comparisonNumber(v){if(v===0)return "0";return v>=10000||v<.01?v.toExponential(1):Number(v.toPrecision(3)).toString();}
function comparisonPlot(gs,fast){
 const rounds=[...new Set(gs.flatMap(g=>Object.keys(g.rounds)))].map(Number).sort((a,b)=>a-b);
 if(!rounds.length)return '<p>暂无结果。</p>';
 const width=Math.max(590,rounds.length*gs.length*76+90),height=360,left=66,right=20,top=30,bottom=68,plotH=height-top-bottom,plotW=width-left-right;
 const perRound=plotW/rounds.length,perSession=perRound/gs.length;
 const all=gs.flatMap(g=>g.measurements),kdValues=all.flatMap(m=>m.kd_nm?[m.kd_nm.value,m.kd_nm.lower,m.kd_nm.upper].filter(v=>v>0):[]);
 let lo=fast?0:kdValues.length?Math.floor(Math.log10(Math.min(...kdValues))):0,hi=fast?100:kdValues.length?Math.ceil(Math.log10(Math.max(...kdValues))):3;
 if(hi===lo){lo-=.5;hi+=.5;}
 const y=v=>top+plotH*(1-((fast?v:Math.log10(v))-lo)/(hi-lo));
 const center=(ri,si)=>left+perRound*ri+perSession*(si+.5);
 let out=`<svg class="comparison-svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img" aria-label="${fast?'逐轮上清阳性率':'逐轮纯化定量散点'}"><text x="${left}" y="16" class="axis-title">${fast?'阳性率（%）':'Kd（nM，对数轴，越低越好）'}</text>`;
 const ticks=fast?[0,25,50,75,100]:Array.from({length:Math.floor(hi-lo)+1},(_,i)=>lo+i).filter((_,i)=>i%Math.max(1,Math.ceil((hi-lo)/6))===0).map(v=>10**v);
 for(const t of ticks){const yy=y(t);out+=`<line class="compare-gridline" x1="${left}" y1="${yy}" x2="${width-right}" y2="${yy}"/><text x="${left-8}" y="${yy+4}" text-anchor="end">${comparisonNumber(t)}</text>`;}
 rounds.forEach((r,ri)=>{
  out+=`<text x="${left+perRound*(ri+.5)}" y="${height-7}" text-anchor="middle">第 ${r} 轮</text>`;
  if(ri)out+=`<line class="compare-divider" x1="${left+perRound*ri}" y1="${top}" x2="${left+perRound*ri}" y2="${top+plotH}"/>`;
  gs.forEach((g,si)=>{
   const x=center(ri,si),color=comparisonColor(g.session_id),count=g.rounds[r];
   if(!count){out+=`<text x="${x}" y="${top+plotH-8}" text-anchor="middle">—</text>`;return;}
   const title=esc(`${sessionName(g.session_id)} · 第 ${r} 轮 · 阳性 ${count.positive} / 有效 ${count.valid} · 待回 ${count.pending} · 失败 ${count.failed}`);
   if(fast){
    if(count.valid){const v=count.positive/count.valid*100,yy=y(v);out+=`<rect class="compare-bar" x="${x-perSession*.29}" y="${yy}" width="${perSession*.58}" height="${Math.max(.8,y(0)-yy)}" fill="${color}"><title>${title}</title></rect><text x="${x}" y="${yy-7}" fill="${color}" text-anchor="middle">${count.positive}/${count.valid}</text>`;}
    else out+=`<text x="${x}" y="${top+plotH-8}" text-anchor="middle">暂无结果</text>`;
   }else{
    const samples=g.measurements.filter(m=>m.round===r),exact=samples.filter(m=>m.kd_nm.relation==='eq').map(m=>m.kd_nm.value);
    for(const m of samples){const kd=m.kd_nm,xx=x+((comparisonHash(m.measurement_id)%10001)/10000-.5)*perSession*.65;
     const tooltip=esc(`${sessionName(g.session_id)} · 第 ${r} 轮\n候选 ${m.candidate_id}\n样品 ${m.sample_id}\n实验 ${m.experiment_id}\n${m.sequence}\nKd ${JSON.stringify(m.kd)}`);
     out+=`<g class="compare-sample" fill="${color}" stroke="${color}"><title>${tooltip}</title>`;
     if(kd.relation==='interval'){out+=`<path d="M${xx},${y(kd.lower)} V${y(kd.upper)} M${xx-3},${y(kd.lower)} h6 M${xx-3},${y(kd.upper)} h6" fill="none" stroke-width="2"/>`;}
     else{const yy=y(kd.value);if(kd.relation==='eq')out+=`<circle cx="${xx}" cy="${yy}" r="3.3" stroke="none" opacity=".72"/>`;else{const dir=['lt','le'].includes(kd.relation)?1:-1;out+=`<path d="M${xx},${yy+dir*5} L${xx-4},${yy-dir*3} L${xx+4},${yy-dir*3} Z" stroke="none"/>`;}}
     out+='</g>';
    }
    if(exact.length){const median=comparisonMedian(exact);out+=`<path d="M${x-perSession*.24},${y(median)} h${perSession*.48}" stroke="${color}" stroke-width="3"><title>${esc(sessionName(g.session_id))} · 精确值中位数 ${comparisonNumber(median)} nM</title></path>`;}
    if(!samples.length)out+=`<text x="${x}" y="${top+plotH-8}" text-anchor="middle">暂无结果</text>`;
   }
   out+=`<text class="compare-count" x="${x}" y="${height-47}" text-anchor="middle" fill="${color}">${fast?`有效 ${count.valid}`:`${count.exact} 精 · ${count.bounded} 界`}</text><text class="compare-count" x="${x}" y="${height-31}" text-anchor="middle">${count.pending?`待回 ${count.pending} · `:''}失败 ${count.failed}</text>`;
  });
 });
 if(!fast&&comparisonState.best){gs.forEach(g=>{let best=Infinity,path='',started=false;rounds.forEach((r,ri)=>{const values=g.measurements.filter(m=>m.round===r&&m.kd_nm.relation==='eq').map(m=>m.kd_nm.value);best=Math.min(best,...values);if(Number.isFinite(best)){const xx=left+perRound*ri,yy=y(best);path+=started?` V${yy}`:`M${xx},${yy}`;path+=` H${xx+perRound}`;started=true;}});out+=`<path class="compare-best-line" d="${path}" stroke="${comparisonColor(g.session_id)}" stroke-width="2" fill="none" stroke-dasharray="6 3"><title>${esc(sessionName(g.session_id))} · 批末累计最低精确 Kd</title></path>`;});}
 return out+'</svg>';
}

const pages=[['overview','总览'],['sessions','Sessions'],['requests','评估请求'],['tools','工具请求'],['todos','管理员待办'],['batches','交接清单'],['imports','结果导入'],['compare','对比分析'],['routes','路由与执行器']];
let rendering=false, epoch=0, readController=new AbortController();
const pageCursors={}, groupPages=new Map(), selectedGroups=new Map(), excluded=new Set();
let previewToken=null;
let page='overview', selected=new Set(), activeSession=null, importPreview=null;
const $=s=>document.querySelector(s), esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pretty=x=>JSON.stringify(x,null,2), panel=(title,body)=>`<div class="panel"><h2>${title}</h2>${body}</div>`;
let authenticated=false,loginEpoch=0;
function lock(message='请输入访问凭证。'){loginEpoch++;epoch++;readController.abort();readController=new AbortController();authenticated=false;document.body.dataset.auth='locked';$('#content').innerHTML='';$('#token').value='';$('#login-error').textContent=message;}
function notice(text,error=false){$('#notice').className=error?'error':'success';$('#notice').textContent=text;}
async function api(path,body,raw=false){
 const isRead=body===undefined, signal=isRead?readController.signal:undefined;
 const r=await fetch('/api/v1/'+path,{signal,method:isRead?'GET':'POST',headers:{...($('#token').value?{Authorization:'Bearer '+$('#token').value}:{}),...(isRead?{}:{'Content-Type':'application/json'})},body:isRead?undefined:JSON.stringify(body)});
 const text=await r.text();if(r.status===401){lock('凭证不正确或尚未登录，请重新输入。');throw Error('请输入正确的访问凭证。');}if(!r.ok)throw Error(text);return raw?text:JSON.parse(text);
}
function safe(fn){return (...args)=>Promise.resolve().then(()=>fn(...args)).catch(e=>{if(e.name!=='AbortError')notice(e.message,true);});}
function pager(target,result,load){const node=$(target);node.innerHTML=`<div class="row"><span>共 ${result.total} 条</span><button data-first class="secondary">首页</button><button data-next class="secondary" ${result.next_cursor?'':'disabled'}>下一页</button></div>`;node.querySelector('[data-first]').onclick=safe(()=>load('0'));node.querySelector('[data-next]').onclick=safe(()=>load(result.next_cursor));}
function debounce(fn){let timer;return()=>{clearTimeout(timer);timer=setTimeout(safe(fn),300);};}
function table(head,rows){return `<div class="overflow"><table><thead><tr>${head.map(x=>`<th>${x}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody></table></div>`;}
function tr(c){return '<tr>'+c.map(x=>`<td>${x}</td>`).join('')+'</tr>';}
function source(p){return `<span class="pill ${p.is_mock?'mock':''}">${p.is_mock?'模拟结果':'外部结果'}</span>`;}
async function download(path,name,post){const text=await api(path,post,true);const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([text],{type:'text/plain;charset=utf-8'}));a.download=name;a.click();URL.revokeObjectURL(a.href);}
$('#nav').innerHTML=pages.map(([id,name])=>`<button data-page="${id}">${name}</button>`).join('');
$('#nav').onclick=e=>{if(e.target.dataset.page){page=e.target.dataset.page;safe(render)();}};
$('#connect').onclick=()=>safe(render)();
$('#login-form').onsubmit=e=>{e.preventDefault();$('#token').value=$('#login-token').value;$('#login-token').value='';$('#connect').click();};
$('#logout').onclick=()=>{lock();selected.clear();selectedGroups.clear();excluded.clear();};
async function render(){const mine=++epoch;readController.abort();readController=new AbortController();rendering=true;document.body.dataset.loading='true';try{
 if(!authenticated){const health=await api('health');if(mine!==epoch)return;authenticated=true;document.body.dataset.auth='ready';$('#connection').textContent='已连接 · '+health.sessions+' 个 session';}
 $('#mode').textContent='评估服务在线';$('#title').textContent=pages.find(x=>x[0]===page)[1];document.querySelectorAll('[data-page]').forEach(x=>x.classList.toggle('active',x.dataset.page===page));
 $('#content').innerHTML='<p class="muted">正在读取页面摘要…</p>';await views[page]();
 }finally{if(mine===epoch||!authenticated){rendering=false;document.body.dataset.loading='false';}}}
function resourceSummary(r){
  const leases=r.leases||[],devices=r.inventory?.devices||[],metrics=r.metrics||[];
  const labels={waiting_worker_slot:'等待 worker 名额',waiting_gpu_memory:'显存不足',waiting_fair_turn:'公平轮转等待',waiting_cpu:'等待 CPU',waiting_host_memory:'主机内存不足',telemetry_stale:'GPU 遥测过期',host_telemetry_unavailable:'主机遥测不可用'};
  const counts={};Object.values(r.scheduler?.waiting||{}).forEach(x=>counts[x]=(counts[x]||0)+1);
  return `<p>活动资源租约 ${leases.length} · ${r.draining?'暂停新派发':'允许派发'} · ${Object.entries(counts).map(([k,v])=>`${esc(labels[k]||k)} ${v}`).join('；')||'暂无等待'}</p>`+
    table(['GPU','使用显存 / 总显存（GiB）','GPU 利用率','活动租约'],devices.map(d=>tr([esc(d.index),`${((d.total_mib-d.free_mib)/1024).toFixed(1)} / ${(d.total_mib/1024).toFixed(1)}`,`${d.utilization}%`,leases.filter(l=>l.gpu_index===d.index).length])))+
    table(['Session','排队','运行','最久等待（分钟）','近1小时成功执行数（去重、非缓存）'],metrics.map(m=>tr([esc(m.session_id),m.queued,m.running,(m.oldest_wait_seconds/60).toFixed(1),m.completed_physical_last_hour])))+
    `<details><summary>资源配置与诊断明细</summary><pre>${esc(pretty(r))}</pre></details>`;
}
const views={
async tools(){
 const available=await api('tools');if(page!=='tools')return;
 $('#content').innerHTML=panel('工具请求',`<div class="row">
 <label>Session<input id="tools-session"></label>
 <label>工具<select id="tools-tool"><option value="">全部</option>${available.items.map(x=>`<option value="${esc(x.name)}">${esc(x.name)}</option>`).join('')}</select></label>
 <label>状态<select id="tools-status"><option value="">全部</option><option value="queued">排队</option><option value="running">运行中</option><option value="completed">已完成</option><option value="partial">部分完成</option><option value="failed">失败</option></select></label>
 <label>执行来源<select id="tools-source"><option value="">全部</option><option value="real">实际计算</option><option value="mock">Mock</option><option value="mixed">混合</option></select></label>
 </div><div id="tools-list"></div><div id="tools-pager"></div>`)+`<div id="tools-detail"></div>`;
 for(const key of ['session','tool','status','source'])$('#tools-'+key).onchange=safe(()=>refreshTools('0'));
 await refreshTools('0');
},
async overview(){const r=await api('overview');if(page!=='overview')return;$('#content').innerHTML='<div class="cards">'+[['Sessions',r.sessions.length],['待交接',r.states.pending_handoff||0],['等待反馈',r.states.awaiting_feedback||0],['交接清单',r.batches]].map(([n,v])=>`<div class="card"><span>${n}</span><div class="number">${v}</div></div>`).join('')+'</div>'+panel('管理员待办',`<p>${r.pending_selection} 个请求待整理 · ${r.pending_send} 份清单待交出</p><button id="open-todos">进入管理员待办</button>`)+panel('发现流程与历史记录',table(['Session / 方法','状态 / 轮次','已消费反馈'],r.sessions.map(x=>tr([sessionCell(x)+'<br>'+esc(x.method),esc(x.state)+' · '+esc(x.round??'—')+(x.stale?' · 心跳陈旧':''),x.consumed??'未知']))));$('#open-todos').onclick=()=>{page='todos';safe(render)();};},
async sessions(){const s=await api('sessions?view=summary&include_hidden='+(showHiddenSessions?'1':'0'));$('#content').innerHTML=panel('创建 Session',`<p class="muted">从预设创建；外部 session 也可以通过 --hub-url 自动注册。停止不撤销已经交接的实验。</p><div class="row"><label>名称<input id="new-id" value="run-${Date.now().toString(36)}"></label><label>预设<select id="new-preset">${Object.entries(s.presets).map(([k,v])=>`<option value="${k}">${esc({'mock-ldm':'脚本化 LDM 流程','mock-pure':'脚本化直接选择','candidate-panel':'候选清单任务'}[k]||v)}</option>`).join('')}</select></label><label>模型与任务配置<select id="new-profile">${(s.profiles||[]).filter(p=>!p.error).map(p=>`<option value="${esc(p.id)}">${esc(p.id)} · ${esc(p.model)}</option>`).join('')}</select></label><label>轮数<input id="new-rounds" type="number" value="2" min="1"></label><label>每轮实验数<input id="new-quota" type="number" value="4" min="1"></label></div><div class="row"><label>靶标<input id="new-target" value="hub-demo-target"></label><label>候选文件（panel 模式）<input id="new-candidates"></label><label>计划文件（panel 模式）<input id="new-schedule"></label><button id="create-session">创建</button></div>`)+panel('Sessions',`<label><input id="sessions-hidden" type="checkbox" ${showHiddenSessions?'checked':''}> 显示隐藏历史 / 临时试跑</label>`+table(['名称','方法 / 管理方式','状态','操作'],s.items.map(x=>tr([`<button class="link" data-session="${esc(x.id)}">${esc(x.display_name||x.id)}</button><br><small>${esc(x.id)}</small><br><small>${esc(x.display_note||'')}</small>${x.hidden?' · 已隐藏':''}`,esc(x.method)+(x.lineage?'<br>来源 '+esc(x.lineage.parent_session)+' · '+esc(x.lineage.checkpoint)+'<br>'+(x.lineage.contains_simulated_history?'含模拟历史 · ':'')+esc(x.assay_backend):'')+'<br>'+ (x.read_only?'只读链接 · '+esc(x.source_id):(x.managed?'Hub 创建':'外部注册')),esc(x.state),x.managed?`<button class="secondary" data-stop="${esc(x.id)}">请求停止</button>${(x.method.startsWith('llm-')||x.lineage)?` <button class="secondary" data-resume="${esc(x.id)}">恢复</button>`:''}`:'—']))))+'<div id="session-detail"></div>';$('#sessions-hidden').onchange=safe(async e=>{showHiddenSessions=e.target.checked;await views.sessions();});$('#create-session').onclick=async()=>{try{await api('sessions/create',{id:$('#new-id').value,preset:$('#new-preset').value,profile:$('#new-profile').value,rounds:+$('#new-rounds').value,quota:+$('#new-quota').value,pool_size:Math.max(12,+$('#new-quota').value*2),target:$('#new-target').value,candidates:$('#new-candidates').value,schedule:$('#new-schedule').value});notice('Session 已创建');await views.sessions();}catch(e){notice(e.message,true);}};document.querySelectorAll('[data-stop]').forEach(b=>b.onclick=async()=>{try{await api(`sessions/${b.dataset.stop}/stop`,{});notice('已请求停止；实验记录保留');}catch(e){notice(e.message,true);}});document.querySelectorAll('[data-resume]').forEach(b=>b.onclick=safe(async()=>{await api(`sessions/${b.dataset.resume}/resume`,{});notice('Session 已恢复');await views.sessions();}));document.querySelectorAll('[data-session]').forEach(b=>b.onclick=()=>showSession(b.dataset.session));},
async requests(){
  $('#content').innerHTML=panel('评估请求总账',`<p class="muted">评价类型、交接方式和流程状态分别记录。已反馈不等于评价结果为阳性。</p><div class="row"><label>Session<input id="request-session"></label><label>交接方式<select id="request-delivery"><option value="">全部</option><option value="manual">管理员手工交接</option><option value="automatic">Hub 自动提交</option></select></label><label>流程状态<select id="request-state"><option value="">全部</option>${Object.entries(stateNames).map(([v,n])=>`<option value="${v}">${n}</option>`).join('')}</select></label><label>评价<input id="request-evaluation"></label><label>执行目标<input id="request-destination"></label></div><div id="request-table"></div><div id="request-pager"></div><div id="request-detail"></div>`);
  for(const node of document.querySelectorAll('[id^="request-"]'))if(node.matches('input,select'))node.oninput=debounce(()=>refreshRequests(''));
  await refreshRequests();
},
async todos(){
  $('#content').innerHTML=panel('管理员待办',`<p class="muted">这里汇集需要手工交接的请求，包括交给计算工具或实验平台的评价。每 5 秒更新。</p><div class="row"><label>筛选<input id="todo-filter" placeholder="Session、评价、靶标、执行目标"></label><button id="choose-visible" class="secondary">选择当前显示的请求</button><button id="clear-selected" class="secondary">清空选择</button></div><div id="todo-groups"></div><div id="todo-pager"></div>`)+panel('生成交接清单',`<div id="selection-count"></div><div class="row"><label>清单编号<input id="batch-id" value="handoff-${Date.now().toString(36)}"></label><label>兼容请求去重<input type="checkbox" id="dedup" checked></label><label>96 孔排板（仅适用评价）<input type="checkbox" id="plate96"></label><button id="preview-export">预览清单</button><button id="export" disabled>确认生成</button></div><div id="export-preview">选择请求后预览。不同执行目标会分成不同清单。</div>`)+panel('清单已生成 · 待交出','<div id="pending-send"></div><div id="pending-pager"></div>');
  $('#todo-filter').oninput=debounce(()=>refreshTodos(''));
  $('#clear-selected').onclick=()=>{selected.clear();selectedGroups.clear();excluded.clear();invalidatePreview();drawTodos();};
  $('#choose-visible').onclick=()=>{for(const g of todoData.groups)selectedGroups.set(g.key,g.count);invalidatePreview();drawTodos();};
  for(const id of ['batch-id','dedup','plate96'])$('#'+id).onchange=invalidatePreview;
  $('#preview-export').onclick=async()=>{try{const body=selectionBody();const r=await api('handoffs/preview-summary',body);exportSelection=pretty(body);previewToken=r.preview_token;$('#export-preview').innerHTML=previewLists(r.items);$('#export').disabled=false;}catch(e){notice(e.message,true);}};
  $('#export').onclick=async()=>{try{const body=selectionBody();if(pretty(body)!==exportSelection)throw Error('选择已变化，请重新预览');await api('handoffs/export-summary',{...body,preview_token:previewToken});selected.clear();selectedGroups.clear();excluded.clear();invalidatePreview();notice('交接清单已生成，请下载并交给对应执行方');await refreshTodos();}catch(e){notice(e.message,true);}};
  await refreshTodos();
},
async batches(){
  $('#content').innerHTML=panel('交接清单',`<p class="muted">清单可以交给计算软件、服务接收方或 CRO。下载不会自动发送。</p><div id="batch-table"></div><div id="batch-pager"></div>`);
  await refreshBatches();
},
async imports(){const b=await api('batches?view=summary');$('#content').innerHTML=panel('导入评价结果',`<div class="row"><label>交接清单<input id="import-batch" list="batch-options"><datalist id="batch-options">${b.items.map(x=>`<option value="${esc(x.id)}">`).join('')}</datalist></label><label>CSV 文件<input type="file" id="import-file" accept=".csv"></label><label>报告引用<input id="report" value="CRO import"></label></div><label>CSV 内容</label><textarea id="csv" placeholder="粘贴 CSV 或选择文件"></textarea><details><summary>自定义列映射（JSON，可选）</summary><textarea id="mapping"></textarea></details><div class="row"><button id="preview-import">校验预览</button><button id="commit-import" disabled>确认导入</button></div><pre id="import-result">尚未校验</pre>`);$('#import-file').onchange=async e=>{$('#csv').value=await e.target.files[0].text();$('#commit-import').disabled=true;};const payload=()=>({batch_id:$('#import-batch').value,text:$('#csv').value,report_ref:$('#report').value,column_map:$('#mapping').value?JSON.parse($('#mapping').value):null});$('#preview-import').onclick=async()=>{try{importPreview=payload();const r=await api('imports/preview',importPreview);$('#import-result').textContent=pretty(r);$('#commit-import').disabled=!r.valid;}catch(e){notice(e.message,true);}};$('#commit-import').onclick=async()=>{try{if(pretty(payload())!==pretty(importPreview))throw Error('内容已变化，请重新预览');const r=await api('imports/commit',importPreview);$('#import-result').textContent=pretty(r);$('#commit-import').disabled=true;notice(r.committed?'结果已保存，等待 session 消费':'校验失败',!r.committed);}catch(e){notice(e.message,true);}};},
async compare(){ await openComparison(); },
async routes(){
  const [r,t,resources]=await Promise.all([api('routes'),api('tasks'),api('resources')]);
  $('#content').innerHTML=panel('路由与执行器',`<p>配置版本 ${r.version}。通过配置文件统一设置评价路由和执行参数。</p>`+table(['评价','靶标','交接方式','执行目标','执行器'],r.routes.map(x=>tr([esc(x.evaluation),esc(x.target),x.delivery==='manual'?'管理员手工交接':'Hub 自动提交',esc(x.destination||x.provider),esc(x.provider)])))+`<label>选择配置文件<input id="config-file" type="file" accept=".json"></label><div class="row"><button id="validate-route" disabled>校验配置</button><button id="apply-route" disabled>应用配置</button></div><pre id="route-result">尚未选择配置文件</pre>`)+panel('资源调度',resourceSummary(resources))+panel('任务评价能力',`<pre>${esc(pretty(t.items))}</pre>`);
  let config=null,validated=null;
  $('#config-file').onchange=async e=>{try{config=JSON.parse(await e.target.files[0].text());validated=null;$('#validate-route').disabled=false;$('#apply-route').disabled=true;$('#route-result').textContent=pretty(config);}catch(e){notice(e.message,true);}};
  $('#validate-route').onclick=async()=>{try{const result=await api('routes/validate',config);validated=pretty(config);$('#apply-route').disabled=false;$('#route-result').textContent=pretty(result);}catch(e){notice(e.message,true);}};
  $('#apply-route').onclick=async()=>{try{if(validated!==pretty(config))throw Error('请先校验配置');await api('routes/apply',config);notice('新配置已应用，仅影响后续请求');await views.routes();}catch(e){notice(e.message,true);}};
}
};
async function showSession(id){try{activeSession=id;const s=await api('sessions/'+id);$('#session-detail').innerHTML=panel(esc(s.display_name||id),`<form id="session-display-form"><p><small>${esc(id)}</small></p><div class="row"><label>显示别名<input name="alias" maxlength="120" value="${esc(s.alias||'')}"></label><label>方法说明<input name="note" maxlength="1000" value="${esc(s.display_note||'')}"></label><label><input name="hidden" type="checkbox" ${s.hidden?'checked':''}> 从默认监控隐藏</label><button>保存显示设置</button></div></form><div class="row"><span>工具调用 ${s.tool_accounting.requests}</span><span>实际执行 ${s.tool_accounting.executions}</span><span>缓存命中 ${s.tool_accounting.cache_hits}</span><span>失败或不可用 ${s.tool_accounting.failures}</span></div>${s.config.lineage?'<p>来源：'+esc(s.config.lineage.parent_session)+' / '+esc(s.config.lineage.checkpoint)+' · '+esc(s.config.assay_backend)+(s.config.lineage.contains_simulated_history?' · 含模拟历史':'')+'</p>':''}<button id="load-checkpoints">查看可分支节点</button><pre id="checkpoint-list"></pre><pre>${esc(pretty(s))}</pre><button id="load-artifacts">按需浏览对话、分支及产物</button><div id="artifacts"></div><pre id="artifact-text"></pre>`);$('#session-display-form').onsubmit=e=>{e.preventDefault();safe(async()=>{const f=e.target;await api(`sessions/${encodeURIComponent(id)}/display`,{alias:f.elements.alias.value,note:f.elements.note.value,hidden:f.elements.hidden.checked});notice('显示设置已保存；实验数据与运行不变');await views.sessions();await showSession(id);})();};$('#load-checkpoints').onclick=safe(async()=>{$('#checkpoint-list').textContent=pretty(await api(`sessions/${id}/checkpoints`));});$('#load-artifacts').onclick=async()=>{try{const r=await api(`sessions/${id}/artifacts`);$('#artifacts').innerHTML=r.items.map(x=>`<p><button class="link" data-artifact="${esc(x.path)}">${esc(x.path)}</button> <small>${x.size} bytes</small></p>`).join('')||'暂无记录';document.querySelectorAll('[data-artifact]').forEach(b=>b.onclick=async()=>{try{await showArtifact(id,b.dataset.artifact,0);}catch(e){notice(e.message,true);}});}catch(e){notice(e.message,true);}};}catch(e){notice(e.message,true);}}
safe(render)();
async function tick(){try{if(!rendering&&authenticated&&!document.hidden){if(page==='overview')await views.overview();else if(page==='todos')await refreshTodos();else if(page==='requests')await refreshRequests();else if(page==='tools')await refreshTools();else if(page==='batches')await refreshBatches();else if(page==='compare')await refreshComparison();}}catch(e){if(e.name!=='AbortError')$('#connection').textContent='连接中断；保留当前选择';}finally{setTimeout(tick,5000);}}

let toolVersion=0;
async function refreshTools(cursor){
 const version=++toolVersion;
 if(cursor!==undefined)pageCursors.tools=cursor;
 const q={cursor:pageCursors.tools||'0',session_id:$('#tools-session').value};
 for(const key of ['tool','status','source'])q[key]=$('#tools-'+key).value;
 const result=await api('tool-requests?'+new URLSearchParams(q));
 if(page!=='tools'||version!==toolVersion)return;
 const show={queued:'排队',running:'运行中',completed:'已完成',partial:'部分完成',failed:'失败',pending:'等待'};
 $('#tools-list').innerHTML=table(['工具 / 请求','Session','来源','提交时间','状态 / 进度','耗时','缓存命中'],
 result.items.map(x=>tr([`<button class="link" data-tool-detail="${esc(x.id)}">${esc(x.tool)}</button><br><small>${esc(x.id)}</small>`,
 esc(x.session_id),esc(x.source),new Date(x.created_at*1000).toLocaleString(),
 `${show[x.status]||esc(x.status)} · ${x.completed}/${x.candidates}${x.failures?' · '+x.failures+' 项失败或不可用':''}`,
 `${x.elapsed_s.toFixed(1)} 秒`,x.cache_hits])));
 pager('#tools-pager',result,refreshTools);
 document.querySelectorAll('[data-tool-detail]').forEach(button=>button.onclick=safe(async()=>{
 const id=button.dataset.toolDetail, result=await api('tool-requests/'+encodeURIComponent(id));
 if(page==='tools')$('#tools-detail').innerHTML=panel(esc(id),table(['候选','状态','产物与关联评估','结果或错误'],
 result.jobs.map(job=>tr([esc(job.candidate_id||job.design?.backend||'生成任务'),show[job.status]||esc(job.status),
 [job.artifact_id,job.structure_id,job.artifact_ref,job.report_ref,job.evaluation_ref].filter(Boolean).map(esc).join('<br>'),
 `<pre>${esc(pretty(job.error??job.design??job.affinity_prediction??job.compute_score??job.physical_executions??''))}</pre>`]))));
 }));
}
setTimeout(tick,5000);

async function showArtifact(id,path,offset){
  const r=await api(`sessions/${id}/artifacts?path=${encodeURIComponent(path)}&offset=${offset}`);
  $('#artifact-text').textContent=r.text;
  let pager=$('#artifact-pager');if(!pager){pager=document.createElement('div');pager.id='artifact-pager';$('#artifact-text').after(pager);}
  pager.innerHTML=`<div class="row"><button id="artifact-prev" ${offset===0?'disabled':''}>上一页</button><span>从第 ${offset+1} 行开始</span><button id="artifact-next" ${r.next_offset<offset+200?'disabled':''}>下一页</button></div>`;
  $('#artifact-prev').onclick=()=>showArtifact(id,path,Math.max(0,offset-200)).catch(e=>notice(e.message,true));
  $('#artifact-next').onclick=()=>showArtifact(id,path,r.next_offset).catch(e=>notice(e.message,true));
}

const stateNames={pending_handoff:'待交接',dispatching:'交接中',awaiting_feedback:'等待反馈',feedback_received:'已反馈',failed:'失败',canceled:'已取消'};
const waitingNames={administrator_selection:'等待管理员整理',administrator_send:'清单已生成，待交出',automatic_dispatch:'等待自动派发',dispatch_confirmation:'等待交接确认',downstream_return:'等待下游返回'};
let todoData={groups:[]},exportSelection=null,refreshingTodos=false;
function invalidatePreview(){exportSelection=null;previewToken=null;if($('#export'))$('#export').disabled=true;}
function selectionBody(){return {batch_id:$('#batch-id').value,experiment_ids:[...selected].sort(),groups:[...selectedGroups.keys()].sort(),excluded_ids:[...excluded].sort(),dedup:$('#dedup').checked,plate96:$('#plate96').checked};}
function visibleGroups(){return todoData.groups;}
function chosen(g,r){return !excluded.has(r.experiment_id)&&(selected.has(r.experiment_id)||selectedGroups.has(g.key));}
function drawTodos(){
 const open=new Set([...document.querySelectorAll('[data-group][open]')].map(e=>e.dataset.group));
 $('#todo-groups').innerHTML=todoData.groups.map(g=>`<details data-group="${esc(g.id)}" ${open.has(g.id)?'open':''}><summary><input type="checkbox" data-select-group="${esc(g.id)}" ${selectedGroups.has(g.key)?'checked':''}> ${esc(g.session_id)} · 第 ${g.round} 轮 · ${esc(g.evaluation)} → ${esc(g.destination)} · ${g.count} 个候选</summary><div data-group-content="${esc(g.id)}">展开后读取候选摘要</div></details>`).join('')||'<p class="muted">暂无匹配的待整理请求。</p>';
 for(const g of todoData.groups){const node=document.querySelector(`[data-group="${g.id}"]`);node.ontoggle=safe(async()=>{if(node.open)await loadGroup(g);});if(node.open&&groupPages.has(g.id))drawGroup(g,groupPages.get(g.id));}
 document.querySelectorAll('[data-select-group]').forEach(e=>{e.onclick=ev=>ev.stopPropagation();e.onchange=()=>{const g=todoData.groups.find(x=>x.id===e.dataset.selectGroup);e.checked?selectedGroups.set(g.key,g.count):selectedGroups.delete(g.key);invalidatePreview();drawTodos();};});
 $('#selection-count').textContent=`已选 ${selectedGroups.size} 组＋${selected.size} 条单独请求，排除 ${excluded.size} 条；预览时核对实际数量`;
}
async function loadGroup(g,cursor='0'){const r=await api('requests?'+new URLSearchParams({view:'summary',group:g.key,waiting_for:'administrator_selection',cursor}));groupPages.set(g.id,r);if(page==='todos')drawGroup(g,r);}
function drawGroup(g,r){const node=document.querySelector(`[data-group-content="${g.id}"]`);if(!node)return;node.innerHTML=table(['选择','候选','靶标','登记时间'],r.items.map(x=>tr([`<input type="checkbox" data-eid="${esc(x.experiment_id)}" ${chosen(g,x)?'checked':''}>`,esc(x.candidate_id),esc(x.target),new Date(x.accepted_at*1000).toLocaleString()])))+'<button data-group-first class="secondary">首页</button> <button data-group-next class="secondary" '+(r.next_cursor?'':'disabled')+'>下一页</button>';
 node.querySelector('[data-group-first]').onclick=safe(()=>loadGroup(g));node.querySelector('[data-group-next]').onclick=safe(()=>loadGroup(g,r.next_cursor));
 node.querySelectorAll('[data-eid]').forEach(e=>e.onchange=()=>{if(e.checked){excluded.delete(e.dataset.eid);if(!selectedGroups.has(g.key))selected.add(e.dataset.eid);}else{selected.delete(e.dataset.eid);if(selectedGroups.has(g.key))excluded.add(e.dataset.eid);}invalidatePreview();$('#selection-count').textContent=`已选 ${selectedGroups.size} 组＋${selected.size} 条，排除 ${excluded.size} 条；请预览核对`;});
}
async function refreshTodos(cursor){if(refreshingTodos)return;refreshingTodos=true;try{if(cursor!==undefined)pageCursors.todos=cursor;const data=await api('admin/todos?'+new URLSearchParams({view:'summary',cursor:pageCursors.todos||'0',search:$('#todo-filter').value}));if(page!=='todos')return;if(!$('#todo-groups').hasChildNodes()||pretty(data)!==pretty(todoData)){todoData=data;drawTodos();}pager('#todo-pager',data,refreshTodos);await loadPending();}finally{refreshingTodos=false;}}
async function loadPending(cursor='0'){const r=await api('batches?'+new URLSearchParams({view:'summary',pending:'1',cursor}));if(page!=='todos')return;$('#pending-send').innerHTML=batchTable(r.items);pager('#pending-pager',r,loadPending);wireBatchButtons();}
function previewLists(items){return table(['清单 / 执行目标','请求数','实际样品数','板数','历史重复提示'],items.map(b=>tr([esc(b.id)+'<br>'+esc(b.destination),b.request_count,b.sample_count,b.plate_count,b.warning_count])));}
function batchTable(items){return items.length?table(['清单 / 执行目标','已返回 / 总样品','状态','操作'],items.map(b=>tr([esc(b.id)+'<br>'+esc(b.destination||'外部接收方'),b.received+' / '+b.sample_count,b.received===b.sample_count?'全部已反馈':b.received?'部分已反馈':b.sent_at?'等待反馈':'待交出',`<button class="secondary" data-download="${esc(b.id)}">下载清单</button> <button class="secondary" data-manifest="${esc(b.id)}">来源映射</button> ${b.sent_at?'':`<button data-sent="${esc(b.id)}">确认已交接</button>`} <button class="secondary" data-import="${esc(b.id)}">导入返回</button>`]))):'<p>暂无清单。</p>';}
function wireBatchButtons(){document.querySelectorAll('[data-download]').forEach(e=>e.onclick=safe(()=>download(`batches/${e.dataset.download}/samples.csv`,e.dataset.download+'.csv')));document.querySelectorAll('[data-manifest]').forEach(e=>e.onclick=safe(()=>download(`batches/${e.dataset.manifest}/manifest.json`,e.dataset.manifest+'.json')));document.querySelectorAll('[data-sent]').forEach(e=>e.onclick=safe(async()=>{await api(`batches/${e.dataset.sent}/mark-sent?view=summary`,{});await(page==='todos'?refreshTodos():refreshBatches());}));document.querySelectorAll('[data-import]').forEach(e=>e.onclick=safe(async()=>{page='imports';await render();$('#import-batch').value=e.dataset.import;}));}
async function refreshBatches(cursor){if(cursor!==undefined)pageCursors.batches=cursor;const r=await api('batches?'+new URLSearchParams({view:'summary',cursor:pageCursors.batches||'0'}));if(page!=='batches')return;const html=batchTable(r.items);if($('#batch-table').innerHTML!==html)$('#batch-table').innerHTML=html;pager('#batch-pager',r,refreshBatches);wireBatchButtons();}
let requestVersion=0;
async function refreshRequests(cursor){const version=++requestVersion;if(cursor!==undefined)pageCursors.requests=cursor;const q={view:'summary',cursor:pageCursors.requests||'0',search:$('#request-session').value};for(const k of ['delivery','state','evaluation','destination'])if($('#request-'+k).value)q[k]=$('#request-'+k).value;
 const r=await api('requests?'+new URLSearchParams(q));if(page!=='requests'||version!==requestVersion)return;
 const html=table(['Session / 候选','评价','交接方式 / 执行目标','状态','清单 / 消费','详情'],r.items.map(x=>tr([esc(x.session_id)+'<br>'+esc(x.candidate_id),esc(x.evaluation),(x.delivery==='manual'?'管理员手工交接':'Hub 自动提交')+'<br>'+esc(x.destination),`<span class="pill">${stateNames[x.state]}</span><br>${waitingNames[x.waiting_for]||''}`,esc(x.batch_id||'—')+'<br>'+({consumed:'已消费',not_consumed:'尚未消费',unknown:'消费情况未确认'}[x.consumption]),`<button data-detail="${esc(x.experiment_id)}" class="secondary">查看详情</button>`])));
 if($('#request-table').innerHTML!==html)$('#request-table').innerHTML=html;pager('#request-pager',r,refreshRequests);
 document.querySelectorAll('[data-detail]').forEach(e=>e.onclick=safe(async()=>{const d=await api('requests/'+encodeURIComponent(e.dataset.detail));if(page==='requests')$('#request-detail').innerHTML=panel(esc(e.dataset.detail),`<pre>${esc(pretty(d))}</pre>`);}));
}
