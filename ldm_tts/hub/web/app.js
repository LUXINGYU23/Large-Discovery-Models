const pages=[['overview','总览'],['sessions','Sessions'],['requests','评估请求'],['todos','管理员待办'],['batches','交接清单'],['imports','结果导入'],['compare','对比分析'],['routes','路由与执行器']];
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
const views={
async overview(){const r=await api('overview');if(page!=='overview')return;$('#content').innerHTML='<div class="cards">'+[['Sessions',r.sessions.length],['待交接',r.states.pending_handoff||0],['等待反馈',r.states.awaiting_feedback||0],['交接清单',r.batches]].map(([n,v])=>`<div class="card"><span>${n}</span><div class="number">${v}</div></div>`).join('')+'</div>'+panel('管理员待办',`<p>${r.pending_selection} 个请求待整理 · ${r.pending_send} 份清单待交出</p><button id="open-todos">进入管理员待办</button>`)+panel('运行中的发现流程',table(['Session / 方法','状态 / 轮次','已消费反馈'],r.sessions.map(x=>tr([esc(x.id)+'<br>'+esc(x.method),esc(x.state)+' · '+esc(x.round??'—')+(x.stale?' · 心跳陈旧':''),x.consumed]))));$('#open-todos').onclick=()=>{page='todos';safe(render)();};},
async sessions(){const s=await api('sessions?view=summary');$('#content').innerHTML=panel('创建 Session',`<p class="muted">从预设创建；外部 session 也可以通过 --hub-url 自动注册。停止不撤销已经交接的实验。</p><div class="row"><label>名称<input id="new-id" value="run-${Date.now().toString(36)}"></label><label>预设<select id="new-preset">${Object.entries(s.presets).map(([k,v])=>`<option value="${k}">${esc({'mock-ldm':'脚本化 LDM 流程','mock-pure':'脚本化直接选择','candidate-panel':'候选清单任务'}[k]||v)}</option>`).join('')}</select></label><label>模型与任务配置<select id="new-profile">${(s.profiles||[]).filter(p=>!p.error).map(p=>`<option value="${esc(p.id)}">${esc(p.id)} · ${esc(p.model)}</option>`).join('')}</select></label><label>轮数<input id="new-rounds" type="number" value="2" min="1"></label><label>每轮实验数<input id="new-quota" type="number" value="4" min="1"></label></div><div class="row"><label>靶标<input id="new-target" value="hub-demo-target"></label><label>候选文件（panel 模式）<input id="new-candidates"></label><label>计划文件（panel 模式）<input id="new-schedule"></label><button id="create-session">创建</button></div>`)+panel('Sessions',table(['名称','方法 / 管理方式','状态','操作'],s.items.map(x=>tr([`<button class="link" data-session="${esc(x.id)}">${esc(x.id)}</button>`,esc(x.method)+'<br>'+ (x.managed?'Hub 创建':'外部注册'),esc(x.state),x.managed?`<button class="secondary" data-stop="${esc(x.id)}">请求停止</button>${x.method.startsWith('llm-')?` <button class="secondary" data-resume="${esc(x.id)}">恢复</button>`:''}`:'—']))))+'<div id="session-detail"></div>';$('#create-session').onclick=async()=>{try{await api('sessions/create',{id:$('#new-id').value,preset:$('#new-preset').value,profile:$('#new-profile').value,rounds:+$('#new-rounds').value,quota:+$('#new-quota').value,pool_size:Math.max(12,+$('#new-quota').value*2),target:$('#new-target').value,candidates:$('#new-candidates').value,schedule:$('#new-schedule').value});notice('Session 已创建');await views.sessions();}catch(e){notice(e.message,true);}};document.querySelectorAll('[data-stop]').forEach(b=>b.onclick=async()=>{try{await api(`sessions/${b.dataset.stop}/stop`,{});notice('已请求停止；实验记录保留');}catch(e){notice(e.message,true);}});document.querySelectorAll('[data-resume]').forEach(b=>b.onclick=safe(async()=>{await api(`sessions/${b.dataset.resume}/resume`,{});notice('Session 已恢复');await views.sessions();}));document.querySelectorAll('[data-session]').forEach(b=>b.onclick=()=>showSession(b.dataset.session));},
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
async compare(){
  const r=await api('comparisons?view=summary');
  $('#content').innerHTML=panel('Session 结果比较',`<p class="muted">按靶标、条件、执行器配置及外部 / 模拟来源分组。上下界单独列出，不当作精确 Kd。</p><div class="row"><label>Session<input id="compare-session" placeholder="名称包含"></label><label>靶标<select id="compare-target"><option value="">全部</option>${[...new Set(r.groups.map(g=>g.target))].map(t=>`<option>${esc(t)}</option>`).join('')}</select></label><label>评价<select id="compare-evaluation"><option value="">全部</option>${[...new Set(r.groups.map(g=>g.evaluation))].map(t=>`<option>${esc(t)}</option>`).join('')}</select></label><label>来源<select id="compare-source"><option value="">全部</option><option value="mock">模拟结果</option><option value="real">真实</option></select></label><button id="compare-filter">筛选</button></div><div id="compare-table"></div>`)+ '<div id="compare-charts"></div>';
  function draw(){
    const groups=r.groups.filter(g=>g.session_id.includes($('#compare-session').value)&&(!$('#compare-target').value||g.target===$('#compare-target').value)&&(!$('#compare-evaluation').value||g.evaluation===$('#compare-evaluation').value)&&(!$('#compare-source').value||g.is_mock===($('#compare-source').value==='mock')));
    $('#compare-table').innerHTML=table(['Session / 来源','评价 / 执行器','有效 / 待返回 / 失败','共享请求 / 独立测量','指标'],groups.map(g=>tr([esc(g.session_id)+'<br>'+source(g),esc(g.evaluation)+'<br>'+esc(g.provider),`${g.valid} / ${g.pending} / ${g.failed}`,`${g.shared} / ${g.unique_measurements}`,g.evaluation==='compute.score'?`${g.physical_executions} 次关联执行，${g.cache_hits} 次缓存命中`:g.positive_rate===null?`${g.exact_kd_count} 个精确 Kd，${g.bounded_kd_count} 个界限值`:(100*g.positive_rate).toFixed(1)+'% 阳性'])));
    $('#compare-charts').innerHTML=groups.map(g=>panel(esc(g.session_id)+' · '+esc(g.evaluation)+' · '+(g.is_mock?'模拟结果':'外部结果'),barChart(g)+`<details><summary>条件、结果与统计</summary><pre>${esc(pretty(g))}</pre></details>`)).join('')||'<p>当前筛选没有可比较的结果。</p>';
  }
  $('#compare-filter').onclick=draw;draw();
},
async routes(){
  const [r,t]=await Promise.all([api('routes'),api('tasks')]);
  $('#content').innerHTML=panel('路由与执行器',`<p>配置版本 ${r.version}。通过配置文件统一设置评价路由和执行参数。</p>`+table(['评价','靶标','交接方式','执行目标','执行器'],r.routes.map(x=>tr([esc(x.evaluation),esc(x.target),x.delivery==='manual'?'管理员手工交接':'Hub 自动提交',esc(x.destination||x.provider),esc(x.provider)])))+`<label>选择配置文件<input id="config-file" type="file" accept=".json"></label><div class="row"><button id="validate-route" disabled>校验配置</button><button id="apply-route" disabled>应用配置</button></div><pre id="route-result">尚未选择配置文件</pre>`)+panel('任务评价能力',`<pre>${esc(pretty(t.items))}</pre>`);
  let config=null,validated=null;
  $('#config-file').onchange=async e=>{try{config=JSON.parse(await e.target.files[0].text());validated=null;$('#validate-route').disabled=false;$('#apply-route').disabled=true;$('#route-result').textContent=pretty(config);}catch(e){notice(e.message,true);}};
  $('#validate-route').onclick=async()=>{try{const result=await api('routes/validate',config);validated=pretty(config);$('#apply-route').disabled=false;$('#route-result').textContent=pretty(result);}catch(e){notice(e.message,true);}};
  $('#apply-route').onclick=async()=>{try{if(validated!==pretty(config))throw Error('请先校验配置');await api('routes/apply',config);notice('新配置已应用，仅影响后续请求');await views.routes();}catch(e){notice(e.message,true);}};
}
};
function barChart(g){const values=[['有效',g.valid],['待返回',g.pending],['失败',g.failed],['缺失评分',g.missing]];const max=Math.max(1,...values.map(x=>x[1]));let svg=`<svg class="chart" viewBox="0 0 600 150" role="img" aria-label="评估结果数量">`;values.forEach(([n,v],i)=>{svg+=`<text x="0" y="${i*34+20}">${n}</text><rect x="85" y="${i*34+4}" width="${v/max*440}" height="22" rx="3"/><text x="${95+v/max*440}" y="${i*34+20}">${v}</text>`;});return svg+'</svg>'+metricCharts(g);}
function metricCharts(g){
  let out=`<p class="muted">靶标 ${esc(g.target)} · 执行器 v${esc(g.provider_version)} · ${g.requests} 次请求 · ${g.unique_measurements} 个独立测量 · ${g.cache_hits} 次缓存命中</p>`;
  const rates=[['结合阳性率',g.positive_rate],['请求失败率',g.failure_rate]].filter(x=>x[1]!==null);
  if(rates.length){out+='<svg class="chart" viewBox="0 0 600 85" role="img" aria-label="阳性率与失败率">';rates.forEach(([n,v],i)=>{out+=`<text x="0" y="${i*35+20}">${n}</text><rect x="110" y="${i*35+4}" width="${v*380}" height="22" rx="3"/><text x="${120+v*380}" y="${i*35+20}">${(100*v).toFixed(1)}%</text>`;});out+='</svg>';}
  if(g.exact_kd_count){const bins=g.kd_histogram,max=Math.max(1,...bins.map(b=>b.count));out+='<h3>精确 Kd 分布（log₁₀ M）</h3><svg class="chart" viewBox="0 0 600 160">';bins.forEach((b,i)=>{const x=40+i*500/bins.length;out+=`<rect x="${x}" y="${120-b.count/max*90}" width="${Math.max(2,450/bins.length)}" height="${b.count/max*90}"/><text x="${x}" y="145">${b.log10_molar}</text><text x="${x}" y="${115-b.count/max*90}">${b.count}</text>`;});out+=`</svg><p>精确值 ${g.exact_kd_count} 个；界限值 ${g.bounded_kd_count} 个，单独统计。</p>`;out+=trendChart(Object.entries(g.rounds).map(([r,v])=>[+r,-Math.log10(v)]),'逐轮最佳精确 Kd（−log₁₀ M）');}else if(g.evaluation==='purified_affinity'){out+=`<p>尚无精确 Kd；界限值 ${g.bounded_kd_count} 个。</p>`;}
  const binary=Object.entries(g.binding_rounds||{}).map(([r,v])=>[+r,v.positive/v.valid*100]);
  if(binary.length)out+=trendChart(binary,'逐轮结合阳性率（%，同条件的独立测量）');
  return out;
}
function trendChart(points,title){
  points.sort((a,b)=>a[0]-b[0]);if(!points.length)return '';
  const xs=points.map(p=>p[0]),ys=points.map(p=>p[1]),xmin=Math.min(...xs),xmax=Math.max(...xs),ymin=Math.min(...ys)-.5,ymax=Math.max(...ys)+.5;
  const xy=points.map(([x,y])=>[60+(x-xmin)/Math.max(1,xmax-xmin)*450,135-(y-ymin)/(ymax-ymin)*100]);
  let out=`<h3>${title}</h3><svg class="chart" viewBox="0 0 600 180" role="img" aria-label="${title}"><polyline points="${xy.map(p=>p.join(',')).join(' ')}" fill="none" stroke="#407b60" stroke-width="2"/>`;
  xy.forEach(([x,y],i)=>{out+=`<circle cx="${x}" cy="${y}" r="4"/><text x="${x}" y="${y-12}" text-anchor="middle">${ys[i].toFixed(2)}</text><text x="${x}" y="165" text-anchor="middle">第 ${xs[i]} 轮</text>`;});
  return out+'</svg>';
}
async function showSession(id){try{activeSession=id;const s=await api('sessions/'+id);$('#session-detail').innerHTML=panel(esc(id),`<pre>${esc(pretty(s))}</pre><button id="load-artifacts">按需浏览对话、分支及产物</button><div id="artifacts"></div><pre id="artifact-text"></pre>`);$('#load-artifacts').onclick=async()=>{try{const r=await api(`sessions/${id}/artifacts`);$('#artifacts').innerHTML=r.items.map(x=>`<p><button class="link" data-artifact="${esc(x.path)}">${esc(x.path)}</button> <small>${x.size} bytes</small></p>`).join('')||'暂无记录';document.querySelectorAll('[data-artifact]').forEach(b=>b.onclick=async()=>{try{await showArtifact(id,b.dataset.artifact,0);}catch(e){notice(e.message,true);}});}catch(e){notice(e.message,true);}};}catch(e){notice(e.message,true);}}
safe(render)();
async function tick(){try{if(!rendering&&authenticated&&!document.hidden){if(page==='overview')await views.overview();else if(page==='todos')await refreshTodos();else if(page==='requests')await refreshRequests();else if(page==='batches')await refreshBatches();}}catch(e){if(e.name!=='AbortError')$('#connection').textContent='连接中断；保留当前选择';}finally{setTimeout(tick,5000);}}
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
