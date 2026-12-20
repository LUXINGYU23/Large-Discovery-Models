// DOM-adapter unit checks; actual browser layout is a separate acceptance step.
const fs=require('node:fs'), vm=require('node:vm'), assert=require('node:assert/strict');
const nodes=new Map();
const node=id=>{if(!nodes.has(id))nodes.set(id,{innerHTML:'',value:'',scrollTop:0,
  classList:{toggle(){}},querySelectorAll(){return [];}});return nodes.get(id);};
const sandbox={console,AbortController,URLSearchParams,setTimeout(){},
  document:{querySelector:node,querySelectorAll(){return [];},body:{dataset:{}}},
  window:{scrollY:0,scrollTo(){}}};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync('ldm_tts/hub/web/app.js','utf8').replace('safe(render)();\nasync function tick','\nasync function tick'),sandbox);
(async()=>{
  await vm.runInContext(`(async()=>{
    const record={id:'stable-id',display_name:'BO <script>',alias:'BO <script>',display_note:'脚本方法',
      method:'sequence_bo',config:{},tool_accounting:{requests:0,executions:0,cache_hits:0,failures:0}};
    sessionCatalog=new Map([[record.id,record]]);
    comparisonState.summary=[{session_id:record.id,target:'target'}];
    comparisonState.search='脚本';
    if(visibleComparisonSessions()[0]!==record.id)throw Error('alias/note search');
    comparisonState.selected.add(record.id);drawComparisonChoices();
    const html=$('#compare-choices').innerHTML;
    if(!html.includes('BO &lt;script&gt;')||html.includes('<script>'))throw Error('unescaped alias');
    if(!html.includes('data-compare-session="stable-id"')||!html.includes('checked'))throw Error('identity changed');
    api=async(path,body)=>{if(body){record.alias=body.alias;record.display_name=body.alias;record.hidden=body.hidden;}
      return path.startsWith('sessions?')?{items:[record],presets:{},profiles:[]}:record;};
    await views.sessions();await showSession(record.id);
    let prevented=false;
    $('#session-display-form').onsubmit({preventDefault(){prevented=true;},target:{elements:{
      alias:{value:'新别名'},note:{value:'说明'},hidden:{checked:true}}}});
    if(!prevented)throw Error('form default must be prevented synchronously');
    await new Promise(resolve=>Promise.resolve().then(resolve));
    if(record.alias!=='新别名'||!record.hidden)throw Error('display form did not save');
  })()`,sandbox);
  assert.ok(nodes.get('#session-detail').innerHTML.includes('session-display-form'));
  console.log('Display UI unit checks passed');
})().catch(e=>{console.error(e);process.exitCode=1;});
