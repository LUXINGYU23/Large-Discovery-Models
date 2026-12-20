/** Real-provider smoke for the same native hook/proxy used by the harness. No experiment service. */
import assert from "node:assert/strict";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { createAgentSession, DefaultResourceLoader, ModelRuntime, SessionManager, SettingsManager } from "@earendil-works/pi-coding-agent";
import { HistoryController, HISTORY_POLICY } from "./history.js";
import { ProviderProxy } from "./provider-proxy.js";
import { parseCompactionConfig } from "./protocol.js";
import { atomicJson } from "./trace.js";

let stdin="";for await(const chunk of process.stdin) stdin+=chunk;
const input=JSON.parse(stdin);stdin="";
const root=process.argv[2]!;
const summary=parseCompactionConfig(input.compaction);
const main=input.main;
const proxy=new ProviderProxy(main.baseUrl,input.apiKey,"compaction-smoke",main.requestBody,main.auth,
  {config:summary,apiKey:input.summaryKey});
delete input.apiKey;delete input.summaryKey;
await mkdir(root,{recursive:true});
await atomicJson(join(root,"configuration.json"),{main,compaction:summary});
const agentDir=join(root,"agent");await mkdir(agentDir,{recursive:true});
await proxy.start();
const modelsPath=join(agentDir,"models.json");
await atomicJson(modelsPath,{providers:{primary:{baseUrl:proxy.baseUrl("main"),
  api:main.wireApi==="responses"?"openai-responses":"openai-completions",apiKey:"sidecar-proxy-token",
  models:[{id:main.model,name:main.model,reasoning:true,input:["text"],
    thinkingLevelMap:{off:"none",low:"low",medium:"medium",high:"high",max:"max",xhigh:"xhigh"},
    compat:main.wireApi==="chat_completions"?{supportsStrictMode:false,supportsStore:false,supportsDeveloperRole:false,maxTokensField:"max_tokens"}:{supportsStrictMode:true},
    contextWindow:262144,maxTokens:16384,cost:{input:0,output:0,cacheRead:0,cacheWrite:0}}]}}});
const runtime=await ModelRuntime.create({authPath:join(agentDir,"auth.json"),modelsPath,refreshOnCreate:false});
await runtime.setRuntimeApiKey("primary","sidecar-proxy-token");
const model=runtime.getModel("primary",main.model)!;
const facts="TASK_FACTS: This is a synthetic file-audit test. Do not invent facts. Item AUDIT-4287 remains pending. Keep /workspace/evidence-17 as an evidence reference. A prior request for missing data was declined; preserve that limitation. Check checkpoint.txt next.";
await writeFile(join(root,"checkpoint.txt"),"Checkpoint identifier: AUDIT-4287. Status: pending.\n");
const manager=SessionManager.create(root,join(root,"sessions"));
// Synthetic archive, never a fabricated real-provider exchange. Repeated numbered records stress the summary input length.
const records=Array.from({length:input.recordCount??5500},(_,i)=>`Archive record ${i}: document ${i*7919%100000} checked; synthetic observation only; no change to task constraints.\n`).join("");
manager.appendMessage({role:"user",content:facts+"\n"+records,timestamp:Date.now()});
manager.appendMessage({role:"user",content:"Recent retained audit notes. ".repeat(4000)+facts,timestamp:Date.now()});
let session: Awaited<ReturnType<typeof createAgentSession>>["session"] | undefined;
const start=Date.now();let authorized=0;let toolReads=0;
async function open(manager: SessionManager) {
  const history=new HistoryController();
  const settings=SettingsManager.inMemory({compaction:HISTORY_POLICY.compaction,retry:{enabled:false}});
  const loader=new DefaultResourceLoader({cwd:root,agentDir,settingsManager:settings,noExtensions:true,noSkills:true,
    noContextFiles:true,noPromptTemplates:true,noThemes:true,extensionFactories:[history.createExtension("sidecar-proxy-token",summary)]});
  await loader.reload();
  const created=await createAgentSession({cwd:root,agentDir,modelRuntime:runtime,model,thinkingLevel:main.thinking,
    sessionManager:manager,settingsManager:settings,resourceLoader:loader,tools:["read"]});
  session=created.session;await session.bindExtensions({});
  session.subscribe(e=>{if(e.type==="tool_execution_end")toolReads++;});
  await history.begin(root,manager);
  await proxy.beginTurn("main",manager.getSessionId(),"smoke",root,async()=>{history.assertReady();authorized++;return authorized<=12;});
  return history;
}
try {
  const history=await open(manager);
  const result=await session!.compact("Summarize this file-audit archive; retain TASK_FACTS, evidence references, limitations and unfinished work. Do not propose new work or call tools.");
  history.assertReady();
  assert(result.summary.includes("AUDIT-4287"));assert(result.summary.includes("evidence-17"));
  assert(/declin|missing|limitation|unavailable/i.test(result.summary));
  await session!.prompt("Read checkpoint.txt using the read tool, then report its identifier and pending status. Do not create or change any files.");
  assert(toolReads>0,"main must resume tool use after summary");
  const sessionFile=manager.getSessionFile()!;
  await proxy.endTurn("main");await session!.dispose();session=undefined;
  const resumed=SessionManager.open(sessionFile);
  await open(resumed);
  await session!.prompt("After restart, read checkpoint.txt again using the read tool and briefly confirm the pending identifier.");
  assert(toolReads>1,"resumed main must use tools");
  const usage=await proxy.endTurn("main");
  const split=JSON.parse(await readFile(join(root,"provider-usage.json"),"utf8"));
  assert(split.byModelAndPurpose.some((x:any)=>x.model===summary.model&&x.purpose==="compaction"));
  assert(split.byModelAndPurpose.some((x:any)=>x.model===main.model&&x.purpose==="research"));
  await atomicJson(join(root,"result.json"),{ok:true,durationSeconds:(Date.now()-start)/1000,toolReads,authorized,
    usage,byModelAndPurpose:split.byModelAndPurpose,summaryCharacters:result.summary.length,evaluationRequests:0});
  process.stdout.write(JSON.stringify({ok:true,toolReads,authorized,durationSeconds:(Date.now()-start)/1000})+"\n");
} catch(error) {
  await atomicJson(join(root,"result.json"),{ok:false,error:String(error),durationSeconds:(Date.now()-start)/1000});
  throw error;
} finally {
  await session?.dispose();await proxy.endTurn("main");await proxy.close();
}
