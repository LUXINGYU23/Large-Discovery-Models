import assert from "node:assert/strict";
import { createServer } from "node:http";
import { mkdtemp, mkdir, writeFile, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { createAgentSession, DefaultResourceLoader, ModelRuntime, SessionManager, SettingsManager } from "@earendil-works/pi-coding-agent";
import { HistoryController, HISTORY_POLICY } from "./history.js";
import { ProviderProxy } from "./provider-proxy.js";
import { parseCompactionConfig, type CompactionConfig } from "./protocol.js";

const config = (baseUrl: string, wireApi: CompactionConfig["wireApi"]): CompactionConfig => ({
  baseUrl, wireApi, providerAuth: "bearer", model: "independent-summary", thinking: "max",
  contextWindow: 262144, maxOutputTokens: 16384, timeoutSeconds: 2, providerRequestBody: {},
});

test("summary provider settings validate independently of model names", () => {
  const c = config("http://127.0.0.1:1", "responses");
  assert.deepEqual(parseCompactionConfig(c), c);
  for (const delta of [{contextWindow:32768}, {thinking:"guess"}, {providerRequestBody:{tools:[]}},
    {baseUrl:"https://user:password@invalid"}, {wireApi:"guess"}, {timeoutSeconds:0}])
    assert.throws(() => parseCompactionConfig({...c,...delta}));
});

for (const mainWire of ["responses", "chat_completions"] as const) {
  for (const summaryWire of ["responses", "chat_completions"] as const) {
    test(`native summary ${mainWire} -> ${summaryWire}, then main continues`, async () => {
      await scenario(mainWire, summaryWire, "success");
    });
  }
}
for (const mode of ["refused", "timeout", "capacity", "truncated"] as const)
  test(`summary ${mode} never commits or falls back to main`, async () => {
    await scenario("chat_completions", "responses", mode);
  });

test("a large main context can compact when the actual summary request fits", async () => {
  await scenario("chat_completions", "responses", "large_main_context");
});

async function scenario(mainWire: CompactionConfig["wireApi"], summaryWire: CompactionConfig["wireApi"],
  mode: "success" | "refused" | "timeout" | "capacity" | "truncated" | "large_main_context") {
  const root = await mkdtemp(join(tmpdir(), "ldm-summary-provider-"));
  const requests: Array<{role: string; body: any}> = [];
  const servers = ["research", "compaction"].map(role => createServer(async (req, res) => {
    let body = "";
    for await (const chunk of req) body += chunk.toString();
    const d = JSON.parse(body); requests.push({role,body:d});
    const wire = role === "research" ? mainWire : summaryWire;
    assert.equal(req.url, wire === "responses" ? "/v1/responses" : "/v1/chat/completions");
    if (role === "compaction") {
      assert.equal(req.headers.authorization, "Bearer summary-secret");
      assert.equal(req.headers["x-goog-api-key"], undefined);
      assert.equal(d.model, "independent-summary");
      assert(!d.tools?.length);
      assert.equal(d[wire === "responses" ? "max_output_tokens" : "max_tokens"], 16384);
      assert.equal(wire === "responses" ? d.reasoning.effort : d.reasoning_effort, "max");
      if (mode === "timeout") return;
    } else {
      assert.equal(req.headers["x-goog-api-key"], "research-secret");
      assert.equal(req.headers.authorization, undefined);
      assert.equal(d.model, "primary");
    }
    res.writeHead(200, {"content-type":"text/event-stream"});
    const text = role === "compaction" ? "Summary: task marker ABC; constraints remain; evidence /workspace/evidence.txt; unfinished verify checksum." : "Continue task ABC.";
    const bad = role === "compaction" && (mode === "refused" || mode === "truncated");
    if (wire === "responses") {
      const item = {type:"message",id:"msg",role:"assistant",status:"completed",content:[{type:"output_text",text,annotations:[]}]};
      const events = [
        {type:"response.created",response:{id:"response",status:"in_progress",output:[]}},
        {type:"response.output_item.added",output_index:0,item:{...item,content:[]}},
        {type:"response.output_item.done",output_index:0,item},
        {type:bad?"response.incomplete":"response.completed",response:{id:"response",status:bad?"incomplete":"completed",output:[item],
          ...(bad ? {incomplete_details:{reason:mode==="refused"?"content_filter":"max_output_tokens"}} : {}),
          usage:{input_tokens:100,output_tokens:20,total_tokens:120}}},
      ];
      for (const event of events) res.write(`data: ${JSON.stringify(event)}\n\n`);
    } else {
      res.write(`data: ${JSON.stringify({id:"chat",object:"chat.completion.chunk",choices:[{index:0,delta:{role:"assistant",content:text},finish_reason:null}]})}\n\n`);
      res.write(`data: ${JSON.stringify({id:"chat",object:"chat.completion.chunk",choices:[{index:0,delta:{},finish_reason:"stop"}],usage:{prompt_tokens:100,completion_tokens:20,total_tokens:120}})}\n\n`);
    }
    res.end("data: [DONE]\n\n");
  }));
  for (const s of servers) await new Promise<void>(r=>s.listen(0,"127.0.0.1",r));
  const url = (i:number) => {const a=servers[i]!.address(); assert(a&&typeof a!=="string"); return `http://127.0.0.1:${a.port}/v1`;};
  const c=config(url(1),summaryWire);
  const proxy=new ProviderProxy(url(0),"research-secret","fixture",{},"google_api_key",{config:c,apiKey:"summary-secret"});
  let session: Awaited<ReturnType<typeof createAgentSession>>["session"] | undefined;
  try {
    await proxy.start();
    const agentDir=join(root,"agent");await mkdir(agentDir);
    const modelsPath=join(agentDir,"models.json");
    await writeFile(modelsPath,JSON.stringify({providers:{fixture:{baseUrl:proxy.baseUrl("main"),
      api:mainWire==="responses"?"openai-responses":"openai-completions",apiKey:"proxy",
      models:[{id:"primary",name:"primary",reasoning:true,input:["text"],thinkingLevelMap:{high:"high",max:"max"},
        contextWindow:262144,maxTokens:32768,cost:{input:0,output:0,cacheRead:0,cacheWrite:0}}]}}}));
    const runtime=await ModelRuntime.create({authPath:join(agentDir,"auth.json"),modelsPath,refreshOnCreate:false});
    await runtime.setRuntimeApiKey("fixture","proxy");
    const model=runtime.getModel("fixture","primary")!;
    const history=new HistoryController();
    const settings=SettingsManager.inMemory({compaction:HISTORY_POLICY.compaction,retry:{enabled:false}});
    const loader=new DefaultResourceLoader({cwd:root,agentDir,settingsManager:settings,noExtensions:true,noSkills:true,
      noContextFiles:true,noPromptTemplates:true,noThemes:true,extensionFactories:[history.createExtension("proxy",c)]});
    await loader.reload();
    const manager=SessionManager.create(root,join(root,"sessions"));
    manager.appendMessage({role:"user",content:"Task ABC; evidence /workspace/evidence.txt. ".repeat(mode==="capacity"?50000:10000),timestamp:Date.now()});
    const recordedInput = mode === "large_main_context" ? 249862 : 210000;
    manager.appendMessage({role:"assistant",content:[{type:"text",text:"recorded"}],api:model.api,provider:model.provider,model:model.id,
      stopReason:"stop",timestamp:Date.now(),usage:{input:recordedInput,output:10,cacheRead:0,cacheWrite:0,totalTokens:recordedInput+10,
        cost:{input:0,output:0,cacheRead:0,cacheWrite:0,total:0}}});
    manager.appendMessage({role:"user",content:"Recent record. ".repeat(6500),timestamp:Date.now()});
    ({session}=await createAgentSession({cwd:root,agentDir,modelRuntime:runtime,model,thinkingLevel:"high",
      sessionManager:manager,settingsManager:settings,resourceLoader:loader,tools:[]}));
    await session.bindExtensions({});await history.begin(root,manager);
    let authorized=0;
    await proxy.beginTurn("main",manager.getSessionId(),"turn",root,async()=>{history.assertReady();authorized++;return true;});
    const success = mode === "success" || mode === "large_main_context";
    if (!success) {
      await assert.rejects(session.compact());
      assert.throws(()=>history.assertReady());
      assert.equal(manager.getBranch().filter(e=>e.type==="compaction").length,0);
      assert(!requests.some(x=>x.role==="research"));
      if(mode==="refused") assert.equal(requests.length,1);
      if (mode === "capacity") {
        assert.equal(requests.length, 0);
        assert.equal(authorized, 0);
        assert.match(await readFile(join(root, "history-recovery.json"), "utf8"), /exceeds configured summary context capacity/);
      }
    } else {
      const result = await session.compact();
      history.assertReady();
      if (mode === "large_main_context") {
        assert(result.tokensBefore + c.maxOutputTokens + 8192 > c.contextWindow);
        assert.equal(requests.length, 1);
      }
      assert.equal(manager.getBranch().filter(e=>e.type==="compaction").length,1);
      const resumed=new HistoryController();await resumed.begin(root,manager);
      await session.prompt("Continue; preserve ABC and the evidence pointer.");
      assert.equal(requests.at(-1)!.role,"research");
      assert(JSON.stringify(requests.at(-1)!.body).includes("unfinished verify checksum"));
      assert.equal(session.model?.id,"primary");
    }
    const usage=await proxy.endTurn("main");
    assert.equal(usage.providerCalls,authorized);
    assert.deepEqual(await proxy.recoveredTurnSummary(root,"turn"),usage);
    const split=JSON.parse(await readFile(join(root,"provider-usage.json"),"utf8"));
    if (success) {
      assert.equal(split.byModelAndPurpose.length,2);
      assert.equal(split.total.input,200);
    }
    const trace=await readFile(join(root,"provider_index.jsonl"),"utf8").catch(()=>"");
    assert(!trace.includes("summary-secret"));assert(!trace.includes("research-secret"));
    if (mode === "large_main_context") {
      const event = trace.trim().split("\n").map(line => JSON.parse(line)).find(row => row.purpose === "compaction");
      const { estimatedInputTokens, reservedOutputTokens, marginTokens, contextWindow } = event.capacity;
      assert(estimatedInputTokens + reservedOutputTokens + marginTokens < contextWindow);
    }
  } finally {
    await session?.dispose();await proxy.close();
    for(const s of servers){s.closeAllConnections();await new Promise<void>(r=>s.close(()=>r()));}
    await rm(root,{recursive:true,force:true});
  }
}
