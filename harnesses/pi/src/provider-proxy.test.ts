import assert from "node:assert/strict";
import { mkdtemp, readFile } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { ProviderProxy, responseTokens } from "./provider-proxy.js";
import { Redactor } from "./trace.js";
import { streamSimple } from "@earendil-works/pi-ai/api/openai-responses";
import { streamSimple as streamChat } from "@earendil-works/pi-ai/api/openai-completions";

test("provider proxy captures raw stream chunks while redacting credentials", async () => {
	const secret = "unit-test-provider-secret";
	let receivedAuthorization = "";
	let receivedBody = "";
	const upstream = createServer(async (request, response) => {
		receivedAuthorization = request.headers.authorization ?? "";
		for await (const chunk of request) receivedBody += chunk.toString();
		response.writeHead(200, {
			"content-type": "text/event-stream",
			"set-cookie": `provider_session=${secret}`,
		});
		response.write("data: first\n\n");
		response.write(`data: ${secret.slice(0, 8)}`);
		response.write(`${secret.slice(8)}\n\n`);
		response.end("data: [DONE]\n\n");
	});
	await new Promise<void>((resolve) => upstream.listen(0, "127.0.0.1", resolve));
	const address = upstream.address();
	assert(address && typeof address !== "string");
	const root = await mkdtemp(join(tmpdir(), "ldm-provider-proxy-"));
	const proxy = new ProviderProxy(`http://127.0.0.1:${address.port}/v1`, secret, "campaign-1");
	try {
		await proxy.start();
		await proxy.beginTurn("target_sar", "session-1", "turn_1", root, async () => true);
		const response = await fetch(`${proxy.baseUrl("target_sar")}/responses`, {
			method: "POST",
			headers: { authorization: "Bearer sidecar-proxy-token", "content-type": "application/json" },
			body: JSON.stringify({ model: "fake", marker: secret }),
		});
		const body = await response.text();
		const summary = await proxy.endTurn("target_sar");
		assert.equal(response.status, 200);
		assert.match(body, new RegExp(secret));
		assert.equal(receivedAuthorization, `Bearer ${secret}`);
		assert.match(receivedBody, new RegExp(secret));
		assert.equal(summary.providerCalls, 1);

		const requestTrace = await readFile(join(root, "provider", "turn_1-provider-1.request.bin"), "utf8");
		const responseTrace = await readFile(join(root, "provider", "turn_1-provider-1.response.bin"), "utf8");
		const metadata = await readFile(join(root, "provider_index.jsonl"), "utf8");
		assert.doesNotMatch(requestTrace, new RegExp(secret));
		assert.doesNotMatch(responseTrace, new RegExp(secret));
		assert.doesNotMatch(metadata, new RegExp(secret));
		assert.match(responseTrace, /\[REDACTED\]/);
		const index = JSON.parse(metadata.trim()) as {
			campaignId: string; profileId: string; sessionId: string;
			response: { chunks: number; headers: Record<string, string> };
		};
		assert.deepEqual([index.campaignId, index.profileId, index.sessionId], ["campaign-1", "target_sar", "session-1"]);
		// HTTP transports can coalesce writes; chunk boundaries are not guaranteed.
		assert(index.response.chunks >= 1);
		assert.equal(index.response.headers["set-cookie"], "[REDACTED]");

		await proxy.beginTurn("target_sar", "session-1", "turn_1", root, async () => true);
		const recovered = await fetch(proxy.baseUrl("target_sar") + "/responses", {
			method: "POST",
			body: "{}",
		});
		await recovered.text();
		const recoveredSummary = await proxy.endTurn("target_sar");
		assert.equal(recoveredSummary.providerCalls, 2);
		assert.match(await readFile(join(root, "provider", "turn_1-provider-1.request.bin"), "utf8"), /fake/);
		assert.equal(await readFile(join(root, "provider", "turn_1-provider-2.request.bin"), "utf8"), "{}");
	} finally {
		await proxy.close();
		await new Promise<void>((resolve, reject) => upstream.close((error) => (error ? reject(error) : resolve())));
	}
});

test("turn token counts come from the persisted responses and survive recovery", async () => {
	let calls = 0;
	const upstream = createServer(async (request, response) => {
		for await (const _ of request) { /* drain */ }
		calls += 1;
		response.writeHead(200, { "content-type": "text/event-stream" });
		response.write(`event: response.created\ndata: {"type":"response.created","response":{"usage":null}}\n\n`);
		response.end(`event: response.completed\ndata: ${JSON.stringify({ type: "response.completed", response: { usage: {
			input_tokens: 100 * calls, input_tokens_details: { cached_tokens: 60 }, output_tokens: 7 * calls,
			output_tokens_details: { reasoning_tokens: 3 }, total_tokens: 107 * calls } } })}\n\n`);
	});
	await new Promise<void>((resolve) => upstream.listen(0, "127.0.0.1", resolve));
	const address = upstream.address();
	assert(address && typeof address !== "string");
	const root = await mkdtemp(join(tmpdir(), "ldm-provider-tokens-"));
	const proxy = new ProviderProxy(`http://127.0.0.1:${address.port}/v1`, "token-test-secret", "campaign-1");
	const post = async () => (await fetch(`${proxy.baseUrl("p")}/responses`, { method: "POST", body: "{}" })).text();
	try {
		await proxy.start();
		await proxy.beginTurn("p", "s", "t1", root, async () => true);
		await post();
		assert.deepEqual((await proxy.endTurn("p")).tokens, { input: 100, cachedInput: 60, output: 7, reasoning: 3 });
		await proxy.beginTurn("p", "s", "t1", root, async () => true);
		await post();
		const expected = { input: 300, cachedInput: 120, output: 21, reasoning: 6 };
		assert.deepEqual((await proxy.endTurn("p")).tokens, expected);
		assert.deepEqual((await proxy.recoveredTurnSummary(root, "t1")).tokens, expected);
		assert.deepEqual((await proxy.recoveredTurnSummary(root, "other")).tokens,
			{ input: 0, cachedInput: 0, output: 0, reasoning: 0 });
	} finally {
		await proxy.close();
		await new Promise<void>((resolve, reject) => upstream.close((error) => (error ? reject(error) : resolve())));
	}
});

test("response token parsing reads plain JSON and ignores errors and truncated streams", () => {
	assert.deepEqual(responseTokens(JSON.stringify({ usage: { input_tokens: 5, output_tokens: 2 } })),
		{ input: 5, cachedInput: 0, output: 2, reasoning: 0 });
	assert.deepEqual(responseTokens(`{"error":{"message":"bad request"}}`),
		{ input: 0, cachedInput: 0, output: 0, reasoning: 0 });
	assert.deepEqual(responseTokens(`event: response.completed\ndata: {"type":"response.completed","response":{"usage":{"inp`),
		{ input: 0, cachedInput: 0, output: 0, reasoning: 0 });
});

test("stream redaction handles credentials split at every byte boundary", () => {
	const secret = "unit-test-provider-secret";
	for (let split = 1; split < secret.length; split++) {
		const stream = new Redactor([secret]).stream();
		const output = Buffer.concat([
			stream.update(Buffer.from(`data: ${secret.slice(0, split)}`)),
			stream.update(Buffer.from(`${secret.slice(split)}\n\n`)),
			stream.end(),
		]).toString();
		assert.doesNotMatch(output, new RegExp(secret));
		assert.match(output, /\[REDACTED\]/);
	}
});

test("provider proxy rejects credentials embedded in the base URL", () => {
	assert.throws(
		() => new ProviderProxy("https://user:secret@provider.example/v1", "secret", "campaign-1"),
		/base URL must not contain credentials/,
	);
});

test("provider proxy permits only the authorized request and never reuses its ID", async () => {
	let upstreamCalls = 0;
	const upstream = createServer((_request, response) => {
		upstreamCalls += 1;
		response.end("ok");
	});
	await new Promise<void>((resolve) => upstream.listen(0, "127.0.0.1", resolve));
	const address = upstream.address();
	assert(address && typeof address !== "string");
	const root = await mkdtemp(join(tmpdir(), "ldm-provider-authorization-"));
	const proxy = new ProviderProxy(`http://127.0.0.1:${address.port}/v1`, "fixture", "campaign");
	let balance = 1;
	const requests: Array<{ profileId: string; providerRequestId: string; requestDigest: string }> = [];
	const authorize = async (request: typeof requests[number]) => {
		requests.push(request);
		if (balance === 0) return false;
		balance -= 1;
		return true;
	};
	try {
		await proxy.start();
		await proxy.beginTurn("a", "session-a", "turn-a", join(root, "a"), authorize);
		await proxy.beginTurn("b", "session-b", "turn-b", join(root, "b"), authorize);
		const responses = await Promise.all(["a", "b"].map((profile) => fetch(proxy.baseUrl(profile) + "/responses", {
			method: "POST", body: "{}",
		})));
		assert.deepEqual(responses.map((response) => response.status).sort(), [200, 403]);
		await Promise.all(responses.map((response) => response.text()));
		assert.equal(upstreamCalls, 1);
		const a = await proxy.endTurn("a");
		const b = await proxy.endTurn("b");
		assert.equal(a.providerCalls + b.providerCalls, 1);
		assert.equal(requests.length, 2);
		assert(requests.every((request) => /^[a-f0-9]{64}$/.test(request.requestDigest)));
		const denied = a.providerCalls === 0 ? "a" : "b";
		await proxy.beginTurn(denied, `session-${denied}`, `turn-${denied}`, join(root, denied), authorize);
		const retry = await fetch(proxy.baseUrl(denied) + "/responses", { method: "POST", body: "{}" });
		assert.equal(retry.status, 403);
		await retry.text();
		assert.equal((await proxy.endTurn(denied)).providerCalls, 0);
		assert.equal(requests.at(-1)?.providerRequestId, `turn-${denied}-provider-2`);
		assert.equal(upstreamCalls, 1);
		let release!: (authorized: boolean) => void;
		let ready!: () => void;
		const authorizationReady = new Promise<void>((resolve) => { ready = resolve; });
		await proxy.beginTurn("late", "session-late", "turn-late", join(root, "late"), async () => {
			ready();
			return new Promise<boolean>((resolve) => { release = resolve; });
		});
		const lateRequest = fetch(proxy.baseUrl("late") + "/responses", { method: "POST", body: "{}" });
		await authorizationReady;
		await proxy.endTurn("late");
		release(true);
		const lateResponse = await lateRequest;
		assert.equal(lateResponse.status, 409);
		await lateResponse.text();
		assert.equal(upstreamCalls, 1);
	} finally {
		await proxy.close();
		await new Promise<void>((resolve) => upstream.close(() => resolve()));
	}
});

test("provider proxy applies and traces the declared generation settings", async () => {
	let received: Record<string, unknown> = {};
	const upstream = createServer(async (request, response) => {
		let body = "";
		for await (const chunk of request) body += chunk.toString();
		received = JSON.parse(body);
		assert.equal(Number(request.headers["content-length"]), Buffer.byteLength(body));
		response.end("ok");
	});
	await new Promise<void>((resolve) => upstream.listen(0, "127.0.0.1", resolve));
	const address = upstream.address();
	assert(address && typeof address !== "string");
	const root = await mkdtemp(join(tmpdir(), "ldm-provider-settings-"));
	const settings = { temperature: 0.4, max_output_tokens: 1024, reasoning: { effort: "high" }, top_p: 0.9, tool_choice: "auto" };
	const proxy = new ProviderProxy(`http://127.0.0.1:${address.port}/v1`, "unit-test-token", "campaign", settings);
	try {
		await proxy.start();
		await proxy.beginTurn("research", "session", "turn", root, async () => true);
		const response = await fetch(proxy.baseUrl("research") + "/responses", {
			method: "POST", body: JSON.stringify({ model: "fixture", input: [], temperature: 1, tool_choice: "required" }),
		});
		assert.equal(await response.text(), "ok");
		await proxy.endTurn("research");
		assert.deepEqual(received, { model: "fixture", input: [], ...settings });
		assert.deepEqual(JSON.parse(await readFile(join(root, "provider/turn-provider-1.request.bin"), "utf8")), received);
	} finally {
		await proxy.close();
		await new Promise<void>((resolve) => upstream.close(() => resolve()));
	}
	assert.throws(() => new ProviderProxy("https://provider.example/v1", "fixture", "campaign", { tools: [] }), /protocol fields/);
});

for (const [thinking, effort] of [["off", "none"], ["high", "high"]] as const) {
	test(`actual Pi SDK ${thinking} request preserves the explicit Direct reasoning effort`, async () => {
		let received: Record<string, unknown> = {};
		const upstream = createServer(async (request, response) => {
			let body = "";
			for await (const chunk of request) body += chunk.toString();
			received = JSON.parse(body);
			response.writeHead(200, { "content-type": "text/event-stream" });
			response.end(`data: ${JSON.stringify({ type: "response.completed", response: {
				id: "fixture", status: "completed", output: [], usage: { input_tokens: 1, output_tokens: 0 },
			} })}\n\n`);
		});
		await new Promise<void>((resolve) => upstream.listen(0, "127.0.0.1", resolve));
		const address = upstream.address();
		assert(address && typeof address !== "string");
		const root = await mkdtemp(join(tmpdir(), "ldm-reasoning-parity-"));
		const proxy = new ProviderProxy(`http://127.0.0.1:${address.port}/v1`, "fixture", "campaign", {
			reasoning: { effort },
		});
		try {
			await proxy.start();
			await proxy.beginTurn("research", "session", "turn", root, async () => true);
			const stream = streamSimple({
				id: "fixture", name: "fixture", api: "openai-responses", provider: "ldm-harness-research",
				baseUrl: proxy.baseUrl("research"), reasoning: true, thinkingLevelMap: { off: "none", high: "high" },
				input: ["text"], contextWindow: 4096, maxTokens: 128,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			}, { messages: [{ role: "user", content: "OK", timestamp: 0 }] }, {
				apiKey: "sidecar-proxy-token", ...(thinking === "off" ? {} : { reasoning: thinking }), maxRetries: 0,
			});
			const result = await stream.result();
			assert.notEqual(result.stopReason, "error", result.errorMessage);
			assert.deepEqual(received.reasoning, { effort });
			assert.equal((await proxy.endTurn("research")).providerCalls, 1);
		} finally {
			await proxy.close();
			await new Promise<void>((resolve) => upstream.close(() => resolve()));
		}
	});
}


test("null output limit omits SDK caps for research and native summaries", async () => {
 const captured: Record<string, unknown>[] = [];
 const upstream = createServer(async (req, res) => {
  let body = ""; for await (const part of req) body += part.toString();
  captured.push(JSON.parse(body));res.end("ok");
 });
 await new Promise<void>(resolve => upstream.listen(0, "127.0.0.1", resolve));
 const addr = upstream.address();assert(addr && typeof addr !== "string");
 const root = await mkdtemp(join(tmpdir(), "ldm-no-output-cap-"));
 const proxy = new ProviderProxy(`http://127.0.0.1:${addr.port}`, "fixture", "campaign", {max_output_tokens:null,reasoning:{effort:"max"}});
 try {
  await proxy.start();await proxy.beginTurn("research", "s", "t", root, async () => true);
  for (const suffix of ["/responses", "/compaction/responses"]) {
   const response = await fetch(proxy.baseUrl("research") + suffix, {method:"POST",body:JSON.stringify({max_output_tokens:32768,reasoning:{effort:"medium"}})});
   await response.text();assert.equal(response.status,200);
  }
  assert(captured.every(p => !("max_output_tokens" in p)));
  assert.deepEqual(captured.map(p => p.reasoning),[{effort:"max"},{effort:"medium"}]);
  for (let i=1;i<=2;i++) assert(!("max_output_tokens" in JSON.parse(await readFile(join(root,"provider",`t-provider-${i}.request.bin`),"utf8"))));
 } finally {await proxy.endTurn("research");await proxy.close();await new Promise<void>(resolve => upstream.close(()=>resolve()));}
});

test("Google Chat auth, options, token accounting and redaction survive recovery", async () => {
 const secret="vertex-fixture-secret";
 let authorization: string | undefined; let key: string | string[] | undefined; let payload: any; let url="";
 const upstream=createServer(async(req,res)=>{
  authorization=req.headers.authorization;key=req.headers["x-goog-api-key"];url=req.url??"";
  let body="";for await(const c of req)body+=c;payload=JSON.parse(body);
  res.writeHead(200,{"content-type":"text/event-stream"});
  res.end('data: '+JSON.stringify({choices:[],usage:{prompt_tokens:100,completion_tokens:7,completion_tokens_details:{reasoning_tokens:13},prompt_tokens_details:{cached_tokens:40},total_tokens:120}})+'\n\ndata: [DONE]\n\n');
 });
 await new Promise<void>(resolve=>upstream.listen(0,"127.0.0.1",resolve));
 const addr=upstream.address();assert(addr&&typeof addr!=="string");
 const root=await mkdtemp(join(tmpdir(),"ldm-vertex-"));
 const proxy=new ProviderProxy(`http://127.0.0.1:${addr.port}/v1/projects/project/locations/global/endpoints/openapi`,secret,"test",{max_tokens:512,reasoning_effort:"high"},"google_api_key");
 try{
  await proxy.start();await proxy.beginTurn("agent","s","t",root,async()=>true);
  const response=await fetch(proxy.baseUrl("agent")+"/chat/completions",{method:"POST",headers:{authorization:"Bearer placeholder","x-goog-api-key":"untrusted"},body:JSON.stringify({model:"google/gemini-4-neon",messages:[],max_tokens:10})});
  await response.text();const summary=await proxy.endTurn("agent");
  assert.equal(response.status,200);assert.equal(authorization,undefined);assert.equal(key,secret);
  assert.equal(url,"/v1/projects/project/locations/global/endpoints/openapi/chat/completions");
  assert.equal(payload.max_tokens,512);assert.equal(payload.reasoning_effort,"high");
  assert.deepEqual(summary.tokens,{input:100,cachedInput:40,output:20,reasoning:13});
  assert.deepEqual((await proxy.recoveredTurnSummary(root,"t")).tokens,summary.tokens);
  const index=await readFile(join(root,"provider_index.jsonl"),"utf8");assert(!index.includes(secret));assert(!index.includes("untrusted"));
 }finally{await proxy.close();await new Promise<void>(resolve=>upstream.close(()=>resolve()));}
});

test("Chat OpenAI reasoning already included is not counted twice",()=>{
 assert.deepEqual(responseTokens(JSON.stringify({usage:{prompt_tokens:100,completion_tokens:20,completion_tokens_details:{reasoning_tokens:13},total_tokens:120}})),{input:100,cachedInput:0,output:20,reasoning:13});
});


for (const sdk of ["root", "coding-agent"]) {
test(`Google Chat ${sdk} SDK preserves opaque tool signatures across serialized history`, async () => {
 const nestedPath = "../node_modules/@earendil-works/pi-coding-agent/node_modules/@earendil-works/pi-ai/dist/api/openai-completions.js";
 const chat = sdk === "root" ? streamChat : (await import(nestedPath)).streamSimple;
 let count=0; let replay:any;
 const upstream=createServer(async(req,res)=>{
  let body="";for await(const part of req)body+=part;
  const payload=JSON.parse(body);count++;
  res.writeHead(200,{"content-type":"text/event-stream"});
  const delta=count===1?{role:"assistant",tool_calls:[{index:0,id:"call-1",type:"function",function:{name:"lookup",arguments:'{"id":"x"}'},extra_content:{google:{thought_signature:"opaque-fixture"}}}]}:{role:"assistant",content:"OK"};
  if(count===2)replay=payload.messages.find((m:any)=>m.role==="assistant");
  res.end('data: '+JSON.stringify({id:"response-"+count,choices:[{index:0,delta,finish_reason:count===1?"tool_calls":"stop"}]})+'\n\ndata: [DONE]\n\n');
 });
 await new Promise<void>(resolve=>upstream.listen(0,"127.0.0.1",resolve));
 const addr=upstream.address();assert(addr&&typeof addr!=="string");
 const model:any={id:"google/gemini-fixture",name:"fixture",api:"openai-completions",provider:"ldm-google-fixture",baseUrl:`http://127.0.0.1:${addr.port}`,reasoning:true,input:["text"],contextWindow:4096,maxTokens:128,cost:{input:0,output:0,cacheRead:0,cacheWrite:0},compat:{supportsStrictMode:false,supportsStore:false}};
 const user:any={role:"user",content:"lookup x",timestamp:0};
 try{
  const result=await chat(model,{messages:[user]},{apiKey:"fixture",maxRetries:0}).result();
  assert.notEqual(result.stopReason,"error",result.errorMessage);
  const call:any=result.content.find((c:any)=>c.type==="toolCall");
  assert.equal(call.thoughtSignature,"ldm-google-chat:opaque-fixture");
  const restored=JSON.parse(JSON.stringify(result));
  const answer=await chat(model,{messages:[user,restored,{role:"toolResult",toolCallId:"call-1",toolName:"lookup",content:[{type:"text",text:"found"}],isError:false,timestamp:1}]},{apiKey:"fixture",maxRetries:0}).result();
  assert.notEqual(answer.stopReason,"error",answer.errorMessage);
  assert.equal(replay.tool_calls[0].extra_content.google.thought_signature,"opaque-fixture");
 }finally{await new Promise<void>(resolve=>upstream.close(()=>resolve()));}
});

}
