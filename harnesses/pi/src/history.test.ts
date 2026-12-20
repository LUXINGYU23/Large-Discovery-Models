import assert from "node:assert/strict";
import { createServer } from "node:http";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { createAgentSession, DefaultResourceLoader, ModelRuntime, SessionManager, SettingsManager } from "@earendil-works/pi-coding-agent";
import { HistoryController, HistoryRecoveryError, HISTORY_POLICY } from "./history.js";
import { ProviderProxy } from "./provider-proxy.js";
import { ContextPressureController } from "./context-pressure.js";
import { WEB_EVIDENCE_MARKER } from "./web-evidence.js";
import { sha256 } from "./trace.js";

test("continuation allowance and blocked history survive a process restart", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-history-resume-"));
	try {
		const manager = SessionManager.create(root, join(root, "sessions"));
		manager.appendMessage({ role: "user", content: "preserve evidence", timestamp: Date.now() });
		for (let i = 0; i < 2; i += 1) {
			const history = new HistoryController();
			await history.begin(root, manager);
			await history.continueTurn("stop");
		}
		const exhausted = new HistoryController();
		await exhausted.begin(root, manager);
		await assert.rejects(exhausted.continueTurn("stop"), HistoryRecoveryError);
		manager.appendMessage({ role: "user", content: "resume again", timestamp: Date.now() });
		await assert.rejects(new HistoryController().begin(root, manager), HistoryRecoveryError);
		manager.appendCompaction("Repaired native summary", manager.getLeafId()!, 100);
		const repaired = new HistoryController();
		await repaired.begin(root, manager);
		await repaired.continueTurn("stop");
		assert.equal(manager.getBranch().filter(e => e.type === "message").length, 2);
	} finally { await rm(root, { recursive: true, force: true }); }
});

for (const mode of ["success", "incomplete", "automatic_failure", "transient", "truncated_then_repaired"] as const) {
	const fail = mode === "incomplete" || mode === "automatic_failure";
	test(`native compaction hook: ${mode}`, async () => {
		const root = await mkdtemp(join(tmpdir(), "ldm-history-native-"));
		const requests: Array<Record<string, unknown>> = [];
		const server = createServer(async (request, response) => {
			assert.equal(request.url, "/responses");
			let body = "";
			for await (const chunk of request) body += chunk.toString();
			requests.push(JSON.parse(body));
			if (mode === "transient" && requests.length === 1) {
				response.writeHead(200, { "content-type": "text/event-stream" });
				response.end(`data: ${JSON.stringify({ type: "response.failed", response: {
					id: "resp_retry", status: "failed", output: [], error: { code: "server_error", message: "temporary 502" },
				} })}\n\ndata: [DONE]\n\n`);
				return;
			}
			const item = { type: "message", id: "msg_summary", role: "assistant", status: "completed",
				content: [{ type: "output_text", text: "Summary of archived evidence.", annotations: [] }] };
			const incomplete = fail || (mode === "truncated_then_repaired" && requests.length === 1);
			const events = [
				{ type: "response.created", response: { id: "resp_summary", status: "in_progress", output: [] } },
				{ type: "response.output_item.added", output_index: 0, item: { ...item, content: [] } },
				{ type: "response.output_item.done", output_index: 0, item },
				{ type: incomplete ? "response.incomplete" : "response.completed", response: {
					id: "resp_summary", status: incomplete ? "incomplete" : "completed", output: [item],
					...(incomplete ? { incomplete_details: { reason: "max_output_tokens" } } : {}),
					usage: { input_tokens: 100, output_tokens: 20, total_tokens: 120,
						input_tokens_details: { cached_tokens: 0 }, output_tokens_details: { reasoning_tokens: 0 } },
				} },
			];
			response.writeHead(200, { "content-type": "text/event-stream" });
			for (const event of events) response.write(`data: ${JSON.stringify(event)}\n\n`);
			response.end("data: [DONE]\n\n");
		});
		await new Promise<void>(resolve => server.listen(0, "127.0.0.1", resolve));
		const address = server.address();
		assert(address && typeof address !== "string");
		let session: Awaited<ReturnType<typeof createAgentSession>>["session"] | undefined;
		const proxy = new ProviderProxy(`http://127.0.0.1:${address.port}`, "fixture-key", "test-history", {
			reasoning: { effort: "max" }, max_output_tokens: 1024, tool_choice: "required",
		});
		try {
			await proxy.start();
			const agentDir = join(root, "agent");
			await mkdir(agentDir);
			const modelsPath = join(agentDir, "models.json");
			await writeFile(modelsPath, JSON.stringify({ providers: { fixture: {
				baseUrl: proxy.baseUrl("research"), api: "openai-responses", apiKey: "fixture-key",
				models: [{ id: "fixture", name: "fixture", reasoning: true, input: ["text"],
					thinkingLevelMap: { low: "low", max: "max" },
					contextWindow: 262144, maxTokens: 32768, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 } }],
			} } }));
			const runtime = await ModelRuntime.create({ authPath: join(agentDir, "auth.json"), modelsPath, refreshOnCreate: false });
			await runtime.setRuntimeApiKey("fixture", "fixture-key");
			const model = runtime.getModel("fixture", "fixture");
			assert(model);
			const settings = SettingsManager.inMemory({ compaction: HISTORY_POLICY.compaction, retry: { enabled: false } });
			const history = new HistoryController();
			const pressure = new ContextPressureController(join(root, ".web-evidence"), HISTORY_POLICY.compaction.reserveTokens);
			const loader = new DefaultResourceLoader({ cwd: root, agentDir, settingsManager: settings,
				noExtensions: true, noSkills: true, noContextFiles: true, noPromptTemplates: true, noThemes: true,
				extensionFactories: [pressure.createExtension(() => session?.messages ?? []), history.createExtension("fixture-key")] });
			await loader.reload();
			const manager = SessionManager.create(root, join(root, "sessions"));
			manager.appendMessage({ role: "user", content: "archived evidence ".repeat(10000), timestamp: Date.now() });
			const webEvidence = "Full paper evidence beyond the receipt preview.\n".repeat(1000);
			if (mode === "success") manager.appendMessage({ role: "toolResult", toolName: "web_fetch", toolCallId: "paper",
				content: [{ type: "text", text: webEvidence }], isError: false, timestamp: Date.now() });
			manager.appendMessage({ role: "assistant", content: [{ type: "text", text: "Recorded evidence" }],
				api: "openai-responses", provider: "fixture", model: "fixture", stopReason: "stop", timestamp: Date.now(),
				usage: { input: 210000, output: 10, cacheRead: 0, cacheWrite: 0, totalTokens: 210010,
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } } });
			manager.appendMessage({ role: "user", content: "recent evidence ".repeat(7000), timestamp: Date.now() });
			({ session } = await createAgentSession({ cwd: root, agentDir, modelRuntime: runtime, model,
				thinkingLevel: "max", sessionManager: manager, settingsManager: settings, resourceLoader: loader, tools: [] }));
			await session.bindExtensions({});
			await history.begin(root, manager);
			await proxy.beginTurn("research", manager.getSessionId(), "turn", root, async () => { history.assertReady(); return true; });
			const oldIds = manager.getBranch().map(e => e.id);
			if (fail) {
				if (mode === "automatic_failure") await session.prompt("Continue research");
				else await assert.rejects(session.compact());
				assert.throws(() => history.assertReady(), HistoryRecoveryError);
				assert.equal(manager.getBranch().filter(e => e.type === "compaction").length, 0);
				await assert.rejects(new HistoryController().begin(root, manager), HistoryRecoveryError);
			} else {
				await session.compact();
				history.assertReady();
				assert.equal(manager.getBranch().filter(e => e.type === "compaction").length, 1);
				assert.deepEqual(manager.getBranch().slice(0, oldIds.length).map(e => e.id), oldIds);
				assert.match(await readFile(join(root, "history-events.jsonl"), "utf8"), /compaction_committed/);
			}
			assert.equal(requests.length, mode === "success" ? 1 : 2, "no research dispatch on failed compaction");
			assert.equal((requests[0]!.reasoning as { effort: string }).effort, "high");
			if (fail || mode === "truncated_then_repaired") {
				assert.equal((requests[1]!.reasoning as { effort: string }).effort, "low");
				assert.match(JSON.stringify(requests[1]), /at most 2,000 words/);
			}
			assert.equal(requests[0]!.max_output_tokens, 32768);
			assert.notEqual(requests[0]!.tool_choice, "required");
			assert.equal(session.thinkingLevel, "max", "research reasoning must remain unchanged");
			if (mode === "success") {
				assert(JSON.stringify(requests[0]).includes(WEB_EVIDENCE_MARKER), "summarizer must receive evidence recall receipts");
				assert(!JSON.stringify(requests[0]).includes(webEvidence.slice(0, 2000)));
				assert.equal(await readFile(join(pressure.archive.root, `${sha256(webEvidence)}.md`), "utf8"), webEvidence);
				await session.prompt("Continue research after summarizing");
				assert.deepEqual(requests.at(-1)!.reasoning, { effort: "max" });
				assert.equal(requests.at(-1)!.max_output_tokens, 1024);
				assert.equal(requests.at(-1)!.tool_choice, "required");
			}
		} finally {
			await session?.dispose();
			await proxy.endTurn("research");
			await proxy.close();
			await new Promise<void>((resolve, reject) => server.close(error => error ? reject(error) : resolve()));
			await rm(root, { recursive: true, force: true });
		}
	});
}

test("a blocked truncated summary is cleared only after a new compaction commits", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-history-truncated-"));
	try {
		const manager = SessionManager.create(root, join(root, "sessions"));
		manager.appendMessage({ role: "user", content: "preserved history", timestamp: Date.now() });
		const old = new HistoryController();
		await old.begin(root, manager);
		await old.fail("Summarization failed: generation hit the token cap and the summary is incomplete");
		const resumed = new HistoryController();
		await assert.rejects(resumed.begin(root, manager, async () => {}), HistoryRecoveryError);
		await resumed.begin(root, manager, async () => {
			resumed.assertReady();
			manager.appendCompaction("Repaired summary", manager.getLeafId()!, 100);
		});
		assert.match(await readFile(join(root, "history-events.jsonl"), "utf8"), /history_repaired/);
		resumed.assertReady();
	} finally { await rm(root, { recursive: true, force: true }); }
});

test("local capacity failure retries summary and requires a committed compaction", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-history-capacity-"));
	try {
		const manager = SessionManager.create(root, join(root, "sessions"));
		manager.appendMessage({ role: "user", content: "preserved history", timestamp: Date.now() });
		const history = new HistoryController();
		await history.begin(root, manager);
		await history.fail("History compaction failed: Compaction input exceeds configured summary context capacity; history was not truncated");
		await assert.rejects(history.begin(root, manager, async () => {}), HistoryRecoveryError);
		await history.begin(root, manager, async () => {
			manager.appendCompaction("Valid summary", manager.getLeafId()!, 100);
		});
		history.assertReady();
		await history.fail("Summary refused: content_filter");
		await assert.rejects(history.begin(root, manager, async () => { throw new Error("must not retry"); }), /content_filter/);
	} finally { await rm(root, { recursive: true, force: true }); }
});

test("transport-failed summary resumes only after a new native summary commits", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-history-transport-"));
	try {
		const manager = SessionManager.create(root, join(root, "sessions"));
		manager.appendMessage({ role: "user", content: "preserved evidence", timestamp: Date.now() });
		const history = new HistoryController();
		await history.begin(root, manager);
		const failure = 'History compaction failed: Summarization failed: OpenAI API error (502): {"type":"ldm_harness_transport_error"}';
		await history.fail(failure);
		await assert.rejects(new HistoryController().begin(root, manager, async () => { throw new Error("still offline"); }), /still offline/);
		assert.equal(JSON.parse(await readFile(join(root, "history-recovery.json"), "utf8")).failure.message, failure);
		await assert.rejects(new HistoryController().begin(root, manager, async () => {}), HistoryRecoveryError);
		const resumed = new HistoryController();
		await resumed.begin(root, manager, async () => {
			resumed.assertReady();
			manager.appendCompaction("Preserved evidence summary", manager.getLeafId()!, 100);
		});
		resumed.assertReady();
		await resumed.fail("History compaction failed: content_filter");
		await assert.rejects(resumed.begin(root, manager, async () => { throw new Error("must not retry"); }), /content_filter/);
	} finally { await rm(root, { recursive: true, force: true }); }
});

test("a wall-time pause needs explicit recovery and a newly committed summary", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-history-wall-time-"));
	try {
		const manager = SessionManager.create(root, join(root, "sessions"));
		manager.appendMessage({ role: "user", content: "preserved history", timestamp: Date.now() });
		const history = new HistoryController();
		await history.begin(root, manager);
		await history.fail("Session wall-time limit reached: 900s; explicit repair is required before resuming this turn.");
		let calls = 0;
		const compact = async () => {
			calls++;
			manager.appendCompaction("Repaired summary", manager.getLeafId()!, 100);
		};
		await assert.rejects(history.begin(root, manager, compact), HistoryRecoveryError);
		assert.equal(calls, 0);
		await history.begin(root, manager, compact, true);
		assert.equal(calls, 1);
		history.assertReady();
	} finally { await rm(root, { recursive: true, force: true }); }
});

test("explicit timeout resume preserves short history and does not forgive unrelated failures", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-history-short-resume-"));
	try {
		const manager = SessionManager.create(root, join(root, "sessions"));
		manager.appendMessage({ role: "user", content: "preserved history", timestamp: Date.now() });
		const history = new HistoryController();
		await history.begin(root, manager);
		await history.continueTurn("stop");
		await history.fail("Session wall-time limit reached: 3600s; explicit repair is required before resuming this turn.");
		const before = manager.getLeafId();
		const short = async () => { throw new Error("Nothing to compact (session too small)"); };
		await assert.rejects(history.begin(root, manager, short), HistoryRecoveryError);
		await assert.rejects(history.begin(root, manager, async () => { throw new Error("network failed"); }, true), /network failed/);
		await history.begin(root, manager, short, true);
		history.assertReady();
		assert.equal(manager.getLeafId(), before);
		assert.equal(JSON.parse(await readFile(join(root, "history-recovery.json"), "utf8")).continuations, 1);
		await history.fail("History compaction failed: unrelated failure");
		await assert.rejects(history.begin(root, manager, short, true), HistoryRecoveryError);
	} finally { await rm(root, { recursive: true, force: true }); }
});

test("a verified worker preflight failure can resume without discarding history", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-history-worker-repair-"));
	try {
		const manager = SessionManager.create(root, join(root, "sessions"));
		manager.appendMessage({ role: "user", content: "preserved history", timestamp: Date.now() });
		const history = new HistoryController();
		await history.begin(root, manager);
		const before = manager.getLeafId();
		await history.fail("Session wall-time limit reached: 900s; explicit repair is required before resuming this turn.");
		const resumed = new HistoryController();
		await resumed.begin(root, manager, async () => { throw new Error("Nothing to compact"); }, true, true);
		resumed.assertReady();
		assert.equal(manager.getLeafId(), before);
		assert.match(await readFile(join(root, "history-events.jsonl"), "utf8"), /worker_preflight_repaired/);
		await resumed.fail("History integrity check failed");
		await assert.rejects(new HistoryController().begin(root, manager, undefined, true, true), HistoryRecoveryError);
	} finally { await rm(root, { recursive: true, force: true }); }
});


test("output-limit continuation requires compaction and remains bounded across restarts", async () => {
 const root = await mkdtemp(join(tmpdir(), "ldm-output-limit-"));
 try {
  const manager = SessionManager.create(root, join(root, "sessions"));
  manager.appendMessage({ role: "user", content: "research", timestamp: Date.now() });
  let compactions = 0;
  for (let i = 0; i < 2; i++) {
   const history = new HistoryController();
   await history.begin(root, manager);
   await history.continueTurn("length", async () => {
    manager.appendCompaction("Preserved research", manager.getLeafId()!, 100);
    compactions++;
   });
  }
  const exhausted = new HistoryController();
  await exhausted.begin(root, manager);
  await assert.rejects(exhausted.continueTurn("length", async () => { compactions++; }), HistoryRecoveryError);
  assert.equal(compactions, 2);
  await assert.rejects(new HistoryController().begin(root, manager), HistoryRecoveryError);
 } finally { await rm(root, { recursive: true, force: true }); }
});
