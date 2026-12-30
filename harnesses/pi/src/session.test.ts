import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { setImmediate } from "node:timers/promises";
import test from "node:test";
import type { Message } from "@earendil-works/pi-ai";
import { convertResponsesMessages } from "@earendil-works/pi-ai/api/openai-responses-shared";
import { SessionManager } from "@earendil-works/pi-coding-agent";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { PiSessionPool, PersistentProfileSession, initializationConfiguration, sessionTools, sessionModelSettings, sessionModelEntry } from "./session.js";
import { pinInitialization } from "./session-store.js";
import { promptCwdExtension } from "./prompt-cwd.js";
import { TurnExecutionError } from "./protocol.js";
import { HistoryController, HistoryRecoveryError } from "./history.js";

test("aligned forks replay inherited thinking as reasoning inputs", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-thinking-fork-"));
	try {
		const main = sessionModelSettings({}, "main");
		const leaf = sessionModelSettings({}, "leaf");
		const parent = SessionManager.create(root, join(root, "parent"));
		parent.appendMessage({ role: "user", content: "start", timestamp: Date.now() });
		const reasoning = { type: "reasoning", id: "rs_parent", summary: [{ type: "summary_text", text: "parent thought" }] };
		parent.appendMessage({ role: "assistant", api: "openai-responses", provider: main.providerId, model: "test-model",
			content: [{ type: "thinking", thinking: "parent thought", thinkingSignature: JSON.stringify(reasoning) }],
			usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
			stopReason: "stop", timestamp: Date.now() });
		const fork = SessionManager.forkFrom(parent.getSessionFile()!, root, join(root, "leaf"));
		const messages = fork.buildSessionContext().messages as Message[];
		const model = { id: "test-model", provider: leaf.providerId, api: "openai-responses", input: ["text"] } as never;
		const input = convertResponsesMessages(model, { messages }, new Set());
		assert.deepEqual(input.filter(item => "type" in item && item.type === "reasoning"), [reasoning]);
		assert.equal(input.some(item => "role" in item && item.role === "assistant"), false);
		const legacyModel = { id: "test-model", provider: sessionModelSettings(undefined, "leaf").providerId,
			api: "openai-responses", input: ["text"] } as never;
		assert.equal(convertResponsesMessages(legacyModel, { messages }, new Set()).some(
			item => "role" in item && item.role === "assistant"), true);
	} finally { await rm(root, { recursive: true, force: true }); }
});

test("alignment configures window and compaction while retaining defaults", () => {
	assert.deepEqual(sessionModelSettings(undefined, "main"), {
		providerId: "ldm-harness-main", contextWindow: 262144,
		compaction: { enabled: true, reserveTokens: 65536, keepRecentTokens: 20000 },
	});
	assert.deepEqual(sessionModelSettings({ contextWindow: 131072,
		compaction: { reserveTokens: 24000, keepRecentTokens: 8000 } }, "leaf"), {
		providerId: "ldm-harness", contextWindow: 131072,
		compaction: { enabled: true, reserveTokens: 24000, keepRecentTokens: 8000 },
	});
});

test("aligned tool order and working-directory prompt match Pi", async () => {
	assert.deepEqual(sessionTools(false, [], "submit_candidates", [], undefined, ["read", "bash", "edit", "write"]),
		["read", "bash", "edit", "write", "submit_candidates"]);
	let handler!: (event: { systemPrompt: string }) => Promise<{ systemPrompt: string }>;
	promptCwdExtension("/workspace")({ on: (_name: string, fn: typeof handler) => { handler = fn; } } as never);
	assert.deepEqual(await handler({ systemPrompt: "Instructions\nCurrent working directory: /host/session" }),
		{ systemPrompt: "Instructions\nCurrent working directory: /workspace" });
});

test("aligned continuation text is used for truncated and ordinary responses", async () => {
	for (const reason of ["length", "stop"]) {
		const prompts: string[] = [];
		const context = {
			config: { alignment: { nativeHistory: true, continuationText: "Continue with files" }, submissionContract: { toolName: "submit" } },
			history: { assertReady: () => {}, continueTurn: async (_reason: string, recover: unknown) => assert.equal(recover, undefined) },
			session: { messages: [{ role: "assistant", stopReason: reason }], prompt: async (message: string) => {
				prompts.push(message);
				if (prompts.length === 2) context.submissions.submission = true;
			} },
			submissions: { submission: false },
		};
		const prototype = PersistentProfileSession.prototype as unknown as { promptWithTimeout(message: string, limits: { wallTimeSeconds: number }): Promise<void> };
		await prototype.promptWithTimeout.call(context, "start", { wallTimeSeconds: 5 });
		assert.deepEqual(prompts, ["start", "Continue with files"]);
	}
});

test("soft deadline steers once at 80% wall time with submission tool name and cancels on early finish", async (t) => {
	t.mock.timers.enable({ apis: ["setTimeout"] });
	const steers: string[] = [];
	let finishPrompt!: () => void;
	const slowContext = {
		config: { submissionContract: { toolName: "submit_candidates" } },
		history: { assertReady: () => {}, continueTurn: async () => {}, fail: async () => {} },
		session: {
			messages: [{ role: "assistant", stopReason: "stop" }],
			steer: async (text: string) => { steers.push(text); },
			abort: async () => {},
			abortCompaction: () => {},
			prompt: () => new Promise<void>((resolve) => { finishPrompt = resolve; }),
		},
		submissions: { submission: false },
	};
	const prototype = PersistentProfileSession.prototype as unknown as { promptWithTimeout(message: string, limits: { wallTimeSeconds: number }): Promise<void> };
	const runPromise = prototype.promptWithTimeout.call(slowContext, "start", { wallTimeSeconds: 100 });
	t.mock.timers.tick(79_000);
	await setImmediate();
	assert.equal(steers.length, 0);
	t.mock.timers.tick(1_500);
	await setImmediate();
	assert.equal(steers.length, 1);
	assert.match(steers[0] ?? "", /TIME LIMIT WARNING/);
	assert.match(steers[0] ?? "", /submit_candidates/);
	slowContext.submissions.submission = true;
	finishPrompt();
	await runPromise;

	const earlySteers: string[] = [];
	const fastContext = {
		config: { submissionContract: { toolName: "submit_candidates" } },
		history: { assertReady: () => {}, continueTurn: async () => {} },
		session: {
			messages: [{ role: "assistant", stopReason: "stop" }],
			steer: async (text: string) => { earlySteers.push(text); },
			prompt: async () => { fastContext.submissions.submission = true; },
		},
		submissions: { submission: false },
	};
	await prototype.promptWithTimeout.call(fastContext, "start", { wallTimeSeconds: 100 });
	t.mock.timers.tick(90_000);
	await setImmediate();
	assert.equal(earlySteers.length, 0);
});

test("aligned agents file is written into the fork workspace", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-aligned-agents-"));
	try {
		const context = { workspace: root, resourceRoot: join(root, ".ldm-resources"),
			profile: { skillDirs: [] }, skillDirSha256: [], config: { alignment: { agentsGuestPath: "/workspace/AGENTS.md" } } };
		const prototype = PersistentProfileSession.prototype as unknown as { snapshotResources(agents: string): Promise<string[]> };
		await prototype.snapshotResources.call(context, "leaf instructions");
		assert.equal(await readFile(join(root, "AGENTS.md"), "utf8"), "leaf instructions");
		assert.equal(await readFile(join(root, ".ldm-resources/AGENTS.md"), "utf8"), "leaf instructions");
	} finally { await rm(root, { recursive: true, force: true }); }
});

test("aligned turn omits the tool budget message", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-aligned-budget-"));
	try {
		let message = "";
		const profile = Object.assign(Object.create(PersistentProfileSession.prototype), {
			profileRoot: join(root, "sessions/research"), profile: { profileId: "research" }, historyCursor: 0,
			config: { artifactRoot: root, limits: {}, alignment: { budgetMessage: false }, submissionContract: { toolName: "submit" } },
			session: { sessionManager: { getSessionId: () => "session" } },
			history: { begin: async () => {}, assertReady: () => {} },
			policy: { begin: async () => {}, budgetMessage: () => "budget", end: () => ({ toolCalls: {} }) },
			submissions: { begin: async () => {} },
			proxy: { beginTurn: async () => {}, endTurn: async () => ({ providerCalls: 0, artifactBytes: 0 }) },
			promptWithTimeout: async (value: string) => { message = value; throw new Error("stop"); },
		});
		await assert.rejects(profile.runTurn({ profileId: "research", turnId: "turn", inputDigest: "digest",
			historyFromSeq: 0, historyToSeq: 1, message: "Original message" }, async () => ({}), async () => true));
		assert.equal(message, "Original message");
	} finally { await rm(root, { recursive: true, force: true }); }
});

test("a failed parallel turn drains other sessions before recovery", async () => {
	const pool = new PiSessionPool({ baseUrl: "https://example.test", campaignId: "test" } as never, "test");
	const sessions = (pool as unknown as { sessions: Map<string, { runTurn: () => Promise<unknown> }> }).sessions;
	let first = true;
	const usage = { providerCalls: 3, toolCalls: { bash: 2 }, artifactBytes: 120 };
	let release!: () => void;
	const pending = new Promise<void>((resolve) => { release = resolve; });
	sessions.set("a", { runTurn: async () => {
		if (first) { first = false; throw new TurnExecutionError("provider 502", [{ profileId: "a", turnId: "a-1", usage }], true); }
		return { sessionId: "a" };
	} });
	const committed = { sessionId: "b", profileId: "b", turnId: "b-1", usage };
	sessions.set("b", { runTurn: async () => { await pending; return committed; } });
	const inputs = [{ profileId: "a", turnId: "a-1" }, { profileId: "b", turnId: "b-1" }] as never;
	const validate = async () => ({} as never);
	const authorize = async () => true;
	let settled = false;
	const failed = pool.runTurns(inputs, validate, authorize).finally(() => { settled = true; });
	const assertion = assert.rejects(failed, (error: unknown) => {
		assert.ok(error instanceof TurnExecutionError);
		assert.match(error.message, /provider 502/);
		assert.equal(error.retryable, true);
		assert.deepEqual(error.turnUsage, [
			{ profileId: "a", turnId: "a-1", usage }, { profileId: "b", turnId: "b-1", usage },
		]);
		return true;
	});
	await setImmediate();
	assert.equal(settled, false);
	release();
	await assertion;
	assert.deepEqual(await pool.runTurns(inputs, validate, authorize), [{ sessionId: "a" }, committed]);
});

test("partial-turn continuation keeps history and classifies execution failures", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-failed-turn-"));
	try {
		const messages: string[] = [];
		const failures = [
			"provider response failed: server_error: An error occurred while processing your request.",
			"provider response failed: internal_server_error: Try again later.",
			"provider response failed: overloaded_error: Try again later.",
			"provider response failed: rate_limit_exceeded: Slow down.",
			"provider response failed: request_timeout: Try again later.",
			"provider response failed: terminated",
			"session wall-time limit reached: 1800s",
			"provider response failed: 401 unauthorized",
			"provider response failed: insufficient_quota: Check billing.",
		];
		const profile = Object.assign(Object.create(PersistentProfileSession.prototype), {
			history: new HistoryController(),
			profileRoot: join(root, "sessions/research"),
			profile: { profileId: "research" }, config: { artifactRoot: root, limits: {}, submissionContract: { toolName: "submit_candidates" } },
			session: { sessionManager: { getSessionId: () => "session-1" } }, historyCursor: 0,
			policy: { begin: async () => {}, budgetMessage: () => "", end: () => ({ toolCalls: { bash: 2 } }) },
			submissions: { begin: async () => {} },
			proxy: { beginTurn: async () => {}, endTurn: async () => ({ providerCalls: 3, artifactBytes: 120 }) },
			promptWithTimeout: async (message: string) => {
				messages.push(message);
				throw new Error(failures[messages.length - 1]);
			},
		});
		await assert.rejects(profile.runTurn({
			profileId: "research", turnId: "turn-1", inputDigest: "digest", historyFromSeq: 0, historyToSeq: 1, message: "ORIGINAL_HISTORY",
		}, async () => ({}), async () => true), (error: unknown) => {
			assert.ok(error instanceof TurnExecutionError);
			assert.equal(error.retryable, true);
			assert.deepEqual(error.turnUsage, [{ profileId: "research", turnId: "turn-1",
				usage: { providerCalls: 3, toolCalls: { bash: 2 }, artifactBytes: 120 } }]);
			return true;
		});
		for (let index = 1; index < failures.length; index += 1) {
			await assert.rejects(profile.runTurn({
				profileId: "research", turnId: "turn-1", inputDigest: "digest", historyFromSeq: 0, historyToSeq: 1, message: "ORIGINAL_HISTORY",
			}, async () => ({}), async () => true), (error: unknown) => {
				assert.ok(error instanceof TurnExecutionError);
				assert.equal(error.retryable, index < failures.length - 3, failures[index]);
				return true;
			});
		}
		assert.match(messages[0]!, /ORIGINAL_HISTORY/);
		assert.doesNotMatch(messages[1]!, /ORIGINAL_HISTORY/);
		assert.match(messages[1]!, /Continue the interrupted turn.*Tool budgets have not reset/);
		assert.equal(profile.historyCursor, 0);
		await assert.rejects(readFile(join(root, "turns/turn-1/turn_committed.json")), { code: "ENOENT" });
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("a fatal failure is not masked by another session's recoverable failure", async () => {
	const pool = new PiSessionPool({ baseUrl: "https://example.test", campaignId: "test" } as never, "test");
	const sessions = (pool as unknown as { sessions: Map<string, { runTurn: () => Promise<unknown> }> }).sessions;
	sessions.set("a", { runTurn: async () => { throw new TurnExecutionError("timeout", [], true); } });
	sessions.set("b", { runTurn: async () => { throw new Error("digest mismatch"); } });
	await assert.rejects(pool.runTurns([{ profileId: "a" }, { profileId: "b" }] as never, async () => ({} as never), async () => true),
		(error: unknown) => error instanceof TurnExecutionError && !error.retryable && error.message.includes("digest mismatch"));
});

test("wall-time cancellation drains the current prompt without starting another request", async () => {
	let release!: () => void;
	const pending = new Promise<void>((resolve) => { release = resolve; });
	let requests = 0;
	let aborted = false;
	let compactionAborted = false;
	const context = {
		history: { assertReady: () => {}, fail: async () => {} },
		session: {
			messages: [],
			prompt: async () => { requests += 1; await pending; },
			abortCompaction: () => { compactionAborted = true; release(); },
			abort: async () => { aborted = true; await pending; },
		},
		submissions: { submission: undefined },
	};
	const prototype = PersistentProfileSession.prototype as unknown as {
		promptWithTimeout(message: string, limits: { wallTimeSeconds: number }): Promise<void>;
	};
	await assert.rejects(
		prototype.promptWithTimeout.call(context, "research", { wallTimeSeconds: 0.01 }),
		/wall-time limit/,
	);
	await setImmediate();
	assert.equal(aborted, true);
	assert.equal(compactionAborted, true);
	assert.equal(requests, 1);
});

test("native history records a wall-time failure without blocking the session", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-native-timeout-"));
	try {
		const manager = SessionManager.create(root, join(root, "sessions"));
		const history = new HistoryController(true);
		await history.begin(root, manager);
		let release!: () => void;
		const pending = new Promise<void>((resolve) => { release = resolve; });
		const context = {
			history,
			session: {
				messages: [],
				prompt: async () => { await pending; },
				abortCompaction: () => { release(); },
				abort: async () => { await pending; },
			},
			submissions: { submission: undefined },
		};
		const prototype = PersistentProfileSession.prototype as unknown as {
			promptWithTimeout(message: string, limits: { wallTimeSeconds: number }): Promise<void>;
		};
		await assert.rejects(prototype.promptWithTimeout.call(context, "research", { wallTimeSeconds: 0.01 }), /wall-time limit/);
		const state = JSON.parse(await readFile(join(root, "history-recovery.json"), "utf8"));
		assert.match(state.failure.message, /wall-time limit/i);
		assert.equal(state.failure.compactionId, null);
		history.assertReady();
		await new HistoryController(true).begin(root, manager);
	} finally { await rm(root, { recursive: true, force: true }); }
});

test("compaction failures are terminal even when their text contains a retryable provider code", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-history-failure-"));
	try {
		let upstreamCalls = 0;
		const history = new HistoryController();
		const manager = { getSessionId: () => "session-1", getBranch: () => [] };
		const profile = Object.assign(Object.create(PersistentProfileSession.prototype), {
			profileRoot: join(root, "sessions/research"), history,
			profile: { profileId: "research" }, historyCursor: 0,
			config: { artifactRoot: root, limits: {}, submissionContract: { toolName: "submit_candidates" } },
			session: { sessionManager: manager },
			policy: { begin: async () => {}, budgetMessage: () => "", end: () => ({ toolCalls: {} }) },
			submissions: { begin: async () => {} },
			proxy: { beginTurn: async () => {}, endTurn: async () => ({ providerCalls: upstreamCalls, artifactBytes: 0 }) },
			promptWithTimeout: async () => {
				upstreamCalls += 1;
				await history.fail("Compaction failed: context_length_exceeded 502");
				history.assertReady();
			},
		});
		const turn = { profileId: "research", turnId: "turn", inputDigest: "digest", historyFromSeq: 0, historyToSeq: 1, message: "research" };
		for (let i = 0; i < 2; i += 1) {
			await assert.rejects(profile.runTurn(turn, async () => ({}), async () => true),
				(error: unknown) => error instanceof TurnExecutionError && !error.retryable);
		}
		assert.equal(upstreamCalls, 1, "same failed history must not be sent again after resume");
	} finally { await rm(root, { recursive: true, force: true }); }
});

test("failed native compaction of a length stop never receives another submission nudge", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-history-length-"));
	try {
		const history = new HistoryController();
		await history.begin(root, { getBranch: () => [] } as never);
		let calls = 0;
		const context = {
			history, config: { submissionContract: { toolName: "submit_candidates" } },
			session: { messages: [{ role: "assistant", stopReason: "length", timestamp: Date.now() }], prompt: async () => { calls += 1; }, compact: async () => { throw new Error("summary failed"); } },
			submissions: { submission: undefined },
		};
		const prototype = PersistentProfileSession.prototype as unknown as {
			promptWithTimeout(message: string, limits: { wallTimeSeconds: number }): Promise<void>;
		};
		await assert.rejects(prototype.promptWithTimeout.call(context, "research", { wallTimeSeconds: 2 }), HistoryRecoveryError);
		assert.equal(calls, 1);
	} finally { await rm(root, { recursive: true, force: true }); }
});


test("a length stop after successful native compaction gets one bounded continuation", async () => {
 const root = await mkdtemp(join(tmpdir(), "ldm-compacted-length-"));
 try {
  const manager = SessionManager.create(root, join(root,"sessions"));
  const timestamp = Date.now()-1000;
  manager.appendMessage({role:"user",content:"research",timestamp});
  manager.appendCompaction("Preserved work", manager.getLeafId()!, 100);
  const history = new HistoryController();await history.begin(root,manager);
  let calls=0;const submissions:{submission:unknown}={submission:undefined};
  const context={history,config:{submissionContract:{toolName:"submit_candidates"}},submissions,
   session:{messages:[{role:"assistant",stopReason:"length",timestamp}],
    compact:async()=>{throw new Error("Must reuse completed native compaction");},
    prompt:async(message:string)=>{calls++;if(calls===2){assert.match(message,/output-token budget/);submissions.submission={accepted:true};}}}};
  const prototype=PersistentProfileSession.prototype as unknown as {promptWithTimeout(message:string,limits:{wallTimeSeconds:number}):Promise<void>};
  await prototype.promptWithTimeout.call(context,"research",{wallTimeSeconds:2});
  assert.equal(calls,2);assert.equal(JSON.parse(await readFile(join(root,"history-recovery.json"),"utf8")).continuations,1);
 } finally {await rm(root,{recursive:true,force:true});}
});

test("provider model entry uses supplied settings and preserves identity", () => {
	const piModel = { reasoning: false, input: ["text"], contextWindow: 200000, maxTokens: 8192, compat: { supportsTools: true } };
	assert.deepEqual(sessionModelEntry({ model: "claude-test", piModel }, 131072), {
		id: "claude-test", name: "claude-test", ...piModel,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	});
});

function makeSubmission(turnId: string) {
	const submission = { brief: "done" };
	const submissionJson = JSON.stringify({ artifacts: [], submission });
	const submissionDigest = createHash("sha256").update(submissionJson).digest("hex");
	return {
		submissionStatus: "accepted" as const,
		submissionId: `${turnId}-submission-1`,
		submissionJson,
		submissionDigest,
		submission,
		submittedArtifacts: [],
		validationErrors: [],
	};
}

test("remote turn order runs open -> prompt -> sync -> tool_backend.json -> turn_committed.json and replay sends zero RPCs", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-turn-order-"));
	try {
		const events: string[] = [];
		const commitPath = join(root, "turns", "turn-1", "turn_committed.json");
		const terminal = makeSubmission("turn-1");
		const profile = Object.assign(Object.create(PersistentProfileSession.prototype), {
			profileRoot: join(root, "sessions", "research_01"),
			profile: { profileId: "research_01" },
			historyCursor: 0,
			config: {
				artifactRoot: root,
				toolBackend: "remote",
				limits: {},
				alignment: { budgetMessage: false },
				submissionContract: { toolName: "submit_research" },
			},
			session: {
				messages: [],
				sessionManager: { getSessionId: () => "session-1", getSessionFile: () => undefined },
			},
			history: { begin: async () => {}, assertReady: () => {} },
			policy: { begin: async () => {}, budgetMessage: () => "", end: () => ({ toolCalls: {}, toolBudget: {} }) },
			submissions: {
				submission: undefined as unknown,
				begin: async () => { profile.submissions.submission = undefined; },
			},
			proxy: {
				beginTurn: async () => {},
				endTurn: async () => ({ providerCalls: 1, artifactBytes: 10 }),
				recoveredTurnSummary: async () => ({ providerCalls: 1, artifactBytes: 10 }),
			},
			backend: {
				open: async (turnId: string) => {
					events.push(`open:${turnId}`);
					return { sandbox_id: "sb-1" };
				},
				sync: async () => {
					events.push("sync");
					// turn_committed.json must NOT exist yet while sync is running.
					await assert.rejects(readFile(commitPath), { code: "ENOENT" });
					return { files: 3, bytes: 128, skipped: [] };
				},
			},
			promptWithTimeout: async () => {
				events.push("prompt");
				profile.submissions.submission = terminal;
			},
		});
		const turn = {
			profileId: "research_01",
			turnId: "turn-1",
			roundIndex: 0,
			historyFromSeq: 0,
			historyToSeq: 1,
			historyDigest: "a".repeat(64),
			inputDigest: "b".repeat(64),
			message: "start",
			forbiddenQueryTerms: [],
		};
		const committed = await profile.runTurn(turn, async () => ({ decision: "accept", errors: [] }), async () => true);
		assert.equal(committed.replayed, false);
		assert.deepEqual(events, ["open:turn-1", "prompt", "sync"]);
		const backendState = JSON.parse(await readFile(join(root, "sessions/research_01/turns/turn-1/tool_backend.json"), "utf8"));
		assert.equal(backendState.synced, true);
		assert.equal(backendState.sandbox_id, "sb-1");
		assert.deepEqual(backendState.sync, { files: 3, bytes: 128, skipped: [] });
		const committedDisk = JSON.parse(await readFile(commitPath, "utf8"));
		assert.equal(committedDisk.turnId, "turn-1");

		// Replay turn must perform zero open/sync/prompt calls.
		events.length = 0;
		const replayed = await profile.runTurn(turn, async () => ({ decision: "accept", errors: [] }), async () => true);
		assert.equal(replayed.replayed, true);
		assert.deepEqual(events, []);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("failed turn still syncs and sync failure blocks turn_committed.json and recovery commit", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-sync-failure-"));
	try {
		const turn = {
			profileId: "research_01",
			turnId: "turn-fail",
			roundIndex: 0,
			historyFromSeq: 0,
			historyToSeq: 1,
			historyDigest: "a".repeat(64),
			inputDigest: "b".repeat(64),
			message: "start",
			forbiddenQueryTerms: [],
		};
		const commitPath = join(root, "turns", "turn-fail", "turn_committed.json");
		const turnRoot = join(root, "sessions", "research_01", "turns", "turn-fail");
		const terminal = makeSubmission("turn-fail");
		let persistSubmission!: (value: unknown) => Promise<void>;

		// 1) Prompt succeeds and persists submission.json, then sync() throws.
		const profile = Object.assign(Object.create(PersistentProfileSession.prototype), {
			profileRoot: join(root, "sessions", "research_01"),
			profile: { profileId: "research_01" },
			historyCursor: 0,
			config: {
				artifactRoot: root,
				toolBackend: "remote",
				limits: {},
				alignment: { budgetMessage: false },
				submissionContract: { toolName: "submit_research" },
			},
			session: {
				messages: [],
				sessionManager: { getSessionId: () => "session-1", getSessionFile: () => undefined },
			},
			history: { begin: async () => {}, assertReady: () => {} },
			policy: {
				begin: async () => {},
				budgetMessage: () => "",
				snapshot: () => ({ toolCalls: { bash: 1 }, toolBudget: {} }),
				end: () => ({ toolCalls: { bash: 1 }, toolBudget: {} }),
			},
			submissions: {
				submission: undefined as unknown,
				begin: async (_p: string, _t: string, _r: string, persist: (value: unknown) => Promise<void>) => {
					persistSubmission = persist;
				},
			},
			proxy: {
				beginTurn: async () => {},
				endTurn: async () => ({ providerCalls: 1, artifactBytes: 20 }),
				recoveredTurnSummary: async () => ({ providerCalls: 1, artifactBytes: 20 }),
			},
			backend: {
				open: async () => ({ sandbox_id: "sb-gone" }),
				sync: async () => { throw new Error("sandbox_gone during sync"); },
			},
			promptWithTimeout: async () => {
				await persistSubmission(terminal);
				profile.submissions.submission = terminal;
			},
		});

		await assert.rejects(
			profile.runTurn(turn, async () => ({ decision: "accept", errors: [] }), async () => true),
			(error: unknown) => error instanceof TurnExecutionError
				&& error.retryable === false
				&& error.message.includes("sandbox_gone during sync"),
		);
		await assert.rejects(readFile(commitPath), { code: "ENOENT" });
		const state = JSON.parse(await readFile(join(turnRoot, "tool_backend.json"), "utf8"));
		assert.equal(state.synced, false);
		assert.match(state.error, /sandbox_gone during sync/);

		// 2) Recovery call with submission.json present MUST NOT commit the unsynced workspace.
		await assert.rejects(
			profile.runTurn(turn, async () => ({ decision: "accept", errors: [] }), async () => true),
			(error: unknown) => error instanceof TurnExecutionError
				&& error.retryable === false
				&& error.message.includes("cannot commit recovered submission"),
		);
		await assert.rejects(readFile(commitPath), { code: "ENOENT" });

		// 3) Failed model prompt still invokes sync() in finally.
		let syncedOnFailure = false;
		const failingTurn = { ...turn, turnId: "turn-model-err" };
		profile.backend = {
			open: async () => ({ sandbox_id: "sb-ok" }),
			sync: async () => { syncedOnFailure = true; return { files: 1, bytes: 5, skipped: [] }; },
		};
		profile.promptWithTimeout = async () => { throw new Error("model gave up"); };
		await assert.rejects(
			profile.runTurn(failingTurn, async () => ({ decision: "accept", errors: [] }), async () => true),
			/model gave up/,
		);
		assert.equal(syncedOnFailure, true);
		const failState = JSON.parse(await readFile(join(root, "sessions/research_01/turns/turn-model-err/tool_backend.json"), "utf8"));
		assert.equal(failState.synced, true);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("remote recovery refuses to commit when tool_backend.json is absent but commits when synced=true", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-recovery-guard-"));
	try {
		const turn = {
			profileId: "research_01",
			turnId: "turn-crash",
			roundIndex: 0,
			historyFromSeq: 0,
			historyToSeq: 1,
			historyDigest: "a".repeat(64),
			inputDigest: "b".repeat(64),
			message: "start",
			forbiddenQueryTerms: [],
		};
		const turnRoot = join(root, "sessions", "research_01", "turns", "turn-crash");
		const terminal = makeSubmission("turn-crash");
		await mkdir(turnRoot, { recursive: true });
		await writeFile(join(turnRoot, "submission.json"), JSON.stringify({
			submission: terminal,
			toolUsage: { toolCalls: {}, toolBudget: {} },
		}));

		const makeProfile = () => Object.assign(Object.create(PersistentProfileSession.prototype), {
			profileRoot: join(root, "sessions", "research_01"),
			profile: { profileId: "research_01" },
			historyCursor: 0,
			config: {
				artifactRoot: root,
				toolBackend: "remote",
				limits: {},
				submissionContract: { toolName: "submit_research" },
			},
			session: {
				messages: [],
				sessionManager: { getSessionId: () => "session-1", getSessionFile: () => undefined },
			},
			proxy: { recoveredTurnSummary: async () => ({ providerCalls: 1, artifactBytes: 0 }) },
		});

		// Without tool_backend.json, remote recovery refuses to commit and records synced=false.
		await assert.rejects(
			makeProfile().runTurn(turn, async () => ({ decision: "accept", errors: [] }), async () => true),
			(error: unknown) => error instanceof TurnExecutionError && !error.retryable,
		);
		const recorded = JSON.parse(await readFile(join(turnRoot, "tool_backend.json"), "utf8"));
		assert.equal(recorded.synced, false);

		// When tool_backend.json has synced=true (crash between sync and commit), recovery commits cleanly.
		await writeFile(join(turnRoot, "tool_backend.json"), JSON.stringify({ synced: true, sync: { files: 1, bytes: 1, skipped: [] } }));
		const committed = await makeProfile().runTurn(turn, async () => ({ decision: "accept", errors: [] }), async () => true);
		assert.equal(committed.replayed, true);
		assert.equal(committed.submissionStatus, "accepted");
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("same-turn retry invalidates prior synced=true and requires matching attemptId before recovery commit", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-retry-attempt-"));
	try {
		const turn = {
			profileId: "research_01",
			turnId: "turn-retry",
			roundIndex: 0,
			historyFromSeq: 0,
			historyToSeq: 1,
			historyDigest: "a".repeat(64),
			inputDigest: "b".repeat(64),
			message: "start",
			forbiddenQueryTerms: [],
		};
		const turnRoot = join(root, "sessions", "research_01", "turns", "turn-retry");
		const commitPath = join(root, "turns", "turn-retry", "turn_committed.json");
		const backendPath = join(turnRoot, "tool_backend.json");
		const submissionPath = join(turnRoot, "submission.json");
		const terminal = makeSubmission("turn-retry");
		let persistSubmission!: (value: unknown) => Promise<void>;

		// Attempt 1: provider hits 503 with no submission; sync succeeds and writes synced=true with attemptId A1.
		const attempt1 = Object.assign(Object.create(PersistentProfileSession.prototype), {
			profileRoot: join(root, "sessions", "research_01"),
			profile: { profileId: "research_01" },
			historyCursor: 0,
			config: {
				artifactRoot: root,
				toolBackend: "remote",
				limits: {},
				alignment: { budgetMessage: false },
				submissionContract: { toolName: "submit_research" },
			},
			session: {
				messages: [],
				sessionManager: { getSessionId: () => "session-1", getSessionFile: () => undefined },
			},
			history: { begin: async () => {}, assertReady: () => {} },
			policy: {
				begin: async () => {},
				budgetMessage: () => "",
				snapshot: () => ({ toolCalls: {}, toolBudget: {} }),
				end: () => ({ toolCalls: {}, toolBudget: {} }),
			},
			submissions: {
				submission: undefined as unknown,
				begin: async (_p: string, _t: string, _r: string, persist: (value: unknown) => Promise<void>) => {
					persistSubmission = persist;
				},
			},
			proxy: {
				beginTurn: async () => {},
				endTurn: async () => ({ providerCalls: 1, artifactBytes: 10 }),
				recoveredTurnSummary: async () => ({ providerCalls: 2, artifactBytes: 20 }),
			},
			backend: {
				open: async () => ({ sandbox_id: "sb-1" }),
				sync: async () => ({ files: 1, bytes: 10, skipped: [] }),
			},
			promptWithTimeout: async () => {
				throw new Error("provider response failed: 503 service unavailable");
			},
		});

		await assert.rejects(
			attempt1.runTurn(turn, async () => ({ decision: "accept", errors: [] }), async () => true),
			(error: unknown) => error instanceof TurnExecutionError && error.retryable === true,
		);
		const afterAttempt1 = JSON.parse(await readFile(backendPath, "utf8"));
		assert.equal(afterAttempt1.synced, true);
		assert.equal(typeof afterAttempt1.attemptId, "string");
		const attemptId1: string = afterAttempt1.attemptId;

		// Attempt 2: resets tool_backend.json to synced=false with new attemptId A2 BEFORE open(),
		// writes submission.json (carrying A2), then fails before completing sync.
		let stateBeforeOpen: Record<string, unknown> | undefined;
		attempt1.backend = {
			open: async () => {
				stateBeforeOpen = JSON.parse(await readFile(backendPath, "utf8"));
				return { sandbox_id: "sb-2" };
			},
			sync: async () => {
				throw new Error("interrupted during second sync");
			},
		};
		attempt1.promptWithTimeout = async () => {
			await persistSubmission(terminal);
			attempt1.submissions.submission = terminal;
		};
		await assert.rejects(
			attempt1.runTurn(turn, async () => ({ decision: "accept", errors: [] }), async () => true),
			(error: unknown) => error instanceof TurnExecutionError && error.retryable === false,
		);
		assert.equal(stateBeforeOpen?.synced, false);
		assert.equal(typeof stateBeforeOpen?.attemptId, "string");
		assert.notEqual(stateBeforeOpen?.attemptId, attemptId1);

		const savedSub = JSON.parse(await readFile(submissionPath, "utf8"));
		assert.equal(savedSub.attemptId, stateBeforeOpen?.attemptId);
		await assert.rejects(readFile(commitPath), { code: "ENOENT" });

		// Recovery branch MUST refuse to commit when tool_backend.json has synced=false.
		await assert.rejects(
			attempt1.runTurn(turn, async () => ({ decision: "accept", errors: [] }), async () => true),
			(error: unknown) => error instanceof TurnExecutionError && !error.retryable,
		);
		await assert.rejects(readFile(commitPath), { code: "ENOENT" });

		// Even if stale synced=true from attemptId1 were on disk, attemptId mismatch MUST block recovery commit.
		await writeFile(backendPath, JSON.stringify(afterAttempt1));
		await assert.rejects(
			attempt1.runTurn(turn, async () => ({ decision: "accept", errors: [] }), async () => true),
			(error: unknown) => error instanceof TurnExecutionError
				&& !error.retryable
				&& error.message.includes("does not match submission attempt"),
		);
		await assert.rejects(readFile(commitPath), { code: "ENOENT" });
		const rewrittenState = JSON.parse(await readFile(backendPath, "utf8"));
		assert.equal(rewrittenState.synced, false);
		assert.equal(rewrittenState.attemptId, savedSub.attemptId);

		// Once tool_backend.json matches savedSub.attemptId with synced=true, recovery commits cleanly.
		await writeFile(backendPath, JSON.stringify({
			attemptId: savedSub.attemptId,
			synced: true,
			sync: { files: 2, bytes: 20, skipped: [] },
		}));
		const committed = await attempt1.runTurn(turn, async () => ({ decision: "accept", errors: [] }), async () => true);
		assert.equal(committed.replayed, true);
		assert.equal(committed.submissionStatus, "accepted");
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("initialization identity ignores ephemeral baseUrl across controller restarts but pins model config", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-init-baseurl-"));
	try {
		const baseConfig = {
			type: "initialize",
			requestId: "req-1",
			protocolVersion: "1",
			campaignId: "camp-1",
			artifactRoot: root,
			baseUrl: "http://frp-1.example:18900/k/tok1/r/camp-1",
			model: "deepseek-reasoner",
			thinking: "high",
			seed: 0,
		} as never;
		const digest = await pinInitialization(root, { configuration: initializationConfiguration(baseConfig) });
		// Resuming on a replacement controller sandbox changes requestId, artifactRoot, and baseUrl.
		const resumed = {
			...(baseConfig as Record<string, unknown>),
			requestId: "req-2",
			artifactRoot: join(root, "other-path"),
			baseUrl: "http://frp-2.example:29999/k/tok2/r/camp-1",
		} as never;
		assert.equal(await pinInitialization(root, { configuration: initializationConfiguration(resumed) }), digest);
		// Changing model or thinking must still be rejected.
		await assert.rejects(
			pinInitialization(root, { configuration: initializationConfiguration({ ...(resumed as Record<string, unknown>), model: "other-model" } as never) }),
			/identity changed/,
		);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});
