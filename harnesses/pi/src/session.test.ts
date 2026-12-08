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
import { fileURLToPath } from "node:url";
import { PiSessionPool, PersistentProfileSession, sessionTools, sessionModelSettings, sessionModelEntry } from "./session.js";
import { promptCwdExtension } from "./prompt-cwd.js";
import { TurnExecutionError, type InitializeFrame, type ToolExecutor } from "./protocol.js";
import { canonicalSha256, sha256 } from "./trace.js";
import { directorySha256 } from "./session-store.js";
import { HistoryController, HistoryRecoveryError } from "./history.js";
import { ContextPressureController } from "./context-pressure.js";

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
	assert.deepEqual(sessionModelEntry({ model: "custom-model", piModel }, 131072), {
		id: "custom-model", name: "custom-model", ...piModel,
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

		// Even if stale synced=true from attemptId1 were on disk, attemptId mismatch MUST block recovery commit
		// AND preserve attemptId1 so a consecutive recovery retry cannot sync attemptId1's sandbox as attemptId2.
		await writeFile(backendPath, JSON.stringify(afterAttempt1));
		let mismatchSyncCalled = false;
		let mismatchReleaseCalled = false;
		attempt1.backend = {
			open: async () => ({ sandbox_id: "sb-should-not-open" }),
			sync: async () => {
				mismatchSyncCalled = true;
				return { files: 1, bytes: 10, skipped: [] };
			},
			release: async () => {
				mismatchReleaseCalled = true;
				return { released: true };
			},
		};
		for (let recoveryAttempt = 0; recoveryAttempt < 2; recoveryAttempt += 1) {
			await assert.rejects(
				attempt1.runTurn(turn, async () => ({ decision: "accept", errors: [] }), async () => true),
				(error: unknown) => error instanceof TurnExecutionError
					&& !error.retryable
					&& error.message.includes("does not match submission attempt"),
			);
			await assert.rejects(readFile(commitPath), { code: "ENOENT" });
			const rewrittenState = JSON.parse(await readFile(backendPath, "utf8"));
			assert.equal(rewrittenState.synced, false);
			assert.equal(rewrittenState.attemptId, attemptId1);
		}
		assert.equal(mismatchSyncCalled, false, "mismatched attempt must never trigger sync");
		assert.equal(mismatchReleaseCalled, false, "mismatched attempt must never trigger release");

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

test("remote turn releases after turn_committed.json, tolerates release failure, skips release on sync failure, and recovers via resumeSandboxId", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-release-recovery-"));
	try {
		const turn = {
			profileId: "research_01",
			turnId: "turn-resync",
			roundIndex: 0,
			historyFromSeq: 0,
			historyToSeq: 1,
			historyDigest: "a".repeat(64),
			inputDigest: "b".repeat(64),
			message: "start",
			forbiddenQueryTerms: [],
		};
		const commitPath = join(root, "turns", "turn-resync", "turn_committed.json");
		const turnRoot = join(root, "sessions", "research_01", "turns", "turn-resync");
		const backendPath = join(turnRoot, "tool_backend.json");
		const terminal = makeSubmission("turn-resync");
		let persistSubmission!: (value: unknown) => Promise<void>;
		const events: string[] = [];
		let failSync = true;
		let openSandboxIdDuringPrompt: string | undefined;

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
				open: async (turnId: string) => {
					events.push(`open:${turnId}`);
					return { sandboxId: "sb-keep-42" };
				},
				sync: async (turnId?: string, resumeSandboxId?: string) => {
					events.push(`sync:${turnId ?? ""}:${resumeSandboxId ?? ""}`);
					if (failSync) throw new Error("transient sync timeout");
					return { files: 2, bytes: 64, skipped: [] };
				},
				release: async (turnId?: string) => {
					// turn_committed.json MUST already exist before release runs for committed turns!
					const committedDisk = JSON.parse(await readFile(commitPath, "utf8"));
					assert.equal(committedDisk.turnId, "turn-resync");
					events.push(`release:${turnId ?? ""}`);
					return { released: true };
				},
			},
			promptWithTimeout: async () => {
				const midState = JSON.parse(await readFile(backendPath, "utf8"));
				openSandboxIdDuringPrompt = midState.sandboxId;
				assert.equal(midState.synced, false);
				await persistSubmission(terminal);
				profile.submissions.submission = terminal;
			},
		});

		// 1) Initial attempt: sync fails -> throws infra_error, preserves sandboxId, NEVER calls release.
		await assert.rejects(
			profile.runTurn(turn, async () => ({ decision: "accept", errors: [] }), async () => true),
			(error: unknown) => error instanceof TurnExecutionError
				&& error.retryable === false
				&& error.code === "infra_error"
				&& error.message.includes("transient sync timeout"),
		);
		assert.equal(openSandboxIdDuringPrompt, "sb-keep-42");
		assert.deepEqual(events, ["open:turn-resync", "sync:turn-resync:"]);
		const afterSyncFail = JSON.parse(await readFile(backendPath, "utf8"));
		assert.equal(afterSyncFail.synced, false);
		assert.equal(afterSyncFail.sandboxId, "sb-keep-42");
		await assert.rejects(readFile(commitPath), { code: "ENOENT" });

		// 2) Recovery attempt while sync still fails -> throws infra_error, still NEVER calls release.
		await assert.rejects(
			profile.runTurn(turn, async () => ({ decision: "accept", errors: [] }), async () => true),
			(error: unknown) => error instanceof TurnExecutionError
				&& error.retryable === false
				&& error.code === "infra_error"
				&& error.message.includes("transient sync timeout"),
		);
		assert.deepEqual(events, ["open:turn-resync", "sync:turn-resync:", "sync:turn-resync:sb-keep-42"]);

		// 3) Recovery attempt when sync succeeds -> updates tool_backend.json, commits, THEN calls release.
		failSync = false;
		const recovered = await profile.runTurn(turn, async () => ({ decision: "accept", errors: [] }), async () => true);
		assert.equal(recovered.replayed, true);
		assert.equal(recovered.submissionStatus, "accepted");
		assert.deepEqual(events, [
			"open:turn-resync",
			"sync:turn-resync:",
			"sync:turn-resync:sb-keep-42",
			"sync:turn-resync:sb-keep-42",
			"release:turn-resync",
		]);
		const afterRecovery = JSON.parse(await readFile(backendPath, "utf8"));
		assert.equal(afterRecovery.synced, true);
		assert.equal(afterRecovery.sandboxId, "sb-keep-42");
		assert.equal("error" in afterRecovery, false);

		// 4) Best-effort release: release throwing after commit does NOT fail the committed turn.
		const turn2 = { ...turn, turnId: "turn-release-err", roundIndex: 1, historyFromSeq: 1, historyToSeq: 2 };
		const terminal2 = makeSubmission("turn-release-err");
		let releaseAttempted = false;
		profile.backend = {
			open: async () => ({ sandboxId: "sb-2" }),
			sync: async () => ({ files: 1, bytes: 4, skipped: [] }),
			release: async () => {
				releaseAttempted = true;
				throw new Error("sandbox already vanished");
			},
		};
		profile.promptWithTimeout = async () => {
			await persistSubmission(terminal2);
			profile.submissions.submission = terminal2;
		};
		const committed2 = await profile.runTurn(turn2, async () => ({ decision: "accept", errors: [] }), async () => true);
		assert.equal(committed2.turnId, "turn-release-err");
		assert.equal(releaseAttempted, true);

		// 5) Failed turn with successful sync still calls release, and open failure throws infra_error without release.
		const turn3 = { ...turn, turnId: "turn-model-fail", roundIndex: 2, historyFromSeq: 2, historyToSeq: 3 };
		const releasedTurns: string[] = [];
		profile.backend = {
			open: async () => ({ sandboxId: "sb-3" }),
			sync: async () => ({ files: 0, bytes: 0, skipped: [] }),
			release: async (tid?: string) => { releasedTurns.push(tid ?? ""); return { released: true }; },
		};
		profile.promptWithTimeout = async () => { throw new Error("provider response failed: 401 unauthorized"); };
		await assert.rejects(
			profile.runTurn(turn3, async () => ({ decision: "accept", errors: [] }), async () => true),
			(error: unknown) => error instanceof TurnExecutionError
				&& error.code === undefined
				&& !error.retryable,
		);
		assert.deepEqual(releasedTurns, ["turn-model-fail"]);

		const turn4 = { ...turn, turnId: "turn-open-fail", roundIndex: 2, historyFromSeq: 2, historyToSeq: 3 };
		profile.backend = {
			open: async () => { throw new Error("quota exceeded creating sandbox"); },
			sync: async () => { assert.fail("sync must not run after open failure"); },
			release: async () => { assert.fail("release must not run after open failure"); },
		};
		await assert.rejects(
			profile.runTurn(turn4, async () => ({ decision: "accept", errors: [] }), async () => true),
			(error: unknown) => error instanceof TurnExecutionError
				&& error.code === "infra_error"
				&& !error.retryable,
		);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("PiSessionPool.runTurns propagates infra_error code across parallel profiles", async () => {
	const pool = new PiSessionPool({ baseUrl: "https://example.test", campaignId: "test" } as never, "test");
	const sessions = (pool as unknown as { sessions: Map<string, { runTurn: () => Promise<unknown> }> }).sessions;
	sessions.set("a", { runTurn: async () => { throw new TurnExecutionError("provider 503", [], true); } });
	sessions.set("b", { runTurn: async () => { throw new TurnExecutionError("tool backend open failed", [], false, "infra_error"); } });
	await assert.rejects(
		pool.runTurns([{ profileId: "a" }, { profileId: "b" }] as never, async () => ({} as never), async () => true),
		(error: unknown) => error instanceof TurnExecutionError
			&& !error.retryable
			&& error.code === "infra_error"
			&& error.message.includes("tool backend open failed"),
	);
});

test("ContextPressureController triggers onArchived callback and retains original messages when sync fails", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-context-archive-hook-"));
	try {
		const bigBody = "# Paper\n" + "Detailed experimental findings.\n".repeat(600);
		const msg = {
			role: "toolResult" as const,
			toolName: "web_fetch",
			toolCallId: "f1",
			content: [{ type: "text" as const, text: bigBody }],
			isError: false,
			timestamp: 2,
		};
		const userMsg = { role: "user" as const, content: "Inspect paper", timestamp: 1 };
		const ctx = {
			model: { provider: "test", id: "model", contextWindow: 1000 },
			getSystemPrompt: () => "system",
		};

		// 1) Successful onArchived hook projects the receipt after syncing.
		let syncCalls = 0;
		const okController = new ContextPressureController(join(root, "ok"), 100, async () => { syncCalls += 1; });
		const okHandlers = new Map<string, (...args: any[]) => Promise<any>>();
		okController.createExtension(() => [userMsg, msg])({
			on: (name: string, handler: (...args: any[]) => Promise<any>) => okHandlers.set(name, handler),
			appendEntry: () => {},
			getActiveTools: () => [],
			getAllTools: () => [],
		} as never);
		const okProjected = await okHandlers.get("context")!({ messages: [userMsg, msg] }, ctx);
		assert.equal(syncCalls, 1);
		assert.match(JSON.stringify(okProjected.messages[1]), /ldm_web_evidence_v1/);

		// 2) Failing onArchived hook retains original messages and records distinct remote-sync-failed details
		// in both context and session_before_compact hooks.
		const entries: Array<Record<string, unknown>> = [];
		const failController = new ContextPressureController(join(root, "fail"), 100, async () => {
			throw new Error("put_resource EIO");
		});
		const failHandlers = new Map<string, (...args: any[]) => Promise<any>>();
		failController.createExtension(() => [userMsg, msg])({
			on: (name: string, handler: (...args: any[]) => Promise<any>) => failHandlers.set(name, handler),
			appendEntry: (_type: string, data: Record<string, unknown>) => entries.push(data),
			getActiveTools: () => [],
			getAllTools: () => [],
		} as never);
		const failProjected = await failHandlers.get("context")!({ messages: [userMsg, msg] }, ctx);
		assert.deepEqual(failProjected.messages, [userMsg, msg]);
		const contextSyncFail = entries.find((entry) => entry.phase === "remote-sync-failed");
		assert.deepEqual(contextSyncFail, {
			phase: "remote-sync-failed",
			reason: "remote-sync-failed",
			error: "put_resource EIO",
			retainedOriginals: true,
		});
		assert.equal(entries.some((entry) => entry.phase === "archive-failed"), false);

		entries.length = 0;
		const compactEvent = {
			reason: "threshold",
			preparation: { messagesToSummarize: [msg], turnPrefixMessages: [] },
		};
		const compactResult = await failHandlers.get("session_before_compact")!(compactEvent, ctx);
		assert.equal(compactResult, undefined);
		assert.deepEqual(compactEvent.preparation.messagesToSummarize, [msg]);
		const compactSyncFail = entries.find((entry) => entry.phase === "remote-sync-failed");
		assert.deepEqual(compactSyncFail, {
			phase: "remote-sync-failed",
			reason: "remote-sync-failed",
			error: "put_resource EIO",
			retainedOriginals: true,
		});

		// 3) Local archive failure (e.g. corrupted archive file) still records archive-failed, distinct from remote-sync-failed.
		const localEntries: Array<Record<string, unknown>> = [];
		const corruptRoot = join(root, "corrupt");
		await mkdir(corruptRoot, { recursive: true });
		const digest = createHash("sha256").update(bigBody).digest("hex");
		await writeFile(join(corruptRoot, `${digest}.md`), "corrupted-bytes", "utf8");
		const corruptController = new ContextPressureController(corruptRoot, 100, async () => {
			assert.fail("onArchived must not run when local archiving fails");
		});
		const corruptHandlers = new Map<string, (...args: any[]) => Promise<any>>();
		corruptController.createExtension(() => [userMsg, msg])({
			on: (name: string, handler: (...args: any[]) => Promise<any>) => corruptHandlers.set(name, handler),
			appendEntry: (_type: string, data: Record<string, unknown>) => localEntries.push(data),
			getActiveTools: () => [],
			getAllTools: () => [],
		} as never);
		const corruptProjected = await corruptHandlers.get("context")!({ messages: [userMsg, msg] }, ctx);
		assert.deepEqual(corruptProjected.messages, [userMsg, msg]);
		assert(localEntries.some((entry) => entry.phase === "archive-failed"));
		assert.equal(localEntries.some((entry) => entry.phase === "remote-sync-failed"), false);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("uncommitted turn retry preserves priorSandboxId across consecutive failed open calls", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-open-retry-sid-"));
	try {
		const turn = {
			profileId: "research_01",
			turnId: "turn-open-retry",
			roundIndex: 0,
			historyFromSeq: 0,
			historyToSeq: 1,
			historyDigest: "a".repeat(64),
			inputDigest: "b".repeat(64),
			message: "start",
			forbiddenQueryTerms: [],
		};
		const turnRoot = join(root, "sessions", "research_01", "turns", "turn-open-retry");
		const backendPath = join(turnRoot, "tool_backend.json");
		await mkdir(turnRoot, { recursive: true });
		await writeFile(backendPath, JSON.stringify({
			attemptId: "prior-attempt",
			sandboxId: "sb-preserve-7",
			synced: false,
			error: "prior sync interrupted",
		}));

		const openArgs: Array<{ turnId: string; resumeSandboxId: string | undefined }> = [];
		let openAttempts = 0;
		const terminal = makeSubmission("turn-open-retry");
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
			policy: { begin: async () => {}, budgetMessage: () => "", snapshot: () => ({ toolCalls: {}, toolBudget: {} }), end: () => ({ toolCalls: {}, toolBudget: {} }) },
			submissions: { submission: undefined as unknown, begin: async () => { profile.submissions.submission = undefined; } },
			proxy: { beginTurn: async () => {}, endTurn: async () => ({ providerCalls: 1, artifactBytes: 10 }) },
			backend: {
				open: async (turnId: string, resumeSandboxId?: string) => {
					openAttempts += 1;
					openArgs.push({ turnId, resumeSandboxId });
					if (openAttempts === 1) throw new Error("transient network error on attach");
					return { sandboxId: resumeSandboxId ?? "sb-unexpected" };
				},
				sync: async () => ({ files: 1, bytes: 10, skipped: [] }),
				release: async () => ({ released: true }),
			},
			promptWithTimeout: async () => {
				profile.submissions.submission = terminal;
			},
		});

		// Attempt 1: open fails transiently, but tool_backend.json MUST still retain sandboxId="sb-preserve-7".
		await assert.rejects(
			profile.runTurn(turn, async () => ({ decision: "accept", errors: [] }), async () => true),
			(error: unknown) => error instanceof TurnExecutionError && error.code === "infra_error",
		);
		const afterFirstOpenFail = JSON.parse(await readFile(backendPath, "utf8"));
		assert.equal(afterFirstOpenFail.synced, false);
		assert.equal(afterFirstOpenFail.sandboxId, "sb-preserve-7");

		// Attempt 2: open receives the preserved sandboxId="sb-preserve-7" and completes cleanly.
		const committed = await profile.runTurn(turn, async () => ({ decision: "accept", errors: [] }), async () => true);
		assert.equal(committed.turnId, "turn-open-retry");
		assert.deepEqual(openArgs, [
			{ turnId: "turn-open-retry", resumeSandboxId: "sb-preserve-7" },
			{ turnId: "turn-open-retry", resumeSandboxId: "sb-preserve-7" },
		]);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("commit failure after successful sync still releases sandbox and keeps synced=true on both normal and resync paths", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-commit-enospc-"));
	try {
		const enospc = Object.assign(new Error("ENOSPC: no space left on device"), { code: "ENOSPC" });

		// 1) Normal turn: sync succeeds -> commit throws ENOSPC -> release MUST run and tool_backend.json stays synced=true.
		const normalTurn = {
			profileId: "research_01",
			turnId: "turn-normal-enospc",
			roundIndex: 0,
			historyFromSeq: 0,
			historyToSeq: 1,
			historyDigest: "a".repeat(64),
			inputDigest: "b".repeat(64),
			message: "start",
			forbiddenQueryTerms: [],
		};
		const normalBackendPath = join(root, "sessions", "research_01", "turns", "turn-normal-enospc", "tool_backend.json");
		const releasedNormal: string[] = [];
		const terminalNormal = makeSubmission("turn-normal-enospc");
		const normalProfile = Object.assign(Object.create(PersistentProfileSession.prototype), {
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
			policy: { begin: async () => {}, budgetMessage: () => "", snapshot: () => ({ toolCalls: {}, toolBudget: {} }), end: () => ({ toolCalls: {}, toolBudget: {} }) },
			submissions: { submission: undefined as unknown, begin: async () => { normalProfile.submissions.submission = undefined; } },
			proxy: { beginTurn: async () => {}, endTurn: async () => ({ providerCalls: 1, artifactBytes: 10 }) },
			backend: {
				open: async () => ({ sandboxId: "sb-normal-1" }),
				sync: async () => ({ files: 1, bytes: 12, skipped: [] }),
				release: async (tid?: string) => { releasedNormal.push(tid ?? ""); return { released: true }; },
			},
			promptWithTimeout: async () => { normalProfile.submissions.submission = terminalNormal; },
			commit: async () => { throw enospc; },
		});

		await assert.rejects(
			normalProfile.runTurn(normalTurn, async () => ({ decision: "accept", errors: [] }), async () => true),
			(error: unknown) => error === enospc,
		);
		assert.deepEqual(releasedNormal, ["turn-normal-enospc"]);
		assert.equal(JSON.parse(await readFile(normalBackendPath, "utf8")).synced, true);

		// 2) Recovery resync: sync succeeds -> commit throws ENOSPC -> release MUST run, synced MUST stay true, error is ENOSPC (not infra_error).
		const resyncTurn = { ...normalTurn, turnId: "turn-resync-enospc" };
		const resyncTurnRoot = join(root, "sessions", "research_01", "turns", "turn-resync-enospc");
		const resyncBackendPath = join(resyncTurnRoot, "tool_backend.json");
		const terminalResync = makeSubmission("turn-resync-enospc");
		await mkdir(resyncTurnRoot, { recursive: true });
		await writeFile(join(resyncTurnRoot, "submission.json"), JSON.stringify({
			submission: terminalResync,
			toolUsage: { toolCalls: { bash: 1 }, toolBudget: {} },
			attemptId: "attempt-resync-1",
		}));
		await writeFile(resyncBackendPath, JSON.stringify({
			attemptId: "attempt-resync-1",
			sandboxId: "sb-resync-1",
			synced: false,
			error: "prior sync failed",
		}));
		const releasedResync: string[] = [];
		const resyncProfile = Object.assign(Object.create(PersistentProfileSession.prototype), {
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
			proxy: { recoveredTurnSummary: async () => ({ providerCalls: 1, artifactBytes: 10 }) },
			backend: {
				sync: async (_tid?: string, sid?: string) => {
					assert.equal(sid, "sb-resync-1");
					return { files: 2, bytes: 24, skipped: [] };
				},
				release: async (tid?: string) => { releasedResync.push(tid ?? ""); return { released: true }; },
			},
			commit: async () => { throw enospc; },
		});

		await assert.rejects(
			resyncProfile.runTurn(resyncTurn, async () => ({ decision: "accept", errors: [] }), async () => true),
			(error: unknown) => error === enospc,
		);
		assert.deepEqual(releasedResync, ["turn-resync-enospc"]);
		const resyncState = JSON.parse(await readFile(resyncBackendPath, "utf8"));
		assert.equal(resyncState.synced, true);
		assert.equal("error" in resyncState, false);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("default unaligned turns keep context_length_exceeded retryable while aligned turns treat context overflow as non-retryable", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-context-overflow-retry-"));
	try {
		const overflowAssistant = {
			role: "assistant",
			stopReason: "error",
			errorMessage: "context_length_exceeded: Your input exceeds the context window of this model.",
			usage: { input: 300_000, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 300_000, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
		};
		const makeProfile = (alignment: Record<string, unknown> | undefined) => Object.assign(
			Object.create(PersistentProfileSession.prototype),
			{
				profileRoot: join(root, "sessions", alignment ? "aligned" : "default"),
				profile: { profileId: alignment ? "aligned" : "default" },
				historyCursor: 0,
				config: {
					artifactRoot: root,
					limits: {},
					...(alignment === undefined ? {} : { alignment }),
					submissionContract: { toolName: "submit_candidates" },
				},
				session: {
					messages: [overflowAssistant],
					sessionManager: { getSessionId: () => "session-1", getSessionFile: () => undefined },
				},
				history: new HistoryController(Boolean(alignment?.nativeHistory)),
				policy: { begin: async () => {}, budgetMessage: () => "", end: () => ({ toolCalls: {}, toolBudget: {} }) },
				submissions: { begin: async () => {} },
				proxy: { beginTurn: async () => {}, endTurn: async () => ({ providerCalls: 1, artifactBytes: 0 }) },
				promptWithTimeout: async () => {
					throw new Error(`provider response failed: ${overflowAssistant.errorMessage}`);
				},
			},
		);

		// Default (Gondolin / unaligned main mode): preserves origin/main retryable=true semantics for context_length_exceeded.
		await assert.rejects(
			makeProfile(undefined).runTurn({
				profileId: "default",
				turnId: "turn-default-overflow",
				roundIndex: 0,
				historyFromSeq: 0,
				historyToSeq: 1,
				historyDigest: "a".repeat(64),
				inputDigest: "b".repeat(64),
				message: "go",
				forbiddenQueryTerms: [],
			}, async () => ({ decision: "accept", errors: [] }), async () => true),
			(error: unknown) => error instanceof TurnExecutionError && error.retryable === true && error.code === undefined,
		);

		// Aligned mode: context overflow remains non-retryable.
		await assert.rejects(
			makeProfile({ nativeHistory: true }).runTurn({
				profileId: "aligned",
				turnId: "turn-aligned-overflow",
				roundIndex: 0,
				historyFromSeq: 0,
				historyToSeq: 1,
				historyDigest: "a".repeat(64),
				inputDigest: "b".repeat(64),
				message: "go",
				forbiddenQueryTerms: [],
			}, async () => ({ decision: "accept", errors: [] }), async () => true),
			(error: unknown) => error instanceof TurnExecutionError && error.retryable === false && error.code === undefined,
		);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("remote PiSessionPool pins content digests without volatile host paths for cross-snapshot resume", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-remote-resume-"));
	const artifactRoot = join(root, "run");
	const snapA = join(root, "snapshot-a");
	const snapB = join(root, "snapshot-b");
	const agentsText = "# Shared research agent\n";
	const skillText = "---\nname: s1\ndescription: skill one\n---\n# Skill 1\n";
	const extText = "export default function ext() {}\n";

	const writeSnapshot = async (dir: string, agents = agentsText): Promise<{ dir: string; agentsPath: string; skillDir: string; extPath: string }> => {
		const skillDir = join(dir, "skills", "s1");
		await mkdir(skillDir, { recursive: true });
		const agentsPath = join(dir, "AGENTS.md");
		const extPath = join(dir, "ext.mjs");
		await writeFile(agentsPath, agents, "utf8");
		await writeFile(join(skillDir, "SKILL.md"), skillText, "utf8");
		await writeFile(extPath, extText, "utf8");
		return { dir, agentsPath, skillDir, extPath };
	};

	const policyMcpPath = fileURLToPath(new URL("./policy-mcp.js", import.meta.url));
	const contract = {
		contractId: "research_brief",
		toolName: "submit_research",
		payloadSchema: {
			type: "object",
			properties: { brief: { type: "string" } },
			required: ["brief"],
			additionalProperties: false,
		},
		artifactRules: [],
		maxValidationAttempts: null,
	};
	const contractJson = JSON.stringify(contract);
	const dummyExecutor: ToolExecutor = async () => ({});

	const makeConfig = async (
		snap: { dir: string; agentsPath: string; skillDir: string; extPath: string },
		opts?: { agentsSha?: string; toolNames?: string[]; mcpConfigSha?: string },
	): Promise<InitializeFrame> => {
		const agentsSha256 = opts?.agentsSha ?? sha256(agentsText);
		const skillSha = await directorySha256(snap.skillDir);
		const extSha = sha256(extText);
		const profileSetSha256 = canonicalSha256([{
			agentsSha256,
			profileId: "main_research",
			skillDirSha256: [skillSha],
		}]);
		return {
			type: "initialize",
			requestId: "req-init",
			protocolVersion: "0.5.0",
			campaignId: "camp-resume",
			artifactRoot,
			baseUrl: "http://127.0.0.1:18900",
			api: "openai-responses",
			model: "fake-model",
			thinking: "off",
			taskId: "nucleobench",
			caseId: "case-1",
			seed: 0,
			submissionContract: contract,
			submissionContractSha256: sha256(contractJson),
			toolBackend: "remote",
			remoteEnvironment: { provider: "delta", profile: "task-cpu", image: "img:v1", layout: { user: "ldmagent" }, transport: "process" },
			profileSetSha256,
			profiles: [{
				profileId: "main_research",
				agentsPath: snap.agentsPath,
				agentsSha256,
				skillDirs: [snap.skillDir],
				skillDirSha256: [skillSha],
			}],
			toolExtensions: [{
				path: snap.extPath,
				sha256: extSha,
				toolNames: opts?.toolNames ?? ["describe_task"],
			}],
			mcpServers: [{
				serverId: "policy",
				transport: "stdio",
				tools: ["inspect_policy_contract", "validate_policy_draft", "evaluate_policy_draft"],
				configSha256: opts?.mcpConfigSha ?? "c".repeat(64),
				command: process.execPath,
				args: [policyMcpPath, "stdio"],
				env: {
					LDM_POLICY_ROOT: { value: snap.dir },
					LDM_POLICY_WORKSPACE: { value: join(snap.dir, "ws") },
				},
			}],
			networkPolicy: { allowedHosts: [], deniedHosts: [], forbiddenQueryPatterns: [] },
			limits: { wallTimeSeconds: 60, toolCallBudgets: { web_search: 0, web_fetch: 0 } },
			context7Enabled: false,
		};
	};

	try {
		const a = await writeSnapshot(snapA);
		const b = await writeSnapshot(snapB);

		const poolA = new PiSessionPool(await makeConfig(a), "unused-key", {}, dummyExecutor);
		await poolA.initialize();
		await poolA.close();

		// Resume same artifactRoot from snapshot B with identical contents at different absolute paths.
		const poolB = new PiSessionPool(await makeConfig(b), "unused-key", {}, dummyExecutor);
		await poolB.initialize();
		await poolB.close();

		// Modifying toolNames must fail initialization identity pinning.
		const poolWrongTools = new PiSessionPool(
			await makeConfig(b, { toolNames: ["different_tool"] }),
			"unused-key",
			{},
			dummyExecutor,
		);
		await assert.rejects(
			poolWrongTools.initialize(),
			/Harness initialization identity changed/,
		);
		await poolWrongTools.close();

		// Modifying MCP configSha256 must fail initialization identity pinning.
		const poolWrongMcp = new PiSessionPool(
			await makeConfig(b, { mcpConfigSha: "d".repeat(64) }),
			"unused-key",
			{},
			dummyExecutor,
		);
		await assert.rejects(
			poolWrongMcp.initialize(),
			/Harness initialization identity changed/,
		);
		await poolWrongMcp.close();

		// Modifying AGENTS.md content (even with matching updated sha) must fail identity pinning.
		const changedAgents = "# Altered agent\n";
		const c = await writeSnapshot(join(root, "snapshot-c"), changedAgents);
		const poolAltered = new PiSessionPool(
			await makeConfig(c, { agentsSha: sha256(changedAgents) }),
			"unused-key",
			{},
			dummyExecutor,
		);
		await assert.rejects(
			poolAltered.initialize(),
			/Harness initialization identity changed/,
		);
		await poolAltered.close();

		// Modifying AGENTS.md on disk without updating agentsSha256 fails digest verification.
		await writeFile(b.agentsPath, "# Tampered on disk\n", "utf8");
		const poolTampered = new PiSessionPool(await makeConfig(b), "unused-key", {}, dummyExecutor);
		await assert.rejects(
			poolTampered.initialize(),
			/AGENTS\.md digest mismatch/,
		);
		await poolTampered.close();
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});
