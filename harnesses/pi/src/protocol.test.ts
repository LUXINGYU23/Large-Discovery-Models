import assert from "node:assert/strict";
import test from "node:test";
import {
	HARNESS_PROTOCOL_VERSION,
	LEGACY_PROTOCOL_VERSIONS,
	ProtocolError,
	TOOL_EXEC_OPS,
	TurnExecutionError,
	parseFrame,
} from "./protocol.js";
import { SIDECAR_RELEASE_VERSION } from "./release.js";
import { sha256 } from "./trace.js";

test("parseFrame accepts the explicit responses configuration", () => {
	const candidateSchema = {
		type: "object",
		properties: { value: { type: "number", enum: [1, 0.000001] } },
		required: ["value"],
		additionalProperties: false,
	};
	const submissionContract = {
		contractId: "candidate_batch",
		toolName: "submit_candidates",
		payloadSchema: {
			type: "object",
			properties: {
				candidates: { type: "array", minItems: 16, maxItems: 16, items: candidateSchema },
			},
			required: ["candidates"],
			additionalProperties: false,
		},
		artifactRules: [],
		maxValidationAttempts: null,
	};
	const submissionContractJson = JSON.stringify(submissionContract);
	const input = {
		type: "initialize",
		requestId: "init-1",
		protocolVersion: SIDECAR_RELEASE_VERSION,
		campaignId: "campaign-1",
		artifactRoot: "/run/harness",
		baseUrl: "https://provider.example",
		wireApi: "responses",
		model: "model",
		thinking: "max",
		providerRequestBody: { temperature: 0.5, reasoning: { effort: "max" } },
		taskId: "synthonbench",
		caseId: "surrogate:1M:kif11",
		seed: 1,
		submissionContractJson,
		submissionContractSha256: sha256(submissionContractJson),
		guestRuntime: {
			imageRef: "ldm/synthonbench-research:aaaaaaaaaaaa",
			recipeSha256: "a".repeat(64),
			rootfsSize: "8G",
			installPolicy: "session_overlay",
		},
		profileSetSha256: "c".repeat(64),
		profiles: [{
			profileId: "target_sar",
			agentsPath: "/resources/AGENTS.md",
			agentsSha256: "a".repeat(64),
			skillDirs: [],
			skillDirSha256: [],
		}],
		toolExtensions: [],
		mcpServers: [{
			serverId: "literature",
			transport: "streamable_http",
			url: "https://mcp.example/mcp",
			headers: {
				Authorization: {
					secretName: "mcp.literature.header.auth",
					secretSource: "secret_env:LITERATURE_TOKEN",
					prefix: "Bearer ",
				},
			},
			tools: ["search"],
			configSha256: "d".repeat(64),
		}],
		networkPolicy: { allowedHosts: ["pubmed.ncbi.nlm.nih.gov"], deniedHosts: ["example.invalid"], forbiddenQueryPatterns: ["benchmark score"] },
		limits: { wallTimeSeconds: 60, toolCallBudgets: { web_search: 4 } },
		context7Enabled: true,
	};
	const frame = parseFrame(JSON.stringify(input));
	assert.equal(frame.type, "initialize");
	if (frame.type === "initialize") {
		assert.equal(frame.thinking, "max");
		assert.equal(frame.api, "openai-responses");
		assert.deepEqual(frame.providerRequestBody, { temperature: 0.5, reasoning: { effort: "max" } });
		assert.deepEqual(frame.submissionContract, submissionContract);
		assert.equal(frame.guestRuntime?.imageRef, "ldm/synthonbench-research:aaaaaaaaaaaa");
		assert.equal(frame.mcpServers[0]?.serverId, "literature");
	}
	const alignment = {
		builtinTools: ["read", "bash", "edit", "write"], appendSystemPrompt: "runtime",
		agentsGuestPath: "/workspace/AGENTS.md", promptCwd: "/workspace",
		shell: ["/bin/bash", "-c"], guestEnv: { HOME: "/root" }, guestResources: { cpus: 4, memoryMb: 8192 },
		readOnlyMounts: { "/workspace/inputs": "/inputs" }, budgetMessage: false,
		nativeHistory: true, maxContinuations: 0, continuationText: "Continue",
	};
	const aligned = parseFrame(JSON.stringify({ ...input, alignment, limits: { wallTimeSeconds: 60, toolCallBudgets: { edit: 2 } } }));
	if (aligned.type !== "initialize") assert.fail("expected initialize frame");
	assert.deepEqual(aligned.alignment, alignment);
	const { providerRequestBody: _options, ...withoutOptions } = input;
	assert.equal(parseFrame(JSON.stringify(withoutOptions)).type, "initialize");
	const { wireApi: _wireApi, ...modern } = withoutOptions;
	const piModel = { reasoning: false, input: ["text"], contextWindow: 200000, maxTokens: 8192 };
	const anthropic = parseFrame(JSON.stringify({ ...modern, api: "anthropic-messages", piModel, alignment: { gateway: true } }));
	if (anthropic.type !== "initialize") assert.fail("expected initialize frame");
	assert.equal(anthropic.api, "anthropic-messages");
	assert.deepEqual(anthropic.piModel, piModel);
	assert.equal(anthropic.alignment?.gateway, true);
	assert.throws(() => parseFrame(JSON.stringify({ ...withoutOptions, api: "anthropic-messages" })), /disagree/);
	assert.throws(() => parseFrame(JSON.stringify({ ...modern, api: "anthropic-messages", providerRequestBody: {} })), /requires openai-responses/);
	assert.throws(() => parseFrame(JSON.stringify({ ...modern, api: "anthropic-messages", alignment: { gateway: "yes" } })), /gateway/);

	const plugin = parseFrame(JSON.stringify({
		...input,
		solPi: { version: 1, actionFusion: true, observationPack: true, onlineContextCompact: true },
		limits: { ...input.limits, toolCallBudgets: { obs_recall: 3 } },
	}));
	assert.equal(plugin.type, "initialize");
	if (plugin.type === "initialize") assert.equal(plugin.solPi?.actionFusion, true);
	const forkSource = { sessionSha256: "a".repeat(64), workspaceSha256: "b".repeat(64), historyCursor: 17 };
	const forkSources = Object.fromEntries(input.profiles.map((p) => [p.profileId, forkSource]));
	const multiple = parseFrame(JSON.stringify({ ...input, forkSources }));
	if (multiple.type !== "initialize") assert.fail("expected initialize frame");
	assert.deepEqual(multiple.forkSources, forkSources);
	assert.throws(() => parseFrame(JSON.stringify({ ...input, forkSources, solPi: {} })), /external state/);
	assert.throws(() => parseFrame(JSON.stringify({ ...input, forkSources: Object.fromEntries(
		input.profiles.map((p) => [p.profileId, { ...forkSource, historyCursor: -1 }])) })), /historyCursor/);
	assert.throws(() => parseFrame(JSON.stringify({ ...input, forkSources: {} })), /forkSources/);
	assert.throws(() => parseFrame(JSON.stringify({ ...input, forkSources: { stranger: forkSource } })), /forkSources/);
});

test("parseFrame rejects a submission contract with a changed digest", () => {
	assert.throws(
		() => parseFrame(JSON.stringify({
			type: "initialize",
			requestId: "init-1",
			protocolVersion: SIDECAR_RELEASE_VERSION,
			campaignId: "campaign-1",
			artifactRoot: "/run/harness",
			baseUrl: "https://provider.example",
			wireApi: "responses",
			model: "model",
			thinking: "max",
			taskId: "fixture",
			caseId: "case",
			seed: 1,
			submissionContractJson: JSON.stringify({
				contractId: "fixture",
				toolName: "submit_fixture",
				payloadSchema: { type: "object", properties: {}, additionalProperties: false },
				artifactRules: [],
				maxValidationAttempts: null,
			}),
			submissionContractSha256: "b".repeat(64),
			guestRuntime: {
				imageRef: "ldm/fixture-research:aaaaaaaaaaaa",
				recipeSha256: "a".repeat(64),
				rootfsSize: "4G",
				installPolicy: "session_overlay",
			},
			profileSetSha256: "c".repeat(64),
			profiles: [{
				profileId: "chemist",
				agentsPath: "/resources/AGENTS.md",
				agentsSha256: "a".repeat(64),
				skillDirs: [],
				skillDirSha256: [],
			}],
			toolExtensions: [],
			mcpServers: [],
			networkPolicy: { allowedHosts: [], deniedHosts: [], forbiddenQueryPatterns: [] },
			limits: { wallTimeSeconds: 60, toolCallBudgets: {} },
			context7Enabled: true,
		})),
		(error: unknown) => error instanceof ProtocolError && error.code === "invalid_frame",
	);
});

test("parseFrame rejects a different sidecar release version", () => {
	assert.throws(
		() => parseFrame(JSON.stringify({
			type: "initialize",
			requestId: "init-other-release",
			protocolVersion: "0.0.0",
			campaignId: "campaign-1",
		})),
		(error: unknown) => error instanceof ProtocolError && error.code === "protocol_mismatch",
	);
});

test("parseFrame requires named secret bootstrap values", () => {
	const frame = parseFrame(JSON.stringify({
		type: "bootstrap_secret",
		requestId: "secret-1",
		protocolVersion: SIDECAR_RELEASE_VERSION,
		campaignId: "campaign-1",
		apiKey: "provider-secret",
		namedSecrets: { "mcp.remote.header.auth": "mcp-secret" },
	}));
	assert.equal(frame.type, "bootstrap_secret");
	if (frame.type === "bootstrap_secret") {
		assert.equal(frame.namedSecrets["mcp.remote.header.auth"], "mcp-secret");
	}
});

test("parseFrame rejects path traversal turn identifiers", () => {
	assert.throws(
		() => parseFrame(JSON.stringify({
			type: "run_turn",
			requestId: "turn-1",
			protocolVersion: SIDECAR_RELEASE_VERSION,
			campaignId: "campaign-1",
			turns: [{
				profileId: "target_sar",
				turnId: "../escape",
				roundIndex: 0,
				historyFromSeq: 0,
				historyToSeq: 0,
				historyDigest: "b".repeat(64),
				inputDigest: "a".repeat(64),
				message: "message",
				forbiddenQueryTerms: [],
			}],
		})),
		(error: unknown) => error instanceof ProtocolError && error.code === "invalid_frame",
	);
});

test("parseFrame rejects unknown fields instead of silently ignoring them", () => {
	assert.throws(
		() => parseFrame(JSON.stringify({
			type: "close",
			requestId: "close-1",
			protocolVersion: SIDECAR_RELEASE_VERSION,
			campaignId: "campaign-1",
			unexpectedField: true,
		})),
		(error: unknown) => error instanceof ProtocolError && error.code === "invalid_frame",
	);
});

test("parseFrame accepts a consistent submission validation result", () => {
	const frame = parseFrame(JSON.stringify({
		type: "submission_validation_result",
		requestId: "turn-1",
		protocolVersion: SIDECAR_RELEASE_VERSION,
		campaignId: "campaign-1",
		validationId: "validation-1",
		submissionDigest: "d".repeat(64),
		decision: "retry",
		errors: [{
			path: "/candidates/2",
			code: "historical_duplicate",
			message: "The candidate was already evaluated.",
			hint: "Replace this entry.",
		}],
	}));
	assert.equal(frame.type, "submission_validation_result");
	if (frame.type === "submission_validation_result") {
		assert.equal(frame.errors[0]?.code, "historical_duplicate");
	}
});

test("parseFrame requires an exact provider authorization result", () => {
	const frame = {
		type: "provider_authorization_result", requestId: "run-1",
		protocolVersion: SIDECAR_RELEASE_VERSION, campaignId: "campaign-1",
		authorizationId: "authorization-1", providerRequestId: "turn-provider-1",
		requestDigest: "d".repeat(64), authorized: true,
	};
	assert.deepEqual(parseFrame(JSON.stringify(frame)), frame);
	assert.throws(() => parseFrame(JSON.stringify({ ...frame, authorized: 1 })),
		(error: unknown) => error instanceof ProtocolError && error.code === "invalid_frame");
	assert.throws(() => parseFrame(JSON.stringify({ ...frame, extra: true })),
		(error: unknown) => error instanceof ProtocolError && error.code === "invalid_frame");
});

test("parseFrame rejects inconsistent submission validation results", () => {
	assert.throws(
		() => parseFrame(JSON.stringify({
			type: "submission_validation_result",
			requestId: "turn-1",
			protocolVersion: SIDECAR_RELEASE_VERSION,
			campaignId: "campaign-1",
			validationId: "validation-1",
			submissionDigest: "d".repeat(64),
			decision: "accept",
			errors: [{
				path: "/candidates/0",
				code: "invalid_candidate",
				message: "Invalid.",
				hint: "Replace this entry.",
			}],
		})),
		(error: unknown) => error instanceof ProtocolError && error.code === "invalid_frame",
	);
});

function baseInitializeInput(protocolVersion = HARNESS_PROTOCOL_VERSION) {
	const submissionContract = {
		contractId: "candidate_batch",
		toolName: "submit_candidates",
		payloadSchema: { type: "object", properties: {}, additionalProperties: false },
		artifactRules: [],
		maxValidationAttempts: null,
	};
	const submissionContractJson = JSON.stringify(submissionContract);
	return {
		type: "initialize",
		requestId: "init-1",
		protocolVersion,
		campaignId: "campaign-1",
		artifactRoot: "/run/harness",
		baseUrl: "https://provider.example",
		api: "openai-responses",
		model: "model",
		thinking: "high",
		taskId: "dev_d085",
		caseId: "case-1",
		seed: 1,
		submissionContractJson,
		submissionContractSha256: sha256(submissionContractJson),
		guestRuntime: {
			imageRef: "ldm/dev-d085:aaaaaaaaaaaa",
			recipeSha256: "a".repeat(64),
			rootfsSize: "4G",
			installPolicy: "session_overlay",
		},
		profileSetSha256: "c".repeat(64),
		profiles: [{
			profileId: "research_01",
			agentsPath: "/resources/AGENTS.md",
			agentsSha256: "a".repeat(64),
			skillDirs: [],
			skillDirSha256: [],
		}],
		toolExtensions: [],
		mcpServers: [],
		networkPolicy: { allowedHosts: [], deniedHosts: [], forbiddenQueryPatterns: [] },
		limits: { wallTimeSeconds: 60, toolCallBudgets: {} },
		context7Enabled: false,
	};
}

test("parseFrame supports 0.5.0 and backward-compatible 0.4.0 and 0.3.0 gondolin frames", () => {
	assert.equal(HARNESS_PROTOCOL_VERSION, "0.5.0");
	assert.deepEqual(LEGACY_PROTOCOL_VERSIONS, ["0.4.0", "0.3.0"]);
	assert.deepEqual(TOOL_EXEC_OPS, [
		"open",
		"exec",
		"read_file",
		"write_file",
		"mkdir",
		"access",
		"stat",
		"put_resource",
		"sync",
		"release",
		"cancel",
	]);
	const v05 = parseFrame(JSON.stringify(baseInitializeInput("0.5.0")));
	const v04 = parseFrame(JSON.stringify(baseInitializeInput("0.4.0")));
	const { api: _api, ...v03Base } = baseInitializeInput("0.3.0");
	const v03 = parseFrame(JSON.stringify({ ...v03Base, wireApi: "responses" }));
	assert.equal(v05.type, "initialize");
	assert.equal(v04.type, "initialize");
	assert.equal(v03.type, "initialize");
	if (v05.type !== "initialize" || v04.type !== "initialize" || v03.type !== "initialize") assert.fail("expected initialize");
	assert.equal(v05.protocolVersion, "0.5.0");
	assert.equal(v04.protocolVersion, "0.4.0");
	assert.equal(v03.protocolVersion, "0.3.0");
	assert.equal(v03.api, "openai-responses");
	assert.equal(v03.wireApi, "responses");
	assert.equal("toolBackend" in v05, false);
	assert.equal("remoteEnvironment" in v05, false);
	assert.deepEqual({ ...v05, protocolVersion: "0.4.0" }, v04);

	const explicitGondolin = parseFrame(JSON.stringify({
		...baseInitializeInput("0.4.0"),
		toolBackend: "gondolin",
	}));
	assert.equal(explicitGondolin.type, "initialize");
	if (explicitGondolin.type === "initialize") {
		assert.equal(explicitGondolin.toolBackend, "gondolin");
	}

	for (const legacyVersion of ["0.4.0", "0.3.0"]) {
		const legacyClose = parseFrame(JSON.stringify({
			type: "close",
			requestId: "close-1",
			protocolVersion: legacyVersion,
			campaignId: "campaign-1",
		}));
		assert.equal(legacyClose.type, "close");
		assert.equal(legacyClose.protocolVersion, legacyVersion);
	}

	const { guestRuntime: _guestRuntime, ...withoutGuest } = baseInitializeInput("0.5.0");
	assert.throws(
		() => parseFrame(JSON.stringify(withoutGuest)),
		(error: unknown) => error instanceof ProtocolError && error.code === "invalid_frame",
	);
	assert.throws(
		() => parseFrame(JSON.stringify({ ...baseInitializeInput("0.5.0"), remoteEnvironment: { provider: "cloud" } })),
		(error: unknown) => error instanceof ProtocolError && error.code === "invalid_frame",
	);

	const infraErr = new TurnExecutionError("open failed", [], false, "infra_error");
	assert.equal(infraErr.code, "infra_error");
	assert.equal(new TurnExecutionError("plain", [], false).code, undefined);
});

test("parseFrame validates remote toolBackend preconditions, main host tools, solPi rejection, and version requirements", () => {
	const { guestRuntime: _guestRuntime, ...base } = baseInitializeInput("0.5.0");
	const alignedRemote = {
		...base,
		toolBackend: "remote",
		remoteEnvironment: { provider: "cloud", image: "agent:latest", layout: { user: "ldmagent" } },
		alignment: { builtinTools: ["read", "bash", "edit", "write"] },
	};
	const parsed = parseFrame(JSON.stringify(alignedRemote));
	assert.equal(parsed.type, "initialize");
	if (parsed.type !== "initialize") assert.fail("expected initialize");
	assert.equal(parsed.toolBackend, "remote");
	assert.equal(parsed.guestRuntime, undefined);
	assert.deepEqual(parsed.remoteEnvironment, alignedRemote.remoteEnvironment);

	// Optional remoteEnvironment may be omitted.
	const { remoteEnvironment: _env, ...withoutEnv } = alignedRemote;
	const parsedWithoutEnv = parseFrame(JSON.stringify(withoutEnv));
	assert.equal(parsedWithoutEnv.type, "initialize");

	// Remote backend is rejected on protocol 0.4.0 and 0.3.0.
	for (const legacyVersion of ["0.4.0", "0.3.0"]) {
		assert.throws(
			() => parseFrame(JSON.stringify({ ...alignedRemote, protocolVersion: legacyVersion })),
			(error: unknown) => error instanceof ProtocolError && error.code === "protocol_mismatch",
		);
	}

	// Regular main mode (no alignment) is allowed under remote with toolExtensions, mcpServers, web_*, and context7.
	const { alignment: _alignment, ...mainRemoteBase } = alignedRemote;
	const mainRemote = parseFrame(JSON.stringify({
		...mainRemoteBase,
		toolExtensions: [{ path: "/ext.mjs", sha256: "d".repeat(64), toolNames: ["custom_tool"] }],
		mcpServers: [{
			serverId: "lit",
			transport: "streamable_http",
			url: "https://mcp.example/mcp",
			headers: {},
			tools: ["search"],
			configSha256: "d".repeat(64),
		}],
		context7Enabled: true,
		limits: {
			wallTimeSeconds: 60,
			toolCallBudgets: {
				web_search: 2,
				web_fetch: 2,
				custom_tool: 3,
				mcp__lit__search: 4,
				"query-docs": 1,
			},
		},
	}));
	assert.equal(mainRemote.type, "initialize");
	if (mainRemote.type !== "initialize") assert.fail("expected initialize");
	assert.equal(mainRemote.toolBackend, "remote");
	assert.equal(mainRemote.alignment, undefined);
	assert.equal(mainRemote.toolExtensions.length, 1);
	assert.equal(mainRemote.mcpServers.length, 1);
	assert.equal(mainRemote.context7Enabled, true);

	// Empty alignment object (without builtinTools) also uses regular main mode.
	assert.equal(parseFrame(JSON.stringify({ ...alignedRemote, alignment: {} })).type, "initialize");

	// alignment.builtinTools mode allows extension/MCP budgets, but rejects web_search budget because web_* is disabled.
	const alignedWithTools = parseFrame(JSON.stringify({
		...alignedRemote,
		toolExtensions: [{ path: "/ext.mjs", sha256: "d".repeat(64), toolNames: ["custom_tool"] }],
		mcpServers: [{
			serverId: "lit",
			transport: "streamable_http",
			url: "https://mcp.example/mcp",
			headers: {},
			tools: ["search"],
			configSha256: "d".repeat(64),
		}],
		limits: { wallTimeSeconds: 60, toolCallBudgets: { custom_tool: 2, mcp__lit__search: 1, edit: 3 } },
	}));
	assert.equal(alignedWithTools.type, "initialize");
	assert.throws(
		() => parseFrame(JSON.stringify({
			...alignedRemote,
			limits: { wallTimeSeconds: 60, toolCallBudgets: { web_search: 2 } },
		})),
		(error: unknown) => error instanceof ProtocolError && error.code === "invalid_frame",
	);

	// Disallowed builtin tool or duplicate in alignment.builtinTools.
	assert.throws(
		() => parseFrame(JSON.stringify({ ...alignedRemote, alignment: { builtinTools: ["read", "web_search"] } })),
		(error: unknown) => error instanceof ProtocolError && error.code === "invalid_frame",
	);
	assert.throws(
		() => parseFrame(JSON.stringify({ ...alignedRemote, alignment: { builtinTools: ["read", "read"] } })),
		(error: unknown) => error instanceof ProtocolError && error.code === "invalid_frame",
	);

	// guestRuntime must be omitted for remote.
	assert.throws(
		() => parseFrame(JSON.stringify({ ...alignedRemote, guestRuntime: baseInitializeInput("0.5.0").guestRuntime })),
		(error: unknown) => error instanceof ProtocolError && error.code === "invalid_frame",
	);

	// solPi is explicitly rejected for remote (both main and aligned modes).
	assert.throws(
		() => parseFrame(JSON.stringify({ ...alignedRemote, solPi: { version: 1 } })),
		(error: unknown) => error instanceof ProtocolError
			&& error.code === "invalid_frame"
			&& error.message === "remote toolBackend does not support solPi",
	);
	assert.throws(
		() => parseFrame(JSON.stringify({ ...mainRemoteBase, solPi: { version: 1 } })),
		(error: unknown) => error instanceof ProtocolError
			&& error.code === "invalid_frame"
			&& error.message === "remote toolBackend does not support solPi",
	);
});

test("parseFrame parses tool_exec_response success and error frames", () => {
	const okFrame = {
		type: "tool_exec_response",
		requestId: "run-1",
		protocolVersion: "0.5.0",
		campaignId: "campaign-1",
		toolRequestId: "run-1-tool-000001",
		ok: true,
		result: { exitCode: 0, outputBase64: "b2sK", timedOut: false },
	};
	assert.deepEqual(parseFrame(JSON.stringify(okFrame)), okFrame);

	const errFrame = {
		type: "tool_exec_response",
		requestId: "run-1",
		protocolVersion: "0.5.0",
		campaignId: "campaign-1",
		toolRequestId: "run-1-tool-000002",
		ok: false,
		error: { code: "ENOENT", syscall: "open", path: "/workspace/missing.txt", message: "no such file or directory" },
	};
	assert.deepEqual(parseFrame(JSON.stringify(errFrame)), errFrame);

	for (const legacyVersion of ["0.4.0", "0.3.0"]) {
		assert.throws(
			() => parseFrame(JSON.stringify({ ...okFrame, protocolVersion: legacyVersion })),
			(error: unknown) => error instanceof ProtocolError && error.code === "protocol_mismatch",
		);
	}
	assert.throws(
		() => parseFrame(JSON.stringify({ ...okFrame, error: errFrame.error })),
		(error: unknown) => error instanceof ProtocolError && error.code === "invalid_frame",
	);
	assert.throws(
		() => parseFrame(JSON.stringify({ ...errFrame, error: { code: "ENOENT" } })),
		(error: unknown) => error instanceof ProtocolError && error.code === "invalid_frame",
	);
});
