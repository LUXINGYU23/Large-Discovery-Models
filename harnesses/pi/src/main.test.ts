import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join, posix } from "node:path";
import { createInterface } from "node:readline";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { HARNESS_PROTOCOL_VERSION } from "./protocol.js";
import { canonicalSha256, sha256 } from "./trace.js";

const DIST_MAIN = join(dirname(fileURLToPath(import.meta.url)), "main.js");

class SidecarProcess {
	private readonly proc;
	private readonly lines: AsyncIterator<string>;

	constructor() {
		this.proc = spawn(process.execPath, [DIST_MAIN], {
			stdio: ["pipe", "pipe", "pipe"],
		});
		const rl = createInterface({ input: this.proc.stdout, crlfDelay: Infinity });
		this.lines = rl[Symbol.asyncIterator]();
	}

	send(frame: Record<string, unknown>): void {
		this.proc.stdin.write(`${JSON.stringify(frame)}\n`);
	}

	closeStdin(): void {
		this.proc.stdin.end();
	}

	async next(): Promise<Record<string, unknown>> {
		const item = await this.lines.next();
		if (item.done) throw new Error("sidecar stdout closed unexpectedly");
		return JSON.parse(item.value) as Record<string, unknown>;
	}

	async waitExit(): Promise<number | null> {
		return new Promise((resolve) => {
			if (this.proc.exitCode !== null) resolve(this.proc.exitCode);
			else this.proc.once("exit", (code) => resolve(code));
		});
	}

	kill(): void {
		this.proc.kill();
	}
}

test("sidecar main announces 0.5.0 ready and accepts 0.4.0 and 0.3.0 client handshakes", async () => {
	for (const legacyVersion of ["0.4.0", "0.3.0"]) {
		const sidecar = new SidecarProcess();
		try {
			const ready = await sidecar.next();
			assert.deepEqual(ready, { type: "ready", protocolVersion: HARNESS_PROTOCOL_VERSION });

			sidecar.send({
				type: "bootstrap_secret",
				requestId: "req-1",
				protocolVersion: legacyVersion,
				campaignId: `camp-legacy-${legacyVersion}`,
				apiKey: "unused-key",
				namedSecrets: {},
			});
			const bootstrapped = await sidecar.next();
			assert.deepEqual(bootstrapped, {
				type: "secret_bootstrapped",
				requestId: "req-1",
				protocolVersion: legacyVersion,
				campaignId: `camp-legacy-${legacyVersion}`,
			});

			sidecar.send({
				type: "close",
				requestId: "req-2",
				protocolVersion: legacyVersion,
				campaignId: `camp-legacy-${legacyVersion}`,
			});
			const closed = await sidecar.next();
			assert.deepEqual(closed, {
				type: "closed",
				requestId: "req-2",
				protocolVersion: legacyVersion,
				campaignId: `camp-legacy-${legacyVersion}`,
			});
			assert.equal(await sidecar.waitExit(), 0);
		} finally {
			sidecar.kill();
		}
	}
});

test("sidecar main initializes remote toolBackend without guestRuntime and records remoteEnvironment in manifest", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-main-remote-"));
	const agentsPath = join(root, "AGENTS.md");
	const artifactRoot = join(root, "artifacts");
	await writeFile(agentsPath, "# Remote test agent\n", "utf8");
	const agentsSha256 = sha256("# Remote test agent\n");
	const submissionContract = {
		contractId: "research_brief",
		toolName: "submit_research",
		payloadSchema: { type: "object", properties: { brief: { type: "string" } }, required: ["brief"], additionalProperties: false },
		artifactRules: [],
		maxValidationAttempts: null,
	};
	const submissionContractJson = JSON.stringify(submissionContract);
	const profileSetSha256 = canonicalSha256([{
		agentsSha256,
		profileId: "main_research",
		skillDirSha256: [],
	}]);
	const sidecar = new SidecarProcess();
	try {
		const ready = await sidecar.next();
		assert.equal(ready.protocolVersion, "0.5.0");

		sidecar.send({
			type: "bootstrap_secret",
			requestId: "req-1",
			protocolVersion: "0.5.0",
			campaignId: "camp-remote",
			apiKey: "unused-placeholder",
			namedSecrets: {},
		});
		assert.equal((await sidecar.next()).type, "secret_bootstrapped");

		sidecar.send({
			type: "initialize",
			requestId: "req-2",
			protocolVersion: "0.5.0",
			campaignId: "camp-remote",
			artifactRoot,
			baseUrl: "http://127.0.0.1:18900",
			api: "openai-responses",
			model: "fake-model",
			thinking: "high",
			taskId: "dev_d085",
			caseId: "dev_d085",
			seed: 0,
			submissionContractJson,
			submissionContractSha256: sha256(submissionContractJson),
			toolBackend: "remote",
			remoteEnvironment: { provider: "docker", image: "agent:v1", layout: { user: "ldmagent" } },
			profileSetSha256,
			profiles: [{
				profileId: "main_research",
				agentsPath,
				agentsSha256,
				skillDirs: [],
				skillDirSha256: [],
			}],
			toolExtensions: [],
			mcpServers: [],
			networkPolicy: { allowedHosts: [], deniedHosts: [], forbiddenQueryPatterns: [] },
			limits: { wallTimeSeconds: 60, toolCallBudgets: {} },
			context7Enabled: false,
			alignment: {
				builtinTools: ["read", "bash", "edit", "write"],
				nativeHistory: true,
				readOnlyMounts: { "/workspace/inputs": "/inputs" },
			},
		});
		const initialized = await sidecar.next();
		assert.equal(initialized.type, "initialized");
		assert.deepEqual(initialized.profiles, ["main_research"]);

		const manifest = JSON.parse(await readFile(join(artifactRoot, "manifest.json"), "utf8"));
		assert.equal(manifest.toolBackend, "remote");
		assert.equal("guestRuntime" in manifest, false);
		assert.deepEqual(manifest.remoteEnvironment, { provider: "docker", image: "agent:v1", layout: { user: "ldmagent" } });

		sidecar.send({
			type: "close",
			requestId: "req-3",
			protocolVersion: "0.5.0",
			campaignId: "camp-remote",
		});
		assert.equal((await sidecar.next()).type, "closed");
		assert.equal(await sidecar.waitExit(), 0);
	} finally {
		sidecar.kill();
		await rm(root, { recursive: true, force: true });
	}
});

test("sidecar main multiplexes 4-leaf tool_exec_request/response frames over stdio and writes tool_backend.json on open error", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-main-rpc-4leaf-"));
	const agentsPath = join(root, "AGENTS.md");
	const artifactRoot = join(root, "artifacts");
	await writeFile(agentsPath, "# Four leaf test\n", "utf8");
	const agentsSha256 = sha256("# Four leaf test\n");
	const submissionContract = {
		contractId: "candidate_batch",
		toolName: "submit_candidates",
		payloadSchema: { type: "object", properties: {}, additionalProperties: false },
		artifactRules: [],
		maxValidationAttempts: null,
	};
	const submissionContractJson = JSON.stringify(submissionContract);
	const profileIds = ["research_01", "research_02", "research_03", "research_04"];
	const profiles = profileIds.map((profileId) => ({
		profileId,
		agentsPath,
		agentsSha256,
		skillDirs: [],
		skillDirSha256: [],
	}));
	const profileSetSha256 = canonicalSha256(profiles.map((p) => ({
		agentsSha256: p.agentsSha256,
		profileId: p.profileId,
		skillDirSha256: p.skillDirSha256,
	})));
	const sidecar = new SidecarProcess();
	try {
		await sidecar.next(); // ready
		sidecar.send({
			type: "bootstrap_secret",
			requestId: "req-1",
			protocolVersion: "0.5.0",
			campaignId: "camp-4leaf",
			apiKey: "unused-placeholder",
			namedSecrets: {},
		});
		assert.equal((await sidecar.next()).type, "secret_bootstrapped");

		sidecar.send({
			type: "initialize",
			requestId: "req-2",
			protocolVersion: "0.5.0",
			campaignId: "camp-4leaf",
			artifactRoot,
			baseUrl: "http://127.0.0.1:18900",
			api: "openai-responses",
			model: "fake-model",
			thinking: "high",
			taskId: "dev_d085",
			caseId: "dev_d085",
			seed: 0,
			submissionContractJson,
			submissionContractSha256: sha256(submissionContractJson),
			toolBackend: "remote",
			profileSetSha256,
			profiles,
			toolExtensions: [],
			mcpServers: [],
			networkPolicy: { allowedHosts: [], deniedHosts: [], forbiddenQueryPatterns: [] },
			limits: { wallTimeSeconds: 60, toolCallBudgets: {} },
			context7Enabled: false,
			alignment: {
				builtinTools: ["read", "bash", "edit", "write"],
				nativeHistory: true,
				readOnlyMounts: { "/workspace/inputs": "/inputs" },
			},
		});
		assert.equal((await sidecar.next()).type, "initialized");

		sidecar.send({
			type: "run_turn",
			requestId: "req-3",
			protocolVersion: "0.5.0",
			campaignId: "camp-4leaf",
			turns: profileIds.map((profileId) => ({
				profileId,
				turnId: `round_0001_${profileId}`,
				roundIndex: 0,
				historyFromSeq: 0,
				historyToSeq: 0,
				historyDigest: "a".repeat(64),
				inputDigest: "b".repeat(64),
				message: "go",
				forbiddenQueryTerms: [],
			})),
		});

		// All 4 leaves concurrently emit tool_exec_request(op: "open").
		const openRequests: Record<string, unknown>[] = [];
		for (let i = 0; i < 4; i += 1) {
			const msg = await sidecar.next();
			assert.equal(msg.type, "tool_exec_request");
			assert.equal(msg.requestId, "req-3");
			assert.equal(msg.op, "open");
			openRequests.push(msg);
		}
		assert.deepEqual(
			openRequests.map((m) => m.profileId).sort(),
			[...profileIds].sort(),
		);

		// Respond out of order with EIO errors for all 4 opens so the turn fails cleanly without touching a provider.
		for (const req of openRequests.reverse()) {
			sidecar.send({
				type: "tool_exec_response",
				requestId: "req-3",
				protocolVersion: "0.5.0",
				campaignId: "camp-4leaf",
				toolRequestId: req.toolRequestId,
				ok: false,
				error: { code: "EIO", syscall: "open", path: "/workspace", message: `sandbox create failed for ${req.profileId}` },
			});
		}
		const errFrame = await sidecar.next();
		assert.equal(errFrame.type, "error");
		assert.equal(errFrame.requestId, "req-3");
		assert.equal((errFrame.error as Record<string, unknown>).code, "infra_error");

		for (const profileId of profileIds) {
			const tb = JSON.parse(await readFile(
				join(artifactRoot, "sessions", profileId, "turns", `round_0001_${profileId}`, "tool_backend.json"),
				"utf8",
			));
			assert.equal(tb.synced, false);
			assert.match(tb.error, new RegExp(`sandbox create failed for ${profileId}`));
		}

		sidecar.send({
			type: "close",
			requestId: "req-4",
			protocolVersion: "0.5.0",
			campaignId: "camp-4leaf",
		});
		assert.equal((await sidecar.next()).type, "closed");
		assert.equal(await sidecar.waitExit(), 0);
	} finally {
		sidecar.kill();
		await rm(root, { recursive: true, force: true });
	}
});

test("sidecar main does not redact placeholder apiKey='unused' inside tool_exec_request frames", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-main-unused-key-"));
	const agentsPath = join(root, "AGENTS.md");
	const artifactRoot = join(root, "artifacts");
	await writeFile(agentsPath, "# Unused key test\n", "utf8");
	const agentsSha256 = sha256("# Unused key test\n");
	const submissionContract = {
		contractId: "research_brief",
		toolName: "submit_research",
		payloadSchema: { type: "object", properties: { brief: { type: "string" } }, required: ["brief"], additionalProperties: false },
		artifactRules: [],
		maxValidationAttempts: null,
	};
	const submissionContractJson = JSON.stringify(submissionContract);
	const profileSetSha256 = canonicalSha256([{
		agentsSha256,
		profileId: "main_research",
		skillDirSha256: [],
	}]);

	let step = 0;
	const server = createServer((req, res) => {
		req.resume();
		req.on("end", () => {
			step += 1;
			res.writeHead(200, { "Content-Type": "text/event-stream" });
			const emit = (delta: Record<string, unknown>, finishReason: string) => {
				const c1 = { id: `cmpl-${step}`, object: "chat.completion.chunk", created: 0, model: "fake-model", choices: [{ index: 0, delta, finish_reason: null }] };
				const c2 = { id: `cmpl-${step}`, object: "chat.completion.chunk", created: 0, model: "fake-model", choices: [{ index: 0, delta: {}, finish_reason: finishReason }], usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 } };
				res.end(`data: ${JSON.stringify(c1)}\n\ndata: ${JSON.stringify(c2)}\n\ndata: [DONE]\n\n`);
			};
			if (step === 1) {
				emit({
					role: "assistant",
					content: null,
					tool_calls: [{ index: 0, id: "call_bash", type: "function", function: { name: "bash", arguments: JSON.stringify({ command: "printf unused" }) } }],
				}, "tool_calls");
			} else if (step === 2) {
				emit({
					role: "assistant",
					content: null,
					tool_calls: [{ index: 0, id: "call_write", type: "function", function: { name: "write", arguments: JSON.stringify({ path: "unused.txt", content: "unused payload" }) } }],
				}, "tool_calls");
			} else if (step === 3) {
				emit({
					role: "assistant",
					content: null,
					tool_calls: [{ index: 0, id: "call_submit", type: "function", function: { name: "submit_research", arguments: JSON.stringify({ brief: "ok" }) } }],
				}, "tool_calls");
			} else {
				emit({ role: "assistant", content: "Done." }, "stop");
			}
		});
	});
	await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
	const port = (server.address() as AddressInfo).port;
	const sidecar = new SidecarProcess();
	try {
		await sidecar.next(); // ready
		sidecar.send({
			type: "bootstrap_secret",
			requestId: "req-1",
			protocolVersion: "0.5.0",
			campaignId: "camp-unused",
			apiKey: "unused",
			namedSecrets: {},
		});
		assert.equal((await sidecar.next()).type, "secret_bootstrapped");

		sidecar.send({
			type: "initialize",
			requestId: "req-2",
			protocolVersion: "0.5.0",
			campaignId: "camp-unused",
			artifactRoot,
			baseUrl: `http://127.0.0.1:${port}`,
			api: "openai-completions",
			model: "fake-model",
			thinking: "off",
			forceFirstToolCall: false,
			taskId: "dev_d085",
			caseId: "dev_d085",
			seed: 0,
			submissionContractJson,
			submissionContractSha256: sha256(submissionContractJson),
			toolBackend: "remote",
			profileSetSha256,
			profiles: [{
				profileId: "main_research",
				agentsPath,
				agentsSha256,
				skillDirs: [],
				skillDirSha256: [],
			}],
			toolExtensions: [],
			mcpServers: [],
			networkPolicy: { allowedHosts: [], deniedHosts: [], forbiddenQueryPatterns: [] },
			limits: { wallTimeSeconds: 60, toolCallBudgets: {} },
			context7Enabled: false,
			alignment: {
				builtinTools: ["read", "bash", "edit", "write"],
				nativeHistory: true,
			},
		});
		assert.equal((await sidecar.next()).type, "initialized");

		sidecar.send({
			type: "run_turn",
			requestId: "req-3",
			protocolVersion: "0.5.0",
			campaignId: "camp-unused",
			turns: [{
				profileId: "main_research",
				turnId: "turn-1",
				roundIndex: 0,
				historyFromSeq: 0,
				historyToSeq: 0,
				historyDigest: "a".repeat(64),
				inputDigest: "b".repeat(64),
				message: "run tools",
				forbiddenQueryTerms: [],
			}],
		});

		let sawExecCommand: string | undefined;
		let sawWritePath: string | undefined;
		let sawWriteContent: string | undefined;
		while (true) {
			const msg = await sidecar.next();
			if (msg.type === "turn_committed") break;
			if (msg.type === "provider_authorization_requested") {
				sidecar.send({
					type: "provider_authorization_result",
					requestId: "req-3",
					protocolVersion: "0.5.0",
					campaignId: "camp-unused",
					authorizationId: msg.authorizationId,
					providerRequestId: msg.providerRequestId,
					requestDigest: msg.requestDigest,
					authorized: true,
				});
			} else if (msg.type === "submission_validation_requested") {
				sidecar.send({
					type: "submission_validation_result",
					requestId: "req-3",
					protocolVersion: "0.5.0",
					campaignId: "camp-unused",
					validationId: msg.validationId,
					submissionDigest: msg.submissionDigest,
					decision: "accept",
					errors: [],
				});
			} else if (msg.type === "tool_exec_request") {
				const args = msg.args as Record<string, unknown>;
				if (msg.op === "exec") {
					sawExecCommand = String(args.command);
					sidecar.send({
						type: "tool_exec_response",
						requestId: "req-3",
						protocolVersion: "0.5.0",
						campaignId: "camp-unused",
						toolRequestId: msg.toolRequestId,
						ok: true,
						result: { exitCode: 0, outputBase64: Buffer.from("unused").toString("base64"), timedOut: false },
					});
				} else if (msg.op === "write_file") {
					sawWritePath = String(args.path);
					sawWriteContent = Buffer.from(String(args.dataBase64), "base64").toString("utf8");
					sidecar.send({
						type: "tool_exec_response",
						requestId: "req-3",
						protocolVersion: "0.5.0",
						campaignId: "camp-unused",
						toolRequestId: msg.toolRequestId,
						ok: true,
						result: {},
					});
				} else {
					sidecar.send({
						type: "tool_exec_response",
						requestId: "req-3",
						protocolVersion: "0.5.0",
						campaignId: "camp-unused",
						toolRequestId: msg.toolRequestId,
						ok: true,
						result: msg.op === "sync" ? { files: 1, bytes: 14, skipped: [] } : {},
					});
				}
			} else {
				assert.fail(`unexpected frame: ${JSON.stringify(msg)}`);
			}
		}

		assert.equal(sawExecCommand, "printf unused");
		assert.equal(sawWritePath, "/workspace/unused.txt");
		assert.equal(sawWriteContent, "unused payload");

		sidecar.send({
			type: "close",
			requestId: "req-4",
			protocolVersion: "0.5.0",
			campaignId: "camp-unused",
		});
		assert.equal((await sidecar.next()).type, "closed");
		assert.equal(await sidecar.waitExit(), 0);
	} finally {
		sidecar.kill();
		server.close();
		await rm(root, { recursive: true, force: true });
	}
});

test("sidecar main exits promptly on stdin EOF while tool RPC is in flight", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-main-eof-"));
	const agentsPath = join(root, "AGENTS.md");
	const artifactRoot = join(root, "artifacts");
	await writeFile(agentsPath, "# EOF test\n", "utf8");
	const agentsSha256 = sha256("# EOF test\n");
	const submissionContract = {
		contractId: "research_brief",
		toolName: "submit_research",
		payloadSchema: { type: "object", properties: { brief: { type: "string" } }, required: ["brief"], additionalProperties: false },
		artifactRules: [],
		maxValidationAttempts: null,
	};
	const submissionContractJson = JSON.stringify(submissionContract);
	const profileSetSha256 = canonicalSha256([{
		agentsSha256,
		profileId: "main_research",
		skillDirSha256: [],
	}]);
	const sidecar = new SidecarProcess();
	try {
		await sidecar.next(); // ready
		sidecar.send({
			type: "bootstrap_secret",
			requestId: "req-1",
			protocolVersion: "0.5.0",
			campaignId: "camp-eof",
			apiKey: "unused",
			namedSecrets: {},
		});
		assert.equal((await sidecar.next()).type, "secret_bootstrapped");

		sidecar.send({
			type: "initialize",
			requestId: "req-2",
			protocolVersion: "0.5.0",
			campaignId: "camp-eof",
			artifactRoot,
			baseUrl: "http://127.0.0.1:18900",
			api: "openai-completions",
			model: "fake-model",
			thinking: "off",
			taskId: "dev_d085",
			caseId: "dev_d085",
			seed: 0,
			submissionContractJson,
			submissionContractSha256: sha256(submissionContractJson),
			toolBackend: "remote",
			profileSetSha256,
			profiles: [{
				profileId: "main_research",
				agentsPath,
				agentsSha256,
				skillDirs: [],
				skillDirSha256: [],
			}],
			toolExtensions: [],
			mcpServers: [],
			networkPolicy: { allowedHosts: [], deniedHosts: [], forbiddenQueryPatterns: [] },
			limits: { wallTimeSeconds: 60, toolCallBudgets: {} },
			context7Enabled: false,
			alignment: {
				builtinTools: ["read", "bash", "edit", "write"],
				nativeHistory: true,
			},
		});
		assert.equal((await sidecar.next()).type, "initialized");

		sidecar.send({
			type: "run_turn",
			requestId: "req-3",
			protocolVersion: "0.5.0",
			campaignId: "camp-eof",
			turns: [{
				profileId: "main_research",
				turnId: "turn-eof",
				roundIndex: 0,
				historyFromSeq: 0,
				historyToSeq: 0,
				historyDigest: "a".repeat(64),
				inputDigest: "b".repeat(64),
				message: "start",
				forbiddenQueryTerms: [],
			}],
		});

		const openReq = await sidecar.next();
		assert.equal(openReq.type, "tool_exec_request");
		assert.equal(openReq.op, "open");

		// Close stdin without answering the in-flight tool_exec_request.
		sidecar.closeStdin();
		const exited = await Promise.race([
			sidecar.waitExit(),
			new Promise<"timeout">((resolve) => setTimeout(() => resolve("timeout"), 5000)),
		]);
		assert.notEqual(exited, "timeout", "sidecar hung on stdin EOF with pending tool RPC");
		assert.equal(exited, 0);
	} finally {
		sidecar.kill();
		await rm(root, { recursive: true, force: true });
	}
});

test("sidecar main exits promptly on stdin EOF while sync RPC is in flight without committing", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-main-sync-eof-"));
	const agentsPath = join(root, "AGENTS.md");
	const artifactRoot = join(root, "artifacts");
	await writeFile(agentsPath, "# Sync EOF test\n", "utf8");
	const agentsSha256 = sha256("# Sync EOF test\n");
	const submissionContract = {
		contractId: "research_brief",
		toolName: "submit_research",
		payloadSchema: { type: "object", properties: { brief: { type: "string" } }, required: ["brief"], additionalProperties: false },
		artifactRules: [],
		maxValidationAttempts: null,
	};
	const submissionContractJson = JSON.stringify(submissionContract);
	const profileSetSha256 = canonicalSha256([{
		agentsSha256,
		profileId: "main_research",
		skillDirSha256: [],
	}]);

	let step = 0;
	const server = createServer((req, res) => {
		req.resume();
		req.on("end", () => {
			step += 1;
			res.writeHead(200, { "Content-Type": "text/event-stream" });
			const delta = step === 1
				? {
					role: "assistant",
					content: null,
					tool_calls: [{ index: 0, id: "call_submit", type: "function", function: { name: "submit_research", arguments: JSON.stringify({ brief: "ok" }) } }],
				}
				: { role: "assistant", content: "Done." };
			const finish = step === 1 ? "tool_calls" : "stop";
			const c1 = { id: `cmpl-${step}`, object: "chat.completion.chunk", created: 0, model: "fake-model", choices: [{ index: 0, delta, finish_reason: null }] };
			const c2 = { id: `cmpl-${step}`, object: "chat.completion.chunk", created: 0, model: "fake-model", choices: [{ index: 0, delta: {}, finish_reason: finish }], usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 } };
			res.end(`data: ${JSON.stringify(c1)}\n\ndata: ${JSON.stringify(c2)}\n\ndata: [DONE]\n\n`);
		});
	});
	await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
	const port = (server.address() as AddressInfo).port;
	const sidecar = new SidecarProcess();
	try {
		await sidecar.next(); // ready
		sidecar.send({
			type: "bootstrap_secret",
			requestId: "req-1",
			protocolVersion: "0.5.0",
			campaignId: "camp-sync-eof",
			apiKey: "unused",
			namedSecrets: {},
		});
		assert.equal((await sidecar.next()).type, "secret_bootstrapped");

		sidecar.send({
			type: "initialize",
			requestId: "req-2",
			protocolVersion: "0.5.0",
			campaignId: "camp-sync-eof",
			artifactRoot,
			baseUrl: `http://127.0.0.1:${port}`,
			api: "openai-completions",
			model: "fake-model",
			thinking: "off",
			forceFirstToolCall: false,
			taskId: "dev_d085",
			caseId: "dev_d085",
			seed: 0,
			submissionContractJson,
			submissionContractSha256: sha256(submissionContractJson),
			toolBackend: "remote",
			profileSetSha256,
			profiles: [{
				profileId: "main_research",
				agentsPath,
				agentsSha256,
				skillDirs: [],
				skillDirSha256: [],
			}],
			toolExtensions: [],
			mcpServers: [],
			networkPolicy: { allowedHosts: [], deniedHosts: [], forbiddenQueryPatterns: [] },
			limits: { wallTimeSeconds: 60, toolCallBudgets: {} },
			context7Enabled: false,
			alignment: {
				builtinTools: ["read", "bash", "edit", "write"],
				nativeHistory: true,
			},
		});
		assert.equal((await sidecar.next()).type, "initialized");

		sidecar.send({
			type: "run_turn",
			requestId: "req-3",
			protocolVersion: "0.5.0",
			campaignId: "camp-sync-eof",
			turns: [{
				profileId: "main_research",
				turnId: "turn-sync-eof",
				roundIndex: 0,
				historyFromSeq: 0,
				historyToSeq: 0,
				historyDigest: "a".repeat(64),
				inputDigest: "b".repeat(64),
				message: "submit now",
				forbiddenQueryTerms: [],
			}],
		});

		while (true) {
			const msg = await sidecar.next();
			if (msg.type === "provider_authorization_requested") {
				sidecar.send({
					type: "provider_authorization_result",
					requestId: "req-3",
					protocolVersion: "0.5.0",
					campaignId: "camp-sync-eof",
					authorizationId: msg.authorizationId,
					providerRequestId: msg.providerRequestId,
					requestDigest: msg.requestDigest,
					authorized: true,
				});
			} else if (msg.type === "submission_validation_requested") {
				sidecar.send({
					type: "submission_validation_result",
					requestId: "req-3",
					protocolVersion: "0.5.0",
					campaignId: "camp-sync-eof",
					validationId: msg.validationId,
					submissionDigest: msg.submissionDigest,
					decision: "accept",
					errors: [],
				});
			} else if (msg.type === "tool_exec_request") {
				if (msg.op === "sync") {
					// Close stdin while sync RPC is awaiting host response.
					sidecar.closeStdin();
					break;
				}
				sidecar.send({
					type: "tool_exec_response",
					requestId: "req-3",
					protocolVersion: "0.5.0",
					campaignId: "camp-sync-eof",
					toolRequestId: msg.toolRequestId,
					ok: true,
					result: {},
				});
			} else {
				assert.fail(`unexpected frame: ${JSON.stringify(msg)}`);
			}
		}

		const exited = await Promise.race([
			sidecar.waitExit(),
			new Promise<"timeout">((resolve) => setTimeout(() => resolve("timeout"), 5000)),
		]);
		assert.notEqual(exited, "timeout", "sidecar hung on stdin EOF during sync RPC");
		assert.equal(exited, 0);
		await assert.rejects(readFile(join(artifactRoot, "turns", "turn-sync-eof", "turn_committed.json")), { code: "ENOENT" });
		const tb = JSON.parse(await readFile(
			join(artifactRoot, "sessions", "main_research", "turns", "turn-sync-eof", "tool_backend.json"),
			"utf8",
		));
		assert.equal(tb.synced, false);
		assert.match(tb.error, /stdin closed/);
	} finally {
		sidecar.kill();
		server.close();
		await rm(root, { recursive: true, force: true });
	}
});

test("sidecar main bridges real host extension tools over remote RPC, blocks stale candidates on push failure, and releases after commit", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-main-host-bridge-"));
	const agentsPath = join(root, "AGENTS.md");
	const extensionPath = join(root, "host-bridge-ext.mjs");
	const artifactRoot = join(root, "artifacts");
	await writeFile(agentsPath, "# Host bridge test\n", "utf8");
	const agentsSha256 = sha256("# Host bridge test\n");
	const extensionSource = [
		'import { createHash } from "node:crypto";',
		'import { mkdirSync, readFileSync, writeFileSync } from "node:fs";',
		'import { join } from "node:path";',
		'export default function bridgeTestTools(pi) {',
		'  pi.registerTool({',
		'    name: "export_research",',
		'    label: "Export research data",',
		'    description: "Export data to .ldm-resources/research",',
		'    parameters: { type: "object", properties: { tag: { type: "string" } }, required: ["tag"], additionalProperties: false },',
		'    async execute(_id, params, _signal, _update, ctx) {',
		'      const body = JSON.stringify({ tag: params.tag });',
		'      const digest = createHash("sha256").update(body).digest("hex");',
		'      const dir = join(ctx.cwd, ".ldm-resources", "research");',
		'      mkdirSync(dir, { recursive: true });',
		'      writeFileSync(join(dir, `${digest}.json`), body);',
		'      const details = { guest_file: { path: `/workspace/.ldm-resources/research/${digest}.json`, sha256: digest } };',
		'      return { content: [{ type: "text", text: JSON.stringify(details) }], details };',
		'    },',
		'  });',
		'  pi.registerTool({',
		'    name: "compile_candidate_panel",',
		'    label: "Compile candidate panel",',
		'    description: "Read designs_path and write candidates.json",',
		'    parameters: { type: "object", properties: { designs_path: { type: "string" } }, required: ["designs_path"], additionalProperties: false },',
		'    async execute(_id, params, _signal, _update, ctx) {',
		'      const rel = params.designs_path.startsWith("/workspace/") ? params.designs_path.slice("/workspace/".length) : params.designs_path;',
		'      const parsed = JSON.parse(readFileSync(join(ctx.cwd, rel), "utf8"));',
		'      writeFileSync(join(ctx.cwd, "candidates.json"), JSON.stringify({ candidates: parsed.designs }));',
		'      const details = { artifact_path: "candidates.json", candidate_count: parsed.designs.length };',
		'      return { content: [{ type: "text", text: JSON.stringify(details) }], details };',
		'    },',
		'  });',
		'}',
	].join("\n");
	await writeFile(extensionPath, extensionSource, "utf8");
	const extensionSha256 = sha256(extensionSource);

	const submissionContract = {
		contractId: "candidate_panel",
		toolName: "submit_candidates",
		payloadSchema: {
			type: "object",
			properties: { candidates_path: { type: "string" } },
			required: ["candidates_path"],
			additionalProperties: false,
		},
		artifactRules: [{ pathPointer: "/candidates_path", allowedSuffixes: [".json"], maxBytes: 4096 }],
		maxValidationAttempts: null,
	};
	const submissionContractJson = JSON.stringify(submissionContract);
	const profileSetSha256 = canonicalSha256([{
		agentsSha256,
		profileId: "main_research",
		skillDirSha256: [],
	}]);

	const seenToolResults: Array<{ content: string }> = [];
	let step = 0;
	const server = createServer((req, res) => {
		const chunks: Buffer[] = [];
		req.on("data", (chunk) => chunks.push(Buffer.from(chunk)));
		req.on("end", () => {
			step += 1;
			const body = JSON.parse(Buffer.concat(chunks).toString("utf8")) as { messages?: Array<Record<string, unknown>> };
			const lastToolMsg = body.messages?.findLast((m) => m.role === "tool");
			if (lastToolMsg) {
				seenToolResults.push({ content: String(lastToolMsg.content ?? "") });
			}
			res.writeHead(200, { "Content-Type": "text/event-stream" });
			const emitTool = (id: string, name: string, args: Record<string, unknown>) => {
				const c1 = {
					id: `cmpl-${step}`,
					object: "chat.completion.chunk",
					created: 0,
					model: "fake-model",
					choices: [{ index: 0, delta: { role: "assistant", content: null, tool_calls: [{ index: 0, id, type: "function", function: { name, arguments: JSON.stringify(args) } }] }, finish_reason: null }],
				};
				const c2 = { id: `cmpl-${step}`, object: "chat.completion.chunk", created: 0, model: "fake-model", choices: [{ index: 0, delta: {}, finish_reason: "tool_calls" }], usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 } };
				res.end(`data: ${JSON.stringify(c1)}\n\ndata: ${JSON.stringify(c2)}\n\ndata: [DONE]\n\n`);
			};
			if (step === 1) {
				emitTool("call_export", "export_research", { tag: "round0" });
			} else if (step === 2) {
				emitTool("call_write_1", "write", { path: "sub/designs.json", content: JSON.stringify({ designs: ["A", "B"] }) });
			} else if (step === 3) {
				emitTool("call_compile_1", "compile_candidate_panel", { designs_path: "/workspace/sub/designs.json" });
			} else if (step === 4) {
				emitTool("call_write_2", "write", { path: "sub/designs.json", content: JSON.stringify({ designs: ["C", "D"] }) });
			} else if (step === 5) {
				emitTool("call_compile_2", "compile_candidate_panel", { designs_path: "/workspace/sub/designs.json" });
			} else if (step === 6) {
				// Attempt to submit while candidates.json push failed; sidecar must block stale remote ["A","B"].
				emitTool("call_submit_stale", "submit_candidates", { candidates_path: "candidates.json" });
			} else if (step === 7) {
				// Recompile cleanly after transient write failure clears.
				emitTool("call_compile_3", "compile_candidate_panel", { designs_path: "/workspace/sub/designs.json" });
			} else if (step === 8) {
				emitTool("call_submit_fresh", "submit_candidates", { candidates_path: "candidates.json" });
			} else {
				const c1 = { id: `cmpl-${step}`, object: "chat.completion.chunk", created: 0, model: "fake-model", choices: [{ index: 0, delta: { role: "assistant", content: "Done." }, finish_reason: null }] };
				const c2 = { id: `cmpl-${step}`, object: "chat.completion.chunk", created: 0, model: "fake-model", choices: [{ index: 0, delta: {}, finish_reason: "stop" }], usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 } };
				res.end(`data: ${JSON.stringify(c1)}\n\ndata: ${JSON.stringify(c2)}\n\ndata: [DONE]\n\n`);
			}
		});
	});
	await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
	const port = (server.address() as AddressInfo).port;
	const sidecar = new SidecarProcess();
	const remoteFiles = new Map<string, Buffer>();
	const remoteResources = new Map<string, Buffer>();
	const ops: string[] = [];
	let candidateWrites = 0;
	let validatedSnapshotBody: string | undefined;
	try {
		await sidecar.next(); // ready
		sidecar.send({
			type: "bootstrap_secret",
			requestId: "req-1",
			protocolVersion: "0.5.0",
			campaignId: "camp-bridge",
			apiKey: "unused",
			namedSecrets: {},
		});
		assert.equal((await sidecar.next()).type, "secret_bootstrapped");

		sidecar.send({
			type: "initialize",
			requestId: "req-2",
			protocolVersion: "0.5.0",
			campaignId: "camp-bridge",
			artifactRoot,
			baseUrl: `http://127.0.0.1:${port}`,
			api: "openai-completions",
			model: "fake-model",
			thinking: "off",
			forceFirstToolCall: false,
			taskId: "nucleobench",
			caseId: "case-bridge",
			seed: 0,
			submissionContractJson,
			submissionContractSha256: sha256(submissionContractJson),
			toolBackend: "remote",
			profileSetSha256,
			profiles: [{
				profileId: "main_research",
				agentsPath,
				agentsSha256,
				skillDirs: [],
				skillDirSha256: [],
			}],
			toolExtensions: [{
				path: extensionPath,
				sha256: extensionSha256,
				toolNames: ["export_research", "compile_candidate_panel"],
			}],
			mcpServers: [],
			networkPolicy: { allowedHosts: [], deniedHosts: [], forbiddenQueryPatterns: [] },
			limits: { wallTimeSeconds: 60, toolCallBudgets: { web_search: 0, web_fetch: 0 } },
			context7Enabled: false,
		});
		assert.equal((await sidecar.next()).type, "initialized");

		sidecar.send({
			type: "run_turn",
			requestId: "req-3",
			protocolVersion: "0.5.0",
			campaignId: "camp-bridge",
			turns: [{
				profileId: "main_research",
				turnId: "turn-bridge-1",
				roundIndex: 0,
				historyFromSeq: 0,
				historyToSeq: 0,
				historyDigest: "a".repeat(64),
				inputDigest: "b".repeat(64),
				message: "run bridge flow",
				forbiddenQueryTerms: [],
			}],
		});

		while (true) {
			const msg = await sidecar.next();
			if (msg.type === "turn_committed") break;
			if (msg.type === "provider_authorization_requested") {
				sidecar.send({
					type: "provider_authorization_result",
					requestId: "req-3",
					protocolVersion: "0.5.0",
					campaignId: "camp-bridge",
					authorizationId: msg.authorizationId,
					providerRequestId: msg.providerRequestId,
					requestDigest: msg.requestDigest,
					authorized: true,
				});
			} else if (msg.type === "submission_validation_requested") {
				const artifacts = msg.artifacts as Array<{ snapshotPath: string }>;
				validatedSnapshotBody = await readFile(join(artifactRoot, artifacts[0]!.snapshotPath), "utf8");
				sidecar.send({
					type: "submission_validation_result",
					requestId: "req-3",
					protocolVersion: "0.5.0",
					campaignId: "camp-bridge",
					validationId: msg.validationId,
					submissionDigest: msg.submissionDigest,
					decision: "accept",
					errors: [],
				});
			} else if (msg.type === "tool_exec_request") {
				const op = String(msg.op);
				const args = msg.args as Record<string, unknown>;
				ops.push(op);
				const replyOk = (result: Record<string, unknown>) => sidecar.send({
					type: "tool_exec_response",
					requestId: "req-3",
					protocolVersion: "0.5.0",
					campaignId: "camp-bridge",
					toolRequestId: msg.toolRequestId,
					ok: true,
					result,
				});
				const replyErr = (code: string, syscall: string, target: string, message: string) => sidecar.send({
					type: "tool_exec_response",
					requestId: "req-3",
					protocolVersion: "0.5.0",
					campaignId: "camp-bridge",
					toolRequestId: msg.toolRequestId,
					ok: false,
					error: { code, syscall, path: target, message },
				});

				if (op === "open") {
					replyOk({ sandboxId: "sb-bridge-1" });
				} else if (op === "mkdir") {
					replyOk({});
				} else if (op === "write_file") {
					const target = String(args.path);
					if (target === "/workspace/candidates.json") {
						candidateWrites += 1;
						if (candidateWrites === 2) {
							replyErr("EIO", "write", target, "simulated candidate push failure");
							continue;
						}
					}
					remoteFiles.set(target, Buffer.from(String(args.dataBase64), "base64"));
					replyOk({});
				} else if (op === "read_file") {
					const target = String(args.path);
					const body = remoteFiles.get(target);
					if (!body) replyErr("ENOENT", "open", target, "no such file");
					else replyOk({ dataBase64: body.toString("base64") });
				} else if (op === "stat") {
					const target = String(args.path);
					const body = remoteFiles.get(target);
					if (!body) replyErr("ENOENT", "stat", target, "no such file");
					else replyOk({ type: "file", size: body.length, realpath: target });
				} else if (op === "put_resource") {
					const target = posix.join("/workspace", String(args.root), String(args.relativePath));
					remoteResources.set(target, Buffer.from(String(args.dataBase64), "base64"));
					replyOk({ path: target });
				} else if (op === "sync") {
					replyOk({ files: remoteFiles.size, bytes: 100, skipped: [] });
				} else if (op === "release") {
					// Commit file must already exist when release arrives!
					const committedDisk = JSON.parse(await readFile(join(artifactRoot, "turns", "turn-bridge-1", "turn_committed.json"), "utf8"));
					assert.equal(committedDisk.turnId, "turn-bridge-1");
					replyOk({ released: true });
				} else {
					replyOk({});
				}
			} else {
				assert.fail(`unexpected frame: ${JSON.stringify(msg)}`);
			}
		}

		// Verify put_resource pushed the exported research file (and NOT pre-seeded AGENTS.md).
		assert.equal(remoteResources.size, 1);
		const [exportedRemotePath, exportedRemoteBuf] = [...remoteResources.entries()][0]!;
		assert.match(exportedRemotePath, /^\/workspace\/\.ldm-resources\/research\/[a-f0-9]{64}\.json$/);
		assert.deepEqual(JSON.parse(exportedRemoteBuf.toString("utf8")), { tag: "round0" });

		// Verify push failure surfaced to the LLM and blocked stale submission!
		assert(seenToolResults.some((item) => item.content.includes("simulated candidate push failure")));
		assert(seenToolResults.some((item) => item.content.includes("stale_remote_artifact")));

		// Verify the accepted submission contains the fresh ["C","D"] candidates, never stale ["A","B"]!
		assert.deepEqual(JSON.parse(validatedSnapshotBody ?? "{}"), { candidates: ["C", "D"] });

		// Verify sync ran before release.
		assert.equal(ops.at(-2), "sync");
		assert.equal(ops.at(-1), "release");

		sidecar.send({
			type: "close",
			requestId: "req-4",
			protocolVersion: "0.5.0",
			campaignId: "camp-bridge",
		});
		assert.equal((await sidecar.next()).type, "closed");
		assert.equal(await sidecar.waitExit(), 0);
	} finally {
		sidecar.kill();
		server.close();
		await rm(root, { recursive: true, force: true });
	}
});

test("sidecar main returns infra_error on sync failure without release, then resyncs via resumeSandboxId and releases on recovery", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-main-sync-recover-"));
	const agentsPath = join(root, "AGENTS.md");
	const artifactRoot = join(root, "artifacts");
	await writeFile(agentsPath, "# Sync recover test\n", "utf8");
	const agentsSha256 = sha256("# Sync recover test\n");
	const submissionContract = {
		contractId: "research_brief",
		toolName: "submit_research",
		payloadSchema: { type: "object", properties: { brief: { type: "string" } }, required: ["brief"], additionalProperties: false },
		artifactRules: [],
		maxValidationAttempts: null,
	};
	const submissionContractJson = JSON.stringify(submissionContract);
	const profileSetSha256 = canonicalSha256([{
		agentsSha256,
		profileId: "main_research",
		skillDirSha256: [],
	}]);

	let step = 0;
	const server = createServer((req, res) => {
		req.resume();
		req.on("end", () => {
			step += 1;
			res.writeHead(200, { "Content-Type": "text/event-stream" });
			const delta = step === 1
				? {
					role: "assistant",
					content: null,
					tool_calls: [{ index: 0, id: "call_submit", type: "function", function: { name: "submit_research", arguments: JSON.stringify({ brief: "recovered" }) } }],
				}
				: { role: "assistant", content: "Done." };
			const finish = step === 1 ? "tool_calls" : "stop";
			const c1 = { id: `cmpl-${step}`, object: "chat.completion.chunk", created: 0, model: "fake-model", choices: [{ index: 0, delta, finish_reason: null }] };
			const c2 = { id: `cmpl-${step}`, object: "chat.completion.chunk", created: 0, model: "fake-model", choices: [{ index: 0, delta: {}, finish_reason: finish }], usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 } };
			res.end(`data: ${JSON.stringify(c1)}\n\ndata: ${JSON.stringify(c2)}\n\ndata: [DONE]\n\n`);
		});
	});
	await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
	const port = (server.address() as AddressInfo).port;
	const sidecar = new SidecarProcess();
	const turnPayload = {
		profileId: "main_research",
		turnId: "turn-sync-recover",
		roundIndex: 0,
		historyFromSeq: 0,
		historyToSeq: 0,
		historyDigest: "a".repeat(64),
		inputDigest: "b".repeat(64),
		message: "submit now",
		forbiddenQueryTerms: [],
	};
	try {
		await sidecar.next(); // ready
		sidecar.send({
			type: "bootstrap_secret",
			requestId: "req-1",
			protocolVersion: "0.5.0",
			campaignId: "camp-recover",
			apiKey: "unused",
			namedSecrets: {},
		});
		assert.equal((await sidecar.next()).type, "secret_bootstrapped");
		sidecar.send({
			type: "initialize",
			requestId: "req-2",
			protocolVersion: "0.5.0",
			campaignId: "camp-recover",
			artifactRoot,
			baseUrl: `http://127.0.0.1:${port}`,
			api: "openai-completions",
			model: "fake-model",
			thinking: "off",
			forceFirstToolCall: false,
			taskId: "dev_d085",
			caseId: "dev_d085",
			seed: 0,
			submissionContractJson,
			submissionContractSha256: sha256(submissionContractJson),
			toolBackend: "remote",
			profileSetSha256,
			profiles: [{
				profileId: "main_research",
				agentsPath,
				agentsSha256,
				skillDirs: [],
				skillDirSha256: [],
			}],
			toolExtensions: [],
			mcpServers: [],
			networkPolicy: { allowedHosts: [], deniedHosts: [], forbiddenQueryPatterns: [] },
			limits: { wallTimeSeconds: 60, toolCallBudgets: {} },
			context7Enabled: false,
			alignment: { builtinTools: ["read", "bash", "edit", "write"], nativeHistory: true },
		});
		assert.equal((await sidecar.next()).type, "initialized");

		// Attempt 1: sync fails -> must return error.code === "infra_error" and MUST NOT call release!
		sidecar.send({
			type: "run_turn",
			requestId: "req-3",
			protocolVersion: "0.5.0",
			campaignId: "camp-recover",
			turns: [turnPayload],
		});
		const attempt1Ops: string[] = [];
		let errFrame: Record<string, unknown> | undefined;
		while (true) {
			const msg = await sidecar.next();
			if (msg.type === "error") {
				errFrame = msg;
				break;
			}
			if (msg.type === "provider_authorization_requested") {
				sidecar.send({
					type: "provider_authorization_result",
					requestId: "req-3",
					protocolVersion: "0.5.0",
					campaignId: "camp-recover",
					authorizationId: msg.authorizationId,
					providerRequestId: msg.providerRequestId,
					requestDigest: msg.requestDigest,
					authorized: true,
				});
			} else if (msg.type === "submission_validation_requested") {
				sidecar.send({
					type: "submission_validation_result",
					requestId: "req-3",
					protocolVersion: "0.5.0",
					campaignId: "camp-recover",
					validationId: msg.validationId,
					submissionDigest: msg.submissionDigest,
					decision: "accept",
					errors: [],
				});
			} else if (msg.type === "tool_exec_request") {
				attempt1Ops.push(String(msg.op));
				if (msg.op === "open") {
					sidecar.send({
						type: "tool_exec_response",
						requestId: "req-3",
						protocolVersion: "0.5.0",
						campaignId: "camp-recover",
						toolRequestId: msg.toolRequestId,
						ok: true,
						result: { sandboxId: "sb-sync-retry-1" },
					});
				} else if (msg.op === "sync") {
					sidecar.send({
						type: "tool_exec_response",
						requestId: "req-3",
						protocolVersion: "0.5.0",
						campaignId: "camp-recover",
						toolRequestId: msg.toolRequestId,
						ok: false,
						error: { code: "EIO", syscall: "sync", path: "/workspace", message: "transient sync failure" },
					});
				} else {
					assert.fail(`unexpected tool op in attempt 1: ${msg.op}`);
				}
			} else {
				assert.fail(`unexpected frame in attempt 1: ${JSON.stringify(msg)}`);
			}
		}
		assert.equal((errFrame?.error as Record<string, unknown>)?.code, "infra_error");
		assert.deepEqual(attempt1Ops, ["open", "sync"]);

		// Attempt 2 (recovery): sends sync with resumeSandboxId, commits, then sends release!
		sidecar.send({
			type: "run_turn",
			requestId: "req-4",
			protocolVersion: "0.5.0",
			campaignId: "camp-recover",
			turns: [turnPayload],
		});
		const syncReq = await sidecar.next();
		assert.equal(syncReq.type, "tool_exec_request");
		assert.equal(syncReq.op, "sync");
		assert.deepEqual(syncReq.args, { resumeSandboxId: "sb-sync-retry-1" });
		sidecar.send({
			type: "tool_exec_response",
			requestId: "req-4",
			protocolVersion: "0.5.0",
			campaignId: "camp-recover",
			toolRequestId: syncReq.toolRequestId,
			ok: true,
			result: { files: 1, bytes: 12, skipped: [] },
		});

		const releaseReq = await sidecar.next();
		assert.equal(releaseReq.type, "tool_exec_request");
		assert.equal(releaseReq.op, "release");
		assert.deepEqual(releaseReq.args, { turnId: "turn-sync-recover" });
		sidecar.send({
			type: "tool_exec_response",
			requestId: "req-4",
			protocolVersion: "0.5.0",
			campaignId: "camp-recover",
			toolRequestId: releaseReq.toolRequestId,
			ok: true,
			result: { released: true },
		});

		const committed = await sidecar.next();
		assert.equal(committed.type, "turn_committed");
		const turns = committed.turns as Array<Record<string, unknown>>;
		assert.equal(turns[0]?.replayed, true);
		assert.equal(turns[0]?.submissionStatus, "accepted");

		sidecar.send({
			type: "close",
			requestId: "req-5",
			protocolVersion: "0.5.0",
			campaignId: "camp-recover",
		});
		assert.equal((await sidecar.next()).type, "closed");
		assert.equal(await sidecar.waitExit(), 0);
	} finally {
		sidecar.kill();
		server.close();
		await rm(root, { recursive: true, force: true });
	}
});
