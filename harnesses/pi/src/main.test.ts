import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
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

test("sidecar main announces 0.5.0 ready and accepts 0.4.0 client handshake", async () => {
	const sidecar = new SidecarProcess();
	try {
		const ready = await sidecar.next();
		assert.deepEqual(ready, { type: "ready", protocolVersion: HARNESS_PROTOCOL_VERSION });

		sidecar.send({
			type: "bootstrap_secret",
			requestId: "req-1",
			protocolVersion: "0.4.0",
			campaignId: "camp-legacy",
			apiKey: "unused-key",
			namedSecrets: {},
		});
		const bootstrapped = await sidecar.next();
		assert.deepEqual(bootstrapped, {
			type: "secret_bootstrapped",
			requestId: "req-1",
			protocolVersion: "0.4.0",
			campaignId: "camp-legacy",
		});

		sidecar.send({
			type: "close",
			requestId: "req-2",
			protocolVersion: "0.4.0",
			campaignId: "camp-legacy",
		});
		const closed = await sidecar.next();
		assert.deepEqual(closed, {
			type: "closed",
			requestId: "req-2",
			protocolVersion: "0.4.0",
			campaignId: "camp-legacy",
		});
		assert.equal(await sidecar.waitExit(), 0);
	} finally {
		sidecar.kill();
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
