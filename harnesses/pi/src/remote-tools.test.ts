import assert from "node:assert/strict";
import { lstat, mkdir, mkdtemp, readdir, readFile, rm, utimes, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, posix } from "node:path";
import test from "node:test";
import {
	MAX_RPC_PAYLOAD_BYTES,
	RemoteToolController,
	TRUNCATED_HEAD_NOTICE,
	ToolExecBroker,
	buildToolExecError,
	enforceExecOutputLimit,
	normalizeWorkspaceRelativePath,
} from "./remote-tools.js";
import type { ToolExecRequest, ToolExecRequestFrame, ToolExecResponseFrame } from "./protocol.js";
import { snapshotSubmissionArtifacts } from "./submission.js";

class FakeRemoteSandbox {
	readonly files = new Map<string, Buffer>();
	readonly resources = new Map<string, Buffer>();
	readonly released: Array<string | null> = [];
	readonly dirs = new Set<string>(["/workspace", "/workspace/inputs", "/tmp"]);
	readonly symlinks = new Map<string, string>();
	readonly readOnlyPrefixes = ["/workspace/inputs"];
	readonly calls: ToolExecRequest[] = [];
	failWritePaths = new Set<string>();
	failPutResource = false;
	execHandler?: (
		args: Record<string, unknown>,
		signal?: AbortSignal,
	) => Promise<Record<string, unknown>>;

	private isReadOnly(filePath: string): boolean {
		return this.readOnlyPrefixes.some((prefix) => filePath === prefix || filePath.startsWith(`${prefix}/`));
	}

	async handle(request: ToolExecRequest, signal?: AbortSignal): Promise<Record<string, unknown>> {
		this.calls.push(request);
		switch (request.op) {
			case "open":
				return { sandbox_id: "sb-fake-1" };
			case "sync":
				return { files: this.files.size, bytes: 0, skipped: [] };
			case "release":
				this.released.push(request.turnId);
				return { released: true };
			case "put_resource": {
				const root = String(request.args.root);
				const rel = String(request.args.relativePath);
				const target = posix.join("/workspace", root, rel);
				if (this.failPutResource) {
					throw buildToolExecError({ code: "EIO", syscall: "put_resource", path: target, message: "put_resource failed" });
				}
				this.resources.set(target, Buffer.from(String(request.args.dataBase64), "base64"));
				return { path: target };
			}
			case "cancel":
				return {};
			case "mkdir": {
				const target = String(request.args.path);
				if (this.isReadOnly(target)) {
					throw buildToolExecError({ code: "EROFS", syscall: "mkdir", path: target, message: "read-only file system" });
				}
				this.dirs.add(target);
				return {};
			}
			case "write_file": {
				const target = String(request.args.path);
				if (this.failWritePaths.has(target)) {
					throw buildToolExecError({ code: "EIO", syscall: "write", path: target, message: "injected write failure" });
				}
				if (this.isReadOnly(target)) {
					throw buildToolExecError({ code: "EROFS", syscall: "open", path: target, message: "read-only file system" });
				}
				this.dirs.add(posix.dirname(target));
				this.files.set(target, Buffer.from(String(request.args.dataBase64), "base64"));
				return {};
			}
			case "access": {
				const target = String(request.args.path);
				if (!this.files.has(target) && !this.dirs.has(target)) {
					throw buildToolExecError({ code: "ENOENT", syscall: "access", path: target, message: "no such file or directory" });
				}
				return {};
			}
			case "read_file": {
				const target = String(request.args.path);
				const data = this.files.get(target);
				if (!data) {
					throw buildToolExecError({ code: "ENOENT", syscall: "open", path: target, message: "no such file or directory" });
				}
				return { dataBase64: data.toString("base64") };
			}
			case "stat": {
				const target = String(request.args.path);
				const linkTarget = this.symlinks.get(target);
				if (linkTarget) {
					return { type: "file", size: 2, realpath: linkTarget };
				}
				const data = this.files.get(target);
				if (data) {
					return { type: "file", size: data.length, realpath: target };
				}
				if (this.dirs.has(target)) {
					return { type: "dir", size: 0, realpath: target };
				}
				throw buildToolExecError({ code: "ENOENT", syscall: "stat", path: target, message: "no such file or directory" });
			}
			case "exec": {
				if (this.execHandler) return this.execHandler(request.args, signal);
				const command = String(request.args.command);
				if (command === "echo created > /workspace/from_bash.txt && echo ok") {
					this.files.set("/workspace/from_bash.txt", Buffer.from("created\n"));
					return { exitCode: 0, outputBase64: Buffer.from("ok\n").toString("base64"), timedOut: false };
				}
				return { exitCode: 0, outputBase64: "", timedOut: false };
			}
		}
	}
}

function registerRemoteExtension(controller: RemoteToolController): {
	tools: Map<string, any>;
	hooks: Map<string, (event: any) => Promise<any>>;
} {
	const tools = new Map<string, any>();
	const hooks = new Map<string, (event: any) => Promise<any>>();
	controller.createExtension(true)({
		on: (name: string, handler: (event: any) => Promise<any>) => hooks.set(name, handler),
		registerTool: (tool: any) => tools.set(tool.name, tool),
	} as never);
	return { tools, hooks };
}

function registerRemoteTools(controller: RemoteToolController): Map<string, any> {
	return registerRemoteExtension(controller).tools;
}

test("remote tools route read/write/edit/bash/submission over RPC without touching host workspace", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-remote-tools-"));
	const hostWorkspace = join(root, "sessions", "research_01", "workspace");
	const turnRoot = join(root, "sessions", "research_01", "turns", "turn-1");
	await mkdir(hostWorkspace, { recursive: true });
	try {
		const sandbox = new FakeRemoteSandbox();
		const controller = new RemoteToolController(
			"research_01",
			hostWorkspace,
			"sessions/research_01/workspace",
			(req, signal) => sandbox.handle(req, signal),
			["/workspace/inputs"],
			{
				builtinTools: ["read", "bash", "edit", "write"],
				shell: ["/bin/bash", "-c"],
				guestEnv: { HOME: "/home/ldmagent", PATH: "/usr/bin:/bin" },
			},
			{ provider: "cloud", image: "agent:v1" },
		);
		const tools = registerRemoteTools(controller);
		assert.deepEqual([...tools.keys()].sort(), ["bash", "edit", "read", "write"]);

		await controller.open("turn-1");
		assert.deepEqual(sandbox.calls[0], {
			profileId: "research_01",
			turnId: "turn-1",
			op: "open",
			args: { workspace: "sessions/research_01/workspace", readOnly: ["/workspace/inputs"] },
		});

		// Bash writes a file inside remote sandbox.
		const bashRes = await tools.get("bash").execute("b1", { command: "echo created > /workspace/from_bash.txt && echo ok" });
		assert.equal(bashRes.content[0].text, "ok\n");
		const execCall = sandbox.calls.find((c) => c.op === "exec");
		assert.deepEqual(execCall?.args, {
			command: "echo created > /workspace/from_bash.txt && echo ok",
			cwd: "/workspace",
			timeoutSec: null,
			shell: ["/bin/bash", "-c"],
			env: { HOME: "/home/ldmagent", PATH: "/usr/bin:/bin" },
		});

		// Read the file written by bash.
		const readRes = await tools.get("read").execute("r1", { path: "from_bash.txt" });
		assert.equal(readRes.content[0].text, "created\n");

		// Edit the file in remote sandbox.
		await tools.get("edit").execute("e1", {
			path: "from_bash.txt",
			edits: [{ oldText: "created", newText: "edited" }],
		});
		assert.equal(sandbox.files.get("/workspace/from_bash.txt")?.toString("utf8"), "edited\n");

		// Write candidate file in remote sandbox.
		await tools.get("write").execute("w1", { path: "candidate.json", content: '{"value":42}\n' });
		assert.equal(sandbox.files.get("/workspace/candidate.json")?.toString("utf8"), '{"value":42}\n');

		// Snapshot submission artifact strictly through remote ArtifactFs.
		const artifacts = await snapshotSubmissionArtifacts(
			[{ pathPointer: "/candidates/0", allowedSuffixes: [".json"], maxBytes: 1024 }],
			hostWorkspace,
			root,
			turnRoot,
			1,
			{ candidates: ["candidate.json"] },
			controller.artifactFs(),
			controller.workspaceRoot(),
		);
		assert.equal(artifacts.length, 1);
		assert.equal(await readFile(join(root, artifacts[0]!.snapshotPath), "utf8"), '{"value":42}\n');

		// Critical invariant: host workspace has ZERO files before sync!
		assert.deepEqual(await readdir(hostWorkspace), []);

		// Error cases: read missing, write read-only, edit missing, bash non-zero & timeout.
		await assert.rejects(
			tools.get("read").execute("r-miss", { path: "missing.txt" }),
			(error: NodeJS.ErrnoException) => error.code === "ENOENT"
				&& error.message === "ENOENT: no such file or directory, access '/workspace/missing.txt'",
		);
		await assert.rejects(
			tools.get("write").execute("w-ro", { path: "/workspace/inputs/denied.txt", content: "no" }),
			(error: NodeJS.ErrnoException) => error.code === "EROFS"
				&& error.message.includes("EROFS: read-only file system"),
		);
		await assert.rejects(
			tools.get("edit").execute("e-miss", { path: "missing.txt", edits: [{ oldText: "a", newText: "b" }] }),
			/Could not edit file: missing\.txt\. Error code: ENOENT\./,
		);

		sandbox.execHandler = async () => ({
			exitCode: 7,
			outputBase64: Buffer.from("boom\n").toString("base64"),
			timedOut: false,
		});
		await assert.rejects(
			tools.get("bash").execute("b-fail", { command: "exit 7" }),
			/boom[\s\S]*Command exited with code 7/,
		);

		sandbox.execHandler = async () => ({
			exitCode: null,
			outputBase64: Buffer.from("partial\n").toString("base64"),
			timedOut: true,
		});
		await assert.rejects(
			tools.get("bash").execute("b-to", { command: "sleep 10", timeout: 3 }),
			/partial[\s\S]*Command timed out after 3 seconds/,
		);

		await controller.sync();
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("bash >60 KiB overflow relocates temp file to remote /tmp and deletes local copy (success and non-zero exit)", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-remote-overflow-"));
	const hostWorkspace = join(root, "workspace");
	const customTmp = join(root, "host-tmp");
	await mkdir(hostWorkspace, { recursive: true });
	await mkdir(customTmp, { recursive: true });
	const previousTmpdir = process.env.TMPDIR;
	process.env.TMPDIR = customTmp;
	try {
		const sandbox = new FakeRemoteSandbox();
		const controller = new RemoteToolController(
			"research_01",
			hostWorkspace,
			"sessions/research_01/workspace",
			(req, signal) => sandbox.handle(req, signal),
			[],
			{ builtinTools: ["read", "bash", "edit", "write"] },
		);
		const tools = registerRemoteTools(controller);
		await controller.open("turn-1");

		const lines = Array.from({ length: 1200 }, (_, i) => `line-${String(i).padStart(4, "0")}-${"x".repeat(50)}`).join("\n") + "\n";
		const payload = Buffer.from(lines, "utf8");
		assert(payload.length > 60 * 1024, `expected >60 KiB payload, got ${payload.length}`);

		// 1) Normal exit (rc = 0) with >60 KiB output.
		sandbox.execHandler = async () => ({
			exitCode: 0,
			outputBase64: payload.toString("base64"),
			timedOut: false,
		});
		const updates: any[] = [];
		const result = await tools.get("bash").execute("b-big-ok", { command: "big" }, undefined, (u: any) => updates.push(u));
		const remotePath: string = result.details?.fullOutputPath;
		assert.match(remotePath, /^\/tmp\/pi-bash-[0-9a-f]{16}\.log$/);
		assert(result.content[0].text.includes(`Full output: ${remotePath}]`), result.content[0].text);
		assert(!result.content[0].text.includes(customTmp), "host TMPDIR path must be rewritten");
		assert.deepEqual(sandbox.files.get(remotePath), payload);
		// Local temp file must have been removed.
		await assert.rejects(lstat(join(customTmp, remotePath.slice("/tmp/".length))), { code: "ENOENT" });
		assert.deepEqual(await readdir(customTmp), []);
		// Model can also read the relocated overflow file via the read tool, while arbitrary /tmp files stay blocked.
		const readBack = await tools.get("read").execute("r-overflow", { path: remotePath, offset: 1, limit: 2 });
		assert(readBack.content[0].text.startsWith("line-0000-"));
		await assert.rejects(tools.get("read").execute("r-other-tmp", { path: "/tmp/other.log" }), /outside the session workspace/);

		// 2) Non-zero exit (rc = 1) with >60 KiB output.
		sandbox.execHandler = async () => ({
			exitCode: 1,
			outputBase64: payload.toString("base64"),
			timedOut: false,
		});
		let errMessage = "";
		await assert.rejects(
			tools.get("bash").execute("b-big-err", { command: "big-fail" }),
			(error: Error) => {
				errMessage = error.message;
				return error.message.includes("Command exited with code 1");
			},
		);
		const match = errMessage.match(/Full output: (\/tmp\/pi-bash-[0-9a-f]{16}\.log)\]/);
		assert(match, `expected remote /tmp overflow path in error message: ${errMessage}`);
		assert(!errMessage.includes(customTmp), "host TMPDIR path must be rewritten in error message");
		const errRemotePath = match[1]!;
		assert.deepEqual(sandbox.files.get(errRemotePath), payload);
		await assert.rejects(lstat(join(customTmp, errRemotePath.slice("/tmp/".length))), { code: "ENOENT" });
		assert.deepEqual(await readdir(customTmp), []);
	} finally {
		if (previousTmpdir === undefined) delete process.env.TMPDIR;
		else process.env.TMPDIR = previousTmpdir;
		await rm(root, { recursive: true, force: true });
	}
});

test("AbortSignal sends cancel op via ToolExecBroker and aborts bash cleanly", async () => {
	const sent: Array<{ type: string; fields: Record<string, unknown> }> = [];
	const broker = new ToolExecBroker((_frame, type, fields) => {
		sent.push({ type, fields });
	});
	const frame = { requestId: "run-9", campaignId: "camp-1", protocolVersion: "0.5.0" };
	const controller = new RemoteToolController(
		"research_01",
		"/host/workspace",
		"sessions/research_01/workspace",
		(req, signal) => broker.request(frame, req, signal),
		[],
		{ builtinTools: ["read", "bash", "edit", "write"] },
	);
	const tools = registerRemoteTools(controller);
	const abortController = new AbortController();
	const pending = tools.get("bash").execute("b-cancel", { command: "sleep 60" }, abortController.signal);

	assert.equal(sent.length, 1);
	assert.equal(sent[0]?.fields.op, "exec");
	const originalId = String(sent[0]?.fields.toolRequestId);

	abortController.abort();
	await assert.rejects(pending, /Command aborted/);

	assert.equal(sent.length, 2);
	assert.equal(sent[1]?.fields.op, "cancel");
	assert.deepEqual(sent[1]?.fields.args, { toolRequestId: originalId });

	// Late responses for both the cancelled exec and the cancel ack must be absorbed cleanly.
	broker.resolve({
		type: "tool_exec_response",
		requestId: frame.requestId,
		protocolVersion: frame.protocolVersion,
		campaignId: frame.campaignId,
		toolRequestId: originalId,
		ok: true,
		result: { exitCode: null, outputBase64: "", timedOut: false },
	});
	broker.resolve({
		type: "tool_exec_response",
		requestId: frame.requestId,
		protocolVersion: frame.protocolVersion,
		campaignId: frame.campaignId,
		toolRequestId: String(sent[1]?.fields.toolRequestId),
		ok: true,
		result: {},
	});
});

test("ToolExecBroker routes four concurrent interleaved leaf RPCs to their owners and rejects on close", async () => {
	const frames: Array<ToolExecRequestFrame> = [];
	const broker = new ToolExecBroker((frame, type, fields) => {
		frames.push({
			type,
			requestId: frame.requestId,
			protocolVersion: frame.protocolVersion,
			campaignId: frame.campaignId,
			...fields,
		});
	});
	const cmd = { requestId: "run-42", campaignId: "camp-1", protocolVersion: "0.5.0" };
	const profiles = ["research_01", "research_02", "research_03", "research_04"];
	const promises = profiles.map((profileId, idx) => broker.request(cmd, {
		profileId,
		turnId: `round_0001_${profileId}`,
		op: "read_file",
		args: { path: `/workspace/leaf-${idx}.txt` },
	}));
	assert.equal(frames.length, 4);

	// Resolve in reverse / interleaved order, with leaf 2 returning an errno error.
	for (const idx of [3, 1, 2, 0]) {
		const req = frames[idx]!;
		const response: ToolExecResponseFrame = idx === 2
			? {
				type: "tool_exec_response",
				requestId: cmd.requestId,
				protocolVersion: cmd.protocolVersion,
				campaignId: cmd.campaignId,
				toolRequestId: req.toolRequestId,
				ok: false,
				error: { code: "EACCES", syscall: "open", path: `/workspace/leaf-${idx}.txt`, message: "permission denied" },
			}
			: {
				type: "tool_exec_response",
				requestId: cmd.requestId,
				protocolVersion: cmd.protocolVersion,
				campaignId: cmd.campaignId,
				toolRequestId: req.toolRequestId,
				ok: true,
				result: { dataBase64: Buffer.from(`leaf-${idx}`).toString("base64") },
			};
		broker.resolve(response);
	}

	assert.deepEqual(await promises[0], { dataBase64: Buffer.from("leaf-0").toString("base64") });
	assert.deepEqual(await promises[1], { dataBase64: Buffer.from("leaf-1").toString("base64") });
	await assert.rejects(promises[2]!, (err: NodeJS.ErrnoException) => err.code === "EACCES");
	assert.deepEqual(await promises[3], { dataBase64: Buffer.from("leaf-3").toString("base64") });

	// Verify rejectAll rejects pending calls on close.
	const dangling = broker.request(cmd, { profileId: "research_01", turnId: null, op: "sync", args: {} });
	broker.rejectAll(new Error("sidecar closing"));
	await assert.rejects(dangling, /sidecar closing/);
});

test("32 MiB frame limit enforces EFBIG on read_file/write_file and tail retention on exec", async () => {
	const oversized = Buffer.alloc(MAX_RPC_PAYLOAD_BYTES + 16, 0x61);
	const truncated = enforceExecOutputLimit(oversized);
	assert.equal(truncated.truncatedHead, true);
	assert.equal(truncated.output.length, MAX_RPC_PAYLOAD_BYTES);

	const small = Buffer.from("hello");
	assert.deepEqual(enforceExecOutputLimit(small), { output: small, truncatedHead: false });

	const controller = new RemoteToolController(
		"research_01",
		"/host/workspace",
		"sessions/research_01/workspace",
		async (req) => {
			if (req.op === "read_file") {
				return { dataBase64: oversized.toString("base64") };
			}
			return {};
		},
		[],
		{ builtinTools: ["read", "bash", "edit", "write"] },
	);
	const opts = await controller.toolOptions();
	await assert.rejects(
		opts.read!.operations!.readFile("/workspace/huge.bin"),
		(error: NodeJS.ErrnoException) => error.code === "EFBIG",
	);
	await assert.rejects(
		opts.write!.operations!.writeFile("/workspace/huge.bin", oversized.toString("latin1")),
		(error: NodeJS.ErrnoException) => error.code === "EFBIG",
	);
});

test("exec >32 MiB and truncatedHead=true prepend truncation notice without misleading full-output claim", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-remote-trunc-"));
	const hostWorkspace = join(root, "workspace");
	const customTmp = join(root, "host-tmp");
	await mkdir(hostWorkspace, { recursive: true });
	await mkdir(customTmp, { recursive: true });
	const previousTmpdir = process.env.TMPDIR;
	process.env.TMPDIR = customTmp;
	try {
		const sandbox = new FakeRemoteSandbox();
		const controller = new RemoteToolController(
			"research_01",
			hostWorkspace,
			"sessions/research_01/workspace",
			(req, signal) => sandbox.handle(req, signal),
			[],
			{ builtinTools: ["read", "bash", "edit", "write"] },
		);
		const tools = registerRemoteTools(controller);
		await controller.open("turn-1");

		// 1) Direct bashOperations with host truncatedHead=true prepends notice.
		sandbox.execHandler = async () => ({
			exitCode: 0,
			outputBase64: Buffer.from("tail-bytes\n").toString("base64"),
			timedOut: false,
			truncatedHead: true,
		});
		const chunks: Buffer[] = [];
		const opts = await controller.toolOptions();
		await opts.bash!.operations!.exec("big", "/workspace", {
			onData: (chunk) => chunks.push(chunk),
		});
		assert.equal(Buffer.concat(chunks).toString("utf8"), `${TRUNCATED_HEAD_NOTICE}tail-bytes\n`);

		// 2) Full bash tool with >32 MiB output relocates within 32 MiB cap and marks both saved file and inline output.
		const oversized = Buffer.alloc(MAX_RPC_PAYLOAD_BYTES + 64, 0x78);
		oversized.write("\ntail-marker\n", oversized.length - 13, "utf8");
		sandbox.execHandler = async () => ({
			exitCode: 0,
			outputBase64: oversized.toString("base64"),
			timedOut: false,
		});
		const result = await tools.get("bash").execute("b-32m", { command: "huge" });
		const remotePath: string = result.details?.fullOutputPath;
		assert.match(remotePath, /^\/tmp\/pi-bash-[0-9a-f]{16}\.log$/);
		const saved = sandbox.files.get(remotePath);
		assert(saved, "relocated file should exist in remote sandbox");
		assert(saved.length <= MAX_RPC_PAYLOAD_BYTES, `saved file ${saved.length} must fit within 32 MiB`);
		assert(saved.subarray(0, TRUNCATED_HEAD_NOTICE.length).toString("utf8") === TRUNCATED_HEAD_NOTICE);
		assert(result.content[0].text.includes(TRUNCATED_HEAD_NOTICE.trim()), result.content[0].text);
		assert.deepEqual(await readdir(customTmp), []);
	} finally {
		if (previousTmpdir === undefined) delete process.env.TMPDIR;
		else process.env.TMPDIR = previousTmpdir;
		await rm(root, { recursive: true, force: true });
	}
});

test("relocateOverflowFile failure preserves original RPC error without secondary ENOENT", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-remote-relocate-err-"));
	const hostWorkspace = join(root, "workspace");
	const customTmp = join(root, "host-tmp");
	await mkdir(hostWorkspace, { recursive: true });
	await mkdir(customTmp, { recursive: true });
	const previousTmpdir = process.env.TMPDIR;
	process.env.TMPDIR = customTmp;
	try {
		const payload = Buffer.from("a".repeat(64 * 1024), "utf8");
		let writeAttempts = 0;
		const controller = new RemoteToolController(
			"research_01",
			hostWorkspace,
			"sessions/research_01/workspace",
			async (req) => {
				if (req.op === "open") return {};
				if (req.op === "exec") {
					return { exitCode: 0, outputBase64: payload.toString("base64"), timedOut: false };
				}
				if (req.op === "write_file") {
					writeAttempts += 1;
					throw buildToolExecError({
						code: "ENOSPC",
						syscall: "write",
						path: String(req.args.path),
						message: "no space left on device",
					});
				}
				return {};
			},
			[],
			{ builtinTools: ["read", "bash", "edit", "write"] },
		);
		const tools = registerRemoteTools(controller);
		await controller.open("turn-1");

		await assert.rejects(
			tools.get("bash").execute("b-enospc", { command: "big" }),
			(error: NodeJS.ErrnoException) => error.code === "ENOSPC"
				&& error.message.includes("no space left on device")
				&& !error.message.includes("ENOENT"),
		);
		assert.equal(writeAttempts, 1, "relocateOverflowFile must not be retried in catch block");
		assert.deepEqual(await readdir(customTmp), []);
	} finally {
		if (previousTmpdir === undefined) delete process.env.TMPDIR;
		else process.env.TMPDIR = previousTmpdir;
		await rm(root, { recursive: true, force: true });
	}
});

test("normalizeWorkspaceRelativePath strips /workspace/ prefix and rejects escapes", () => {
	assert.equal(normalizeWorkspaceRelativePath("designs.json"), "designs.json");
	assert.equal(normalizeWorkspaceRelativePath("/workspace/sub/designs.json"), "sub/designs.json");
	assert.equal(normalizeWorkspaceRelativePath("/workspace/a/../sub/designs.json"), "sub/designs.json");
	assert.equal(normalizeWorkspaceRelativePath("./sub/designs.json"), "sub/designs.json");

	for (const bad of [
		"",
		"   ",
		".",
		"/workspace",
		"/workspace/",
		"sub/",
		"../outside.json",
		"sub/../../outside.json",
		"/workspace/../etc/passwd",
		"/workspace//../etc/passwd",
		"/etc/passwd",
		"sub\\designs.json",
	]) {
		assert.throws(() => normalizeWorkspaceRelativePath(bad), `expected rejection for ${JSON.stringify(bad)}`);
	}
});

test("host-tool file bridge pre-pulls workspace files, syncs put_resource, pushes compile_candidate_panel, and blocks stale remote artifacts on push failure", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-remote-bridge-"));
	const hostWorkspace = join(root, "sessions", "research_01", "workspace");
	const turnRoot = join(root, "sessions", "research_01", "turns", "turn-1");
	await mkdir(join(hostWorkspace, ".ldm-resources"), { recursive: true });
	// Pre-seeded resource written before open() should not be re-pushed on first tool_result.
	await writeFile(join(hostWorkspace, ".ldm-resources", "AGENTS.md"), "# Seeded\n", "utf8");
	try {
		const sandbox = new FakeRemoteSandbox();
		const controller = new RemoteToolController(
			"research_01",
			hostWorkspace,
			"sessions/research_01/workspace",
			(req, signal) => sandbox.handle(req, signal),
			["/workspace/.web-evidence"],
			undefined,
			undefined,
			"submit_candidates",
		);
		const { tools, hooks } = registerRemoteExtension(controller);
		const onCall = hooks.get("tool_call");
		const onResult = hooks.get("tool_result");
		assert.equal(typeof onCall, "function");
		assert.equal(typeof onResult, "function");
		if (!onCall || !onResult) assert.fail("expected remote bridge hooks");

		await controller.open("turn-1");

		// 1) Pre-pull: strips /workspace/, removes stale host file, creates nested parent dir, pulls remote content.
		await mkdir(join(hostWorkspace, "sub"), { recursive: true });
		await writeFile(join(hostWorkspace, "sub", "designs.json"), '{"stale":true}', "utf8");
		sandbox.files.set("/workspace/sub/designs.json", Buffer.from('{"designs":[{"id":1}]}', "utf8"));
		assert.equal(await onCall({
			type: "tool_call",
			toolCallId: "c1",
			toolName: "compile_candidate_panel",
			input: { designs_path: "/workspace/sub/designs.json" },
		}), undefined);
		assert.equal(await readFile(join(hostWorkspace, "sub", "designs.json"), "utf8"), '{"designs":[{"id":1}]}');

		// Pre-pull deletes stale host copy and silently skips when remote returns ENOENT.
		await writeFile(join(hostWorkspace, "deleted_remote.py"), "old", "utf8");
		assert.equal(await onCall({
			type: "tool_call",
			toolCallId: "c2",
			toolName: "mcp__ldm_policy__validate_policy_draft",
			input: { artifact_path: "deleted_remote.py" },
		}), undefined);
		await assert.rejects(lstat(join(hostWorkspace, "deleted_remote.py")), { code: "ENOENT" });

		// Pre-pull blocks path traversal escape without touching remote RPC.
		const callsBeforeEscape = sandbox.calls.length;
		const blocked = await onCall({
			type: "tool_call",
			toolCallId: "c3",
			toolName: "compile_candidate_panel",
			input: { designs_path: "/workspace/../etc/passwd" },
		});
		assert.equal(blocked?.block, true);
		assert.equal(sandbox.calls.length, callsBeforeEscape);

		// Builtin and terminal tools are ignored by the bridge.
		const callsBeforeBuiltin = sandbox.calls.length;
		assert.equal(await onCall({
			type: "tool_call",
			toolCallId: "c4",
			toolName: "submit_candidates",
			input: { artifact_path: "../ignored.json" },
		}), undefined);
		assert.equal(sandbox.calls.length, callsBeforeBuiltin);

		// 2) Post-push put_resource: pushes only new/modified files under .ldm-resources and .web-evidence.
		await mkdir(join(hostWorkspace, ".ldm-resources", "research"), { recursive: true });
		const exportedPath = join(hostWorkspace, ".ldm-resources", "research", "exp1.json");
		await writeFile(exportedPath, '{"rows":[1,2]}', "utf8");
		assert.equal(await onResult({
			type: "tool_result",
			toolCallId: "r1",
			toolName: "get_measured_history",
			input: {},
			content: [{ type: "text", text: "{}" }],
			details: {},
			isError: false,
		}), undefined);
		assert.equal(sandbox.resources.get("/workspace/.ldm-resources/research/exp1.json")?.toString("utf8"), '{"rows":[1,2]}');
		assert.equal(sandbox.resources.has("/workspace/.ldm-resources/AGENTS.md"), false, "pre-seeded AGENTS.md must not be redundantly pushed");

		// Unchanged file is NOT re-pushed.
		const putCountAfterFirst = sandbox.calls.filter((c) => c.op === "put_resource").length;
		assert.equal(putCountAfterFirst, 1);
		await onResult({
			type: "tool_result",
			toolCallId: "r2",
			toolName: "get_measured_history",
			input: {},
			content: [{ type: "text", text: "{}" }],
			details: {},
			isError: false,
		});
		assert.equal(sandbox.calls.filter((c) => c.op === "put_resource").length, 1);

		// Modified file (different size/mtime) IS re-pushed, and .web-evidence/ syncs too.
		await writeFile(exportedPath, '{"rows":[1,2,3]}', "utf8");
		await utimes(exportedPath, new Date(Date.now() + 2000), new Date(Date.now() + 2000));
		await mkdir(join(hostWorkspace, ".web-evidence"), { recursive: true });
		await writeFile(join(hostWorkspace, ".web-evidence", "doc.md"), "# Evidence\n", "utf8");
		await onResult({
			type: "tool_result",
			toolCallId: "r3",
			toolName: "get_measured_history",
			input: {},
			content: [{ type: "text", text: "{}" }],
			details: {},
			isError: false,
		});
		assert.equal(sandbox.calls.filter((c) => c.op === "put_resource").length, 3);
		assert.equal(sandbox.resources.get("/workspace/.ldm-resources/research/exp1.json")?.toString("utf8"), '{"rows":[1,2,3]}');
		assert.equal(sandbox.resources.get("/workspace/.web-evidence/doc.md")?.toString("utf8"), "# Evidence\n");

		// put_resource failure surfaces error upwards (both via syncResources and tool_result).
		await writeFile(join(hostWorkspace, ".ldm-resources", "research", "exp2.json"), '{"fail":true}', "utf8");
		sandbox.failPutResource = true;
		await assert.rejects(controller.syncResources(), /put_resource failed/);
		const putErrResult = await onResult({
			type: "tool_result",
			toolCallId: "r4",
			toolName: "get_measured_history",
			input: {},
			content: [{ type: "text", text: "{}" }],
			details: {},
			isError: false,
		});
		assert.equal(putErrResult?.isError, true);
		assert.match(putErrResult?.content?.[0]?.text ?? "", /put_resource failed/);
		sandbox.failPutResource = false;
		await controller.syncResources();
		assert.equal(sandbox.resources.get("/workspace/.ldm-resources/research/exp2.json")?.toString("utf8"), '{"fail":true}');

		// 3) compile_candidate_panel post-push succeeds -> writes remote /workspace/candidates.json.
		await writeFile(join(hostWorkspace, "candidates.json"), '{"candidates":["v1"]}', "utf8");
		assert.equal(await onResult({
			type: "tool_result",
			toolCallId: "r5",
			toolName: "compile_candidate_panel",
			input: { designs_path: "/workspace/sub/designs.json" },
			content: [{ type: "text", text: '{"artifact_path":"candidates.json"}' }],
			details: { artifact_path: "candidates.json" },
			isError: false,
		}), undefined);
		assert.equal(sandbox.files.get("/workspace/candidates.json")?.toString("utf8"), '{"candidates":["v1"]}');

		// 4) compile_candidate_panel post-push FAILS -> returns isError: true and invalidates remote /workspace/candidates.json
		// so ArtifactFs / snapshotSubmissionArtifacts refuses to submit the stale remote v1 file.
		await writeFile(join(hostWorkspace, "candidates.json"), '{"candidates":["v2"]}', "utf8");
		sandbox.failWritePaths.add("/workspace/candidates.json");
		const pushErrResult = await onResult({
			type: "tool_result",
			toolCallId: "r6",
			toolName: "compile_candidate_panel",
			input: { designs_path: "/workspace/sub/designs.json" },
			content: [{ type: "text", text: '{"artifact_path":"candidates.json"}' }],
			details: { artifact_path: "candidates.json" },
			isError: false,
		});
		assert.equal(pushErrResult?.isError, true);
		assert.match(pushErrResult?.content?.[0]?.text ?? "", /injected write failure/);
		assert.equal(sandbox.files.get("/workspace/candidates.json")?.toString("utf8"), '{"candidates":["v1"]}');

		// Attempting to snapshot the stale remote candidates.json MUST be rejected!
		await assert.rejects(
			snapshotSubmissionArtifacts(
				[{ pathPointer: "/candidates_path", allowedSuffixes: [".json"], maxBytes: 1024 }],
				hostWorkspace,
				root,
				turnRoot,
				1,
				{ candidates_path: "candidates.json" },
				controller.artifactFs(),
				controller.workspaceRoot(),
			),
			(error: Error) => {
				const detail = JSON.parse(error.message.slice(error.message.indexOf("{")));
				assert.equal(detail.code, "stale_remote_artifact");
				return true;
			},
		);

		// A subsequent successful write_file (e.g. via write tool or re-compiling) clears invalidation!
		sandbox.failWritePaths.delete("/workspace/candidates.json");
		await tools.get("write").execute("w-fix", { path: "candidates.json", content: '{"candidates":["v2"]}' });
		const validArtifacts = await snapshotSubmissionArtifacts(
			[{ pathPointer: "/candidates_path", allowedSuffixes: [".json"], maxBytes: 1024 }],
			hostWorkspace,
			root,
			turnRoot,
			2,
			{ candidates_path: "candidates.json" },
			controller.artifactFs(),
			controller.workspaceRoot(),
		);
		assert.equal(await readFile(join(root, validArtifacts[0]!.snapshotPath), "utf8"), '{"candidates":["v2"]}');

		// 5) sync with resumeSandboxId and release(turnId) send expected RPC payloads.
		await controller.sync("turn-1", "sb-resume-9");
		const syncCall = sandbox.calls.at(-1);
		assert.deepEqual(syncCall, {
			profileId: "research_01",
			turnId: "turn-1",
			op: "sync",
			args: { resumeSandboxId: "sb-resume-9" },
		});
		await controller.release("turn-1");
		const releaseCall = sandbox.calls.at(-1);
		assert.deepEqual(releaseCall, {
			profileId: "research_01",
			turnId: "turn-1",
			op: "release",
			args: { turnId: "turn-1" },
		});
		assert.deepEqual(sandbox.released, ["turn-1"]);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("dirtyRemoteArtifacts persists across failed sync and same-SID open, and clears on new SID, write_file, release, or close", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-remote-dirty-sid-"));
	const hostWorkspace = join(root, "sessions", "research_01", "workspace");
	const turnRoot = join(root, "sessions", "research_01", "turns", "turn-1");
	await mkdir(hostWorkspace, { recursive: true });
	try {
		const sandbox = new FakeRemoteSandbox();
		let nextOpenSid = "sb-same-1";
		let failOpen = false;
		let failSync = false;
		const controller = new RemoteToolController(
			"research_01",
			hostWorkspace,
			"sessions/research_01/workspace",
			async (req, signal) => {
				if (req.op === "open") {
					sandbox.calls.push(req);
					if (failOpen) {
						throw buildToolExecError({ code: "EIO", syscall: "open", path: "/workspace", message: "transient open error" });
					}
					return { sandboxId: nextOpenSid };
				}
				if (req.op === "sync" && failSync) {
					sandbox.calls.push(req);
					throw buildToolExecError({ code: "EIO", syscall: "sync", path: "/workspace", message: "transient sync error" });
				}
				return sandbox.handle(req, signal);
			},
			[],
			undefined,
			undefined,
			"submit_candidates",
		);
		const { tools, hooks } = registerRemoteExtension(controller);
		const onResult = hooks.get("tool_result");
		if (!onResult) assert.fail("expected tool_result hook");

		await controller.open("turn-1");
		sandbox.files.set("/workspace/candidates.json", Buffer.from('{"candidates":["old"]}', "utf8"));
		await writeFile(join(hostWorkspace, "candidates.json"), '{"candidates":["new"]}', "utf8");

		// Inject write_file failure during compile_candidate_panel post-push.
		sandbox.failWritePaths.add("/workspace/candidates.json");
		const pushErr = await onResult({
			type: "tool_result",
			toolCallId: "compile-dirty",
			toolName: "compile_candidate_panel",
			input: { designs_path: "designs.json" },
			content: [{ type: "text", text: '{"artifact_path":"candidates.json"}' }],
			details: { artifact_path: "candidates.json" },
			isError: false,
		});
		assert.equal(pushErr?.isError, true);

		const expectStaleRejection = async (attempt: number) => {
			await assert.rejects(
				snapshotSubmissionArtifacts(
					[{ pathPointer: "/candidates_path", allowedSuffixes: [".json"], maxBytes: 1024 }],
					hostWorkspace,
					root,
					turnRoot,
					attempt,
					{ candidates_path: "candidates.json" },
					controller.artifactFs(),
					controller.workspaceRoot(),
				),
				(error: Error) => {
					const detail = JSON.parse(error.message.slice(error.message.indexOf("{")));
					assert.equal(detail.code, "stale_remote_artifact");
					return true;
				},
			);
		};

		await expectStaleRejection(1);

		// Failed sync MUST NOT clear dirtyRemoteArtifacts.
		failSync = true;
		await assert.rejects(controller.sync("turn-1"), /transient sync error/);
		failSync = false;

		// Failed open followed by re-attaching to the SAME sandboxId MUST retain dirtyRemoteArtifacts.
		failOpen = true;
		await assert.rejects(controller.open("turn-1", "sb-same-1"), /transient open error/);
		failOpen = false;
		await controller.open("turn-1", "sb-same-1");
		await expectStaleRejection(2);

		// A successful write_file to the dirty path clears only that dirty marker.
		sandbox.failWritePaths.delete("/workspace/candidates.json");
		await tools.get("write").execute("w-repair", { path: "candidates.json", content: '{"candidates":["repaired"]}' });
		const repaired = await snapshotSubmissionArtifacts(
			[{ pathPointer: "/candidates_path", allowedSuffixes: [".json"], maxBytes: 1024 }],
			hostWorkspace,
			root,
			turnRoot,
			3,
			{ candidates_path: "candidates.json" },
			controller.artifactFs(),
			controller.workspaceRoot(),
		);
		assert.equal(await readFile(join(root, repaired[0]!.snapshotPath), "utf8"), '{"candidates":["repaired"]}');

		// Re-dirty on sb-same-1, then switch to a NEW sandboxId -> dirty marker clears.
		sandbox.failWritePaths.add("/workspace/candidates.json");
		await onResult({
			type: "tool_result",
			toolCallId: "compile-dirty-2",
			toolName: "compile_candidate_panel",
			input: { designs_path: "designs.json" },
			content: [{ type: "text", text: '{"artifact_path":"candidates.json"}' }],
			details: { artifact_path: "candidates.json" },
			isError: false,
		});
		await expectStaleRejection(4);
		nextOpenSid = "sb-new-2";
		await controller.open("turn-2");
		const freshNewSandbox = await snapshotSubmissionArtifacts(
			[{ pathPointer: "/candidates_path", allowedSuffixes: [".json"], maxBytes: 1024 }],
			hostWorkspace,
			root,
			turnRoot,
			5,
			{ candidates_path: "candidates.json" },
			controller.artifactFs(),
			controller.workspaceRoot(),
		);
		assert.equal(freshNewSandbox.length, 1);

		// Re-dirty on sb-new-2, then release() clears dirty markers; close() also clears dirty markers.
		await onResult({
			type: "tool_result",
			toolCallId: "compile-dirty-3",
			toolName: "compile_candidate_panel",
			input: { designs_path: "designs.json" },
			content: [{ type: "text", text: '{"artifact_path":"candidates.json"}' }],
			details: { artifact_path: "candidates.json" },
			isError: false,
		});
		await expectStaleRejection(6);
		await controller.release("turn-2");
		const afterRelease = await snapshotSubmissionArtifacts(
			[{ pathPointer: "/candidates_path", allowedSuffixes: [".json"], maxBytes: 1024 }],
			hostWorkspace,
			root,
			turnRoot,
			7,
			{ candidates_path: "candidates.json" },
			controller.artifactFs(),
			controller.workspaceRoot(),
		);
		assert.equal(afterRelease.length, 1);

		await controller.open("turn-3");
		await onResult({
			type: "tool_result",
			toolCallId: "compile-dirty-4",
			toolName: "compile_candidate_panel",
			input: { designs_path: "designs.json" },
			content: [{ type: "text", text: '{"artifact_path":"candidates.json"}' }],
			details: { artifact_path: "candidates.json" },
			isError: false,
		});
		await expectStaleRejection(8);
		await controller.close();
		const afterClose = await snapshotSubmissionArtifacts(
			[{ pathPointer: "/candidates_path", allowedSuffixes: [".json"], maxBytes: 1024 }],
			hostWorkspace,
			root,
			turnRoot,
			9,
			{ candidates_path: "candidates.json" },
			controller.artifactFs(),
			controller.workspaceRoot(),
		);
		assert.equal(afterClose.length, 1);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});
