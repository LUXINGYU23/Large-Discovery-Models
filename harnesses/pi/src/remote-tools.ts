import { lstat, mkdir, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path, { basename, dirname, join, posix, relative, resolve } from "node:path";
import {
	createBashTool,
	createBashToolDefinition,
	createEditTool,
	createEditToolDefinition,
	createReadTool,
	createReadToolDefinition,
	createWriteTool,
	createWriteToolDefinition,
	type BashOperations,
	type ExtensionFactory,
	type ReadOperations,
	type ToolCallEvent,
	type ToolResultEvent,
	type ToolsOptions,
	type WriteOperations,
} from "@earendil-works/pi-coding-agent";
import { GUEST_WORKSPACE, guestPath } from "./gondolin.js";
import {
	ProtocolError,
	type AlignmentConfig,
	type ToolExecError,
	type ToolExecOp,
	type ToolExecRequest,
	type ToolExecResponseFrame,
	type ToolExecutor,
} from "./protocol.js";
import type { ArtifactFs, ResourceRoot, ToolBackend, ToolBackendSyncResult } from "./tool-backend.js";

export const MAX_RPC_PAYLOAD_BYTES = 32 * 1024 * 1024;
export const TRUNCATED_HEAD_NOTICE = "[output exceeded 32 MiB RPC limit; earlier bytes truncated]\n";
const TRUNCATED_HEAD_NOTICE_BYTES = Buffer.from(TRUNCATED_HEAD_NOTICE, "utf8");

const PI_BASH_TEMP_NAME = /^pi-bash-[0-9a-f]{16}\.log$/;
const BUILTIN_REMOTE_TOOLS = new Set<string>(["read", "write", "edit", "bash"]);
const PRE_PULL_INPUT_FIELDS = ["artifact_path", "designs_path"] as const;
const RESOURCE_ROOTS: readonly ResourceRoot[] = [".ldm-resources", ".web-evidence"];

export function normalizeWorkspaceRelativePath(rawPath: string): string {
	const trimmed = rawPath.trim();
	if (!trimmed || trimmed.includes("\\") || trimmed.endsWith("/")) {
		throw new Error(`workspace path is invalid: ${rawPath}`);
	}
	let guestCandidate: string;
	if (trimmed === GUEST_WORKSPACE || trimmed.startsWith(`${GUEST_WORKSPACE}/`)) {
		guestCandidate = posix.normalize(trimmed);
	} else if (trimmed.startsWith("/")) {
		throw new Error(`workspace path escapes ${GUEST_WORKSPACE}: ${rawPath}`);
	} else {
		guestCandidate = posix.resolve(GUEST_WORKSPACE, trimmed);
	}
	if (!guestCandidate.startsWith(`${GUEST_WORKSPACE}/`)) {
		throw new Error(`workspace path escapes ${GUEST_WORKSPACE}: ${rawPath}`);
	}
	const rel = guestCandidate.slice(`${GUEST_WORKSPACE}/`.length);
	if (!rel || rel === "." || rel === ".." || rel.startsWith("../") || rel.endsWith("/")) {
		throw new Error(`workspace path must name a file inside ${GUEST_WORKSPACE}: ${rawPath}`);
	}
	return rel;
}

function isHostAuthoritativeResource(rel: string): boolean {
	return RESOURCE_ROOTS.some((root) => rel === root || rel.startsWith(`${root}/`));
}

function extractRemoteSandboxId(result: Record<string, unknown> | undefined): string | null {
	if (!result) return null;
	if (typeof result.sandboxId === "string" && result.sandboxId.length > 0) return result.sandboxId;
	if (typeof result.sandbox_id === "string" && result.sandbox_id.length > 0) return result.sandbox_id;
	return null;
}

export function enforceExecOutputLimit(output: Buffer, maxBytes = MAX_RPC_PAYLOAD_BYTES): {
	output: Buffer;
	truncatedHead: boolean;
} {
	if (output.length <= maxBytes) {
		return { output, truncatedHead: false };
	}
	return {
		output: output.subarray(output.length - maxBytes),
		truncatedHead: true,
	};
}

export function buildToolExecError(error: ToolExecError): NodeJS.ErrnoException {
	const detail = error.message || error.code;
	let text = `${error.code}: ${detail}`;
	if (error.syscall && error.path) {
		text += `, ${error.syscall} '${error.path}'`;
	} else if (error.syscall) {
		text += `, ${error.syscall}`;
	} else if (error.path) {
		text += `, '${error.path}'`;
	}
	const result = new Error(text) as NodeJS.ErrnoException;
	result.code = error.code;
	if (error.syscall) result.syscall = error.syscall;
	if (error.path) result.path = error.path;
	return result;
}

export class ToolExecBroker {
	private readonly pending = new Map<string, {
		requestId: string;
		campaignId: string;
		resolve: (result: Record<string, unknown>) => void;
		reject: (error: Error) => void;
	}>();
	private readonly cancelled = new Set<string>();
	private nextId = 0;

	constructor(
		private readonly send: (
			frame: { requestId: string; campaignId: string; protocolVersion: string },
			type: "tool_exec_request",
			fields: {
				toolRequestId: string;
				profileId: string;
				turnId: string | null;
				op: ToolExecOp;
				args: Record<string, unknown>;
			},
		) => void,
	) {}

	request(
		frame: { requestId: string; campaignId: string; protocolVersion: string },
		request: ToolExecRequest,
		signal?: AbortSignal,
	): Promise<Record<string, unknown>> {
		if (signal?.aborted) return Promise.reject(new Error("aborted"));
		this.nextId += 1;
		const toolRequestId = `${frame.requestId}-tool-${this.nextId.toString().padStart(6, "0")}`;
		return new Promise<Record<string, unknown>>((resolvePromise, rejectPromise) => {
			const cleanup = () => {
				signal?.removeEventListener("abort", onAbort);
			};
			const onAbort = () => {
				const entry = this.pending.get(toolRequestId);
				if (!entry) return;
				this.pending.delete(toolRequestId);
				this.cancelled.add(toolRequestId);
				cleanup();
				void this.request(frame, {
					profileId: request.profileId,
					turnId: request.turnId,
					op: "cancel",
					args: { toolRequestId },
				}).catch(() => undefined);
				rejectPromise(new Error("aborted"));
			};
			this.pending.set(toolRequestId, {
				requestId: frame.requestId,
				campaignId: frame.campaignId,
				resolve: (result) => {
					cleanup();
					resolvePromise(result);
				},
				reject: (error) => {
					cleanup();
					rejectPromise(error);
				},
			});
			signal?.addEventListener("abort", onAbort, { once: true });
			this.send(frame, "tool_exec_request", {
				toolRequestId,
				profileId: request.profileId,
				turnId: request.turnId,
				op: request.op,
				args: request.args,
			});
		});
	}

	resolve(frame: ToolExecResponseFrame): void {
		const pending = this.pending.get(frame.toolRequestId);
		if (!pending) {
			if (this.cancelled.delete(frame.toolRequestId)) return;
			throw new ProtocolError("invalid_state", `unknown tool execution request: ${frame.toolRequestId}`);
		}
		if (pending.requestId !== frame.requestId || pending.campaignId !== frame.campaignId) {
			throw new ProtocolError("invalid_state", `unknown tool execution request: ${frame.toolRequestId}`);
		}
		this.pending.delete(frame.toolRequestId);
		if (frame.ok) {
			pending.resolve(frame.result);
		} else {
			pending.reject(buildToolExecError(frame.error));
		}
	}

	rejectAll(error: Error): void {
		for (const pending of this.pending.values()) pending.reject(error);
		this.pending.clear();
		this.cancelled.clear();
	}
}

function isPiBashTempPath(candidate: string): boolean {
	const normalized = resolve(candidate);
	return dirname(normalized) === resolve(tmpdir()) && PI_BASH_TEMP_NAME.test(basename(normalized));
}

function remoteTempPath(hostTempPath: string): string {
	return posix.join("/tmp", basename(hostTempPath));
}

function extractOverflowTempPath(message: string): string | undefined {
	let matched: string | undefined;
	for (const match of message.matchAll(/Full output: ([^\]\r\n]+)\]/g)) {
		const candidate = match[1];
		if (candidate && isPiBashTempPath(candidate)) {
			matched = candidate;
		}
	}
	return matched;
}

function rewriteContentPaths<T>(content: T, fromPath: string, toPath: string): T {
	if (!Array.isArray(content)) return content;
	return content.map((block) => {
		if (
			block
			&& typeof block === "object"
			&& "type" in block
			&& block.type === "text"
			&& "text" in block
			&& typeof block.text === "string"
		) {
			return { ...block, text: block.text.split(fromPath).join(toPath) };
		}
		return block;
	}) as T;
}

export class RemoteToolController implements ToolBackend {
	private activeTurnId: string | null = null;
	private activeSandboxId: string | null = null;
	private readonly overflowPaths = new Set<string>();
	private readonly dirtyRemoteArtifacts = new Set<string>();
	private readonly syncedResources = new Map<string, { size: number; mtimeMs: number }>();

	constructor(
		private readonly profileId: string,
		private readonly hostWorkspace: string,
		private readonly relativeWorkspace: string,
		private readonly executeTool: ToolExecutor,
		private readonly readOnlyGuestPaths: readonly string[] = [],
		private readonly alignment?: AlignmentConfig,
		private readonly remoteEnvironment?: Record<string, unknown>,
		private readonly terminalToolName?: string,
	) {}

	private isHostTool(toolName: string): boolean {
		return !BUILTIN_REMOTE_TOOLS.has(toolName) && toolName !== this.terminalToolName;
	}

	private assertNotInvalidated(remotePath: string): void {
		const normalized = posix.normalize(remotePath);
		if (this.dirtyRemoteArtifacts.has(normalized)) {
			throw buildToolExecError({
				code: "ESTALE",
				syscall: "stat",
				path: normalized,
				message: `remote artifact ${normalized} is stale because host-to-sandbox sync failed`,
			});
		}
	}

	private rpc(op: ToolExecOp, args: Record<string, unknown>, signal?: AbortSignal): Promise<Record<string, unknown>> {
		return this.executeTool({
			profileId: this.profileId,
			turnId: this.activeTurnId,
			op,
			args,
		}, signal);
	}

	private resolveReadTarget(filePath: string): string {
		const normalized = posix.normalize(filePath.trim().split(path.sep).join(posix.sep));
		if (this.overflowPaths.has(normalized)) return normalized;
		return guestPath(this.hostWorkspace, filePath);
	}

	private async readRemoteFile(remotePath: string): Promise<Buffer> {
		const result = await this.rpc("read_file", { path: remotePath });
		if (typeof result.dataBase64 !== "string") {
			throw new Error(`remote read_file returned invalid dataBase64 for ${remotePath}`);
		}
		const buffer = Buffer.from(result.dataBase64, "base64");
		if (buffer.length > MAX_RPC_PAYLOAD_BYTES) {
			throw buildToolExecError({
				code: "EFBIG",
				syscall: "read",
				path: remotePath,
				message: "file too large",
			});
		}
		return buffer;
	}

	private async writeRemoteFile(remotePath: string, content: Buffer | string, signal?: AbortSignal): Promise<void> {
		const buffer = typeof content === "string" ? Buffer.from(content, "utf8") : content;
		if (buffer.length > MAX_RPC_PAYLOAD_BYTES) {
			throw buildToolExecError({
				code: "EFBIG",
				syscall: "write",
				path: remotePath,
				message: "file too large",
			});
		}
		await this.rpc("write_file", {
			path: remotePath,
			dataBase64: buffer.toString("base64"),
		}, signal);
		this.dirtyRemoteArtifacts.delete(posix.normalize(remotePath));
	}

	private async collectResourceFiles(root: ResourceRoot): Promise<Array<{
		root: ResourceRoot;
		relativePath: string;
		fullPath: string;
		size: number;
		mtimeMs: number;
	}>> {
		const rootDir = join(this.hostWorkspace, root);
		const found: Array<{
			root: ResourceRoot;
			relativePath: string;
			fullPath: string;
			size: number;
			mtimeMs: number;
		}> = [];
		const walk = async (dir: string): Promise<void> => {
			let entries;
			try {
				entries = await readdir(dir, { withFileTypes: true });
			} catch (error) {
				if ((error as NodeJS.ErrnoException).code === "ENOENT") return;
				throw error;
			}
			entries.sort((a, b) => a.name.localeCompare(b.name));
			for (const entry of entries) {
				const fullPath = join(dir, entry.name);
				const info = await lstat(fullPath);
				if (info.isSymbolicLink()) continue;
				if (info.isDirectory()) {
					await walk(fullPath);
				} else if (info.isFile()) {
					const relativePath = relative(rootDir, fullPath).split(path.sep).join(posix.sep);
					found.push({
						root,
						relativePath,
						fullPath,
						size: info.size,
						mtimeMs: info.mtimeMs,
					});
				}
			}
		};
		await walk(rootDir);
		return found;
	}

	private async snapshotExistingResources(): Promise<void> {
		for (const root of RESOURCE_ROOTS) {
			const files = await this.collectResourceFiles(root);
			for (const file of files) {
				this.syncedResources.set(`${file.root}/${file.relativePath}`, {
					size: file.size,
					mtimeMs: file.mtimeMs,
				});
			}
		}
	}

	async syncResources(roots: readonly ResourceRoot[] = RESOURCE_ROOTS): Promise<void> {
		for (const root of roots) {
			const files = await this.collectResourceFiles(root);
			for (const file of files) {
				const key = `${file.root}/${file.relativePath}`;
				const previous = this.syncedResources.get(key);
				if (previous && previous.size === file.size && previous.mtimeMs === file.mtimeMs) {
					continue;
				}
				if (file.size > MAX_RPC_PAYLOAD_BYTES) {
					throw buildToolExecError({
						code: "EFBIG",
						syscall: "read",
						path: posix.join(GUEST_WORKSPACE, file.root, file.relativePath),
						message: "resource file too large",
					});
				}
				const data = await readFile(file.fullPath);
				if (data.length > MAX_RPC_PAYLOAD_BYTES) {
					throw buildToolExecError({
						code: "EFBIG",
						syscall: "read",
						path: posix.join(GUEST_WORKSPACE, file.root, file.relativePath),
						message: "resource file too large",
					});
				}
				await this.rpc("put_resource", {
					root: file.root,
					relativePath: file.relativePath,
					dataBase64: data.toString("base64"),
				});
				this.syncedResources.set(key, { size: file.size, mtimeMs: file.mtimeMs });
			}
		}
	}

	private async handleHostToolCall(event: ToolCallEvent): Promise<{ block?: boolean; reason?: string } | void> {
		if (!this.isHostTool(event.toolName)) return;
		const input = event.input && typeof event.input === "object" && !Array.isArray(event.input)
			? (event.input as Record<string, unknown>)
			: undefined;
		if (!input) return;
		for (const field of PRE_PULL_INPUT_FIELDS) {
			const rawValue = input[field];
			if (typeof rawValue !== "string") continue;
			let rel: string;
			try {
				rel = normalizeWorkspaceRelativePath(rawValue);
			} catch (error) {
				return { block: true, reason: error instanceof Error ? error.message : String(error) };
			}
			if (isHostAuthoritativeResource(rel)) continue;
			const hostTarget = resolve(this.hostWorkspace, ...rel.split("/"));
			const remotePath = posix.join(GUEST_WORKSPACE, rel);
			if (this.dirtyRemoteArtifacts.has(remotePath)) {
				return {
					block: true,
					reason: `remote artifact ${remotePath} is stale because host-to-sandbox sync failed`,
				};
			}
			try {
				const info = await lstat(hostTarget);
				if (!info.isDirectory()) {
					await rm(hostTarget, { force: true });
				}
			} catch (error) {
				if ((error as NodeJS.ErrnoException).code !== "ENOENT") {
					return {
						block: true,
						reason: `failed to clear stale host file ${rel}: ${error instanceof Error ? error.message : String(error)}`,
					};
				}
			}
			let data: Buffer;
			try {
				data = await this.readRemoteFile(remotePath);
			} catch (error) {
				if ((error as NodeJS.ErrnoException).code === "ENOENT") {
					continue;
				}
				return {
					block: true,
					reason: `failed to fetch remote file ${remotePath}: ${error instanceof Error ? error.message : String(error)}`,
				};
			}
			await mkdir(dirname(hostTarget), { recursive: true });
			await writeFile(hostTarget, data);
		}
	}

	private async handleHostToolResult(event: ToolResultEvent): Promise<{
		content?: ToolResultEvent["content"];
		details?: unknown;
		isError?: boolean;
	} | void> {
		if (!this.isHostTool(event.toolName)) return;
		const details = event.details && typeof event.details === "object" && !Array.isArray(event.details)
			? (event.details as Record<string, unknown>)
			: undefined;
		const errors: string[] = [];
		let staleRemotePath: string | undefined;

		try {
			await this.syncResources();
		} catch (error) {
			errors.push(`failed to sync exported resources to remote sandbox: ${error instanceof Error ? error.message : String(error)}`);
		}

		if (event.toolName === "compile_candidate_panel" && !event.isError) {
			const rawArtifactPath = typeof details?.artifact_path === "string" && details.artifact_path.trim().length > 0
				? details.artifact_path
				: "candidates.json";
			let remotePath = posix.join(GUEST_WORKSPACE, "candidates.json");
			try {
				const rel = normalizeWorkspaceRelativePath(rawArtifactPath);
				remotePath = posix.join(GUEST_WORKSPACE, rel);
				const hostTarget = resolve(this.hostWorkspace, ...rel.split("/"));
				const data = await readFile(hostTarget);
				const remoteDir = posix.dirname(remotePath);
				if (remoteDir !== GUEST_WORKSPACE) {
					await this.rpc("mkdir", { path: remoteDir });
				}
				await this.writeRemoteFile(remotePath, data);
			} catch (error) {
				this.dirtyRemoteArtifacts.add(remotePath);
				staleRemotePath = remotePath;
				errors.push(
					`failed to push compiled artifact to remote sandbox (${remotePath}): ${
						error instanceof Error ? error.message : String(error)
					}`,
				);
			}
		}

		if (errors.length > 0) {
			const errorText = errors.join("; ");
			return {
				content: [{ type: "text", text: errorText }],
				details: {
					...(details ?? {}),
					syncError: errorText,
					...(staleRemotePath === undefined ? {} : { staleRemotePath }),
				},
				isError: true,
			};
		}
	}

	private readOperations(): ReadOperations {
		return {
			readFile: async (filePath) => this.readRemoteFile(this.resolveReadTarget(filePath)),
			access: async (filePath) => {
				await this.rpc("access", { path: this.resolveReadTarget(filePath) });
			},
			detectImageMimeType: async () => null,
		};
	}

	private writeOperations(): WriteOperations {
		return {
			writeFile: async (filePath, content) => {
				await this.writeRemoteFile(guestPath(this.hostWorkspace, filePath), content);
			},
			mkdir: async (directory) => {
				await this.rpc("mkdir", { path: guestPath(this.hostWorkspace, directory) });
			},
		};
	}

	private editOperations() {
		const write = this.writeOperations();
		return {
			readFile: async (filePath: string) => this.readRemoteFile(guestPath(this.hostWorkspace, filePath)),
			writeFile: write.writeFile,
			access: async (filePath: string) => {
				await this.rpc("access", { path: guestPath(this.hostWorkspace, filePath) });
			},
		};
	}

	private bashOperations(onTruncatedHead?: () => void): BashOperations {
		return {
			exec: async (command, cwd, { onData, signal, timeout }) => {
				if (signal?.aborted) throw new Error("aborted");
				const result = await this.rpc("exec", {
					command,
					cwd: guestPath(this.hostWorkspace, cwd),
					timeoutSec: timeout ?? null,
					shell: [...(this.alignment?.shell ?? ["/bin/sh", "-lc"])],
					env: this.alignment?.guestEnv ? { ...this.alignment.guestEnv } : null,
				}, signal);
				const rawBase64 = result.outputBase64 ?? "";
				if (typeof rawBase64 !== "string") {
					throw new Error("remote exec returned invalid outputBase64");
				}
				const rawOutput = rawBase64.length > 0 ? Buffer.from(rawBase64, "base64") : Buffer.alloc(0);
				const { output, truncatedHead: localTruncatedHead } = enforceExecOutputLimit(rawOutput);
				const truncatedHead = localTruncatedHead || result.truncatedHead === true;
				if (truncatedHead) {
					onTruncatedHead?.();
					const maxTailBytes = Math.max(0, MAX_RPC_PAYLOAD_BYTES - TRUNCATED_HEAD_NOTICE_BYTES.length);
					const tail = output.length > maxTailBytes ? output.subarray(output.length - maxTailBytes) : output;
					onData(TRUNCATED_HEAD_NOTICE_BYTES);
					if (tail.length > 0) onData(tail);
				} else if (output.length > 0) {
					onData(output);
				}
				if (signal?.aborted) throw new Error("aborted");
				if (result.timedOut === true) {
					throw new Error(`timeout:${timeout ?? "limit"}`);
				}
				const exitCode = typeof result.exitCode === "number" ? result.exitCode : null;
				return { exitCode };
			},
		};
	}

	private async relocateOverflowFile(hostTmpPath: string, signal?: AbortSignal): Promise<string> {
		const remotePath = remoteTempPath(hostTmpPath);
		try {
			const info = await lstat(hostTmpPath);
			if (!info.isFile() || info.isSymbolicLink()) {
				throw new Error(`unexpected bash overflow file: ${hostTmpPath}`);
			}
			const data = await readFile(hostTmpPath);
			await this.writeRemoteFile(remotePath, data, signal);
			this.overflowPaths.add(remotePath);
			return remotePath;
		} finally {
			await rm(hostTmpPath, { force: true });
		}
	}

	private async executeBash(
		id: string,
		params: { command: string; timeout?: number },
		signal: AbortSignal | undefined,
		onUpdate: ((partialResult: any) => void) | undefined,
	) {
		let observedTempPath: string | undefined;
		let execTruncatedHead = false;
		const wrappedOnUpdate = (update: any) => {
			const candidate = update?.details?.fullOutputPath;
			if (typeof candidate === "string" && isPiBashTempPath(candidate)) {
				observedTempPath = candidate;
			}
			if (!onUpdate) return;
			if (typeof candidate === "string" && isPiBashTempPath(candidate)) {
				const remotePath = remoteTempPath(candidate);
				onUpdate({
					...update,
					content: rewriteContentPaths(update.content, candidate, remotePath),
					details: { ...update.details, fullOutputPath: remotePath },
				});
				return;
			}
			onUpdate(update);
		};
		const tool = createBashTool(GUEST_WORKSPACE, {
			operations: this.bashOperations(() => { execTruncatedHead = true; }),
		});
		let result: Awaited<ReturnType<typeof tool.execute>>;
		try {
			result = await tool.execute(id, params, signal, wrappedOnUpdate);
		} catch (error) {
			const err = error instanceof Error ? error : new Error(String(error));
			const hostTmpPath = observedTempPath ?? extractOverflowTempPath(err.message);
			if (!hostTmpPath) throw err;
			if (signal?.aborted) {
				await rm(hostTmpPath, { force: true });
				throw err;
			}
			const remotePath = await this.relocateOverflowFile(hostTmpPath);
			err.message = err.message.split(hostTmpPath).join(remotePath);
			const notice = TRUNCATED_HEAD_NOTICE.trim();
			if (execTruncatedHead && !err.message.includes(notice)) {
				err.message += `\n${notice}`;
			}
			throw err;
		}
		const detailPath = (result.details as { fullOutputPath?: unknown } | undefined)?.fullOutputPath;
		const rawPath = observedTempPath ?? (typeof detailPath === "string" ? detailPath : undefined);
		const hostTmpPath = rawPath && isPiBashTempPath(rawPath) ? rawPath : undefined;
		if (!hostTmpPath) return result;
		const remotePath = await this.relocateOverflowFile(hostTmpPath, signal);
		const content = rewriteContentPaths(result.content, hostTmpPath, remotePath);
		const notice = TRUNCATED_HEAD_NOTICE.trim();
		if (execTruncatedHead && Array.isArray(content)) {
			const last = content.at(-1);
			if (last && last.type === "text" && !last.text.includes(notice)) {
				content[content.length - 1] = { ...last, text: `${last.text}\n${notice}` };
			}
		}
		return {
			...result,
			content,
			details: result.details && typeof result.details === "object"
				? { ...result.details, fullOutputPath: remotePath }
				: result.details,
		};
	}

	async toolOptions(): Promise<ToolsOptions> {
		return {
			read: { operations: this.readOperations() },
			write: { operations: this.writeOperations() },
			edit: { operations: this.editOperations() },
			bash: { operations: this.bashOperations() },
		};
	}

	createExtension(writeEnabled = true): ExtensionFactory {
		return (pi) => {
			const hostWorkspace = this.hostWorkspace;
			const aligned = this.alignment?.builtinTools !== undefined;
			const localRead = aligned ? createReadToolDefinition(hostWorkspace) : createReadTool(hostWorkspace);
			const localWrite = aligned ? createWriteToolDefinition(hostWorkspace) : createWriteTool(hostWorkspace);
			const localBash = aligned ? createBashToolDefinition(hostWorkspace) : createBashTool(hostWorkspace);
			const localEdit = createEditToolDefinition(hostWorkspace);

			pi.registerTool({
				...localRead,
				execute: async (id, params, signal, onUpdate) => createReadTool(GUEST_WORKSPACE, {
					operations: this.readOperations(),
				}).execute(id, params, signal, onUpdate),
			});
			if (writeEnabled) {
				pi.registerTool({
					...localWrite,
					execute: async (id, params, signal, onUpdate) => createWriteTool(GUEST_WORKSPACE, {
						operations: this.writeOperations(),
					}).execute(id, params, signal, onUpdate),
				});
			}
			if (this.alignment?.builtinTools?.includes("edit")) {
				pi.registerTool({
					...localEdit,
					execute: async (id, params, signal, onUpdate) => createEditTool(GUEST_WORKSPACE, {
						operations: this.editOperations(),
					}).execute(id, params, signal, onUpdate),
				});
			}
			pi.registerTool({
				...localBash,
				execute: async (id, params, signal, onUpdate) => this.executeBash(id, params, signal, onUpdate),
			});
			pi.on("tool_call", (event) => this.handleHostToolCall(event));
			pi.on("tool_result", (event) => this.handleHostToolResult(event));
		};
	}

	async open(turnId: string, resumeSandboxId?: string): Promise<Record<string, unknown>> {
		const previousSandboxId = this.activeSandboxId;
		this.activeTurnId = turnId;
		this.overflowPaths.clear();
		this.syncedResources.clear();
		if (resumeSandboxId === undefined) {
			await this.snapshotExistingResources();
		}
		try {
			const result = await this.rpc("open", {
				workspace: this.relativeWorkspace,
				readOnly: [...this.readOnlyGuestPaths],
				...(resumeSandboxId === undefined ? {} : { resumeSandboxId }),
			});
			const openedSandboxId = extractRemoteSandboxId(result) ?? resumeSandboxId ?? null;
			const sameSandbox = openedSandboxId !== null
				&& previousSandboxId !== null
				&& openedSandboxId === previousSandboxId;
			if (!sameSandbox) {
				this.dirtyRemoteArtifacts.clear();
			}
			this.activeSandboxId = openedSandboxId;
			return result;
		} catch (error) {
			this.activeTurnId = null;
			this.syncedResources.clear();
			throw error;
		}
	}

	async sync(turnId?: string, resumeSandboxId?: string): Promise<ToolBackendSyncResult> {
		const effectiveTurnId = turnId ?? this.activeTurnId;
		try {
			return await this.executeTool({
				profileId: this.profileId,
				turnId: effectiveTurnId,
				op: "sync",
				args: {
					...(resumeSandboxId === undefined ? {} : { resumeSandboxId }),
				},
			});
		} finally {
			this.activeTurnId = null;
			this.overflowPaths.clear();
			this.syncedResources.clear();
		}
	}

	async release(turnId?: string): Promise<Record<string, unknown>> {
		const effectiveTurnId = turnId ?? this.activeTurnId;
		const result = await this.executeTool({
			profileId: this.profileId,
			turnId: effectiveTurnId,
			op: "release",
			args: effectiveTurnId ? { turnId: effectiveTurnId } : {},
		});
		this.dirtyRemoteArtifacts.clear();
		this.activeSandboxId = null;
		return result;
	}

	artifactFs(): ArtifactFs {
		return {
			realpath: async (filePath: string) => {
				const target = guestPath(this.hostWorkspace, filePath);
				this.assertNotInvalidated(target);
				const result = await this.rpc("stat", { path: target });
				if (typeof result.realpath !== "string" || result.realpath.length === 0) {
					throw new Error(`remote stat returned invalid realpath for ${target}`);
				}
				this.assertNotInvalidated(result.realpath);
				return result.realpath;
			},
			stat: async (filePath: string) => {
				const target = guestPath(this.hostWorkspace, filePath);
				this.assertNotInvalidated(target);
				const result = await this.rpc("stat", { path: target });
				const type = result.type;
				const size = result.size;
				if (
					(type !== "file" && type !== "dir" && type !== "other")
					|| typeof size !== "number"
					|| !Number.isFinite(size)
					|| size < 0
				) {
					throw new Error(`remote stat returned invalid metadata for ${target}`);
				}
				return {
					isFile: () => type === "file",
					size,
				};
			},
			readFile: async (filePath: string) => {
				const target = guestPath(this.hostWorkspace, filePath);
				this.assertNotInvalidated(target);
				return this.readRemoteFile(target);
			},
		};
	}

	workspaceRoot(): string {
		return GUEST_WORKSPACE;
	}

	async environmentSnapshot(): Promise<Record<string, unknown>> {
		return {
			toolBackend: "remote",
			...(this.remoteEnvironment === undefined ? {} : { remoteEnvironment: this.remoteEnvironment }),
		};
	}

	async close(): Promise<void> {
		this.activeTurnId = null;
		this.activeSandboxId = null;
		this.overflowPaths.clear();
		this.dirtyRemoteArtifacts.clear();
		this.syncedResources.clear();
	}
}
