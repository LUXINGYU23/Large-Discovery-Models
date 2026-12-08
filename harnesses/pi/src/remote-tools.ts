import { lstat, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path, { basename, dirname, posix, resolve } from "node:path";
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
import type { ArtifactFs, ToolBackend, ToolBackendSyncResult } from "./tool-backend.js";

export const MAX_RPC_PAYLOAD_BYTES = 32 * 1024 * 1024;
export const TRUNCATED_HEAD_NOTICE = "[output exceeded 32 MiB RPC limit; earlier bytes truncated]\n";
const TRUNCATED_HEAD_NOTICE_BYTES = Buffer.from(TRUNCATED_HEAD_NOTICE, "utf8");

const PI_BASH_TEMP_NAME = /^pi-bash-[0-9a-f]{16}\.log$/;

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
	private readonly overflowPaths = new Set<string>();

	constructor(
		private readonly profileId: string,
		private readonly hostWorkspace: string,
		private readonly relativeWorkspace: string,
		private readonly executeTool: ToolExecutor,
		private readonly readOnlyGuestPaths: readonly string[] = [],
		private readonly alignment?: AlignmentConfig,
		private readonly remoteEnvironment?: Record<string, unknown>,
	) {}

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
		};
	}

	async open(turnId: string): Promise<Record<string, unknown>> {
		this.activeTurnId = turnId;
		this.overflowPaths.clear();
		try {
			return await this.rpc("open", {
				workspace: this.relativeWorkspace,
				readOnly: [...this.readOnlyGuestPaths],
			});
		} catch (error) {
			this.activeTurnId = null;
			throw error;
		}
	}

	async sync(): Promise<ToolBackendSyncResult> {
		try {
			return await this.rpc("sync", {});
		} finally {
			this.activeTurnId = null;
			this.overflowPaths.clear();
		}
	}

	artifactFs(): ArtifactFs {
		return {
			realpath: async (filePath: string) => {
				const target = guestPath(this.hostWorkspace, filePath);
				const result = await this.rpc("stat", { path: target });
				if (typeof result.realpath !== "string" || result.realpath.length === 0) {
					throw new Error(`remote stat returned invalid realpath for ${target}`);
				}
				return result.realpath;
			},
			stat: async (filePath: string) => {
				const target = guestPath(this.hostWorkspace, filePath);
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
			readFile: async (filePath: string) => this.readRemoteFile(guestPath(this.hostWorkspace, filePath)),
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
		this.overflowPaths.clear();
	}
}
