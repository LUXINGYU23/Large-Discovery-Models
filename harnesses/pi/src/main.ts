import { createInterface } from "node:readline";
import { PiSessionPool } from "./session.js";
import {
	HARNESS_PROTOCOL_VERSION,
	ProtocolError,
	TurnExecutionError,
	parseFrame,
	type InputFrame,
	type ProviderAuthorizationRequest,
	type ProviderAuthorizationResultFrame,
	type SubmissionValidationDecision,
	type SubmissionValidationRequest,
	type SubmissionValidationResultFrame,
	type ToolExecResponseFrame,
} from "./protocol.js";
import { ToolExecBroker } from "./remote-tools.js";
import { Redactor } from "./trace.js";

let apiKey: string | undefined;
let namedSecrets: Record<string, string> | undefined;
let campaignId: string | undefined;
let sessionProtocolVersion: string | undefined;
let pool: PiSessionPool | undefined;
let redactor = new Redactor([]);
let closing = false;
let stdinClosed = false;

type CommandFrame = Exclude<
	InputFrame,
	SubmissionValidationResultFrame | ProviderAuthorizationResultFrame | ToolExecResponseFrame
>;
let activeCommandFrame: CommandFrame | undefined;

class SubmissionValidationBroker {
	private readonly pending = new Map<string, {
		requestId: string;
		submissionDigest: string;
		resolve: (decision: SubmissionValidationDecision) => void;
		reject: (error: Error) => void;
	}>();
	private nextId = 0;

	request(
		frame: { requestId: string; campaignId: string; protocolVersion: string },
		request: SubmissionValidationRequest,
	): Promise<SubmissionValidationDecision> {
		this.nextId += 1;
		const validationId = `${frame.requestId}-validation-${this.nextId.toString().padStart(6, "0")}`;
		const result = new Promise<SubmissionValidationDecision>((resolve, reject) => {
			this.pending.set(validationId, {
				requestId: frame.requestId,
				submissionDigest: request.submissionDigest,
				resolve,
				reject,
			});
		});
		respondTo(frame, "submission_validation_requested", { validationId, ...request });
		return result;
	}

	resolve(frame: SubmissionValidationResultFrame): void {
		const pending = this.pending.get(frame.validationId);
		if (
			!pending
			|| pending.requestId !== frame.requestId
			|| pending.submissionDigest !== frame.submissionDigest
		) {
			throw new ProtocolError("invalid_state", `unknown submission validation: ${frame.validationId}`);
		}
		this.pending.delete(frame.validationId);
		pending.resolve({ decision: frame.decision, errors: frame.errors });
	}

	rejectAll(error: Error): void {
		for (const pending of this.pending.values()) pending.reject(error);
		this.pending.clear();
	}
}

const validations = new SubmissionValidationBroker();

class ProviderAuthorizationBroker {
	private readonly pending = new Map<string, {
		requestId: string;
		campaignId: string;
		providerRequestId: string;
		requestDigest: string;
		resolve: (authorized: boolean) => void;
		reject: (error: Error) => void;
	}>();
	private nextId = 0;

	request(
		frame: { requestId: string; campaignId: string; protocolVersion: string },
		request: ProviderAuthorizationRequest,
	): Promise<boolean> {
		this.nextId += 1;
		const authorizationId = `${frame.requestId}-authorization-${this.nextId.toString().padStart(6, "0")}`;
		const result = new Promise<boolean>((resolve, reject) => {
			this.pending.set(authorizationId, {
				requestId: frame.requestId,
				campaignId: frame.campaignId,
				providerRequestId: request.providerRequestId,
				requestDigest: request.requestDigest,
				resolve,
				reject,
			});
		});
		respondTo(frame, "provider_authorization_requested", { authorizationId, ...request });
		return result;
	}

	resolve(frame: ProviderAuthorizationResultFrame): void {
		const pending = this.pending.get(frame.authorizationId);
		if (
			!pending
			|| pending.requestId !== frame.requestId
			|| pending.campaignId !== frame.campaignId
			|| pending.providerRequestId !== frame.providerRequestId
			|| pending.requestDigest !== frame.requestDigest
		) {
			throw new ProtocolError("invalid_state", `unknown provider authorization: ${frame.authorizationId}`);
		}
		this.pending.delete(frame.authorizationId);
		pending.resolve(frame.authorized);
	}

	rejectAll(error: Error): void {
		for (const pending of this.pending.values()) pending.reject(error);
		this.pending.clear();
	}
}

const authorizations = new ProviderAuthorizationBroker();
const toolExecs = new ToolExecBroker((frame, type, fields) => {
	process.stdout.write(`${JSON.stringify({
		type,
		requestId: frame.requestId,
		protocolVersion: frame.protocolVersion ?? sessionProtocolVersion ?? HARNESS_PROTOCOL_VERSION,
		campaignId: frame.campaignId,
		...fields,
	})}\n`);
});

function respond(value: unknown): void {
	process.stdout.write(`${JSON.stringify(redactor.value(value))}\n`);
}

function respondTo(
	frame: { requestId: string; campaignId: string; protocolVersion?: string },
	type: string,
	fields: Record<string, unknown> = {},
): void {
	respond({
		type,
		requestId: frame.requestId,
		protocolVersion: frame.protocolVersion ?? sessionProtocolVersion ?? HARNESS_PROTOCOL_VERSION,
		campaignId: frame.campaignId,
		...fields,
	});
}

function errorCode(error: unknown): string {
	if (error instanceof TurnExecutionError) {
		if (error.code !== undefined) return error.code;
		if (error.retryable) return "recoverable_turn_error";
		return "sidecar_error";
	}
	return error instanceof ProtocolError ? error.code : "sidecar_error";
}

async function close(): Promise<void> {
	if (closing) return;
	closing = true;
	validations.rejectAll(new Error("harness sidecar is closing"));
	authorizations.rejectAll(new Error("harness sidecar is closing"));
	toolExecs.rejectAll(new Error("harness sidecar is closing"));
	const activePool = pool;
	pool = undefined;
	try {
		await activePool?.close();
	} finally {
		apiKey = undefined;
		namedSecrets = undefined;
		campaignId = undefined;
		sessionProtocolVersion = undefined;
		activeCommandFrame = undefined;
		redactor = new Redactor([]);
	}
}

process.on("SIGTERM", () => {
	void close().finally(() => process.exit(143));
});
process.on("SIGINT", () => {
	void close().finally(() => process.exit(130));
});

respond({ type: "ready", protocolVersion: HARNESS_PROTOCOL_VERSION });

async function handle(frame: CommandFrame): Promise<boolean> {
	if (frame.type === "bootstrap_secret") {
		if (apiKey || namedSecrets || pool) throw new ProtocolError("invalid_state", "bootstrap_secret is accepted exactly once before initialize");
		apiKey = frame.apiKey;
		namedSecrets = frame.namedSecrets;
		campaignId = frame.campaignId;
		sessionProtocolVersion = frame.protocolVersion;
		redactor = new Redactor([apiKey, ...Object.values(namedSecrets)]);
		respondTo(frame, "secret_bootstrapped");
		return true;
	}
	if (frame.campaignId !== campaignId) throw new ProtocolError("invalid_state", "campaignId changed after bootstrap");
	if (frame.protocolVersion !== sessionProtocolVersion) {
		throw new ProtocolError("protocol_mismatch", "protocolVersion changed after bootstrap");
	}
	if (frame.type === "initialize") {
		if (!apiKey || !namedSecrets) throw new ProtocolError("invalid_state", "bootstrap_secret must precede initialize");
		if (pool) throw new ProtocolError("invalid_state", "sidecar is already initialized");
		pool = new PiSessionPool(
			frame,
			apiKey,
			namedSecrets,
			(request, signal) => {
				if (stdinClosed) {
					return Promise.reject(new Error("harness stdin closed"));
				}
				if (!activeCommandFrame) {
					return Promise.reject(new ProtocolError("invalid_state", "no active sidecar command for tool execution"));
				}
				return toolExecs.request(activeCommandFrame, request, signal);
			},
		);
		try {
			await pool.initialize();
		} catch (error) {
			await pool.close();
			pool = undefined;
			throw error;
		}
		apiKey = undefined;
		namedSecrets = undefined;
		respondTo(frame, "initialized", {
			profiles: frame.profiles.map((profile) => profile.profileId),
			manifest: "manifest.json",
		});
		return true;
	}
	if (frame.type === "run_turn") {
		if (!pool) throw new ProtocolError("invalid_state", "sidecar is not initialized");
		const turns = await pool.runTurns(
			frame.turns,
			(request) => (stdinClosed
				? Promise.reject(new Error("harness stdin closed"))
				: validations.request(frame, request)),
			(request) => (stdinClosed
				? Promise.reject(new Error("harness stdin closed"))
				: authorizations.request(frame, request)),
		);
		respondTo(frame, "turn_committed", { turns });
		return true;
	}
	if (frame.type === "close") {
		await close();
		respondTo(frame, "closed");
		return false;
	}
	return true;
}

const lines = createInterface({ input: process.stdin, crlfDelay: Infinity, terminal: false });
let activeCommand: Promise<void> | undefined;
for await (const line of lines) {
	if (!line.trim()) continue;
	let requestId: string | undefined;
	let requestCampaignId: string | undefined;
	let requestType: string | undefined;
	let frame: InputFrame | undefined;
	try {
		const parsed = JSON.parse(line) as { requestId?: unknown; campaignId?: unknown; type?: unknown };
		if (typeof parsed.requestId === "string") requestId = parsed.requestId;
		if (typeof parsed.type === "string") requestType = parsed.type;
		if (typeof parsed.campaignId === "string") {
			requestCampaignId = parsed.campaignId;
		}
	} catch {
		// parseFrame returns the authoritative protocol error below.
	}
	try {
		frame = parseFrame(line);
	} catch (error) {
		if (requestType === "provider_authorization_result" && activeCommand) {
			authorizations.rejectAll(error as Error);
			continue;
		}
		if (requestType === "tool_exec_response" && activeCommand) {
			toolExecs.rejectAll(error as Error);
			continue;
		}
		respond({
			type: "error",
			requestId,
			protocolVersion: sessionProtocolVersion ?? HARNESS_PROTOCOL_VERSION,
			campaignId: requestCampaignId ?? campaignId,
			error: { code: errorCode(error), message: redactor.text((error as Error).message) },
		});
		continue;
	}
	if (frame.type === "submission_validation_result") {
		try {
			validations.resolve(frame);
		} catch (error) {
			respondTo(frame, "error", {
				error: { code: errorCode(error), message: redactor.text((error as Error).message) },
			});
		}
		continue;
	}
	if (frame.type === "provider_authorization_result") {
		try {
			authorizations.resolve(frame);
		} catch (error) {
			authorizations.rejectAll(error as Error);
		}
		continue;
	}
	if (frame.type === "tool_exec_response") {
		try {
			toolExecs.resolve(frame);
		} catch (error) {
			respondTo(frame, "error", {
				error: { code: errorCode(error), message: redactor.text((error as Error).message) },
			});
		}
		continue;
	}
	if (activeCommand) {
		respondTo(frame, "error", {
			error: { code: "invalid_state", message: "sidecar is processing another command" },
		});
		continue;
	}
	const operation = (async () => {
		activeCommandFrame = frame;
		try {
			if (!(await handle(frame))) lines.close();
		} catch (error) {
			const failure = {
				code: errorCode(error),
				message: redactor.text((error as Error).message),
				...(error instanceof TurnExecutionError ? { turnUsage: error.turnUsage } : {}),
			};
			validations.rejectAll(error as Error);
			authorizations.rejectAll(error as Error);
			toolExecs.rejectAll(error as Error);
			respondTo(frame, "error", {
				error: failure,
			});
		} finally {
			if (activeCommandFrame === frame) activeCommandFrame = undefined;
		}
	})();
	activeCommand = operation;
	void operation.finally(() => {
		if (activeCommand === operation) activeCommand = undefined;
	});
}

stdinClosed = true;
const stdinClosedError = new Error("harness stdin closed");
validations.rejectAll(stdinClosedError);
authorizations.rejectAll(stdinClosedError);
toolExecs.rejectAll(stdinClosedError);
await activeCommand;
await close();
