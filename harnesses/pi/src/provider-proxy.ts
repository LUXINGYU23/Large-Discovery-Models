import { request as httpRequest, type IncomingHttpHeaders, type IncomingMessage, type ServerResponse } from "node:http";
import { request as httpsRequest } from "node:https";
import { createServer, type Server } from "node:http";
import { createHash } from "node:crypto";
import { readFile, readdir, stat } from "node:fs/promises";
import { join } from "node:path";
import { Redactor, TraceWriter, safeHeaders, sha256, atomicJson } from "./trace.js";
import type { CompactionConfig, ProviderAuthorizer, ProviderTokens } from "./protocol.js";

interface ActiveTurn {
	profileId: string;
	sessionId: string;
	turnId: string;
	turnRoot: string;
	requestCount: number;
	authorizedCount: number;
	authorize: ProviderAuthorizer;
	trace: TraceWriter;
	pending: Set<Promise<void>>;
}

export interface ProviderTurnSummary {
	providerCalls: number;
	artifactBytes: number;
	tokens: ProviderTokens;
}

function joinTargetUrl(baseUrl: URL, suffix: string, search: string): URL {
	const target = new URL(baseUrl);
	const basePath = target.pathname.replace(/\/+$/, "");
	const suffixPath = suffix.startsWith("/") ? suffix : `/${suffix}`;
	target.pathname = `${basePath}${suffixPath}` || "/";
	target.search = search;
	target.hash = "";
	return target;
}

function responseHeaders(headers: IncomingHttpHeaders): Record<string, string | string[]> {
	const result: Record<string, string | string[]> = {};
	for (const [name, value] of Object.entries(headers)) {
		if (value !== undefined) result[name] = value;
	}
	return result;
}

const SUMMARY_CONTEXT_MARGIN = 8192;

function summaryCapacity(payload: Record<string, unknown>, config: CompactionConfig) {
	const input = config.wireApi === "responses" ? [payload.instructions, payload.input] : payload.messages;
	// Estimate on the provider-specific request, including system instructions and any previous summary.
	// Pi can send separate history and turn-prefix requests. Each gets its own output reserve.
	const estimatedInputTokens = Math.ceil(Buffer.byteLength(JSON.stringify(input ?? []), "utf8") / 3);
	const requestedOutput = config.wireApi === "responses" ? payload.max_output_tokens
		: payload.max_completion_tokens ?? payload.max_tokens;
	const reservedOutputTokens = typeof requestedOutput === "number" && requestedOutput > 0
		? requestedOutput : config.maxOutputTokens;
	return { estimatedInputTokens, reservedOutputTokens, marginTokens: SUMMARY_CONTEXT_MARGIN,
		contextWindow: config.contextWindow };
}

export class ProviderProxy {
	private readonly targetBaseUrl: URL;
	private readonly redactor: Redactor;
	private readonly activeTurns = new Map<string, ActiveTurn>();
	private server: Server | undefined;
	private port: number | undefined;

	constructor(baseUrl: string, private readonly apiKey: string, private readonly campaignId: string,
		private readonly requestBody: Record<string, unknown> = {},
		private readonly auth: "bearer" | "google_api_key" = "bearer",
		private readonly summary?: { config: CompactionConfig; apiKey: string }) {
		if (auth !== "bearer" && auth !== "google_api_key") throw new Error("unsupported provider authentication");
		const reserved = ["model", "input", "messages", "stream", "tools", "instructions"];
		if (reserved.some((key) => key in requestBody)) throw new Error("provider options cannot override protocol fields");
		this.targetBaseUrl = new URL(baseUrl);
		if (this.targetBaseUrl.protocol !== "http:" && this.targetBaseUrl.protocol !== "https:") {
			throw new Error("provider base URL must use HTTP(S)");
		}
		if (this.targetBaseUrl.username || this.targetBaseUrl.password || this.targetBaseUrl.search || this.targetBaseUrl.hash) {
			throw new Error("provider base URL must not contain credentials, query parameters, or a fragment");
		}
		this.redactor = new Redactor([apiKey, ...(summary ? [summary.apiKey] : [])]);
	}

	async start(): Promise<void> {
		if (this.server) return;
		this.server = createServer((request, response) => {
			void this.forward(request, response);
		});
		await new Promise<void>((resolve, reject) => {
			this.server?.once("error", reject);
			this.server?.listen(0, "127.0.0.1", () => resolve());
		});
		const address = this.server.address();
		if (!address || typeof address === "string") throw new Error("provider proxy did not bind a TCP port");
		this.port = address.port;
	}

	baseUrl(profileId: string): string {
		if (!this.port) throw new Error("provider proxy is not started");
		return `http://127.0.0.1:${this.port}/${encodeURIComponent(profileId)}`;
	}

	async beginTurn(
		profileId: string,
		sessionId: string,
		turnId: string,
		turnRoot: string,
		authorize: ProviderAuthorizer,
	): Promise<void> {
		if (this.activeTurns.has(profileId)) throw new Error(`profile already has an active turn: ${profileId}`);
		const recovered = await existingTrace(turnRoot, turnId);
		this.activeTurns.set(profileId, {
			profileId,
			sessionId,
			turnId,
			turnRoot,
			requestCount: recovered.requestCount,
			authorizedCount: recovered.authorizedCount,
			authorize,
			trace: new TraceWriter(turnRoot, this.redactor, recovered.artifactBytes),
			pending: new Set(),
		});
	}

	async recoveredTurnSummary(turnRoot: string, turnId: string): Promise<ProviderTurnSummary> {
		const recovered = await existingTrace(turnRoot, turnId);
		return { providerCalls: recovered.authorizedCount, artifactBytes: recovered.artifactBytes,
			tokens: await providerTokens(turnRoot, turnId) };
	}

	async endTurn(profileId: string): Promise<ProviderTurnSummary> {
		const active = this.activeTurns.get(profileId);
		if (!active) return { providerCalls: 0, artifactBytes: 0, tokens: zeroTokens() };
		this.activeTurns.delete(profileId);
		await Promise.allSettled([...active.pending]);
		await active.trace.flush();
		return { providerCalls: active.authorizedCount, artifactBytes: active.trace.bytes,
			tokens: await providerTokens(active.turnRoot, active.turnId) };
	}

	async close(): Promise<void> {
		if (!this.server) return;
		const server = this.server;
		this.server = undefined;
		this.port = undefined;
		const closed = new Promise<void>((resolve, reject) => {
			server.close((error) => (error ? reject(error) : resolve()));
		});
		server.closeAllConnections();
		await closed;
	}

	private async readRequest(request: IncomingMessage): Promise<Buffer> {
		const chunks: Buffer[] = [];
		for await (const chunk of request) chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
		return Buffer.concat(chunks);
	}

	private async reject(response: ServerResponse, status: number, message: string): Promise<void> {
		response.writeHead(status, { "content-type": "application/json" });
		response.end(JSON.stringify({ error: { message, type: "ldm_harness_transport_error" } }));
	}

	private async forward(request: IncomingMessage, response: ServerResponse): Promise<void> {
		try {
			const incoming = new URL(request.url ?? "/", "http://127.0.0.1");
			const segments = incoming.pathname.split("/").filter(Boolean);
			const encodedProfile = segments.shift();
			if (!encodedProfile) return await this.reject(response, 404, "missing profile route");
			const profileId = decodeURIComponent(encodedProfile);
			const compaction = segments[0] === "compaction";
			if (compaction) segments.shift();
			const route = compaction ? this.summary : undefined;
			const suffix = segments.join("/");
			if (route && suffix !== (route.config.wireApi === "responses" ? "responses" : "chat/completions"))
				return await this.reject(response, 400, "compaction protocol mismatch");
			const active = this.activeTurns.get(profileId);
			if (!active) return await this.reject(response, 409, "profile has no active turn");
			active.requestCount += 1;
			const requestId = `${active.turnId}-provider-${active.requestCount}`;
			let body = await this.readRequest(request);
			let model: string | undefined;
			let capacity: ReturnType<typeof summaryCapacity> | undefined;
			// Research overrides do not change native summary reasoning. A null output
			// limit explicitly delegates both research and summary limits to the provider.
			if (request.method === "POST" && ["responses", "chat/completions"].includes(segments.join("/"))) {
				const payload = JSON.parse(body.toString("utf8"));
				if (!payload || typeof payload !== "object" || Array.isArray(payload)) throw new Error("provider request must be an object");
				model = typeof payload.model === "string" ? payload.model : undefined;
				if (route) {
					if (model !== route.config.model) throw new Error("compaction model mismatch");
					if (payload.tools?.length || payload.tool_choice) throw new Error("compaction cannot call tools");
					Object.assign(payload, route.config.providerRequestBody);
					capacity = summaryCapacity(payload, route.config);
					const { estimatedInputTokens, reservedOutputTokens, marginTokens, contextWindow } = capacity;
					if (estimatedInputTokens + reservedOutputTokens + marginTokens > contextWindow) {
						await active.trace.append("provider_index.jsonl", { type: "compaction_capacity_rejected", requestId,
							purpose: "compaction", model, wireApi: route.config.wireApi, capacity });
						return await this.reject(response, 400, `Compaction input exceeds configured summary context capacity `
							+ `(estimated input ${estimatedInputTokens}, output reserve ${reservedOutputTokens}, `
							+ `margin ${marginTokens}, context ${contextWindow}); history was not truncated`);
					}
				} else if (!compaction) Object.assign(payload, this.requestBody);
				for (const key of ["max_output_tokens", "max_tokens", "max_completion_tokens"]) {
					if (!route && this.requestBody[key] === null) delete payload[key];
				}
				body = Buffer.from(JSON.stringify(payload));
			}
			const capturedRequest = this.redactor.buffer(body);
			const target = joinTargetUrl(route ? new URL(route.config.baseUrl) : this.targetBaseUrl, suffix, incoming.search);
			const identity = { purpose: compaction ? "compaction" : "research", model,
				wireApi: suffix === "responses" ? "responses" : "chat_completions" };
			await active.trace.writeRaw(join("provider", `${requestId}.request.bin`), capturedRequest);
			const requestDigest = sha256(JSON.stringify({
				method: request.method ?? "POST", url: target.toString(), bodySha256: sha256(body),
			}));
			const authorized = await active.authorize({
				profileId, turnId: active.turnId, providerRequestId: requestId, requestDigest,
			});
			if (!authorized) {
				await active.trace.append("provider_index.jsonl", {
					type: "provider_authorization_denied", campaignId: this.campaignId,
					profileId, sessionId: active.sessionId, turnId: active.turnId,
					requestId, requestDigest,
				});
				return await this.reject(response, 403, "provider authorization denied");
			}
			if (response.destroyed) return;
			if (this.activeTurns.get(profileId) !== active) {
				return await this.reject(response, 409, "turn ended before provider dispatch");
			}
			await active.trace.writeRaw(join("provider", `${requestId}.authorized.json`), Buffer.from(JSON.stringify({ requestDigest, ...identity })));
			active.authorizedCount += 1;

			const headers: Record<string, string | string[]> = {};
			for (const [name, value] of Object.entries(request.headers)) {
				if (value !== undefined && name.toLowerCase() !== "host" && name.toLowerCase() !== "authorization" && name.toLowerCase() !== "x-goog-api-key") {
					headers[name] = value;
				}
			}
			const auth = route?.config.providerAuth ?? this.auth;
			const apiKey = route?.apiKey ?? this.apiKey;
			if (auth === "google_api_key") headers["x-goog-api-key"] = apiKey;
			else headers.authorization = `Bearer ${apiKey}`;
			headers.host = target.host;
			headers["accept-encoding"] = "identity";
			delete headers["transfer-encoding"];
			headers["content-length"] = String(body.length);

			const requester = target.protocol === "https:" ? httpsRequest : httpRequest;
			let resolveExchange!: () => void;
			const exchangeDone = new Promise<void>(resolve => { resolveExchange = resolve; });
			active.pending.add(exchangeDone);
			const finishExchange = () => { active.pending.delete(exchangeDone); resolveExchange(); };
			const upstream = requester(
				target,
				{ method: request.method ?? "POST", headers },
				(upstreamResponse) => {
					response.writeHead(upstreamResponse.statusCode ?? 502, upstreamResponse.headers);
					let chunkIndex = 0;
					let responseBytes = 0;
					const responseHash = createHash("sha256");
					const responseRedactor = this.redactor.stream();
					upstreamResponse.on("data", (value: Buffer | string) => {
						const chunk = Buffer.isBuffer(value) ? value : Buffer.from(value);
						const captured = responseRedactor.update(chunk);
						chunkIndex += 1;
						responseBytes += captured.length;
						responseHash.update(captured);
						try {
							if (captured.length) {
								void active.trace.writeRaw(join("provider", `${requestId}.response.bin`), captured);
							}
							response.write(chunk);
						} catch (error) {
							upstreamResponse.destroy(error as Error);
						}
					});
					upstreamResponse.on("end", () => {
						const tail = responseRedactor.end();
						if (tail.length) {
							responseBytes += tail.length;
							responseHash.update(tail);
							void active.trace.writeRaw(join("provider", `${requestId}.response.bin`), tail);
						}
						void active.trace.append("provider_index.jsonl", {
							type: "provider_exchange",
							...identity,
							...(capacity ? { capacity } : {}),
							campaignId: this.campaignId,
							profileId: active.profileId,
							sessionId: active.sessionId,
							requestId,
							turnId: active.turnId,
							request: {
								method: request.method ?? "POST",
								url: target.toString(),
								headers: safeHeaders(request.headers),
								bytes: body.length,
								sha256: sha256(capturedRequest),
								artifact: `provider/${requestId}.request.bin`,
							},
							response: {
								status: upstreamResponse.statusCode,
								headers: safeHeaders(responseHeaders(upstreamResponse.headers)),
								chunks: chunkIndex,
								bytes: responseBytes,
								sha256: responseHash.digest("hex"),
								artifact: `provider/${requestId}.response.bin`,
							},
						});
						response.end();
						finishExchange();
					});
					upstreamResponse.on("error", (error) => { response.destroy(error); finishExchange(); });
				},
			);
			upstream.on("error", async (error) => {
				await active.trace.append("provider_index.jsonl", {
					type: "provider_transport_error",
					...identity,
					campaignId: this.campaignId,
					profileId: active.profileId,
					sessionId: active.sessionId,
					requestId,
					turnId: active.turnId,
					message: this.redactor.text(error.message),
				});
				if (!response.headersSent) await this.reject(response, 502, "provider transport failed");
				else response.destroy(error);
				finishExchange();
			});
			upstream.end(body);
			response.once("close", () => { if (!response.writableFinished) upstream.destroy(); });
		} catch (error) {
			if (!response.headersSent) await this.reject(response, 500, this.redactor.text((error as Error).message));
			else response.destroy(error as Error);
		}
	}
}

export function zeroTokens(): ProviderTokens {
	return { input: 0, cachedInput: 0, output: 0, reasoning: 0 };
}

function count(value: unknown): number {
	return typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? value : 0;
}

/** Responses / Chat usage from the terminal stream event or a plain JSON body. */
export function responseTokens(body: string): ProviderTokens {
	const tokens = zeroTokens();
	const payloads = body.includes("\ndata:") || body.startsWith("data:") || body.startsWith("event:")
		? body.split("\n").filter((line) => line.startsWith("data:")).map((line) => line.slice(5).trim())
		: [body];
	let usage: Record<string, unknown> | undefined;
	for (const text of payloads) {
		if (!text.includes("\"usage\"")) continue;
		try {
			const value = JSON.parse(text) as { usage?: unknown; response?: { usage?: unknown } };
			const candidate = value.response?.usage ?? value.usage;
			if (candidate && typeof candidate === "object") usage = candidate as Record<string, unknown>;
		} catch {
			// A truncated or non-JSON chunk carries no usable count.
		}
	}
	if (!usage) return tokens;
	const input = (usage.input_tokens_details ?? usage.prompt_tokens_details) as Record<string, unknown> | undefined;
	const output = (usage.output_tokens_details ?? usage.completion_tokens_details) as Record<string, unknown> | undefined;
	tokens.input = count(usage.input_tokens ?? usage.prompt_tokens);
	tokens.cachedInput = count(input?.cached_tokens);
	// Google Chat reports visible completion and reasoning separately. total-input
	// includes both, while normal OpenAI already includes reasoning in completion.
	tokens.output = usage.output_tokens !== undefined ? count(usage.output_tokens)
		: Math.max(count(usage.completion_tokens), count(usage.total_tokens) - tokens.input);
	tokens.reasoning = count(output?.reasoning_tokens);
	return tokens;
}

/** Summed from the persisted responses, so a recovered turn reports the same counts as the live one. */
async function providerTokens(turnRoot: string, turnId: string): Promise<ProviderTokens> {
	const total = zeroTokens();
	const groups: Record<string, { model: string; purpose: string; calls: number; tokens: ProviderTokens }> = {};
	const providerRoot = join(turnRoot, "provider");
	let names: string[] = [];
	try {
		names = await readdir(providerRoot);
	} catch (error) {
		if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
	}
	for (const name of names) {
		if (!name.startsWith(`${turnId}-provider-`) || !name.endsWith(".response.bin")) continue;
		const tokens = responseTokens(await readFile(join(providerRoot, name), "utf8"));
		let identity: { model?: string; purpose?: string } = {};
		try { identity = JSON.parse(await readFile(join(providerRoot, name.replace(".response.bin", ".authorized.json")), "utf8")); }
		catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error; }
		const model = identity.model ?? "legacy-unspecified", purpose = identity.purpose ?? "legacy-unspecified";
		const key = JSON.stringify([purpose, model]);
		const group = groups[key] ??= { model, purpose, calls: 0, tokens: zeroTokens() };
		group.calls += 1;
		for (const key of ["input", "cachedInput", "output", "reasoning"] as const) group.tokens[key] += tokens[key];
		total.input += tokens.input;
		total.cachedInput += tokens.cachedInput;
		total.output += tokens.output;
		total.reasoning += tokens.reasoning;
	}
	await atomicJson(join(turnRoot, "provider-usage.json"), { turnId, total, byModelAndPurpose: Object.values(groups) });
	return total;
}

async function existingTrace(turnRoot: string, turnId: string): Promise<{
	requestCount: number; authorizedCount: number; artifactBytes: number;
}> {
	let artifactBytes = 0;
	let requestCount = 0;
	let authorizedCount = 0;
	const providerRoot = join(turnRoot, "provider");
	let names: string[] = [];
	try {
		names = await readdir(providerRoot);
	} catch (error) {
		if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
	}
	for (const name of names) {
		artifactBytes += (await stat(join(providerRoot, name))).size;
		const prefix = turnId + "-provider-";
		if (name.startsWith(prefix) && name.endsWith(".authorized.json")) authorizedCount += 1;
		if (!name.startsWith(prefix) || !name.endsWith(".request.bin")) continue;
		const value = Number(name.slice(prefix.length, -".request.bin".length));
		if (Number.isSafeInteger(value) && value > requestCount) requestCount = value;
	}
	try {
		artifactBytes += (await stat(join(turnRoot, "provider_index.jsonl"))).size;
	} catch (error) {
		if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
	}
	return { requestCount, authorizedCount, artifactBytes };
}
