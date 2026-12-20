import { createRequire } from "node:module";
import { turnTimeoutSeconds } from "./turn-timeout.js";
import { basename, dirname, isAbsolute, join, posix, relative, resolve, sep } from "node:path";
import { mkdir, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import {
	createSyntheticSourceInfo,
	createAgentSession,
	DefaultResourceLoader,
	ModelRuntime,
	SessionManager,
	SettingsManager,
	type AgentSession,
	type Skill,
} from "@earendil-works/pi-coding-agent";
import { GUEST_RESOURCE_ROOT, GondolinController } from "./gondolin.js";
import { resolveGuestRuntime, type ResolvedGuestRuntime } from "./guest-image.js";
import { DeepSeekWebTools } from "./deepseek-web.js";
import { McpToolBridge } from "./mcp.js";
import { PolicyController, type ToolUsageSnapshot } from "./policy.js";
import { TurnExecutionError } from "./protocol.js";
import type {
	ForkSource,
	HarnessLimits,
	HarnessProfileConfig,
	InitializeFrame,
	SessionTurnInput,
	SubmissionError,
	SubmittedArtifact,
	SubmissionValidator,
} from "./protocol.js";
import { ProviderProxy, type ProviderTurnSummary } from "./provider-proxy.js";
import type { HistoryQuerier, ProviderAuthorizer, TurnUsage } from "./protocol.js";
import { ExperimentHistory, STEERING_MODE, type TaskMessage } from "./experiment-history.js";
import {
	SubmissionController,
	verifySubmissionRecord,
	type TerminalSubmission,
} from "./submission.js";
import { atomicJson, canonicalSha256, sha256 } from "./trace.js";
import { createSolPiExtension, SOL_PI_GUEST_ARCHIVE, solPiTools } from "./sol-pi.js";
import { copyDirectory, directorySha256, initializeFork, optionalJson, pinInitialization } from "./session-store.js";
import { HistoryController, HistoryRecoveryError, HISTORY_POLICY } from "./history.js";
import { ContextPressureController } from "./context-pressure.js";
import { WEB_EVIDENCE_GUEST } from "./web-evidence.js";
import { WEB_RUNTIME } from "./web-runtime.js";

const APP_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const RESOURCE_DIRECTORY = ".ldm-resources";
const MODEL_CONTEXT_WINDOW = 262_144;
const COMPACTION_SETTINGS = HISTORY_POLICY.compaction;
const GUEST_RUNTIME_INSTRUCTIONS = `## Guest runtime
- /workspace is an isolated writable research workspace, not a checkout of the project repository. Do not use git status to inspect the project. Git is available only for cloning public research material when useful.
- Use the registered read and write tools for files. apply_patch is not available in the guest.
- Invoke task and MCP tools directly by their registered tool names. Do not run their implementation files; runtimes such as Node.js may not be installed.
- Long web results may be archived under /workspace/.web-evidence when context is full. Use read with the receipt's path, offset and limit to recover evidence. Preserve archive paths when summarizing research; bash can list this read-only directory if an old receipt has been compacted.`;

interface SavedSubmission {
	submission: TerminalSubmission;
	toolUsage: ToolUsageSnapshot;
}

export interface CommittedTurn {
	profileId: string;
	sessionId: string;
	turnId: string;
	roundIndex: number;
	historyFromSeq: number;
	historyToSeq: number;
	historyDigest: string;
	inputDigest: string;
	replayed: boolean;
	submissionStatus: "accepted" | "rejected";
	submissionId: string;
	submissionJson: string;
	submissionDigest: string;
	submission: Record<string, unknown>;
	submittedArtifacts: SubmittedArtifact[];
	validationErrors: SubmissionError[];
	usage: TurnUsage;
	toolBudget: ToolUsageSnapshot["toolBudget"];
	artifacts: {
		turn: string;
		session: string | undefined;
	};
	/** Final visibility watermark (history component only); the next turn header counts from it. */
	visibleSeq?: number;
	/** Task messages the persisted session shows were delivered in this turn (history component only). */
	taskMessages?: string[];
}

function isInside(root: string, value: string): boolean {
	const path = relative(resolve(root), resolve(value));
	return path === "" || (path !== ".." && !path.startsWith(`..${sep}`) && !isAbsolute(path));
}

function packageRoot(packageName: string): string {
	const require = createRequire(import.meta.url);
	return dirname(require.resolve(`${packageName}/package.json`));
}

function selectedSkills(skills: Skill[], directories: string[]): Skill[] {
	return skills.filter((skill) => directories.some((directory) => isInside(directory, skill.filePath)));
}

function guestResourcePath(hostResourceRoot: string, value: string): string {
	if (!isInside(hostResourceRoot, value)) throw new Error(`resource path escaped snapshot: ${value}`);
	const suffix = relative(hostResourceRoot, value).split(sep).join(posix.sep);
	return suffix ? posix.join(GUEST_RESOURCE_ROOT, suffix) : GUEST_RESOURCE_ROOT;
}

async function runtimePackages(): Promise<Record<string, string>> {
	const lockBody = await readFile(join(APP_ROOT, "package-lock.json"));
	const lock = JSON.parse(lockBody.toString()) as {
		packages?: Record<string, { version?: unknown; resolved?: string }>;
	};
	function version(name: string): string {
		const value = lock.packages?.[`node_modules/${name}`]?.version;
		if (typeof value !== "string") throw new Error(`package version missing from lockfile: ${name}`);
		return value;
	}
	return {
		node: process.version,
		piCodingAgent: version("@earendil-works/pi-coding-agent"),
		gondolin: version("@earendil-works/gondolin"),
		context7: version("@upstash/context7-pi"),
		mcpClient: version("@modelcontextprotocol/client"),
		solPi: version("sol-pi"),
		solPiSource: lock.packages?.["node_modules/sol-pi"]?.resolved ?? "",
		packageLockSha256: sha256(lockBody),
	};
}

function sessionTools(
	context7Enabled: boolean,
	taskTools: string[],
	terminalTool: string,
	mcpTools: string[] = [],
	solPi?: Record<string, unknown>,
	historyTool?: string,
): string[] {
	return [
		"read",
		"write",
		"bash",
		"web_search",
		"web_fetch",
		...(context7Enabled ? ["resolve-library-id", "query-docs"] : []),
		...taskTools,
		...mcpTools,
		...solPiTools(solPi),
		...(historyTool ? [historyTool] : []),
		terminalTool,
	];
}

function configuredMcpToolNames(servers: InitializeFrame["mcpServers"]): string[] {
	return servers.flatMap((server) =>
		server.tools.map((tool) => "mcp__" + server.serverId + "__" + tool),
	);
}

/** Shutdown progress on stderr: an orphaned sidecar that does not exit shows which step it waits on. */
function shutdownTrace(step: string): void {
	process.stderr.write(`sidecar shutdown ${new Date().toISOString()} ${step}\n`);
}

export class PersistentProfileSession {
	private readonly forkSource: ForkSource | undefined;
	private readonly profileRoot: string;
	private readonly workspace: string;
	private readonly resourceRoot: string;
	private readonly sessionDirectory: string;
	private readonly policy: PolicyController;
	private readonly contextPressure: ContextPressureController;
	private readonly gondolin: GondolinController;
	private readonly mcp: McpToolBridge;
	private readonly submissions: SubmissionController;
	readonly experimentHistory: ExperimentHistory | undefined;
	private session: AgentSession | undefined;
	private historyCursor = 0;
	private readonly history = new HistoryController();
	private agentsSha256 = "";
	private skillDirSha256: string[] = [];

	constructor(
		private readonly profile: HarnessProfileConfig,
		private readonly config: InitializeFrame,
		private readonly proxy: ProviderProxy,
		guestRuntime: ResolvedGuestRuntime,
		namedSecrets: Readonly<Record<string, string>>,
		private readonly web: DeepSeekWebTools,
	) {
		this.forkSource = config.forkSources?.[profile.profileId];
		this.profileRoot = join(config.artifactRoot, "sessions", profile.profileId);
		this.workspace = join(this.profileRoot, "workspace");
		this.resourceRoot = join(this.workspace, RESOURCE_DIRECTORY);
		this.sessionDirectory = join(this.profileRoot, "pi-session");
		// Workspace snapshots must carry the evidence referenced by inherited summaries.
		this.contextPressure = new ContextPressureController(join(this.workspace, ".web-evidence"), COMPACTION_SETTINGS.reserveTokens);
		this.policy = new PolicyController(
			config.networkPolicy,
			config.limits.toolCallBudgets,
		);
		this.gondolin = new GondolinController(
			this.workspace,
			this.resourceRoot,
			config.networkPolicy,
			guestRuntime,
			{ [WEB_EVIDENCE_GUEST]: this.contextPressure.archive.root,
				...(config.solPi ? { [SOL_PI_GUEST_ARCHIVE]: join(this.sessionDirectory, "sol-pi") } : {}) },
			config.limits.bashTimeoutSeconds,
		);
		this.mcp = new McpToolBridge(
			config.mcpServers,
			namedSecrets,
			`ldm-pi-${config.campaignId}-${profile.profileId}`,
		);
		this.experimentHistory = config.history ? new ExperimentHistory(config.history) : undefined;
		this.submissions = new SubmissionController(config, this.workspace, this.experimentHistory);
	}

	async initialize(): Promise<void> {
		if (this.forkSource) await initializeFork(join(this.config.artifactRoot, "fork-sources", this.profile.profileId),
			this.profileRoot, this.forkSource);
		await mkdir(this.workspace, { recursive: true });
		await mkdir(this.sessionDirectory, { recursive: true });
		if (this.config.solPi) await mkdir(join(this.sessionDirectory, "sol-pi"), { recursive: true });
		await mkdir(this.contextPressure.archive.root, { recursive: true });
		const agents = await readFile(this.profile.agentsPath, "utf8");
		this.agentsSha256 = sha256(agents);
		if (this.agentsSha256 !== this.profile.agentsSha256) {
			throw new Error(`AGENTS.md digest mismatch for profile ${this.profile.profileId}`);
		}
		this.skillDirSha256 = await Promise.all(this.profile.skillDirs.map(directorySha256));
		if (this.skillDirSha256.some((value, index) => value !== this.profile.skillDirSha256[index])) {
			throw new Error(`skill directory digest mismatch for profile ${this.profile.profileId}`);
		}
		const skillDirectories = await this.snapshotResources(agents);
		for (const extension of this.config.toolExtensions) {
			if (sha256(await readFile(extension.path)) !== extension.sha256) {
				throw new Error(`tool extension digest mismatch: ${extension.path}`);
			}
		}
		await this.mcp.initialize();
		const providerId = `ldm-harness-${this.profile.profileId}`;
		const agentDirectory = join(this.profileRoot, "pi-agent");
		await mkdir(agentDirectory, { recursive: true });
		const modelsPath = join(agentDirectory, "models.json");
		await atomicJson(modelsPath, {
			providers: {
				[providerId]: {
					baseUrl: this.proxy.baseUrl(this.profile.profileId),
					api: this.config.wireApi === "chat_completions" ? "openai-completions" : "openai-responses",
					apiKey: "sidecar-proxy-token",
					models: [{
						id: this.config.model,
						name: this.config.model,
						reasoning: true,
						compat: this.config.wireApi === "chat_completions"
							? { supportsStrictMode: false, supportsStore: false, supportsDeveloperRole: false, maxTokensField: "max_tokens" }
							: { supportsStrictMode: true },
						thinkingLevelMap: {
							off: "none",
							minimal: "minimal",
							low: "low",
							medium: "medium",
							high: "high",
							xhigh: "xhigh",
							max: "max",
						},
						input: ["text"],
						cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
						contextWindow: MODEL_CONTEXT_WINDOW,
						maxTokens: 32768,
					}],
				},
			},
		});

		const authPath = join(agentDirectory, "auth.json");
		let modelRuntime: ModelRuntime;
		try {
			modelRuntime = await ModelRuntime.create({
				authPath,
				modelsPath,
				refreshOnCreate: false,
			});
			await modelRuntime.setRuntimeApiKey(providerId, "sidecar-proxy-token");
		} finally {
			await rm(authPath, { force: true });
		}
		const model = modelRuntime.getModel(providerId, this.config.model);
		if (!model) throw new Error(`Pi model registration failed for ${providerId}/${this.config.model}`);

		const settings = SettingsManager.inMemory({
			compaction: COMPACTION_SETTINGS,
			retry: { enabled: false },
			steeringMode: STEERING_MODE,
		});
		const extensionPaths: string[] = [];
		if (this.config.context7Enabled) {
			extensionPaths.push(join(packageRoot("@upstash/context7-pi"), "extensions", "context7.ts"));
		}
		extensionPaths.push(...this.config.toolExtensions.map((extension) => extension.path));
		const solPi = this.config.solPi ? await createSolPiExtension(
			this.config.solPi, agentDirectory, providerId, this.config.model,
			() => this.gondolin.toolOptions(), join(this.sessionDirectory, "sol-pi"),
		) : undefined;
		const loader = new DefaultResourceLoader({
			cwd: this.workspace,
			agentDir: agentDirectory,
			settingsManager: settings,
			additionalExtensionPaths: extensionPaths,
			additionalSkillPaths: skillDirectories,
			extensionFactories: [
				this.gondolin.createExtension(!this.config.solPi?.actionFusion),
				this.policy.createExtension(),
				this.submissions.createExtension(),
				...(this.experimentHistory ? [this.experimentHistory.createExtension()] : []),
				...(solPi ? [solPi] : []),
				this.contextPressure.createExtension(() => this.session?.messages ?? []),
				// Project evidence or cancel threshold compaction before generating a summary.
				this.history.createExtension("sidecar-proxy-token", this.config.compaction),
			],
			noPromptTemplates: true,
			noThemes: true,
			noContextFiles: true,
			skillsOverride: ({ skills, diagnostics }) => ({
				skills: selectedSkills(skills, skillDirectories).map((skill) => {
					const filePath = guestResourcePath(this.resourceRoot, skill.filePath);
					const baseDir = posix.dirname(filePath);
					return {
						...skill,
						filePath,
						baseDir,
						sourceInfo: createSyntheticSourceInfo(filePath, {
							source: "task-local",
							scope: "project",
							baseDir,
						}),
					};
				}),
				diagnostics,
			}),
			agentsFilesOverride: () => ({
				agentsFiles: [{ path: posix.join(GUEST_RESOURCE_ROOT, "AGENTS.md"), content: agents }],
			}),
			appendSystemPromptOverride: () => [GUEST_RUNTIME_INSTRUCTIONS,
				...(this.config.limits.bashTimeoutSeconds ? [
					`Shell commands have a host-enforced maximum of ${this.config.limits.bashTimeoutSeconds} seconds. Use finite loop attempt limits. After a timeout inspect and repair the script before retrying; saved files remain available.`,
				] : [])],
		});
		await loader.reload();
		const extensionErrors = loader.getExtensions().errors;
		if (extensionErrors.length > 0) {
			throw new Error(`Pi extension load failed: ${extensionErrors.map((item) => item.error).join("; ")}`);
		}

		const manager = SessionManager.continueRecent(this.workspace, this.sessionDirectory);
		const { session } = await createAgentSession({
			cwd: this.workspace,
			agentDir: agentDirectory,
			modelRuntime,
			model,
			thinkingLevel: this.config.thinking,
			resourceLoader: loader,
			settingsManager: settings,
			sessionManager: manager,
			customTools: [...this.web.toolDefinitions(this.config.networkPolicy, () => {
				const message = this.session?.messages.findLast((item) => item.role === "user");
				if (message?.role !== "user") return undefined;
				const question = typeof message.content === "string" ? message.content
					: message.content.filter((block) => block.type === "text").map((block) => block.text).join("\n");
				return this.policy.searchContext(question);
			}), ...this.mcp.toolDefinitions(), ...(this.experimentHistory ? [this.experimentHistory.tool()] : []),
			this.submissions.tool()],
			tools: sessionTools(
				this.config.context7Enabled,
				this.config.toolExtensions.flatMap((extension) => extension.toolNames),
				this.config.submissionContract.toolName,
				configuredMcpToolNames(this.config.mcpServers),
				this.config.solPi,
				this.config.history?.toolName,
			),
		});
		this.session = session;
		await session.bindExtensions({});
		this.historyCursor = await this.recoverHistoryCursor();
	}

	private async snapshotResources(agents: string): Promise<string[]> {
		// Keep task-owned data files referenced by the persistent session.
		await rm(join(this.resourceRoot, "skills"), { recursive: true, force: true });
		await mkdir(this.resourceRoot, { recursive: true });
		const agentsPath = join(this.resourceRoot, "AGENTS.md");
		await writeFile(agentsPath, agents, "utf8");
		const skillDirectories: string[] = [];
		for (const [index, configuredDirectory] of this.profile.skillDirs.entries()) {
			const source = resolve(configuredDirectory);
			const target = join(this.resourceRoot, "skills", String(index), basename(source));
			await copyDirectory(source, target);
			if (await directorySha256(target) !== this.skillDirSha256[index]) {
				throw new Error(`skill snapshot digest mismatch for profile ${this.profile.profileId}`);
			}
			skillDirectories.push(target);
		}
		return skillDirectories;
	}

	async runTurn(input: SessionTurnInput, validate: SubmissionValidator, authorize: ProviderAuthorizer,
		query?: HistoryQuerier): Promise<CommittedTurn> {
		if (!this.session) throw new Error("profile session is not initialized");
		const turnRoot = join(this.profileRoot, "turns", input.turnId);
		const commitPath = join(this.config.artifactRoot, "turns", input.turnId, "turn_committed.json");
		const priorCommit = await optionalJson<CommittedTurn>(commitPath);
		if (priorCommit) {
			if (
				priorCommit.inputDigest !== input.inputDigest
				|| priorCommit.profileId !== input.profileId
				|| priorCommit.historyFromSeq !== input.historyFromSeq
				|| priorCommit.historyToSeq !== input.historyToSeq
				|| priorCommit.historyDigest !== input.historyDigest
			) {
				throw new Error(`committed turn digest mismatch: ${input.turnId}`);
			}
			await verifySubmissionRecord(priorCommit, this.config.artifactRoot);
			this.acceptCursor(input, true);
			this.historyCursor = input.historyToSeq;
			return { ...priorCommit, replayed: true };
		}
		this.acceptCursor(input, false);

		const inputPath = join(turnRoot, "input.json");
		const priorInput = await optionalJson<SessionTurnInput>(inputPath);
		if (priorInput && priorInput.inputDigest !== input.inputDigest) {
			throw new Error(`partial turn digest mismatch: ${input.turnId}`);
		}
		if (!priorInput) await atomicJson(inputPath, input);
		if (this.experimentHistory) {
			if (!query) throw new Error("history-enabled turns require a host history querier");
			// Resume rebuilds the watermark from notices the persisted session contains, then asks for the head.
			await this.experimentHistory.begin(this.profile.profileId, input.turnId, input.historyToSeq, turnRoot, query,
				this.session.sessionManager.getBranch());
		}

		const submissionPath = join(turnRoot, "submission.json");
		const savedSubmission = await optionalJson<SavedSubmission>(submissionPath);
		if (savedSubmission) {
			const provider = await this.proxy.recoveredTurnSummary(turnRoot, input.turnId);
			await this.experimentHistory?.end();
			return this.commit(input, savedSubmission.submission, provider, savedSubmission.toolUsage, true);
		}
		await this.policy.begin(input.forbiddenQueryTerms, join(turnRoot, "tool-budget.json"));

		await this.submissions.begin(
			this.profile.profileId,
			input.turnId,
			turnRoot,
			(value) => atomicJson(submissionPath, {
				submission: value,
				toolUsage: this.policy.snapshot(),
			} satisfies SavedSubmission),
			validate,
		);
		await this.proxy.beginTurn(
			this.profile.profileId,
			this.session.sessionManager.getSessionId(),
			input.turnId,
			turnRoot,
			async (request) => {
				// Pi may continue after an automatic compaction failure. Block upstream dispatch.
				this.history.assertReady();
				return authorize(request);
			},
		);
		let submission: TerminalSubmission | undefined;
		let providerSummary: ProviderTurnSummary;
		let policySummary: ToolUsageSnapshot;
		let failure: Error | undefined;
		const session = this.session;
		const recoverTimedOutTurn = process.env.LDM_PI_RECOVER_TIMEOUT_TURN === input.turnId;
		const workerPreflightRepaired = process.env.LDM_PI_PRELAUNCH_RECOVERY_TURN === input.turnId;
		const originalTools = recoverTimedOutTurn && turnTimeoutSeconds(this.config.limits.wallTimeSeconds) !== undefined
			? session.getActiveToolNames() : undefined;
		try {
			if (originalTools) session.setActiveToolsByName(originalTools.filter((name) => name !== "bash"));
			await this.history.begin(turnRoot, session.sessionManager, () => session.compact(),
				recoverTimedOutTurn, workerPreflightRepaired);
			// Results booked after the frozen base (or notices lost in a crash) reach the agent before its first call.
			await this.experimentHistory?.deliverAtStart();
			await this.promptWithTimeout(
				`${priorInput
					? `Continue the interrupted turn from your existing research and files. The history and submission contract are unchanged. Your previous submission was not accepted; repair any reported errors and call ${this.config.submissionContract.toolName} with the complete result. Tool budgets have not reset.`
					: input.message}\n\n${this.policy.budgetMessage()}`,
				this.config.limits,
			);
			submission = this.submissions.submission;
			if (!submission) {
				const lastMessage = this.session.messages.at(-1);
				if (lastMessage?.role === "assistant" && lastMessage.stopReason === "error") {
					throw new Error(`provider response failed: ${lastMessage.errorMessage ?? "unknown provider error"}`);
				}
				throw new Error(
					`session ${this.profile.profileId} ended without ${this.config.submissionContract.toolName}`,
				);
			}
		} catch (error) {
			failure = error instanceof Error ? error : new Error(String(error));
		} finally {
			if (originalTools) session.setActiveToolsByName(originalTools);
			providerSummary = await this.proxy.endTurn(this.profile.profileId);
			policySummary = this.policy.end();
			await this.experimentHistory?.end();
		}
		if (failure) {
			throw new TurnExecutionError(failure.message, [{
				profileId: input.profileId,
				turnId: input.turnId,
				usage: {
					providerCalls: providerSummary.providerCalls,
					toolCalls: policySummary.toolCalls,
					artifactBytes: providerSummary.artifactBytes,
					tokens: providerSummary.tokens,
				},
			}], !(failure instanceof HistoryRecoveryError) && /context_length_exceeded|stream_read_error|stream ended before a terminal response event|^provider response failed: terminated$|\b(?:server_error|internal_server_error|overloaded_error|rate_limit_exceeded|request_timeout|408|429|500|502|503|504)\b|ECONNRESET|ETIMEDOUT|fetch failed/i.test(failure.message));
		}
		if (!submission) throw new Error("turn ended without a submission");
		return this.commit(input, submission, providerSummary, policySummary);
	}

	manifestEntry(): Record<string, unknown> {
		if (!this.session) throw new Error("profile session is not initialized");
		const sessionFile = this.session.sessionManager.getSessionFile();
		return {
			profileId: this.profile.profileId,
			agentsSha256: this.agentsSha256,
			skills: this.skillDirSha256.map((value, index) => ({ directoryIndex: index, sha256: value })),
			sessionId: this.session.sessionManager.getSessionId(),
			session: sessionFile ? relative(this.config.artifactRoot, sessionFile) : undefined,
			workspace: relative(this.config.artifactRoot, this.workspace),
			environmentSnapshot: relative(
				this.config.artifactRoot,
				join(this.profileRoot, "environment_snapshot.json"),
			),
		};
	}

	mcpManifest(): Array<Record<string, unknown>> {
		return this.mcp.manifest().map((server) => ({ profileId: this.profile.profileId, ...server }));
	}

	async close(): Promise<void> {
		const step = (name: string) => shutdownTrace(`${this.profile.profileId} ${name}`);
		try {
			if (this.session) {
				this.session.abortCompaction();
				await this.session.abort();
				step("session aborted");
				this.session.dispose();
				this.session = undefined;
			}
		} finally {
			try {
				const snapshot = await this.gondolin.environmentSnapshot();
				await atomicJson(join(this.profileRoot, "environment_snapshot.json"), snapshot ?? {
					status: "guest_not_started",
				});
			} catch (error) {
				await atomicJson(join(this.profileRoot, "environment_snapshot.json"), {
					error: (error as Error).message,
				});
			} finally {
				step("environment snapshot written");
				try {
					await this.gondolin.close();
					step("guest closed");
				} finally {
					await this.mcp.close();
					step("mcp closed");
				}
			}
		}
	}

	private async promptWithTimeout(message: string, limits: HarnessLimits): Promise<void> {
		if (!this.session) throw new Error("profile session is not initialized");
		const session = this.session;
		const options = { expandPromptTemplates: false, source: "rpc" as const };
		let expired = false;
		const run = async () => {
			await session.prompt(message, options);
			this.history.assertReady();
			while (!expired && !this.submissions.submission) {
				const lastMessage = session.messages.at(-1);
				const errorMessage = lastMessage?.role === "assistant"
					? lastMessage.errorMessage?.toLowerCase()
					: undefined;
				const interrupted = (
					lastMessage?.role === "assistant"
					&& lastMessage.stopReason === "error"
					&& errorMessage
					&& (
						errorMessage.includes("stream_read_error")
						|| errorMessage.includes("stream ended before a terminal response event")
					)
				);
				if (lastMessage?.role === "assistant" && lastMessage.stopReason === "error" && !interrupted) {
					throw new Error(`provider response failed: ${lastMessage.errorMessage ?? "unknown provider error"}`);
				}
				const truncated = lastMessage?.role === "assistant" && lastMessage.stopReason === "length";
				await this.history.continueTurn(lastMessage?.role === "assistant" ? lastMessage.stopReason : undefined,
					truncated ? async () => {
						if (!this.history.compactedAfter(lastMessage.timestamp)) await session.compact();
					} : undefined);
				await session.prompt(
					truncated
						? "Your previous response exhausted its output-token budget before a submission was accepted. "
							+ `History has been compacted. Continue the same task in short, concrete tool steps, use saved workspace artifacts, and call ${this.config.submissionContract.toolName} when ready.`
						: interrupted
						? "The previous provider stream ended before your submission was accepted. "
							+ `Continue from your existing work, use tools to complete or repair it, and call ${this.config.submissionContract.toolName} when ready.`
						: `No submission has been accepted. Address any validation errors, use the available tools as needed, and call ${this.config.submissionContract.toolName} with the complete result.`,
					options,
				);
				this.history.assertReady();
			}
		};
		let timer: NodeJS.Timeout | undefined;
		const seconds = turnTimeoutSeconds(limits.wallTimeSeconds);
		const timeout = new Promise<never>((_resolve, reject) => {
			if (seconds === undefined) return;
			timer = setTimeout(() => {
				expired = true;
				reject(new Error(`session wall-time limit reached: ${limits.wallTimeSeconds}s`));
			}, seconds * 1000);
		});
		const pending = run();
		try {
			await Promise.race([pending, timeout]);
		} catch (error) {
			if (expired) {
				session.abortCompaction();
				await session.abort();
				await pending.catch(() => undefined);
				await this.history.fail(`Session wall-time limit reached: ${limits.wallTimeSeconds}s; explicit repair is required before resuming this turn.`);
				this.history.assertReady();
			}
			throw error;
		} finally {
			if (timer) clearTimeout(timer);
		}
	}

	private async commit(
		input: SessionTurnInput,
		submission: TerminalSubmission,
		provider: ProviderTurnSummary,
		toolUsage: ToolUsageSnapshot,
		replayed = false,
	): Promise<CommittedTurn> {
		if (!this.session) throw new Error("profile session is not initialized");
		await verifySubmissionRecord(submission, this.config.artifactRoot);
		const sessionFile = this.session.sessionManager.getSessionFile();
		const commit: CommittedTurn = {
			profileId: this.profile.profileId,
			sessionId: this.session.sessionManager.getSessionId(),
			turnId: input.turnId,
			roundIndex: input.roundIndex,
			historyFromSeq: input.historyFromSeq,
			historyToSeq: input.historyToSeq,
			historyDigest: input.historyDigest,
			inputDigest: input.inputDigest,
			replayed,
			...submission,
			usage: {
				providerCalls: provider.providerCalls,
				toolCalls: toolUsage.toolCalls,
				artifactBytes: provider.artifactBytes,
				tokens: provider.tokens,
			},
			toolBudget: toolUsage.toolBudget,
			artifacts: {
				turn: relative(this.config.artifactRoot, join(this.profileRoot, "turns", input.turnId)),
				session: sessionFile ? relative(this.config.artifactRoot, sessionFile) : undefined,
			},
			...(this.experimentHistory ? {
				visibleSeq: this.experimentHistory.visibleSeq,
				taskMessages: this.experimentHistory.taskMessagesFor(input.turnId, this.session.sessionManager.getBranch()),
			} : {}),
		};
		await atomicJson(join(this.config.artifactRoot, "turns", input.turnId, "turn_committed.json"), commit);
		this.historyCursor = input.historyToSeq;
		return commit;
	}

	private acceptCursor(input: SessionTurnInput, replay: boolean): void {
		if (input.historyFromSeq === this.historyCursor) return;
		if (replay && input.historyToSeq === this.historyCursor) return;
		throw new Error(
			`history cursor mismatch for ${this.profile.profileId}: expected ${this.historyCursor}, received ${input.historyFromSeq}`,
		);
	}

	private async recoverHistoryCursor(): Promise<number> {
		const turnRoot = join(this.config.artifactRoot, "turns");
		let names: string[];
		try {
			names = await readdir(turnRoot);
		} catch (error) {
			if ((error as NodeJS.ErrnoException).code === "ENOENT") return this.forkSource?.historyCursor ?? 0;
			throw error;
		}
		const commits = (
			await Promise.all(names.map((name) => optionalJson<CommittedTurn>(join(turnRoot, name, "turn_committed.json"))))
		)
			.filter((value): value is CommittedTurn => value?.profileId === this.profile.profileId)
			.sort((left, right) => left.roundIndex - right.roundIndex || left.historyFromSeq - right.historyFromSeq || left.historyToSeq - right.historyToSeq);
		let cursor = this.forkSource?.historyCursor ?? 0;
		for (const commit of commits) {
			await verifySubmissionRecord(commit, this.config.artifactRoot);
			if (commit.historyFromSeq !== cursor || commit.historyToSeq < cursor) {
				throw new Error(`invalid committed history chain for profile ${this.profile.profileId}`);
			}
			cursor = commit.historyToSeq;
		}
		return cursor;
	}
}

export class PiSessionPool {
	private readonly sessions = new Map<string, PersistentProfileSession>();
	private readonly proxy: ProviderProxy;

	constructor(
		private readonly config: InitializeFrame,
		apiKey: string,
		private readonly namedSecrets: Readonly<Record<string, string>> = {},
	) {
		const summary = config.compaction;
		const summaryKey = summary ? namedSecrets.LDM_COMPACTION_API_KEY : undefined;
		if (summary && !summaryKey) throw new Error("Missing compaction credential in secret channel");
		this.proxy = new ProviderProxy(config.baseUrl, apiKey, config.campaignId, config.providerRequestBody, config.providerAuth,
			summary ? { config: summary, apiKey: summaryKey! } : undefined);
	}

	async initialize(): Promise<void> {
		await mkdir(this.config.artifactRoot, { recursive: true });
		const guestRuntime = await resolveGuestRuntime(this.config.taskId, this.config.guestRuntime);
		const packages = await runtimePackages();
		const { requestId: _requestId, artifactRoot: _artifactRoot, ...configuration } = this.config;
		const { assetDir: _assetDir, ...guestIdentity } = guestRuntime;
		const initializationSha256 = await pinInitialization(this.config.artifactRoot, {
			configuration, guestRuntime: guestIdentity, packages,
			implementationSha256: await directorySha256(join(APP_ROOT, "dist")),
			policyRunnerSha256: sha256(await readFile(join(APP_ROOT, "policy_runner.py"))),
		}, process.env.LDM_PI_PRIOR_IMPLEMENTATION_SHA256, process.env.LDM_PI_ADD_BASH_TIMEOUT_ON_RESUME === "1");
		const profileSetSha256 = canonicalSha256(this.config.profiles.map((profile) => ({
			agentsSha256: profile.agentsSha256,
			profileId: profile.profileId,
			skillDirSha256: profile.skillDirSha256,
		})));
		if (profileSetSha256 !== this.config.profileSetSha256) {
			throw new Error("profile set digest mismatch");
		}
		const web = new DeepSeekWebTools(this.namedSecrets.DEEPSEEK_API_KEY);
		if (["web_search", "web_fetch"].some((name) => this.config.limits.toolCallBudgets[name] !== 0)) {
			web.requireKey();
		}
		await this.proxy.start();
		for (const profile of this.config.profiles) {
			const session = new PersistentProfileSession(
				profile,
				this.config,
				this.proxy,
				guestRuntime,
				this.namedSecrets,
				web,
			);
			this.sessions.set(profile.profileId, session);
		}
		await Promise.all([...this.sessions.values()].map((session) => session.initialize()));
		await atomicJson(join(this.config.artifactRoot, "manifest.json"), {
			initializationSha256,
			protocolVersion: this.config.protocolVersion,
			campaignId: this.config.campaignId,
			taskId: this.config.taskId,
			caseId: this.config.caseId,
			seed: this.config.seed,
			backend: "pi",
			baseUrl: this.config.baseUrl,
			model: this.config.model,
			wireApi: this.config.wireApi,
			...(this.config.providerAuth ? { providerAuth: this.config.providerAuth } : {}),
			thinking: this.config.thinking,
			...(this.config.compaction ? { compactionProvider: this.config.compaction } : {}),
			...(this.config.providerRequestBody ? { providerRequestBody: this.config.providerRequestBody } : {}),
			...(this.config.solPi ? { solPi: this.config.solPi } : {}),
			...(this.config.forkSources ? { forkSources: this.config.forkSources } : {}),
			contextWindow: MODEL_CONTEXT_WINDOW,
			compaction: COMPACTION_SETTINGS,
			historyPolicy: HISTORY_POLICY,
			submissionContractSha256: this.config.submissionContractSha256,
			submissionContract: {
				contractId: this.config.submissionContract.contractId,
				toolName: this.config.submissionContract.toolName,
				artifactRules: this.config.submissionContract.artifactRules,
				maxValidationAttempts: this.config.submissionContract.maxValidationAttempts,
			},
			guestRuntime: {
				imageRef: guestRuntime.imageRef,
				recipeSha256: guestRuntime.recipeSha256,
				buildId: guestRuntime.buildId,
				manifestSha256: guestRuntime.manifestSha256,
				architecture: guestRuntime.architecture,
				rootfsSize: guestRuntime.rootfsSize,
				installPolicy: guestRuntime.installPolicy,
			},
			profileSetSha256,
			networkPolicySha256: canonicalSha256(this.config.networkPolicy),
			networkPolicy: this.config.networkPolicy,
			limits: this.config.limits,
			webSearch: { provider: "deepseek" },
			webRuntime: WEB_RUNTIME,
			contextManagement: { evidenceArchive: WEB_EVIDENCE_GUEST, pruning: "pressure-triggered-web-evidence", estimator: "pi-with-provider-input-anchor" },
			context7Enabled: this.config.context7Enabled,
			tools: sessionTools(
				this.config.context7Enabled,
				this.config.toolExtensions.flatMap((extension) => extension.toolNames),
				this.config.submissionContract.toolName,
				configuredMcpToolNames(this.config.mcpServers),
				this.config.solPi,
				this.config.history?.toolName,
			),
			...(this.config.history ? { experimentHistory: this.config.history } : {}),
			toolExtensions: this.config.toolExtensions,
			mcpServers: [...this.sessions.values()].flatMap((session) => session.mcpManifest()),
			topology: {
				profileCount: this.config.profiles.length,
			},
			packages,
			profiles: [...this.sessions.values()].map((session) => session.manifestEntry()),
		});
	}

	advanceHistoryHead(headSeq: number): void {
		for (const session of this.sessions.values()) session.experimentHistory?.advanceHead(headSeq);
	}

	queueTaskMessage(message: TaskMessage): void {
		for (const session of this.sessions.values()) session.experimentHistory?.queueTaskMessage(message);
	}

	async runTurns(inputs: SessionTurnInput[], validate: SubmissionValidator, authorize: ProviderAuthorizer,
		query?: HistoryQuerier): Promise<CommittedTurn[]> {
		const expected = new Set(this.sessions.keys());
		if (inputs.length !== expected.size || new Set(inputs.map((input) => input.profileId)).size !== inputs.length) {
			throw new Error("run_turn must contain exactly one input for every profile");
		}
		for (const input of inputs) {
			if (!expected.delete(input.profileId)) throw new Error(`unknown or duplicate profile: ${input.profileId}`);
		}
		const results = await Promise.allSettled(inputs.map(
			(input) => this.sessions.get(input.profileId)?.runTurn(input, validate, authorize, query) as Promise<CommittedTurn>,
		));
		const failed = results.find((result) => result.status === "rejected"
			&& !(result.reason instanceof TurnExecutionError && result.reason.retryable))
			?? results.find((result) => result.status === "rejected");
		if (failed?.status === "rejected") {
			throw new TurnExecutionError(String(failed.reason), results.flatMap((result) => {
				if (result.status === "rejected") {
					return result.reason instanceof TurnExecutionError ? result.reason.turnUsage : [];
				}
				return result.value.replayed ? [] : [{
					profileId: result.value.profileId,
					turnId: result.value.turnId,
					usage: result.value.usage,
				}];
			}), results.every((result) => result.status === "fulfilled"
				|| (result.reason instanceof TurnExecutionError && result.reason.retryable)));
		}
		return results.map((result) => (result as PromiseFulfilledResult<CommittedTurn>).value);
	}

	async close(): Promise<void> {
		shutdownTrace("pool closing");
		const proxyClose = this.proxy.close().finally(() => shutdownTrace("provider proxy closed"));
		await Promise.allSettled([...this.sessions.values()].map((session) => session.close()));
		this.sessions.clear();
		await proxyClose;
		shutdownTrace("pool closed");
	}
}
