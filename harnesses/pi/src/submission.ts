import { dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { randomUUID } from "node:crypto";
import { mkdir, open, readFile, readdir, realpath, rm, writeFile } from "node:fs/promises";
import { Type, type TUnsafe } from "typebox";
import type { ExtensionFactory, ToolDefinition } from "@earendil-works/pi-coding-agent";
import type {
	InitializeFrame,
	SubmissionValidator,
	HarnessArtifactRuleConfig,
	SubmissionError,
	SubmittedArtifact,
} from "./protocol.js";
import { atomicJson, canonicalJson, sha256 } from "./trace.js";
import type { ExperimentHistory } from "./experiment-history.js";

export interface TerminalSubmission {
	submissionStatus: "accepted" | "rejected";
	submissionId: string;
	submissionJson: string;
	submissionDigest: string;
	submission: Record<string, unknown>;
	submittedArtifacts: SubmittedArtifact[];
	validationErrors: SubmissionError[];
}

const INLINE_REPORT_BYTES = 12 * 1024;

async function reportForAgent(workspace: string, errors: SubmissionError[]) {
	const by_code: Record<string, number> = Object.create(null);
	for (const error of errors) by_code[error.code] = (by_code[error.code] ?? 0) + 1;
	const report = { total: errors.length, by_code, errors };
	const body = JSON.stringify(report, null, 2);
	if (Buffer.byteLength(body) <= INLINE_REPORT_BYTES) return report;
	// Guest-visible copy contains only public validator diagnostics, never host paths or snapshots.
	const name = `validation-${randomUUID()}.json`;
	try {
		await writeFile(join(workspace, name), body, { flag: "wx", mode: 0o600 });
	} catch {
		// A failed preview export must not drop the validator's reasons.
		return report;
	}
	const preview = errors.slice(0, 5);
	while (preview.length && Buffer.byteLength(JSON.stringify(preview)) > INLINE_REPORT_BYTES) preview.pop();
	return { ...report, errors: preview, full_report: `/workspace/${name}` };
}

export class SubmissionController {
	private readonly parameters: TUnsafe<Record<string, unknown>>;
	private providerRequests = 0;
	private attemptIndex = 0;
	private profileId = "";
	private turnId = "";
	private turnRoot = "";
	private value: TerminalSubmission | undefined;
	private persist: ((submission: TerminalSubmission) => Promise<void>) | undefined;
	private validate: SubmissionValidator | undefined;

	constructor(
		private readonly config: InitializeFrame,
		private readonly workspace: string,
		private readonly history?: ExperimentHistory,
	) {
		this.parameters = Type.Unsafe<Record<string, unknown>>(
			config.submissionContract.payloadSchema,
		);
	}

	async begin(
		profileId: string,
		turnId: string,
		turnRoot: string,
		persist: (submission: TerminalSubmission) => Promise<void>,
		validate: SubmissionValidator,
	): Promise<void> {
		this.profileId = profileId;
		this.turnId = turnId;
		this.turnRoot = turnRoot;
		this.providerRequests = 0;
		this.attemptIndex = 0;
		try {
			for (const name of await readdir(join(turnRoot, "attempts"))) {
				if (/^\d+$/.test(name)) this.attemptIndex = Math.max(this.attemptIndex, Number(name));
			}
		} catch (error) {
			if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
		}
		this.value = undefined;
		this.persist = persist;
		this.validate = validate;
	}

	get submission(): TerminalSubmission | undefined {
		return this.value;
	}

	createExtension(): ExtensionFactory {
		return (pi) => {
			pi.on("before_provider_request", (event) => {
				const payload = event.payload;
				if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
					throw new Error("provider payload must be a JSON object");
				}
				this.providerRequests += 1;
				if (this.value) return payload;
				if (this.providerRequests > 1 || this.config.forceFirstToolCall === false) return payload;
				return {
					...payload,
					tool_choice: "required",
				};
			});
		};
	}

	tool(): ToolDefinition<TUnsafe<Record<string, unknown>>> {
		const toolName = this.config.submissionContract.toolName;
		return {
			name: toolName,
			label: "Submit result",
			description: "Submit the complete structured result. Validation errors must be repaired before resubmission.",
			promptSnippet: `${toolName}: submit the complete structured result`,
			parameters: this.parameters,
			executionMode: "sequential",
			execute: async (_toolCallId, params) => {
				if (this.value) throw new Error(`${toolName} may be called only once per turn`);
				this.attemptIndex += 1;
				if (!this.validate) throw new Error("submission validator is not initialized");
				const submission = { ...params };
				const attemptRoot = join(
					this.turnRoot,
					"attempts",
					this.attemptIndex.toString().padStart(4, "0"),
				);
				let artifacts: SubmittedArtifact[];
				try {
					artifacts = await snapshotSubmissionArtifacts(
						this.config.submissionContract.artifactRules,
						this.workspace,
						this.config.artifactRoot,
						this.turnRoot,
						this.attemptIndex,
						submission,
					);
				} catch (error) {
					await rm(attemptRoot, { recursive: true, force: true });
					if (error instanceof ArtifactError) {
						await atomicJson(join(this.turnRoot, "last-artifact-error.json"), {
							attemptIndex: this.attemptIndex, errors: [error.issue],
						});
					}
					throw error;
				}
				const submissionJson = canonicalJson({ artifacts, submission });
				const submissionDigest = sha256(submissionJson);
				const watermark = this.history?.submissionWatermark();
				const decision = await this.validate({
					profileId: this.profileId,
					turnId: this.turnId,
					attemptIndex: this.attemptIndex,
					submission,
					artifacts,
					submissionJson,
					submissionDigest,
					...watermark,
				});
				if (decision.decision === "stale") {
					// Look first, then submit: neither validated nor counted against the attempt limit.
					if (!this.history) throw new Error("stale submission answer without the history component");
					await rm(attemptRoot, { recursive: true, force: true });
					this.attemptIndex -= 1;
					const notice = await this.history.stale(decision);
					// An ordinary result (not a thrown error) so that the notice is persisted with its details.
					return {
						content: [{ type: "text", text:
							"Not submitted yet: new experiment history arrived before this submission could be checked. "
							+ "It was not validated and does not count as a validation attempt.\n\n" + notice.text
							+ `\n\nReview the new entries, then call ${toolName} again (resubmitting unchanged is allowed).` }],
						details: { status: "stale", ...notice.details },
					};
				}
				if ((decision.decision === "accept") !== (decision.errors.length === 0)) {
					throw new Error("submission validator returned an inconsistent decision");
				}
				if (this.history) await this.history.validated(decision.historySeq);
				const report = decision.errors.length ? await reportForAgent(this.workspace, decision.errors) : undefined;
				const feedback = report ? "Validation report: " + JSON.stringify(report) : "";
				await atomicJson(join(attemptRoot, "validation.json"), {
					attemptIndex: this.attemptIndex,
					decision: decision.decision,
					errors: decision.errors,
					...(report && "full_report" in report
						? { full_report: report.full_report, preview_count: report.errors.length } : {}),
					submission,
					submissionJson,
					submissionDigest,
					artifacts,
					...(watermark ? { ...watermark, historySeq: decision.historySeq } : {}),
				});
				if (decision.decision === "retry") {
					throw new Error(
						"Submission rejected by the task validator. Repair the reported paths and resubmit. "
						+ feedback,
					);
				}
				const terminal: TerminalSubmission = {
					submissionStatus: decision.decision === "accept" ? "accepted" : "rejected",
					submissionId: `${this.turnId}-submission-${this.attemptIndex}`,
					submissionDigest,
					submission,
					submittedArtifacts: artifacts,
					validationErrors: decision.errors,
					submissionJson,
				};
				if (!this.persist) throw new Error("submission turn is not initialized");
				await this.persist(terminal);
				this.value = terminal;
				this.history?.closeTurn();
				const accepted = !this.history
					? "Submission accepted. End this turn now."
					: [
						"Submission accepted: your proposals are recorded.",
						decision.receipt ?? "",
						"A proposal is not an experiment: whether and when any of them is measured is decided by the "
						+ "campaign's selection, so no experiment identifiers exist for them. Their outcome will be "
						+ `visible in the proposals view of ${this.config.history?.toolName}. End this turn now.`,
					].filter(Boolean).join(" ");
				return {
					content: [{
						type: "text",
						text: decision.decision === "accept"
							? accepted
							: "Submission rejected and the turn is closed. " + feedback,
					}],
					details: {
						submissionId: terminal.submissionId,
						status: terminal.submissionStatus,
						...(report ? { validation: report } : {}),
					},
				};
			},
		};
	}

}

export async function snapshotSubmissionArtifacts(
	rules: HarnessArtifactRuleConfig[],
	workspace: string,
	artifactRoot: string,
	turnRoot: string,
	attemptIndex: number,
	submission: Record<string, unknown>,
): Promise<SubmittedArtifact[]> {
	const artifacts: SubmittedArtifact[] = [];
	for (const [index, rule] of rules.entries()) {
		const rawPath = pointerValue(submission, rule.pathPointer);
		if (rawPath === undefined) continue;
		if (typeof rawPath !== "string" || !rawPath) {
			throw artifactError(rule.pathPointer, "invalid_artifact_path", "Artifact path must be a non-empty string.");
		}
		if (
			rawPath.includes("\\")
			|| rawPath.startsWith("/")
			|| rawPath.split("/").some((part) => part === "" || part === "." || part === "..")
		) {
			throw artifactError(rule.pathPointer, "unsafe_artifact_path", "Artifact path must stay inside the session workspace.");
		}
		const suffix = rule.allowedSuffixes.find((value) => rawPath.endsWith(value));
		if (!suffix) {
			throw artifactError(rule.pathPointer, "invalid_artifact_suffix", `Artifact suffix must be one of: ${rule.allowedSuffixes.join(", ")}.`);
		}
		const sourcePath = resolve(workspace, rawPath);
		if (!isInside(workspace, sourcePath)) {
			throw artifactError(rule.pathPointer, "unsafe_artifact_path", "Artifact path escapes the session workspace.");
		}
		let resolvedSource: string;
		try {
			resolvedSource = await realpath(sourcePath);
		} catch (error) {
			throw artifactReadError(rule.pathPointer, error);
		}
		if (!isInside(workspace, resolvedSource)) {
			throw artifactError(rule.pathPointer, "artifact_symlink_escape", "Artifact resolves outside the session workspace.");
		}
		const handle = await open(resolvedSource, "r").catch(error => {
			throw artifactReadError(rule.pathPointer, error);
		});
		let body: Buffer;
		try {
			const stat = await handle.stat();
			if (!stat.isFile()) {
				throw artifactError(rule.pathPointer, "artifact_not_file", "Artifact path must reference a regular file.");
			}
			if (stat.size > rule.maxBytes) {
				throw artifactError(rule.pathPointer, "artifact_too_large", `Artifact size ${stat.size} exceeds the ${rule.maxBytes}-byte limit.`);
			}
			body = await handle.readFile();
		} catch (error) {
			if (error instanceof ArtifactError) throw error;
			throw artifactReadError(rule.pathPointer, error);
		} finally {
			await handle.close();
		}
		if (body.length > rule.maxBytes) {
			throw artifactError(rule.pathPointer, "artifact_too_large", `Artifact size ${body.length} exceeds the ${rule.maxBytes}-byte limit.`);
		}
		const snapshotPath = resolve(
			turnRoot,
			"attempts",
			attemptIndex.toString().padStart(4, "0"),
			"artifacts",
			`artifact-${index.toString().padStart(2, "0")}${suffix}`,
		);
		if (!isInside(turnRoot, snapshotPath)) throw new Error("artifact snapshot path escapes turn root");
		await mkdir(dirname(snapshotPath), { recursive: true });
		await writeFile(snapshotPath, body, { flag: "wx", mode: 0o400 });
		artifacts.push({
			pathPointer: rule.pathPointer,
			relativePath: rawPath,
			snapshotPath: relative(artifactRoot, snapshotPath).replaceAll("\\", "/"),
			sha256: sha256(body),
			sizeBytes: body.length,
		});
	}
	return artifacts;
}

export async function verifySubmissionRecord(
	value: Pick<TerminalSubmission, "submissionStatus" | "submissionJson" | "submissionDigest" | "submission" | "submittedArtifacts" | "validationErrors">,
	artifactRoot: string,
): Promise<void> {
	const expectedJson = canonicalJson({
		artifacts: value.submittedArtifacts,
		submission: value.submission,
	});
	if (value.submissionJson !== expectedJson || sha256(value.submissionJson) !== value.submissionDigest) {
		throw new Error("terminal submission digest mismatch");
	}
	if ((value.submissionStatus === "accepted") !== (value.validationErrors.length === 0)) {
		throw new Error("terminal submission status is inconsistent with validation errors");
	}
	for (const artifact of value.submittedArtifacts) {
		const snapshotPath = resolve(artifactRoot, artifact.snapshotPath);
		if (!isInside(artifactRoot, snapshotPath)) throw new Error("artifact snapshot path escapes artifact root");
		const body = await readFile(snapshotPath);
		if (body.length !== artifact.sizeBytes || sha256(body) !== artifact.sha256) {
			throw new Error(`artifact snapshot digest mismatch: ${artifact.snapshotPath}`);
		}
	}
}

function pointerValue(root: Record<string, unknown>, pointer: string): unknown {
	let value: unknown = root;
	for (const rawToken of pointer.slice(1).split("/")) {
		if (/~(?:[^01]|$)/.test(rawToken)) throw new Error(`invalid JSON Pointer in submission contract: ${pointer}`);
		const token = rawToken.replaceAll("~1", "/").replaceAll("~0", "~");
		if (!value || typeof value !== "object") return undefined;
		value = (value as Record<string, unknown>)[token];
	}
	return value;
}

class ArtifactError extends Error {
	constructor(readonly issue: SubmissionError) {
		super(`Submission artifact rejected: ${JSON.stringify(issue)}`);
	}
}

function artifactReadError(path: string, error: unknown) {
	const code = (error as NodeJS.ErrnoException).code;
	if (code === "ENOENT" || code === "ENOTDIR")
		return artifactError(path, "artifact_not_found", "Artifact file does not exist.", "Save the file in the workspace before submitting.");
	if (code === "EACCES" || code === "EPERM")
		return artifactError(path, "permission_artifact_read", "Artifact read permission denied.", "Check file permissions.");
	return artifactError(path, "system_artifact_read", `Artifact read failed (${code ?? "unknown"}).`, "Check workspace storage.");
}

function artifactError(path: string, code: string, message: string, hint = "Repair the artifact reference and resubmit.") {
	return new ArtifactError({ path, code, message, hint });
}

function isInside(root: string, value: string): boolean {
	const path = relative(resolve(root), resolve(value));
	return path === "" || (path !== ".." && !path.startsWith(`..${sep}`) && !isAbsolute(path));
}
