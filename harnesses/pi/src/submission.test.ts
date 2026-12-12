import assert from "node:assert/strict";
import { chmod, mkdir, mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import {
	SubmissionController,
	snapshotSubmissionArtifacts,
	verifySubmissionRecord,
} from "./submission.js";
import type { InitializeFrame, SubmissionValidator } from "./protocol.js";
import { canonicalJson, sha256 } from "./trace.js";

const RULE = {
	pathPointer: "/artifact_path",
	allowedSuffixes: [".py"],
	maxBytes: 32,
};

async function fixture(): Promise<{
	root: string;
	workspace: string;
	turnRoot: string;
}> {
	const root = await mkdtemp(join(tmpdir(), "ldm-submission-"));
	const workspace = join(root, "sessions", "policy", "workspace");
	const turnRoot = join(root, "turns", "turn-1");
	await mkdir(workspace, { recursive: true });
	return { root, workspace, turnRoot };
}

test("artifact snapshots are immutable and digest-bound", async () => {
	const { root, workspace, turnRoot } = await fixture();
	try {
		await writeFile(join(workspace, "optimization_policy.py"), "VALUE = 1\n");
		const submission = { artifact_path: "optimization_policy.py" };
		const artifacts = await snapshotSubmissionArtifacts(
			[RULE],
			workspace,
			root,
			turnRoot,
			1,
			submission,
		);
		const submissionJson = canonicalJson({ artifacts, submission });
		const submissionDigest = sha256(submissionJson);
		await verifySubmissionRecord({
			submissionStatus: "accepted",
			submissionJson,
			submissionDigest,
			submission,
			submittedArtifacts: artifacts,
			validationErrors: [],
		}, root);

		await writeFile(join(workspace, "optimization_policy.py"), "VALUE = 2\n");
		assert.equal(
			await readFile(join(root, artifacts[0]!.snapshotPath), "utf8"),
			"VALUE = 1\n",
		);
		await assert.rejects(
			verifySubmissionRecord({
				submissionStatus: "accepted",
				submissionJson,
				submissionDigest: "0".repeat(64),
				submission,
				submittedArtifacts: artifacts,
				validationErrors: [],
			}, root),
			/terminal submission digest mismatch/,
		);

		const snapshotPath = join(root, artifacts[0]!.snapshotPath);
		await chmod(snapshotPath, 0o600);
		await writeFile(snapshotPath, "tampered\n");
		await assert.rejects(
			verifySubmissionRecord({
				submissionStatus: "accepted",
				submissionJson,
				submissionDigest,
				submission,
				submittedArtifacts: artifacts,
				validationErrors: [],
			}, root),
			/artifact snapshot digest mismatch/,
		);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("submission JSON orders mixed-case condition keys deterministically", () => {
	assert.equal(
		canonicalJson({
			artifacts: [],
			submission: {
				candidates: [{
					dataset_id: "numeric_grid",
					conditions: {
						slot: "S1",
						setting: "default",
						rate: 100,
						T_weight: 2,
						A_weight: 1,
					},
				}],
			},
		}),
		'{"artifacts":[],"submission":{"candidates":[{"conditions":{"A_weight":1,"T_weight":2,"rate":100,"setting":"default","slot":"S1"},"dataset_id":"numeric_grid"}]}}',
	);
});

test("retry and terminal rejection both deliver the validator's complete report", async () => {
	const { root, workspace, turnRoot } = await fixture();
	try {
		const config = {
			artifactRoot: root,
			submissionContract: { toolName: "submit_rows", payloadSchema: { type: "object" }, artifactRules: [] },
		} as unknown as InitializeFrame;
		const errors = Array.from({ length: 160 }, (_, i) => ({
			path: `/rows/${i}/name`, code: "missing_field", message: `Row ${i + 1} is missing name.`,
			hint: "Supply a string.",
		}));
		const controller = new SubmissionController(config, workspace);
		await controller.begin("policy", "turn-1", turnRoot, async () => {}, async request =>
			request.attemptIndex === 1 ? { decision: "retry", errors: errors.slice(0, 2) }
				: { decision: "reject_turn", errors });
		const execute = () => controller.tool().execute("call", {}, undefined, undefined, {} as never);
		await assert.rejects(execute(), (e: Error) => {
			const report = JSON.parse(e.message.split("Validation report: ")[1]!);
			assert.deepEqual(report.errors, errors.slice(0, 2));
			assert.equal(report.total, 2);
			return true;
		});
		const answer = await execute();
		const content = answer.content[0]!;
		assert.equal(content.type, "text");
		const report = JSON.parse(content.text.split("Validation report: ")[1]!);
		assert.equal(report.by_code.missing_field, 160);
		assert.deepEqual(report.errors, errors.slice(0, 5));
		assert.match(report.full_report, /^\/workspace\/validation-[a-f0-9-]+\.json$/);
		const full = JSON.parse(await readFile(join(workspace, report.full_report.slice(11)), "utf8"));
		assert.deepEqual(full.errors, errors);
		assert.deepEqual(controller.submission?.validationErrors, errors);
		const host = JSON.parse(await readFile(join(turnRoot, "attempts/0002/validation.json"), "utf8"));
		assert.deepEqual(host.errors, errors);
		assert.equal(host.full_report, report.full_report);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("artifact rules allow submissions without an artifact reference", async () => {
	const { root, workspace, turnRoot } = await fixture();
	try {
		assert.deepEqual(
			await snapshotSubmissionArtifacts([RULE], workspace, root, turnRoot, 1, { action: "keep" }),
			[],
		);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("artifact snapshots reject traversal, invalid suffixes, and oversized files", async () => {
	const { root, workspace, turnRoot } = await fixture();
	try {
		await assert.rejects(
			snapshotSubmissionArtifacts([RULE], workspace, root, turnRoot, 1, { artifact_path: "../outside.py" }),
			/unsafe_artifact_path/,
		);
		await writeFile(join(workspace, "policy.txt"), "value\n");
		await assert.rejects(
			snapshotSubmissionArtifacts([RULE], workspace, root, turnRoot, 2, { artifact_path: "policy.txt" }),
			/invalid_artifact_suffix/,
		);
		await writeFile(join(workspace, "large.py"), "x".repeat(RULE.maxBytes + 1));
		await assert.rejects(
			snapshotSubmissionArtifacts([RULE], workspace, root, turnRoot, 3, { artifact_path: "large.py" }),
			/artifact_too_large/,
		);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("artifact snapshots reject symlink escapes", async (context) => {
	const { root, workspace, turnRoot } = await fixture();
	try {
		const external = join(root, "external");
		await mkdir(external);
		await writeFile(join(external, "policy.py"), "VALUE = 1\n");
		try {
			await symlink(external, join(workspace, "linked"), process.platform === "win32" ? "junction" : "dir");
		} catch (error) {
			if ((error as NodeJS.ErrnoException).code === "EPERM") {
				context.skip("symlink creation is unavailable in this environment");
				return;
			}
			throw error;
		}
		await assert.rejects(
			snapshotSubmissionArtifacts([RULE], workspace, root, turnRoot, 1, { artifact_path: "linked/policy.py" }),
			/artifact_symlink_escape/,
		);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("rejected artifacts can be edited and resubmitted across partial-turn recovery", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-repair-"));
	try {
		const workspace = join(root, "workspace");
		const turnRoot = join(root, "turns", "turn-1");
		await mkdir(workspace);
		const path = join(workspace, "policy.py");
		await writeFile(path, "VALUE = 1\n");
		const config = {
			artifactRoot: root,
			submissionContract: {
				toolName: "submit_policy",
				payloadSchema: { type: "object" },
				artifactRules: [{ pathPointer: "/artifact_path", allowedSuffixes: [".py"], maxBytes: 128 }],
			},
		} as unknown as InitializeFrame;
		const attempts: number[] = [];
		const validate: SubmissionValidator = async (request) => {
			attempts.push(request.attemptIndex);
			return request.attemptIndex === 1
				? { decision: "retry", errors: [{ path: "/artifact_path", code: "wrong_shape", message: "Expected two objectives", hint: "Edit the array shape and validate again" }] }
				: { decision: "accept", errors: [] };
		};
		const first = new SubmissionController(config, workspace);
		await first.begin("policy", "turn-1", turnRoot, async () => {}, validate);
		let providerHook!: (event: { payload: object }) => unknown;
		first.createExtension()({ on: (_name: string, hook: typeof providerHook) => { providerHook = hook; } } as never);
		assert.deepEqual(providerHook({ payload: {} }), { tool_choice: "required" });
		const compatible = new SubmissionController({ ...config, forceFirstToolCall: false }, workspace);
		await compatible.begin("policy", "turn-2", join(root, "turns", "turn-2"), async () => {}, validate);
		compatible.createExtension()({ on: (_name: string, hook: typeof providerHook) => { providerHook = hook; } } as never);
		assert.deepEqual(providerHook({ payload: {} }), {});
		await assert.rejects(first.tool().execute("call-1", { artifact_path: "policy.py" }, undefined, undefined, {} as never), /wrong_shape.*Expected two objectives/);
		assert.equal(first.submission, undefined);
		assert.deepEqual(providerHook({ payload: { tool_choice: "auto" } }), { tool_choice: "auto" });
		await writeFile(path, "VALUE = [1, 2]\n");
		const recovered = new SubmissionController(config, workspace);
		await recovered.begin("policy", "turn-1", turnRoot, async () => {}, validate);
		await recovered.tool().execute("call-2", { artifact_path: "policy.py" }, undefined, undefined, {} as never);
		assert.deepEqual(attempts, [1, 2]);
		assert.equal(recovered.submission?.submissionStatus, "accepted");
		const firstReport = JSON.parse(await readFile(join(turnRoot, "attempts/0001/validation.json"), "utf8"));
		const secondReport = JSON.parse(await readFile(join(turnRoot, "attempts/0002/validation.json"), "utf8"));
		assert.equal(firstReport.decision, "retry");
		assert.notEqual(firstReport.submissionDigest, secondReport.submissionDigest);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});
