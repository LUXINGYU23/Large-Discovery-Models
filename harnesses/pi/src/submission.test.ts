import assert from "node:assert/strict";
import { chmod, mkdir, mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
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
					dataset_id: "reductive_amination",
					conditions: {
						substrate: "S1",
						solvent: "NMP",
						reaction_concentration_mM: 100,
						TTIP_equiv: 2,
						AcOH_equiv: 1,
					},
				}],
			},
		}),
		'{"artifacts":[],"submission":{"candidates":[{"conditions":{"AcOH_equiv":1,"TTIP_equiv":2,"reaction_concentration_mM":100,"solvent":"NMP","substrate":"S1"},"dataset_id":"reductive_amination"}]}}',
	);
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

test("shared candidate structure cases against sidecar snapshots", {
	skip: !process.env.LDM_RL_STRUCTURE_CHECK_CASES && "set LDM_RL_STRUCTURE_CHECK_CASES to the shared fixture",
}, async (context) => {
	type StructureCase = {
		name: string;
		layout: { path: string; content?: string; directory?: boolean; symlink?: string }[];
		candidates: string[];
		contract: { n: number; suffixes: string[]; max_bytes: number };
		expected: { error?: string; files?: string[] };
	};
	const cases = JSON.parse(await readFile(process.env.LDM_RL_STRUCTURE_CHECK_CASES!, "utf8")) as StructureCase[];
	for (const item of cases) {
		await context.test(item.name, {
			todo: item.expected.error === "invalid_candidate_count"
				? "snapshotSubmissionArtifacts does not check candidate count" : false,
		}, async () => {
			const { root, workspace, turnRoot } = await fixture();
			try {
				await writeFile(join(root, "outside.json"), "{}");
				for (const entry of item.layout) {
					const target = join(workspace, entry.path);
					await mkdir(dirname(target), { recursive: true });
					if (entry.directory) await mkdir(target);
					else if (entry.symlink) await symlink(join(root, "outside.json"), target);
					else await writeFile(target, entry.content ?? "");
				}
				const rules = item.candidates.map((_candidate, index) => ({
					pathPointer: `/candidates/${index}`, allowedSuffixes: item.contract.suffixes,
					maxBytes: item.contract.max_bytes,
				}));
				const result = snapshotSubmissionArtifacts(rules, workspace, root, turnRoot, 1,
					{ candidates: item.candidates });
				if (item.expected.error) {
					await assert.rejects(result, (error: Error) => {
						assert.equal(JSON.parse(error.message.slice(error.message.indexOf("{"))).code, item.expected.error);
						return true;
					});
				} else {
					const artifacts = await result;
					assert.deepEqual(artifacts.map((artifact) => artifact.relativePath), item.expected.files);
					for (const artifact of artifacts) {
						assert.deepEqual(await readFile(join(root, artifact.snapshotPath)),
							await readFile(join(workspace, artifact.relativePath)));
					}
				}
			} finally { await rm(root, { recursive: true, force: true }); }
		});
	}
});

test("snapshotSubmissionArtifacts validates all structure cases through remote ArtifactFs with /workspace root", async () => {
	type CaseEntry = {
		name: string;
		files?: Record<string, string>;
		dirs?: string[];
		symlinks?: Record<string, string>;
		candidates: string[];
		maxBytes?: number;
		expectedError?: string;
		expectedFiles?: string[];
	};
	const cases: CaseEntry[] = [
		{ name: "normal order", files: { "/workspace/nested/a.json": "a", "/workspace/b.json": "bb" }, candidates: ["b.json", "nested/a.json"], expectedFiles: ["b.json", "nested/a.json"] },
		{ name: "duplicates", files: { "/workspace/a.json": "{}" }, candidates: ["a.json", "a.json"], expectedFiles: ["a.json", "a.json"] },
		{ name: "outside absolute", files: { "/workspace/a.json": "{}" }, candidates: ["/tmp/a.json"], expectedError: "unsafe_artifact_path" },
		{ name: "parent component", candidates: ["../a.json"], expectedError: "unsafe_artifact_path" },
		{ name: "wrong suffix", files: { "/workspace/a.txt": "{}" }, candidates: ["a.txt"], expectedError: "invalid_artifact_suffix" },
		{ name: "missing", candidates: ["missing.json"], expectedError: "artifact_not_found" },
		{ name: "directory", dirs: ["/workspace/dir.json"], candidates: ["dir.json"], expectedError: "artifact_not_file" },
		{ name: "too large", files: { "/workspace/a.json": "12345" }, candidates: ["a.json"], maxBytes: 4, expectedError: "artifact_too_large" },
		{ name: "symlink escape", symlinks: { "/workspace/link.json": "/etc/outside.json" }, candidates: ["link.json"], expectedError: "artifact_symlink_escape" },
	];

	for (const item of cases) {
		const root = await mkdtemp(join(tmpdir(), "ldm-remote-sub-"));
		// Deliberately use a non-existent host workspace path to prove zero bare node:fs reads occur.
		const absentHostWorkspace = join(root, "absent-host-workspace");
		const turnRoot = join(root, "turns", "turn-1");
		const files = new Map<string, Buffer>(
			Object.entries(item.files ?? {}).map(([k, v]) => [k, Buffer.from(v, "utf8")]),
		);
		const dirs = new Set<string>(["/workspace", ...(item.dirs ?? [])]);
		const symlinks = new Map<string, string>(Object.entries(item.symlinks ?? {}));
		const remoteFs = {
			realpath: async (target: string) => {
				if (symlinks.has(target)) return symlinks.get(target)!;
				if (files.has(target) || dirs.has(target)) return target;
				const err = new Error(`ENOENT: no such file or directory, stat '${target}'`) as NodeJS.ErrnoException;
				err.code = "ENOENT";
				throw err;
			},
			stat: async (target: string) => {
				if (files.has(target)) return { isFile: () => true, size: files.get(target)!.length };
				if (dirs.has(target)) return { isFile: () => false, size: 0 };
				const err = new Error(`ENOENT: no such file or directory, stat '${target}'`) as NodeJS.ErrnoException;
				err.code = "ENOENT";
				throw err;
			},
			readFile: async (target: string) => {
				const body = files.get(target);
				if (!body) {
					const err = new Error(`ENOENT: no such file or directory, open '${target}'`) as NodeJS.ErrnoException;
					err.code = "ENOENT";
					throw err;
				}
				return body;
			},
		};
		try {
			const rules = item.candidates.map((_c, index) => ({
				pathPointer: `/candidates/${index}`,
				allowedSuffixes: [".json"],
				maxBytes: item.maxBytes ?? 64,
			}));
			const promise = snapshotSubmissionArtifacts(
				rules,
				absentHostWorkspace,
				root,
				turnRoot,
				1,
				{ candidates: item.candidates },
				remoteFs,
				"/workspace",
			);
			if (item.expectedError) {
				await assert.rejects(promise, (error: Error) => {
					const detail = JSON.parse(error.message.slice(error.message.indexOf("{")));
					assert.equal(detail.code, item.expectedError, item.name);
					return true;
				});
			} else {
				const artifacts = await promise;
				assert.deepEqual(artifacts.map((a) => a.relativePath), item.expectedFiles, item.name);
				for (const artifact of artifacts) {
					const expected = files.get(`/workspace/${artifact.relativePath}`)!;
					assert.deepEqual(await readFile(join(root, artifact.snapshotPath)), expected);
				}
			}
		} finally {
			await rm(root, { recursive: true, force: true });
		}
	}
});

test("snapshotSubmissionArtifacts rejects ESTALE artifacts with stale_remote_artifact", async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-remote-stale-"));
	try {
		const staleError = Object.assign(
			new Error("ESTALE: remote artifact /workspace/candidates.json is stale"),
			{ code: "ESTALE" },
		);
		const staleFs = {
			realpath: async () => { throw staleError; },
			stat: async () => { throw staleError; },
			readFile: async () => { throw staleError; },
		};
		await assert.rejects(
			snapshotSubmissionArtifacts(
				[{ pathPointer: "/candidates_path", allowedSuffixes: [".json"], maxBytes: 1024 }],
				join(root, "absent"),
				root,
				join(root, "turns", "turn-1"),
				1,
				{ candidates_path: "candidates.json" },
				staleFs,
				"/workspace",
			),
			(error: Error) => {
				const detail = JSON.parse(error.message.slice(error.message.indexOf("{")));
				assert.equal(detail.code, "stale_remote_artifact");
				assert.match(detail.message, /stale/);
				return true;
			},
		);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});
