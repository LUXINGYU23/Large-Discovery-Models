import assert from "node:assert/strict";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { GondolinController } from "./gondolin.js";
import { localArtifactFs, type ToolBackend } from "./tool-backend.js";

test("GondolinController implements ToolBackend with no-op open/sync and local artifactFs", async () => {
	const workspace = await mkdtemp(join(tmpdir(), "ldm-tool-backend-"));
	try {
		await writeFile(join(workspace, "candidate.json"), '{"x":1}\n', "utf8");
		const controller: ToolBackend = new GondolinController(
			workspace,
			join(workspace, ".ldm-resources"),
			{ allowedHosts: [], deniedHosts: [], forbiddenQueryPatterns: [] },
			{ assetDir: "/guest", rootfsSize: "4G" } as never,
		);
		assert.equal(controller.workspaceRoot(), workspace);
		assert.equal(await controller.open("turn-1"), undefined);
		assert.equal(await controller.sync(), undefined);
		const fs = controller.artifactFs();
		const target = join(workspace, "candidate.json");
		const real = await fs.realpath(target);
		const info = await fs.stat(real);
		assert.equal(info.isFile(), true);
		assert.equal(info.size, 8);
		assert.equal((await fs.readFile(real)).toString("utf8"), '{"x":1}\n');
	} finally {
		await rm(workspace, { recursive: true, force: true });
	}
});

test("localArtifactFs delegates realpath, stat, and readFile to node:fs", async () => {
	const dir = await mkdtemp(join(tmpdir(), "ldm-local-artifact-fs-"));
	try {
		const file = join(dir, "sample.txt");
		await writeFile(file, "hello", "utf8");
		const fs = localArtifactFs();
		assert.equal((await fs.stat(await fs.realpath(file))).isFile(), true);
		assert.equal((await fs.readFile(file)).toString("utf8"), "hello");
	} finally {
		await rm(dir, { recursive: true, force: true });
	}
});
