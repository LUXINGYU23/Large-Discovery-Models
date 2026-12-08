import assert from "node:assert/strict";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { test } from "node:test";
import { loadTaskGuestRecipe, parseTaskGuestCommand } from "./task-guest-recipe.js";

test("custom image directory and explicit unpinned base", async () => {
	const dir = await mkdtemp(join(tmpdir(), "task-guest-recipe-"));
	try {
		const descriptor = {
			schemaVersion: 1, imageId: "ldmrl-dev-test", rootfsSize: "2G",
			installPolicy: "session_overlay", recipeFiles: ["Dockerfile", "smoke.sh"],
			smokeScript: "smoke.sh",
		};
		await writeFile(join(dir, "Dockerfile"), "FROM local:tag\n");
		await writeFile(join(dir, "smoke.sh"), "#!/bin/sh\n");
		await writeFile(join(dir, "guest-image.json"), JSON.stringify(descriptor));
		await assert.rejects(loadTaskGuestRecipe("test", dir), /digest-pinned/);
		await writeFile(join(dir, "guest-image.json"), JSON.stringify({ ...descriptor, requireDigestPinnedBase: false }));
		const recipe = await loadTaskGuestRecipe("test", dir);
		assert.equal(recipe.imageDirectory, dir);
		assert.deepEqual(recipe.baseImageDigests, []);
		await writeFile(join(dir, "guest-image.json"), JSON.stringify({ ...descriptor, requireDigestPinnedBase: true }));
		await assert.rejects(loadTaskGuestRecipe("test", dir), /digest-pinned/);
		const digest = "a".repeat(64);
		await writeFile(join(dir, "Dockerfile"), `FROM example@sha256:${digest}\n`);
		await writeFile(join(dir, "guest-image.json"), JSON.stringify(descriptor));
		assert.deepEqual((await loadTaskGuestRecipe("test", dir)).baseImageDigests, [`sha256:${digest}`]);
		assert.deepEqual(parseTaskGuestCommand(["--task", "test", "--cache-dir", dir]), {
			taskId: "test", cacheDir: resolve(dir),
		});
		assert.deepEqual(parseTaskGuestCommand(["--task", "test", "--cache-dir", dir, "--image-dir", dir]), {
			taskId: "test", cacheDir: resolve(dir), imageDir: resolve(dir),
		});
	} finally {
		await rm(dir, { recursive: true, force: true });
	}
});
