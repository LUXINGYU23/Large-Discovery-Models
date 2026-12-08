import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);
const RESOLVE_HOOK = join(dirname(fileURLToPath(import.meta.url)), "sidecar-resolve.js");

test("sidecar-resolve hook resolves @modelcontextprotocol/server and zod from an isolated temp directory", async () => {
	const isolatedDir = await mkdtemp(join(tmpdir(), "ldm-sidecar-resolve-"));
	try {
		const scriptPath = join(isolatedDir, "external-mcp.mjs");
		await writeFile(
			scriptPath,
			[
				'import { McpServer } from "@modelcontextprotocol/server";',
				'import { serveStdio } from "@modelcontextprotocol/server/stdio";',
				'import { z } from "zod";',
				'const schema = z.object({ expression: z.string() });',
				'const parsed = schema.parse({ expression: "rank(close)" });',
				'const server = new McpServer({ name: "isolated-test", version: "1.0.0" });',
				'process.stdout.write(JSON.stringify({',
				'  parsed,',
				'  hasServer: typeof server.registerTool === "function",',
				'  hasServeStdio: typeof serveStdio === "function",',
				'}));',
			].join("\n"),
			"utf8",
		);

		const { stdout } = await execFileAsync(
			process.execPath,
			["--import", RESOLVE_HOOK, scriptPath],
			{ cwd: isolatedDir },
		);
		assert.deepEqual(JSON.parse(stdout), {
			parsed: { expression: "rank(close)" },
			hasServer: true,
			hasServeStdio: true,
		});

		// Relative and genuinely nonexistent imports still fail with module-not-found errors.
		const missingRelative = join(isolatedDir, "missing-rel.mjs");
		await writeFile(missingRelative, 'import "./does-not-exist.mjs";\n', "utf8");
		await assert.rejects(
			execFileAsync(process.execPath, ["--import", RESOLVE_HOOK, missingRelative], { cwd: isolatedDir }),
			/ERR_MODULE_NOT_FOUND/,
		);

		const missingBare = join(isolatedDir, "missing-bare.mjs");
		await writeFile(missingBare, 'import "definitely-not-installed-ldm-pkg";\n', "utf8");
		await assert.rejects(
			execFileAsync(process.execPath, ["--import", RESOLVE_HOOK, missingBare], { cwd: isolatedDir }),
			/ERR_MODULE_NOT_FOUND/,
		);
	} finally {
		await rm(isolatedDir, { recursive: true, force: true });
	}
});
