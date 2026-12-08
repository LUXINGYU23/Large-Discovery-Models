import assert from "node:assert/strict";
import test from "node:test";
import { VM } from "@earendil-works/gondolin";
import { GondolinController, guestPath } from "./gondolin.js";

test("guest resources reach VM creation only when configured", async (t) => {
	const create = t.mock.method(VM, "create", async () => ({}) as VM);
	const policy = { allowedHosts: [], deniedHosts: [], forbiddenQueryPatterns: [] };
	const guest = { assetDir: "/guest", rootfsSize: "4G" } as never;
	await new GondolinController("/host", "/resources", policy, guest).toolOptions();
	await new GondolinController("/host", "/resources", policy, guest, {}, {
		guestResources: { cpus: 4, memoryMb: 8192 },
	}).toolOptions();
	assert.equal(create.mock.calls.length, 2);
	assert.equal(create.mock.calls[0]?.arguments[0]?.cpus, undefined);
	assert.equal(create.mock.calls[0]?.arguments[0]?.memory, undefined);
	assert.equal(create.mock.calls[1]?.arguments[0]?.cpus, 4);
	assert.equal(create.mock.calls[1]?.arguments[0]?.memory, "8192M");
});

test("guest paths cannot escape the mounted workspace", () => {
	assert.equal(guestPath("/host/profile", "notes/result.json"), "/workspace/notes/result.json");
	assert.throws(() => guestPath("/host/profile", "../../etc/passwd"));
	assert.throws(() => guestPath("/host/profile", "/workspace/../etc/passwd"));
});

test("aligned edit and bash tools execute inside the guest with the selected shell and environment", async () => {
	let file = "before\n";
	const invocations: Array<{ args: string[]; options: any }> = [];
	const vm = {
		fs: {
			readFile: async () => Buffer.from(file),
			writeFile: async (_path: string, contents: string) => { file = contents; },
			access: async () => {},
		},
		exec: (args: string[], options: any) => {
			invocations.push({ args, options });
			const process = Promise.resolve({ exitCode: 0 });
			return Object.assign(process, { output: async function* () { yield { data: Buffer.from("ok") }; } });
		},
	};
	const alignment = { builtinTools: ["read", "bash", "edit", "write"] as const,
		shell: ["/bin/bash", "-c"], guestEnv: { HOME: "/root", OMP_NUM_THREADS: "4" } };
	const controller = new GondolinController("/host", "/host/resources", {} as never, {} as never, {},
		{ ...alignment, builtinTools: [...alignment.builtinTools] });
	(controller as unknown as { ensureVm: () => Promise<unknown> }).ensureVm = async () => vm;
	const registered = new Map<string, any>();
	controller.createExtension()({ on: () => {}, registerTool: (tool: any) => registered.set(tool.name, tool) } as never);
	assert(registered.has("edit"));
	for (const name of alignment.builtinTools) assert.equal(typeof registered.get(name).promptSnippet, "string");
	await registered.get("edit").execute("edit-1", { path: "a.txt", edits: [{ oldText: "before", newText: "after" }] });
	assert.equal(file, "after\n");
	await registered.get("bash").execute("bash-1", { command: "echo ok" });
	assert.deepEqual(invocations[0]?.args, ["/bin/bash", "-c", "echo ok"]);
	assert.deepEqual(invocations[0]?.options.env, alignment.guestEnv);
	assert.equal(invocations[0]?.options.cwd, "/workspace");
});
