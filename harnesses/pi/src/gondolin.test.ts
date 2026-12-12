import assert from "node:assert/strict";
import test from "node:test";
import { guestPath, effectiveBashTimeout, COMMAND_WATCHDOG, CANCEL_COMMAND } from "./gondolin.js";
import { spawn, spawnSync } from "node:child_process";
import { mkdtemp, readFile, rm, access } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

test("guest paths cannot escape the mounted workspace", () => {
	assert.equal(guestPath("/host/profile", "notes/result.json"), "/workspace/notes/result.json");
	assert.throws(() => guestPath("/host/profile", "../../etc/passwd"));
	assert.throws(() => guestPath("/host/profile", "/workspace/../etc/passwd"));
});

test("host bash maximum applies to omitted, smaller and larger agent deadlines", () => {
	assert.equal(effectiveBashTimeout(undefined, 300), 300);
	assert.equal(effectiveBashTimeout(10, 300), 10);
	assert.equal(effectiveBashTimeout(900, 300), 300);
	assert.equal(effectiveBashTimeout(0, 300), 300);
	assert.equal(effectiveBashTimeout(undefined), undefined);
});

test("guest watchdog kills hanging command and descendants, preserving output and files", { skip: process.platform !== "linux" }, async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-deadline-"));
	try {
		const marker = join(root, "pid");
		const result = spawnSync("python3", ["-c", COMMAND_WATCHDOG,
			`echo saved > '${root}/saved'; echo before; sleep 30 & echo $! > '${root}/child'; wait`, ".2", marker], { encoding: "utf8", timeout: 5000 });
		assert.equal(result.status, 124);
		assert.match(result.stdout, /before/);
		assert.equal((await readFile(join(root, "saved"), "utf8")).trim(), "saved");
		await access(marker + ".timeout");
		const pid = (await readFile(join(root, "child"), "utf8")).trim();
		try { assert.equal((await readFile(`/proc/${pid}/stat`, "utf8")).split(" ")[2], "Z"); }
		catch (e) { if ((e as NodeJS.ErrnoException).code !== "ENOENT") throw e; }
		const ok = spawnSync("python3", ["-c", COMMAND_WATCHDOG, "echo repaired", "1", marker + "-next"], { encoding:"utf8" });
		assert.equal(ok.status, 0); assert.match(ok.stdout, /repaired/);
	} finally { await rm(root, { recursive:true, force:true }); }
});

test("host cancellation also kills a command with a longer guest deadline", { skip: process.platform !== "linux" }, async () => {
	const root = await mkdtemp(join(tmpdir(), "ldm-cancel-"));
	try {
		const marker = join(root, "pid");
		const child = spawn("python3", ["-c", COMMAND_WATCHDOG, "sleep 30 & wait", "30", marker]);
		const exited = new Promise<number | null>((resolve) => child.on("exit", resolve));
		for(let i=0;i<100;i++) {
			try { await access(marker); break; } catch { await new Promise(r=>setTimeout(r,10)); }
		}
		const result = spawnSync("python3", ["-c", CANCEL_COMMAND, marker]);
		assert.equal(result.status, 0);
		const timeout = setTimeout(()=>child.kill("SIGKILL"),3000);
		try { assert.equal(await exited,137); } finally { clearTimeout(timeout); }
	} finally { await rm(root, { recursive:true, force:true }); }
});
