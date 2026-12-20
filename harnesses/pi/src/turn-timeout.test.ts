import assert from "node:assert/strict";
import test from "node:test";
import { turnTimeoutSeconds } from "./turn-timeout.js";
import { PersistentProfileSession } from "./session.js";

test("turn deadline can be disabled without changing its frozen configured value", () => {
	const previous = process.env.LDM_HARNESS_TURN_TIMEOUT;
	try {
		delete process.env.LDM_HARNESS_TURN_TIMEOUT;
		assert.equal(turnTimeoutSeconds(3600), 3600);
		process.env.LDM_HARNESS_TURN_TIMEOUT = "off";
		assert.equal(turnTimeoutSeconds(3600), undefined);
		process.env.LDM_HARNESS_TURN_TIMEOUT = "configured";
		assert.equal(turnTimeoutSeconds(3600), 3600);
		process.env.LDM_HARNESS_TURN_TIMEOUT = "typo";
		assert.throws(() => turnTimeoutSeconds(3600), /configured or off/);
	} finally {
		if (previous === undefined) delete process.env.LDM_HARNESS_TURN_TIMEOUT;
		else process.env.LDM_HARNESS_TURN_TIMEOUT = previous;
	}
});

test("actual prompt waits past the old deadline when off and still times out when configured", async () => {
	const previous = process.env.LDM_HARNESS_TURN_TIMEOUT;
	try {
		for (const mode of ["configured", "off"]) {
			process.env.LDM_HARNESS_TURN_TIMEOUT = mode;
			let failed = false;
			const fake = {
				session: { prompt: () => new Promise(resolve => setTimeout(resolve, 30)),
					abortCompaction() {}, async abort() {}, messages: [] },
				history: { assertReady() {}, async fail() { failed = true; } },
				submissions: { submission: {} },
			};
			const invoke = (PersistentProfileSession.prototype as any).promptWithTimeout
				.call(fake, "fixture", { wallTimeSeconds: 0.005 });
			if (mode === "configured") await assert.rejects(invoke, /wall-time limit/);
			else await invoke;
			assert.equal(failed, mode === "configured");
		}
	} finally {
		if (previous === undefined) delete process.env.LDM_HARNESS_TURN_TIMEOUT;
		else process.env.LDM_HARNESS_TURN_TIMEOUT = previous;
	}
});
