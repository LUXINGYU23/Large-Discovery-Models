import assert from "node:assert/strict";
import { mkdtemp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";

// Pi resolves its own typebox dependency when loading extensions. Native Node
// needs it available to this test as well; the integration is optional in Batch 0.
const extension = await import("./submit_candidates.ts").catch((error: NodeJS.ErrnoException) => {
  if (error.code === "ERR_MODULE_NOT_FOUND" && error.message.includes("typebox")) return undefined;
  throw error;
});

test("submission attempts, ordered copies, and bounded nudges", { skip: !extension && "Pi typebox unavailable" }, async () => {
  const root = await mkdtemp(join(tmpdir(), "ldm-submit-"));
  const workspace = join(root, "workspace");
  const logs = join(root, "logs");
  const contract = join(root, "contract.json");
  const keys = ["LDM_WORKSPACE", "LDM_LOG_ROOT", "LDM_CONTRACT_PATH", "LDM_NUDGE_MAX"] as const;
  const previous = Object.fromEntries(keys.map((key) => [key, process.env[key]]));
  try {
    await mkdir(workspace);
    await writeFile(join(workspace, "a.json"), "one");
    await writeFile(join(workspace, "b.json"), "two");
    await writeFile(contract, JSON.stringify({ n: 3, suffixes: [".json"], max_bytes: 20 }));
    Object.assign(process.env, { LDM_WORKSPACE: workspace, LDM_LOG_ROOT: logs, LDM_CONTRACT_PATH: contract, LDM_NUDGE_MAX: "2" });
    let tool: any;
    let onEnd: () => void = () => {};
    const nudges: string[] = [];
    const pi = {
      registerTool(value: unknown) { tool = value; },
      on(_event: string, handler: () => void) { onEnd = handler; },
      sendUserMessage(message: string) { nudges.push(message); },
    };
    await extension!.default(pi as never);
    onEnd(); onEnd(); onEnd();
    assert.equal(nudges.length, 2);
    await assert.rejects(tool.execute("1", { candidates: ["missing.json"] }), /Artifact file does not exist/);
    const answer = await tool.execute("2", { candidates: ["b.json", "a.json", "b.json"] });
    assert.equal(answer.content[0].text, "Submission accepted. End this turn now.");
    const submissionRoot = join(logs, "submission");
    const rejected = JSON.parse(await readFile(join(submissionRoot, "attempts/0001/validation.json"), "utf8"));
    assert.equal(rejected.decision, "retry");
    const accepted = JSON.parse(await readFile(join(submissionRoot, "attempts/0002/validation.json"), "utf8"));
    assert.equal(accepted.decision, "accept");
    const submission = JSON.parse(await readFile(join(submissionRoot, "submission.json"), "utf8"));
    assert.deepEqual(submission.map((item: { relative_path: string }) => item.relative_path), ["b.json", "a.json", "b.json"]);
    assert.deepEqual(await Promise.all(submission.map((item: { file: string }) => readFile(join(submissionRoot, item.file), "utf8"))), ["two", "one", "two"]);
    await assert.rejects(tool.execute("3", { candidates: ["a.json"] }), /only once per turn/);
    const repeated = JSON.parse(await readFile(join(submissionRoot, "attempts/0003/validation.json"), "utf8"));
    assert.equal(repeated.decision, "retry");
    assert.deepEqual(repeated.submission, { candidates: ["a.json"] });
    onEnd();
    assert.equal(nudges.length, 2);
  } finally {
    for (const key of keys) {
      if (previous[key] === undefined) delete process.env[key];
      else process.env[key] = previous[key];
    }
    await rm(root, { recursive: true, force: true });
  }
});
