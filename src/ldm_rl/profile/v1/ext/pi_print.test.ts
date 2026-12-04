import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdtemp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import test from "node:test";

const piBin = process.env.LDM_PI_BIN;
const extension = resolve("src/ldm_rl/profile/v1/ext/submit_candidates.ts");
const nudge = "No submission has been accepted. Address any validation errors, use the available tools as needed, and call submit_candidates with the complete result.";

test("Pi print mode continues twice and persists a submission", { skip: !piBin && "LDM_PI_BIN is not set", timeout: 60000 }, async () => {
  const root = await mkdtemp(join(tmpdir(), "ldm-pi-print-"));
  const workspace = join(root, "workspace");
  const requests: any[] = [];
  const server = createServer(async (req, res) => {
    let body = "";
    for await (const chunk of req) body += chunk;
    requests.push(JSON.parse(body));
    const count = requests.length;
    const delta = count === 3
      ? { tool_calls: [{ index: 0, id: "call_1", type: "function", function: { name: "submit_candidates", arguments: '{"candidates":["a.json","a.json"]}' } }] }
      : { content: count < 3 ? "Continuing." : "Done." };
    const chunk = { id: `chatcmpl-${count}`, object: "chat.completion.chunk", created: 1, model: "fake", choices: [{ index: 0, delta, finish_reason: null }] };
    const end = { ...chunk, choices: [{ index: 0, delta: {}, finish_reason: count === 3 ? "tool_calls" : "stop" }] };
    res.writeHead(200, { "Content-Type": "text/event-stream" });
    res.end(`data: ${JSON.stringify(chunk)}\n\ndata: ${JSON.stringify(end)}\n\ndata: [DONE]\n\n`);
  });
  try {
    await mkdir(workspace);
    await mkdir(join(root, "agent"));
    await writeFile(join(workspace, "a.json"), "candidate");
    await writeFile(join(root, "contract.json"), JSON.stringify({ n: 2, suffixes: [".json"], max_bytes: 100 }));
    await new Promise<void>((resolveListen) => server.listen(0, "127.0.0.1", resolveListen));
    const address = server.address();
    assert.ok(address && typeof address !== "string");
    await writeFile(join(root, "agent", "models.json"), JSON.stringify({ providers: { fake: {
      baseUrl: `http://127.0.0.1:${address.port}/v1`, api: "openai-completions", apiKey: "unused",
      models: [{ id: "fake", name: "Fake", reasoning: false, input: ["text"], contextWindow: 262144, maxTokens: 32768, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 } }],
    } } }));
    const child = spawn(piBin!, ["--print", "--no-session", "--model", "fake/fake", "-e", extension, "Start."], {
      cwd: workspace,
      timeout: 20000,
      env: { ...process.env, PI_CODING_AGENT_DIR: join(root, "agent"), LDM_WORKSPACE: workspace,
        LDM_LOG_ROOT: join(root, "logs"), LDM_CONTRACT_PATH: join(root, "contract.json"), LDM_NUDGE_MAX: "2" },
    });
    child.stdin.end();
    let output = "";
    child.stdout.on("data", (data) => { output += data; });
    child.stderr.on("data", (data) => { output += data; });
    const code = await new Promise<number | null>((resolveExit, reject) => {
      child.on("error", reject);
      child.on("close", resolveExit);
    });
    assert.equal(code, 0, `requests=${requests.length}\n${output}`);
    assert.equal(requests.length, 4, output);
    for (const [index, expected] of [[1, 1], [2, 2]] as const) {
      const messages = requests[index].messages as { role: string; content: unknown }[];
      assert.equal(messages.filter((m) => m.role === "user" && JSON.stringify(m.content).includes(nudge)).length, expected);
    }
    const submissionRoot = join(root, "logs", "submission");
    const validation = JSON.parse(await readFile(join(submissionRoot, "attempts", "0001", "validation.json"), "utf8"));
    assert.equal(validation.decision, "accept");
    const submission = JSON.parse(await readFile(join(submissionRoot, "submission.json"), "utf8"));
    assert.deepEqual(submission.map((item: { relative_path: string }) => item.relative_path), ["a.json", "a.json"]);
    assert.deepEqual(await Promise.all(submission.map((item: { file: string }) => readFile(join(submissionRoot, item.file), "utf8"))), ["candidate", "candidate"]);
  } finally {
    server.close();
    await rm(root, { recursive: true, force: true });
  }
});
