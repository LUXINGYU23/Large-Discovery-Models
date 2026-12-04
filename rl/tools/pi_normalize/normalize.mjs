import http from "node:http";
import { readFile } from "node:fs/promises";
import readline from "node:readline";
import { gunzipSync } from "node:zlib";
import { isContextOverflow } from "@earendil-works/pi-ai";
import { complete } from "@earendil-works/pi-ai/compat";

async function replay(item) {
  let body = await readFile(item.response_path);
  if (body[0] === 0x1f && body[1] === 0x8b) body = gunzipSync(body);
  const server = http.createServer((request, response) => {
    request.resume();
    request.on("end", () => {
      response.writeHead(item.status, { "content-type": item.content_type || "text/event-stream" });
      response.end(body);
    });
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  try {
    const model = {
      id: item.model, name: item.model, api: item.api, provider: "replay",
      baseUrl: `http://127.0.0.1:${server.address().port}`,
      reasoning: true, input: ["text"],
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      contextWindow: item.context_window, maxTokens: 32,
    };
    const message = await complete(model, {
      messages: [{ role: "user", content: "Replay", timestamp: 0 }],
    }, { apiKey: "unused", maxTokens: 32, maxRetries: 0 });
    return { id: item.id, message, overflow: isContextOverflow(message, item.context_window) };
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
}

for await (const line of readline.createInterface({ input: process.stdin, crlfDelay: Infinity })) {
  if (line.trim()) process.stdout.write(`${JSON.stringify(await replay(JSON.parse(line)))}\n`);
}
