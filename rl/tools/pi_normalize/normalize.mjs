import { readFile } from "node:fs/promises";
import readline from "node:readline";
import { gunzipSync } from "node:zlib";
import { isContextOverflow } from "@earendil-works/pi-ai";
import { complete } from "@earendil-works/pi-ai/compat";

const origFetch = globalThis.fetch;
const responses = new Map();
let seq = 0;

globalThis.fetch = async (input, init) => {
  const url = typeof input === "string" ? input : input?.url || "";
  if (url.startsWith("http://replay.local/")) {
    const key = url.slice("http://replay.local/".length).split("/")[0];
    const entry = responses.get(key);
    if (!entry) return new Response(null, { status: 404 });
    return new Response(entry.body, { status: entry.status, headers: { "content-type": entry.contentType } });
  }
  return origFetch(input, init);
};

async function replay(item) {
  const key = String(++seq);
  try {
    let body = await readFile(item.response_path);
    if (body[0] === 0x1f && body[1] === 0x8b) body = gunzipSync(body);
    responses.set(key, { status: item.status, contentType: item.content_type || "text/event-stream", body });
    const model = {
      id: item.model, name: item.model, api: item.api, provider: "replay",
      baseUrl: `http://replay.local/${key}`,
      reasoning: true, input: ["text"],
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      contextWindow: item.context_window, maxTokens: 32,
    };
    const message = await complete(model, {
      messages: [{ role: "user", content: "Replay", timestamp: 0 }],
    }, { apiKey: "unused", maxTokens: 32, maxRetries: 0 });
    return { id: item.id, message, overflow: isContextOverflow(message, item.context_window) };
  } catch (err) {
    return {
      id: item?.id ?? null,
      message: { stopReason: "error", errorMessage: err?.message || String(err), content: [], usage: {} },
      overflow: false,
    };
  } finally {
    responses.delete(key);
  }
}

for await (const line of readline.createInterface({ input: process.stdin, crlfDelay: Infinity })) {
  if (!line.trim()) continue;
  try {
    const payload = JSON.parse(line);
    const out = Array.isArray(payload) ? await Promise.all(payload.map(replay)) : await replay(payload);
    process.stdout.write(`${JSON.stringify(out)}\n`);
  } catch (err) {
    process.stdout.write(`${JSON.stringify({ error: err?.message || String(err) })}\n`);
  }
}
