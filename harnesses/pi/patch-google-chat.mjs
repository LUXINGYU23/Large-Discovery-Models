// Compatibility patch for pinned pi-ai 0.85.1. Preserve opaque Google tool
// signatures in the SDK's persisted ToolCall.thoughtSignature field, including
// session forks/recovery. Never fabricate signatures or bypass validation.
import { readFileSync, writeFileSync, globSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
const root = fileURLToPath(new URL('./node_modules/', import.meta.url));
const files = globSync('**/@earendil-works/pi-ai/dist/api/openai-completions.js', {cwd: root});
if (!files.length) throw new Error('pi-ai installation missing');
for (const relative of files) {
const file = root + relative;
let source = readFileSync(file, 'utf8');
const marker = '// LDM Google Chat signature compatibility v1';
if (!source.includes(marker)) {
  const edits = [
    ['const block = ensureToolCallBlock(toolCall);', `const block = ensureToolCallBlock(toolCall);
                            ${marker}
                            const googleSignature = toolCall.extra_content?.google?.thought_signature;
                            if (typeof googleSignature === "string" && googleSignature) {
                                block.thoughtSignature = "ldm-google-chat:" + googleSignature;
                            }`],
    ['arguments: JSON.stringify(tc.arguments),\n                        },\n                    };', `arguments: JSON.stringify(tc.arguments),
                        },
                        ...(model.id.startsWith("google/") && tc.thoughtSignature?.startsWith("ldm-google-chat:")
                            ? {extra_content: {google: {thought_signature: tc.thoughtSignature.slice(16)}}} : {}),
                    };`],
  ];
  for (const [before, after] of edits) {
    if (source.split(before).length !== 2) throw new Error('pi-ai source changed; review Google Chat signature patch');
    source = source.replace(before, after);
  }
  writeFileSync(file, source);
}

}
