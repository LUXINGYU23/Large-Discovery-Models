// Run from rl/ after installing harnesses/pi or tools/pi_normalize dependencies.
import { existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const compatCandidates = [
  resolve('../harnesses/pi/node_modules/@earendil-works/pi-ai/dist/compat.js'),
  resolve('tools/pi_normalize/node_modules/@earendil-works/pi-ai/dist/compat.js'),
];
const compatPath = compatCandidates.find(existsSync) ?? compatCandidates[0];
const { stream } = await import(pathToFileURL(compatPath));
const [api, baseUrl] = process.argv.slice(2);
const model = {
  id: 'fake', name: 'fake', api, provider: 'fake', baseUrl,
  reasoning: false, input: ['text'], cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  contextWindow: 200000, maxTokens: 1024,
};
const context = {
  messages: [{ role: 'user', content: [{ type: 'text', text: 'Go' }], timestamp: Date.now() }],
  tools: [{ name: 'bash', description: 'Run a command', parameters: { type: 'object', properties: { command: { type: 'string' } }, required: ['command'] } }],
};
const result = await stream(model, context, { apiKey: 'unused' }).result();
if (result.stopReason === 'error' || result.stopReason === 'aborted') throw new Error(result.errorMessage);
if (!result.content.some(x => x.type === 'text' && x.text === 'hello')) throw new Error(JSON.stringify(result));
if (!result.content.some(x => x.type === 'toolCall' && x.name === 'bash' && x.arguments.command === 'echo hi')) throw new Error(JSON.stringify(result));
console.log(JSON.stringify(result));
