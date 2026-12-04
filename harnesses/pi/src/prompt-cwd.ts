import type { ExtensionFactory } from "@earendil-works/pi-coding-agent";

export function promptCwdExtension(cwd: string): ExtensionFactory {
	return (pi) => {
		pi.on("before_agent_start", async (event) => ({
			systemPrompt: event.systemPrompt.replace(/Current working directory: [^\n]*$/, `Current working directory: ${cwd}`),
		}));
	};
}
