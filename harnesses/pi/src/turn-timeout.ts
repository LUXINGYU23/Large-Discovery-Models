/** Runtime-only override: keep frozen prompts/configuration and all other budgets. */
export function turnTimeoutSeconds(configuredSeconds: number): number | undefined {
	const mode = process.env.LDM_HARNESS_TURN_TIMEOUT ?? "configured";
	if (mode !== "configured" && mode !== "off") {
		throw new Error("LDM_HARNESS_TURN_TIMEOUT must be configured or off");
	}
	return mode === "off" ? undefined : configuredSeconds;
}
