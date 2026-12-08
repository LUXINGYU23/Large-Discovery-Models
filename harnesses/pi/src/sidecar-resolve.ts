import { registerHooks } from "node:module";

const ANCHOR_URL = new URL("../package.json", import.meta.url).href;

function isBareSpecifier(specifier: string): boolean {
	return (
		specifier.length > 0
		&& !specifier.startsWith(".")
		&& !specifier.startsWith("/")
		&& !specifier.startsWith("node:")
		&& !specifier.startsWith("file:")
		&& !specifier.startsWith("data:")
		&& !specifier.startsWith("#")
	);
}

registerHooks({
	resolve(specifier, context, nextResolve) {
		try {
			return nextResolve(specifier, context);
		} catch (error) {
			if (!isBareSpecifier(specifier) || context.parentURL === ANCHOR_URL) {
				throw error;
			}
			try {
				return nextResolve(specifier, { ...context, parentURL: ANCHOR_URL });
			} catch {
				throw error;
			}
		}
	},
});
