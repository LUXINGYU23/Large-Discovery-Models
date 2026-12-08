import { readFile, realpath, stat } from "node:fs/promises";
import type { ExtensionFactory, ToolsOptions } from "@earendil-works/pi-coding-agent";

export type ResourceRoot = ".ldm-resources" | ".web-evidence";

export interface ArtifactStat {
	isFile(): boolean;
	size: number;
}

export interface ArtifactFs {
	realpath(filePath: string): Promise<string>;
	stat(filePath: string): Promise<ArtifactStat>;
	readFile(filePath: string): Promise<Buffer>;
}

export interface ToolBackendSyncResult {
	files?: number;
	bytes?: number;
	skipped?: string[];
	[key: string]: unknown;
}

export interface ToolBackend {
	toolOptions(): Promise<ToolsOptions>;
	createExtension(writeEnabled?: boolean): ExtensionFactory;
	environmentSnapshot(): Promise<Record<string, unknown> | undefined>;
	open(turnId: string, resumeSandboxId?: string): Promise<Record<string, unknown> | undefined>;
	sync(turnId?: string, resumeSandboxId?: string): Promise<ToolBackendSyncResult | undefined>;
	release?(turnId?: string): Promise<Record<string, unknown> | undefined>;
	syncResources?(roots?: readonly ResourceRoot[]): Promise<void>;
	artifactFs(): ArtifactFs;
	workspaceRoot(): string;
	close(): Promise<void>;
}

export function localArtifactFs(): ArtifactFs {
	return {
		realpath: (filePath) => realpath(filePath),
		stat: (filePath) => stat(filePath),
		readFile: (filePath) => readFile(filePath),
	};
}
