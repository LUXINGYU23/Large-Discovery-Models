import { open, realpath } from "node:fs/promises";
import { isAbsolute, relative, resolve, sep } from "node:path";

export interface Contract {
  n: number;
  suffixes: string[];
  max_bytes: number;
}

export interface ValidationError {
  path: string;
  code: string;
  message: string;
  hint: string;
}

export interface CheckedFile {
  relative_path: string;
  suffix: string;
  body: Buffer;
}

export type CheckResult =
  | { files: CheckedFile[]; errors: [] }
  | { files: []; errors: ValidationError[] };

function error(path: string, code: string, message: string): CheckResult {
  return { files: [], errors: [{ path, code, message, hint: "Repair the artifact reference and resubmit." }] };
}

function inside(root: string, path: string): boolean {
  const rel = relative(resolve(root), resolve(path));
  return rel === "" || (rel !== ".." && !rel.startsWith(`..${sep}`) && !isAbsolute(rel));
}

/** Inspect files without changing the workspace or submission directory. */
export async function checkCandidates(
  workspace: string, candidates: string[], contract: Contract,
): Promise<CheckResult> {
  if (candidates.length < 1 || candidates.length > contract.n) {
    return error("/candidates", "invalid_candidate_count", `Submit between 1 and ${contract.n} candidates.`);
  }
  const files: CheckedFile[] = [];
  for (const [index, rawPath] of candidates.entries()) {
    const pointer = `/candidates/${index}`;
    if (typeof rawPath !== "string" || !rawPath) {
      return error(pointer, "invalid_artifact_path", "Artifact path must be a non-empty string.");
    }
    if (rawPath.includes("\\") || rawPath.startsWith("/") ||
        rawPath.split("/").some((part) => part === "" || part === "." || part === "..")) {
      return error(pointer, "unsafe_artifact_path", "Artifact path must stay inside the session workspace.");
    }
    const suffix = contract.suffixes.find((value) => rawPath.endsWith(value));
    if (!suffix) {
      return error(pointer, "invalid_artifact_suffix", `Artifact suffix must be one of: ${contract.suffixes.join(", ")}.`);
    }
    const source = resolve(workspace, rawPath);
    if (!inside(workspace, source)) {
      return error(pointer, "unsafe_artifact_path", "Artifact path escapes the session workspace.");
    }
    let resolved: string;
    try {
      resolved = await realpath(source);
    } catch {
      return error(pointer, "artifact_not_found", "Artifact file does not exist.");
    }
    if (!inside(workspace, resolved)) {
      return error(pointer, "artifact_symlink_escape", "Artifact resolves outside the session workspace.");
    }
    const handle = await open(resolved, "r");
    let body: Buffer;
    try {
      const stat = await handle.stat();
      if (!stat.isFile()) {
        return error(pointer, "artifact_not_file", "Artifact path must reference a regular file.");
      }
      if (stat.size > contract.max_bytes) {
        return error(pointer, "artifact_too_large", `Artifact exceeds the ${contract.max_bytes}-byte limit.`);
      }
      body = await handle.readFile();
    } finally {
      await handle.close();
    }
    if (body.length > contract.max_bytes) {
      return error(pointer, "artifact_too_large", `Artifact exceeds the ${contract.max_bytes}-byte limit.`);
    }
    files.push({ relative_path: rawPath, suffix, body });
  }
  return { files, errors: [] };
}
