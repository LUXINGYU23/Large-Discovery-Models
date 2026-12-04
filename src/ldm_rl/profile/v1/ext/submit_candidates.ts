import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { checkCandidates, type Contract } from "./structure_check.ts";

const name = "submit_candidates";
const nudge = "No submission has been accepted. Address any validation errors, use the available tools as needed, and call submit_candidates with the complete result.";

export default async function (pi: ExtensionAPI): Promise<void> {
  const contractPath = process.env.LDM_CONTRACT_PATH ?? "/opt/ldm-agent/contract.json";
  const contract = JSON.parse(await readFile(contractPath, "utf8")) as Contract;
  const workspace = process.env.LDM_WORKSPACE ?? "/workspace";
  const submissionRoot = join(process.env.LDM_LOG_ROOT ?? "/logs/agent", "submission");
  const nudgeMax = Number(process.env.LDM_NUDGE_MAX ?? 2);
  let attempt = 0;
  let accepted = false;
  let nudges = 0;

  pi.registerTool({
    name,
    label: "Submit result",
    description: "Submit the complete structured result. Validation errors must be repaired before resubmission.",
    promptSnippet: `${name}: submit the complete structured result`,
    parameters: Type.Unsafe<{ candidates: string[] }>({
      type: "object",
      additionalProperties: false,
      properties: {
        candidates: {
          type: "array", minItems: 1, maxItems: contract.n,
          items: { type: "string", minLength: 1, maxLength: 1024 },
        },
      },
      required: ["candidates"],
    }),
    executionMode: "sequential",
    async execute(_toolCallId, params) {
      attempt += 1;
      const attemptRoot = join(submissionRoot, "attempts", String(attempt).padStart(4, "0"));
      await mkdir(attemptRoot, { recursive: true });
      if (accepted) {
        const message = `${name} may be called only once per turn`;
        await writeFile(join(attemptRoot, "validation.json"), JSON.stringify({
          attemptIndex: attempt, submission: params, decision: "retry", errors: [message],
        }, null, 2));
        throw new Error(message);
      }
      const result = await checkCandidates(workspace, params.candidates, contract);
      const decision = result.errors.length ? "retry" : "accept";
      await writeFile(join(attemptRoot, "validation.json"), JSON.stringify({
        attemptIndex: attempt, submission: params, decision, errors: result.errors,
      }, null, 2));
      if (result.errors.length) {
        throw new Error(`Submission artifact rejected: ${JSON.stringify(result.errors[0])}`);
      }
      const filesRoot = join(submissionRoot, "files");
      await mkdir(filesRoot, { recursive: true });
      const submission = [];
      for (const [ordinal, file] of result.files.entries()) {
        const filename = `${ordinal}${file.suffix}`;
        await writeFile(join(filesRoot, filename), file.body);
        submission.push({ ordinal, relative_path: file.relative_path, file: `files/${filename}`, size_bytes: file.body.length });
      }
      await writeFile(join(submissionRoot, "submission.json"), JSON.stringify(submission, null, 2));
      accepted = true;
      return { content: [{ type: "text", text: "Submission accepted. End this turn now." }], details: {} };
    },
  });

  pi.on("agent_end", () => {
    if (!accepted && nudges < nudgeMax) {
      nudges += 1;
      pi.sendUserMessage(nudge, { deliverAs: "followUp" });
    }
  });
}
