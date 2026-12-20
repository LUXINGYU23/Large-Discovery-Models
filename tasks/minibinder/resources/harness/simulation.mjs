import { request } from "node:http";

function invoke(name, args) {
  const body = JSON.stringify({name, arguments: args});
  return new Promise((resolve, reject) => {
    const req = request({socketPath: process.env.MINIBINDER_SIM_SOCKET ?? "/worker/simulation.sock",
      method: "POST", path: "/", headers: {"Content-Length": Buffer.byteLength(body)}}, response => {
      let text = "";
      response.setEncoding("utf8");
      response.on("data", chunk => { text += chunk; });
      response.on("end", () => {
        if (response.statusCode !== 200) {
          reject(new Error(text));
          return;
        }
        try {
          resolve({content: [{type: "text", text}], details: JSON.parse(text)});
        } catch (error) {
          reject(error);
        }
      });
    });
    req.setTimeout(15000, () => req.destroy(new Error("simulation tool timed out")));
    req.on("error", reject);
    req.end(body);
  });
}

export default function register(pi) {
  const idList = {type: "array", minItems: 1, items: {type: "string", minLength: 1}};
  const candidate = {type: "object", additionalProperties: false,
    properties: {candidate_id: {type: "string", minLength: 1}, sequence: {type: "string", minLength: 40, maxLength: 100},
      round: {type: "integer", minimum: 1}}, required: ["candidate_id", "sequence", "round"]};
  const tools = [
    ["register_candidates", "Register sequence IDs in an upcoming assay round.", "candidates",
      {type: "array", minItems: 1, items: candidate}],
    ["simulate_binding", "Submit or reuse a compute-only binding-score job for each registered candidate.",
      "candidate_ids", idList],
    ["predict_complex", "Predict a complex for registered candidates and get its reusable structure ID.",
      "candidate_ids", idList],
    ["predict_affinity", "Estimate affinity on registered structures. This is a computational prediction.",
      "structure_ids", idList],
    ["score_ipsae", "Score interface confidence on registered public structures with matching PAE; does not predict affinity or record a formal C observation.",
      "structure_ids", idList],
    ["simulation_status", "Read compute-job status and available auxiliary scores.", "job_ids", idList],
  ];
  for (const [name, description, key, schema] of tools) {
    if (process.env.MINIBINDER_MOCK_SEARCH === "1" && ["predict_complex", "predict_affinity", "score_ipsae"].includes(name)) continue;
    if (process.env.MINIBINDER_STRUCTURE_TOOLS_ONLY === "1" && name === "simulate_binding") continue;
    pi.registerTool({name, label: name, description, parameters: {type: "object", additionalProperties: false,
      properties: {[key]: schema, ...(name === "predict_complex" ? {model: {type: "string", enum: ["esmfold2", "boltz2"], description: "Default esmfold2; boltz2 requires an installed public route."}} : {})}, required: [key]}, execute: (_id, args) => invoke(name, args)});
  }
  if (process.env.MINIBINDER_AGENT_METHOD === "pure") {
    const name = "submit_designs";
    pi.registerTool({name, label: name, description: "Freeze the chosen wet-assay candidates for this round.",
      parameters: {type: "object", additionalProperties: false, required: ["round", "candidate_ids"],
        properties: {round: {type: "integer", minimum: 1}, candidate_ids: idList}},
      execute: (_id, args) => invoke(name, args)});
  }
}
