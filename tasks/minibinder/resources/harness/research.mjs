import { readFileSync } from 'node:fs';

// Read-only evidence; no HTTP client, execution route or evaluation credential.
export default function register(pi) {
  const context = () => JSON.parse(readFileSync('/artifacts/public-context.json', 'utf8'));
  // Tool budgets are part of the persistent session identity. Authorize per turn.
  pi.on('tool_call', event => {
    if (!['web_search', 'web_fetch'].includes(event.toolName)) return;
    const c = context();
    if (!c.web_enabled || c.phase !== 'target_review') {
      return {block: true, reason: 'Web access is restricted to the main target review.'};
    }
    const input = JSON.stringify(event.input);
    if ((c.task.target_sequence && input.includes(c.task.target_sequence)) || /[ACDEFGHIKLMNPQRSTVWY]{40,}/.test(input)) {
      return {block: true, reason: 'Use public names and accessions only. Do not send sequences.'};
    }
  });
  const tools = [
    ['get_public_observations', 'Read returned computational and laboratory measurements.', c => c.history ?? []],
    ['get_gp_recommendation', 'Read the current comparison. Only compute_advice evaluates an extra computation.',
      c => c.recommendation ? {...c.recommendation, ...(c.wet_override ? {wet_override: c.wet_override} : {})}
        : {status: 'not_yet_available', phase: c.phase}],
    ['get_research_status', 'Read the current experimental round, decision phase and available computation capacity.',
      c => ({round: c.round, assay: c.assay, phase: c.phase, task: c.task, target_review: c.target_review,
        web_enabled: c.web_enabled, allowed_actions: c.allowed_actions, compute_results: c.compute_results,
        wet_override: c.wet_override,
        ...(c.benchmark_context ? {benchmark_context: c.benchmark_context} : {}),
        remaining_compute_capacity: c.remaining_compute_capacity, experiment: c.experiment, required_count: c.required_count})],
  ];
  for (const [name, description, select] of tools) {
    pi.registerTool({name, label: name, description,
      parameters: {type: 'object', additionalProperties: false, properties: {}, required: []},
      execute: async () => {
        const result = select(context());
        return {content: [{type: 'text', text: JSON.stringify(result)}], details: result};
      }});
  }
}
