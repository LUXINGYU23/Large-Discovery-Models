import { readFileSync } from 'node:fs';

// Read-only evidence; no HTTP client, execution route or evaluation credential.
export default function register(pi) {
  const tools = [
    ['get_public_observations', 'Read returned computational and laboratory measurements.', c => c.history ?? []],
    ['get_gp_recommendation', 'Read the frozen GP batch and its advisory; the main researcher decides computation.', c => c.recommendation ?? null],
    ['get_research_status', 'Read the current experimental round, decision phase and available computation capacity.',
      c => ({round: c.round, assay: c.assay, phase: c.phase, remaining_compute_capacity: c.remaining_compute_capacity, experiment: c.experiment, required_count: c.required_count})],
  ];
  for (const [name, description, select] of tools) {
    pi.registerTool({name, label: name, description,
      parameters: {type: 'object', additionalProperties: false, properties: {}, required: []},
      execute: async () => {
        const result = select(JSON.parse(readFileSync('/artifacts/public-context.json', 'utf8')));
        return {content: [{type: 'text', text: JSON.stringify(result)}], details: result};
      }});
  }
}
