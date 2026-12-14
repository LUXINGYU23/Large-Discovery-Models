"""Small real Pi research integration check; no experimental requests are sent.

Uses the installed research profile and four native proposal branches, with one
candidate per branch. This is an interface check, not an efficacy experiment.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from ldm_tts.hub.client import HubClient
from tasks.minibinder.research.harness import PiResearcher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--hub-url', required=True)
    parser.add_argument('--target', required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--session-id', required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    backends = ['boltzgen', 'proteinmpnn', 'solublempnn', 'solublecaliby']
    runtime = SimpleNamespace(out_dir=args.out_dir, agent_profile=args.profile,
        hub_url=args.hub_url, campaign_id=args.session_id, seed=42, per_round=1,
        protein_design_backends=backends, protein_design_budget=12,
        research_candidates_per_branch=1, bo_acquisition_horizon='remaining_rounds', bo_hit_kd_nm=10)
    client = HubClient(args.hub_url)
    client.request('POST', '/api/v1/sessions/register', dict(id=args.session_id,
        run_dir=str(args.out_dir.resolve()), config=dict(target=args.target,
            protein_design_backends=backends, protein_design_budget=12)))
    researcher = PiResearcher(runtime)
    context = dict(phase='expand_wet', round=1, epoch=1, expansion_index=1,
        channel=1, history=[], excluded=[], recommendation=None,
        research_request='Tool integration acceptance. Each of the four branches must call '
            'list_design_tools, then generate ONE 60-residue BoltzGen binder using its own '
            'role-prefixed request_id and a different seed. Poll tool_status until complete, '
            'inspect get_artifact and submit that exact generated sequence with its design:<artifact_id> '
            'reference. Do not synthesize a substitute sequence. No laboratory or scoring submissions.')
    rows = researcher.expand(context)
    if len(rows) != 4 or any(not r['artifact_refs'] for r in rows):
        raise ValueError('Acceptance requires four artifact-backed branch candidates')
    (args.out_dir/'accepted.json').write_text(json.dumps(rows, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(accepted=len(rows), session=args.session_id)))


if __name__ == '__main__':
    main()
