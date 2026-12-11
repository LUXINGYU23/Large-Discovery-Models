"""Validated research candidates through the standard ReservoirExpander seam."""
from ldm_tts.contracts import RawProposal
from ldm_tts.engine.expansion import ExpansionResult
from ldm_tts.harness import canonical_sha256
from tasks.minibinder.core.protocol import canonical_sequence

ROLES = ('exploit_evidence', 'discriminate_hypotheses', 'explore_alternatives', 'challenge_assumptions')
FIELDS = {'sequence', 'parent_sequence', 'hypothesis_id', 'modification', 'evidence', 'artifact_refs'}


def validate_candidates(items, *, count, blocked=()):
    if not isinstance(items, list) or len(items) != count:
        raise ValueError(f'submit exactly {count} candidates')
    collision_seen, collisions = set(blocked), []
    for i, item in enumerate(items):
        if isinstance(item, dict) and isinstance(item.get('sequence'), str):
            sequence = canonical_sequence(item['sequence'])
            if sequence in collision_seen:
                collisions.append(dict(index=i, row=i+1, sequence=sequence))
            collision_seen.add(sequence)
    if collisions:
        raise ValueError(f'duplicate or previously assayed sequences; replace all listed rows '
                         f'(index is zero-based, row is one-based): {collisions}')
    seen, result = set(blocked), []
    for i, item in enumerate(items):
        if not isinstance(item, dict) or set(item) != FIELDS:
            raise ValueError(f'candidate {i}: required fields are {sorted(FIELDS)}')
        sequence = canonical_sequence(item['sequence'])
        if sequence in seen:
            raise ValueError(f'candidate {i}: duplicate or previously assayed sequence; replace it')
        if item['parent_sequence'] is not None:
            canonical_sequence(item['parent_sequence'])
        if any(not isinstance(item[k], str) or not item[k].strip() for k in ('hypothesis_id', 'modification', 'evidence')):
            raise ValueError(f'candidate {i}: hypothesis, modification and evidence are required')
        if not isinstance(item['artifact_refs'], list) or any(not isinstance(x, str) for x in item['artifact_refs']):
            raise ValueError('artifact_refs must be strings; do not invent structure evidence')
        seen.add(sequence)
        result.append(dict(item, sequence=sequence, candidate_id='research-'+canonical_sha256(sequence)[:20]))
    return result


class ResearchExpander:
    def __init__(self, researcher):
        self.researcher = researcher

    def expand(self, request):
        items = self.researcher.expand(request.context)
        return ExpansionResult(proposals=tuple(RawProposal(item, 'research_subagent') for item in items),
                               metadata={'candidate_version': canonical_sha256(items)}, selection_mode='acquisition')
