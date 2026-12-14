"""Validated research candidates through the standard ReservoirExpander seam."""
from ldm_tts.contracts import RawProposal
from ldm_tts.engine.expansion import ExpansionResult
from ldm_tts.harness import HarnessSubmissionError, canonical_sha256
from ldm_tts.harness.validation import SubmissionIssues, field_errors, kind
from tasks.minibinder.feedback.contracts import (
    AMINO_ACIDS, MAX_SEQUENCE_LENGTH, MIN_SEQUENCE_LENGTH, canonical_sequence,
)

ROLES = ('exploit_evidence', 'discriminate_hypotheses', 'explore_alternatives', 'challenge_assumptions')
FIELDS = {'sequence', 'parent_sequence', 'hypothesis_id', 'modification', 'evidence', 'artifact_refs'}


def _check_sequence(value, path, label, errors):
    try:
        return canonical_sequence(value)
    except ValueError:
        if not isinstance(value, str):
            errors.append(HarnessSubmissionError(path, 'sequence_type',
                f'{label} is {kind(value)}, expected a string.', 'Check the field type.'))
            return
        normalized = value.strip().upper()
        if not MIN_SEQUENCE_LENGTH <= len(normalized) <= MAX_SEQUENCE_LENGTH:
            errors.append(HarnessSubmissionError(path, 'sequence_length',
                f'{label} length {len(normalized)}, expected {MIN_SEQUENCE_LENGTH}–{MAX_SEQUENCE_LENGTH}.',
                'Check the length after trimming whitespace.'))
        invalid = [i for i, char in enumerate(normalized, 1) if char not in AMINO_ACIDS]
        if invalid:
            positions = ', '.join(f'{i}={ascii(normalized[i-1])}' for i in invalid)
            errors.append(HarnessSubmissionError(path, 'sequence_characters',
                f'{label} has {len(invalid)} invalid characters. Positions (1-based): {positions}',
                f'Allowed characters: {"".join(sorted(AMINO_ACIDS))}.'))


def validate_candidate_payload(payload, **kwargs):
    errors = field_errors(payload, {'candidates'}, label='candidates.json')
    if not isinstance(payload, dict) or 'candidates' not in payload:
        raise SubmissionIssues(errors)
    return validate_candidates(payload['candidates'], **kwargs, initial_errors=errors)


def validate_candidates(items, *, count, blocked=(), accepted_elsewhere=None, initial_errors=(), artifact_lookup=None):
    valid, errors = inspect_candidates(items, count=count, blocked=blocked,
                                       accepted_elsewhere=accepted_elsewhere, initial_errors=initial_errors,
                                       artifact_lookup=artifact_lookup)
    if errors:
        raise SubmissionIssues(errors)
    return [value for _, value in valid]


def inspect_candidates(items, *, count, blocked=(), accepted_elsewhere=None, initial_errors=(), artifact_lookup=None):
    """Return original row numbers for fully valid records, plus all diagnostics."""
    errors = list(initial_errors)
    if not isinstance(items, list):
        errors.append(HarnessSubmissionError('/candidates', 'array_required',
            f'candidates is {kind(items)}, expected an array.', f'Supply an array of {count} objects.'))
        raise SubmissionIssues(errors)
    if len(items) != count:
        delta = count - len(items)
        errors.append(HarnessSubmissionError('/candidates', 'candidate_count',
            f'Expected exactly {count} candidates, found {len(items)}.',
            f'{"Add" if delta > 0 else "Remove"} {abs(delta)} rows. Row numbers refer to the submitted file.'))

    other, first = accepted_elsewhere or {}, {}
    if not isinstance(blocked, dict):
        blocked = dict.fromkeys(blocked, 'the exclusion list for this detection channel')
    result = []
    for i, item in enumerate(items):
        label, path = f'Row {i+1}', f'/candidates/{i}'
        before = len(errors)
        errors.extend(field_errors(item, FIELDS, path=path, label=label))
        if not isinstance(item, dict):
            continue
        sequence = None
        if 'sequence' in item:
            sequence = _check_sequence(item['sequence'], path+'/sequence', label+' sequence', errors)
        if sequence is not None:
            conflicts = []
            if sequence in first:
                conflicts.append(('duplicate_row', f'row {first[sequence]} in this file'))
            if sequence in blocked:
                conflicts.append(('duplicate_history', blocked[sequence]))
            if sequence in other:
                conflicts.append(('duplicate_branch', f'an accepted proposal in branch {other[sequence]}'))
            for code, source in conflicts:
                errors.append(HarnessSubmissionError(path+'/sequence', code,
                    f'{label} sequence duplicates {source}.', 'Provide a distinct entry for this row.'))
        if item.get('parent_sequence') is not None:
            _check_sequence(item['parent_sequence'], path+'/parent_sequence', label+' parent_sequence', errors)
        for key in ('hypothesis_id', 'modification', 'evidence'):
            if key in item and (not isinstance(item[key], str) or not item[key].strip()):
                actual = 'blank string' if isinstance(item[key], str) else kind(item[key])
                errors.append(HarnessSubmissionError(path+'/'+key, 'nonempty_string_required',
                    f'{label} {key} is a {actual}, expected nonempty text.', 'Supply a nonblank string.'))
        if 'artifact_refs' in item:
            refs = item['artifact_refs']
            if not isinstance(refs, list):
                errors.append(HarnessSubmissionError(path+'/artifact_refs', 'array_required',
                    f'{label} artifact_refs is {kind(refs)}, expected an array of strings.',
                    'Use an empty array if no references exist.'))
            else:
                for j, ref in enumerate(refs):
                    if not isinstance(ref, str):
                        errors.append(HarnessSubmissionError(f'{path}/artifact_refs/{j}', 'reference_type',
                            f'{label} artifact_refs entry {j+1} is {kind(ref)}, expected a string.',
                            'Provide a string reference or omit the invalid entry.'))
                    elif ref.startswith(('design:', 'design-parent:')):
                        try:
                            if artifact_lookup is None:
                                raise ValueError('Design artifacts are not enabled for this session')
                            kind_, identity = ref.split(':',1)
                            record = artifact_lookup(identity)
                            expected = sequence if kind_ == 'design' else item.get('parent_sequence')
                            if not expected or record.get('sequence') != expected:
                                raise ValueError('Artifact sequence does not match '+
                                    ('sequence' if kind_ == 'design' else 'parent_sequence')+
                                    '; a backbone alone is not a sequence design')
                        except ValueError as exc:
                            errors.append(HarnessSubmissionError(f'{path}/artifact_refs/{j}', 'design_artifact_mismatch',
                                f'{label}: {exc}', 'Use get_artifact and reference the actual output, or correct the parent reference.'))
        # Report repeated exclusions too. A malformed row alone must not displace
        # a later complete record with the same identifier during partial admission.
        if sequence is not None and (len(errors) == before or sequence in blocked or sequence in other):
            first.setdefault(sequence, i+1)
        if len(errors) == before and sequence is not None:
            result.append((i+1, dict(item, sequence=sequence,
                                     candidate_id='research-'+canonical_sha256(sequence)[:20])))
    return result, tuple(errors)


class ResearchExpander:
    def __init__(self, researcher):
        self.researcher = researcher

    def expand(self, request):
        items = self.researcher.expand(request.context)
        return ExpansionResult(proposals=tuple(RawProposal(item, 'research_subagent') for item in items),
                               metadata={'candidate_version': canonical_sha256(items)}, selection_mode='acquisition')
