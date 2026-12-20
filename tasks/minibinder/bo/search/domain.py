"""Sequence proposals over the task's legal domain, without a length grid."""
from tasks.minibinder.feedback.contracts import (
    AMINO_ACIDS, MIN_SEQUENCE_LENGTH, MAX_SEQUENCE_LENGTH, canonical_sequence,
)

ALPHABET = ''.join(sorted(AMINO_ACIDS))
SEARCH_VERSION = 'task-domain-substitution-insertion-deletion-v1'


def legal_lengths():
    return range(MIN_SEQUENCE_LENGTH, MAX_SEQUENCE_LENGTH + 1)


def random_sequences(rng, count):
    """Sample length uniformly from every legal integer, then sample residues."""
    return [''.join(rng.choice(list(ALPHABET), int(rng.integers(
        MIN_SEQUENCE_LENGTH, MAX_SEQUENCE_LENGTH + 1)))) for _ in range(count)]


def mutate(sequence, rng, *, return_operations=False):
    """One or two legal edits; length is optimized along with residue identity."""
    chars = list(canonical_sequence(sequence))
    edits = []
    for _ in range(int(rng.integers(1, 3))):
        operations = ['substitute']
        if len(chars) < MAX_SEQUENCE_LENGTH:
            operations.append('insert')
        if len(chars) > MIN_SEQUENCE_LENGTH:
            operations.append('delete')
        op = str(rng.choice(operations))
        edits.append(op)
        if op == 'insert':
            chars.insert(int(rng.integers(len(chars) + 1)), str(rng.choice(list(ALPHABET))))
        elif op == 'delete':
            del chars[int(rng.integers(len(chars)))]
        else:
            pos = int(rng.integers(len(chars)))
            chars[pos] = str(rng.choice([a for a in ALPHABET if a != chars[pos]]))
    child = ''.join(chars)
    return (child, edits) if return_operations else child


def metadata():
    return dict(version=SEARCH_VERSION, min_length=MIN_SEQUENCE_LENGTH, max_length=MAX_SEQUENCE_LENGTH,
                global_length_sampling='uniform_legal_integer',
                local_edits=['substitution', 'insertion', 'deletion'])
