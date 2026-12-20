import numpy as np
import pytest

from tasks.minibinder.bo.search.domain import legal_lengths, random_sequences, mutate, metadata
from tasks.minibinder.feedback.contracts import canonical_sequence


def test_global_proposals_cover_task_domain_and_repeat_with_seed():
    samples = random_sequences(np.random.default_rng(42), 1000)
    assert {len(s) for s in samples} == set(legal_lengths())
    assert samples == random_sequences(np.random.default_rng(42), 1000)
    assert all(canonical_sequence(s) == s for s in samples)
    assert metadata()['global_length_sampling'] == 'uniform_legal_integer'


@pytest.mark.parametrize('length', [40, 60, 100])
def test_mutations_are_legal_and_can_change_length(length):
    rng = np.random.default_rng(42)
    samples = [mutate('A'*length, rng, return_operations=True) for _ in range(300)]
    assert all(canonical_sequence(s) == s for s, _ in samples)
    assert any(len(s) != length for s, _ in samples)
    if length > min(legal_lengths()):
        assert any(len(s) < length for s, _ in samples)
    if length < max(legal_lengths()):
        assert any(len(s) > length for s, _ in samples)
    assert {'substitute', 'insert', 'delete'} == {op for _, ops in samples for op in ops}


def test_hill_climb_can_leave_parent_length_without_global_help(monkeypatch):
    torch = pytest.importorskip('torch')
    from tasks.minibinder.bo.search import sequences
    monkeypatch.setattr(sequences, 'random_sequences', lambda rng, count: ['A'*60]*count)

    class Representation:
        def hard(self, s, parent=None):
            if parent is not None:
                assert len(s) == len(parent)
            return torch.tensor([len(s)], dtype=torch.float64)

    def value(x):
        return -(x[..., 0, 0]-61).square()

    ranked, diagnostic = sequences.search(value, Representation(), ['A'*60], seed=42)
    assert len(ranked[0][0]) == 61
    assert diagnostic[0]['length_changing_proposals'] > 0
    assert diagnostic[0]['local_proposals'] <= 192
    with pytest.raises(ValueError, match='fixed length grids are retired'):
        sequences.search(value, Representation(), ['A'*60], seed=42, lengths=[40,60,80,100])
