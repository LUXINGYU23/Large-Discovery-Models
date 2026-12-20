import json
import torch

from tasks.minibinder.bo.modeling.features import SequenceFeatures
from tasks.minibinder.bo.modeling.gp import inputs
from tasks.minibinder.bo.modeling.kernel_audit import kernel_spec, kernel_usage, fit_kernel_audit
from tasks.minibinder.bo.modeling.representations import SequenceRepresentation, SequenceCovariance


def test_unaligned_tk_is_numerically_global_and_reported_as_such():
    seqs = ['ACDE'*10, 'ACDF'*10]
    rep = SequenceRepresentation('kmer_tk')
    vectors = torch.stack([rep.hard(s) for s in seqs])
    matrix = SequenceCovariance(rep)(inputs(vectors, 0, vector=True)).to_dense()
    torch.testing.assert_close(matrix, vectors[:, :8400] @ vectors[:, :8400].T)
    audit = kernel_usage(rep, seqs, vectors=vectors)
    assert audit['effective_kernel'] == 'global_only'
    assert audit['TK_distinct_sequence_pairs'] == 0
    assert audit['TK_diagonal_active'] is False


def test_alignment_coverage_and_inheritance_are_scoped_to_actual_inputs():
    parent, child, other = 'ACDE'*10, 'ACDE'*9+'ACDF', 'W'*40
    rep = SequenceRepresentation('kmer_tk', {parent: SequenceFeatures(scaffold_id='lineage', alignment=parent)})
    rep.hard(child, parent=parent)
    seqs = [parent, child, other]
    vectors = torch.stack([rep.hard(s) for s in seqs])
    audit = kernel_usage(rep, seqs, vectors=vectors)
    assert audit['aligned_sequences'] == 2
    assert audit['TK_distinct_sequence_pairs'] == 1
    assert audit['TK_diagonal_active']
    single = kernel_usage(rep, [parent, other])
    assert single['TK_diagonal_active'] and single['TK_distinct_sequence_pairs'] == 0
    fit = fit_kernel_audit(rep, seqs, [[2, 0, .5, 0, 1]], vectors=vectors)
    assert fit['representation_domain']['effective_kernel'] == 'global_plus_TK'
    assert fit['observed_training_sequences']['effective_kernel'] == 'global_only'
    # Reading metadata must not change the covariance or the encoded inputs.
    torch.testing.assert_close(vectors, torch.stack([rep.hard(s) for s in seqs]))
    json.dumps(fit, allow_nan=False)


def test_spec_records_configuration_separately_from_usage(tmp_path):
    file = tmp_path/'features.json'
    file.write_text('{}')
    spec = kernel_spec('kmer_tk', {}, 3, file)
    assert spec['representation_dimension'] == 8400
    assert spec['component_powers'] == [1, 2, 4]
    assert spec['supplied_aligned_sequences'] == 0
    assert len(spec['features_file_sha256']) == 64
    rep = SequenceRepresentation('kmer_tk')
    empty = kernel_usage(rep, [])
    assert empty['sequence_count'] == 0 and not empty['TK_diagonal_active']
