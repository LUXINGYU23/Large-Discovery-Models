"""Describe configured kernels separately from their effective sequence inputs.

These records are diagnostics only. They never change representations or select
features. Counts of distinct same-family pairs exclude the diagonal: a TK term
can affect a diagonal even when no two distinct sequences share an alignment.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def kernel_spec(name, features=None, components=1, feature_path=None):
    if name == 'gated_kmer_splitssk_hamming_protbert':
        from .dynamic_gated import VERSION, PARTS
        from .encoders import PROTBERT, REVISION
        return dict(version=VERSION, configured_kernel=name, components=list(PARTS),
                    encoder_model=PROTBERT, encoder_revision=REVISION, component_powers=[2**q for q in range(components)],
                    global_kernel='product((1-g)+g*k)', local_kernel=None, full_ssk=False,
                    normalization='frozen_context_ProtBERT_zscore_median_distance; unit_diagonal_parts')
    features = features or {}
    aligned = {s: dict(scaffold_id=f.scaffold_id, alignment=f.alignment)
               for s, f in features.items() if f.scaffold_id is not None and f.alignment}
    protein = name.startswith('protbert_')
    from tasks.minibinder.bo.modeling.encoders import PROTBERT, REVISION
    return dict(version='sequence-kernel-audit-v1', configured_kernel=name,
        representation=('frozen_ProtBERT_residue_mean' if protein else
                        'bounded_gap_2_3_mer_counts' if name == 'subsequence' else 'contiguous_2_3_mer_counts'),
        representation_dimension=None if protein else 8400,
        encoder_model=PROTBERT if protein else None, encoder_revision=REVISION if protein else None,
        implementation_sha256=hashlib.sha256(Path(__file__).with_name('representations.py').read_bytes()).hexdigest(),
        normalization='none_before_metric' if protein else 'joint_L2_2_3_mer_counts',
        global_kernel=('RBF' if name == 'protbert_rbf' else 'Matern_5_2') if protein else 'normalized_count_inner_product',
        local_kernel='aligned_same_family_exponential_Hamming' if name == 'kmer_tk' else None,
        local_weight=0.5 if name == 'kmer_tk' else 0,
        supplied_aligned_sequences=len(aligned), alignment_sha256=_digest(aligned),
        features_path=str(feature_path) if feature_path else None,
        features_file_sha256=hashlib.sha256(Path(feature_path).read_bytes()).hexdigest() if feature_path else None,
        component_powers=[2**q for q in range(components)], unit_diagonal_sequence_kernel=True,
        scope='startup_configuration_not_proof_of_TK_usage')


def kernel_usage(rep, sequences, components=1, vectors=None):
    if hasattr(rep, 'audit'):
        return dict(rep.audit(), configured_kernel=rep.name, effective_kernel='gated_four',
                    scope_sequence_count=len(sequences), sequences_sha256=_digest(list(sequences)))
    # Read the actual encoded family tags, including cached encodings and inherited
    # alignments, rather than inferring activation from the configured kernel name.
    sequences = list(sequences)
    tags = ([int(v[-1].item()) for v in vectors] if vectors is not None else
            [int(rep.hard(s)[-1].item()) for s in sequences])
    families = Counter(tag for tag in tags if tag >= 0)
    aligned = sum(families.values())
    pairs = sum(n*(n-1)//2 for n in families.values())
    enabled = rep.name == 'kmer_tk' and aligned > 0
    effective = ('global_plus_TK' if enabled else 'global_only')
    return dict(version='sequence-kernel-audit-v1', configured_kernel=rep.name,
        effective_kernel=effective, representation_dimension=rep.dimension,
        component_powers=[2**q for q in range(components)], sequence_count=len(sequences),
        sequences_sha256=_digest(sequences), encoded_families_sha256=_digest(tags),
        aligned_sequences=aligned, aligned_families=len(families),
        TK_diagonal_active=enabled, TK_distinct_sequence_pairs=pairs if enabled else 0,
        TK_inactive_reason=('no_aligned_inputs_in_this_scope' if rep.name == 'kmer_tk' else 'not_configured') if not enabled else None)


def fit_kernel_audit(rep, sequences, history, components=1, vectors=None):
    indices = sorted({int(r[0]) for r in history})
    observed = [sequences[i] for i in indices]
    training_vectors = None if vectors is None else vectors[indices]
    return dict(representation_domain=kernel_usage(rep, sequences, components, vectors),
                observed_training_sequences=kernel_usage(rep, observed, components, training_vectors))
