import itertools
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ldm_tts.contracts import Candidate

from ldm_rl.cases.db.encoders import make_encoder


def make(tmp_path, name, params, files=None):
    public = tmp_path / 'public'
    public.mkdir(exist_ok=True)
    for key, value in (files or {}).items():
        (public / key).write_text(value if isinstance(value, str) else json.dumps(value))
    case = SimpleNamespace(root=tmp_path, case_id='test',
                           bo={'encoder': {'name': name, 'version': 'v1', 'params': params}})
    return make_encoder(case)


def encode(enc, doc):
    return enc.encode(Candidate('c', doc, 'c'))


def check(enc, doc):
    vector = encode(enc, doc)
    assert vector.metadata == {'representable': True}
    assert len(vector.values) == enc.dimension and np.isfinite(vector.values).all()
    assert enc.canonicalize(doc) is not None
    assert encode(enc, {}).metadata == {'representable': False}
    assert enc.canonicalize('{"a": 1, "a": 2}') is None
    assert enc.canonicalize('{"a": NaN}') is None
    assert enc.canonicalize({'x': float('inf')}) is None
    assert enc.describe().dimension == enc.dimension
    assert set(enc.continuous_dims).isdisjoint(enc.categorical_dims + enc.tanimoto_dims)
    return vector


def test_continuous_modes_and_fourier_normalization(tmp_path):
    enc = make(tmp_path, 'ContinuousVectorEncoder', {'mode': 'flat_list', 'key': 'x', 'length': 2,
               'bounds_file': 'bounds.json', 'groups': [[0], [1]]}, {'bounds.json': {'lb': [0, 0], 'ub': [2, 4]}})
    assert check(enc, {'x': [1, 2]}).values == (0.5, 0.5)
    assert enc.continuous_groups == ((0,), (1,))
    enc = make(tmp_path, 'ContinuousVectorEncoder', {'mode': 'concat_lists', 'fields': [
        {'key': 'x', 'length': 2}, {'key': 'y', 'length': 1, 'log': True}], 'group_by_field': True})
    assert check(enc, {'x': [1, 2], 'y': [100]}).values == (1, 2, 2)
    enc = make(tmp_path, 'ContinuousVectorEncoder', {'mode': 'nested_dict_keys', 'root_key': 'units',
        'outer_keys': ['G1', 'G2'], 'inner_keys': ['K', 'T1'], 'log_inner_keys': ['T1'], 'group_by_inner': True})
    check(enc, {'units': {'G1': {'K': 1, 'T1': 0.1}, 'G2': {'K': 2, 'T1': 0.01}}})
    assert enc.continuous_groups == ((0, 2), (1, 3))
    enc = make(tmp_path, 'ContinuousVectorEncoder', {'mode': 'd218_iss', 'outer_keys': ['ISS1', 'ISS2', 'ISS3'],
        'scalar_keys': ['damping', 'stiffness'], 'filters_key': 'filters', 'max_filters': 2})
    check(enc, {key: {'damping': 1, 'stiffness': 2, 'filters': []} for key in ['ISS1', 'ISS2', 'ISS3']})
    enc = make(tmp_path, 'ContinuousVectorEncoder', {'mode': 'fourier_2d', 'nfp_key': 'n_field_periods',
        'r_key': 'r_cos', 'z_key': 'z_sin', 'allowed_nfp': [2, 3, 4, 5], 'm_max': 7, 'n_max': 6})
    a = {'n_field_periods': 3, 'r_cos': [[1, 2, 3], [0, 1, 2]], 'z_sin': [[4, 5, 6], [1, 2, 3]]}
    b = {'n_field_periods': 3, 'r_cos': [[0, 1, 2, 3, 0], [0, 0, 1, 2, 0]],
         'z_sin': [[0, 4, 5, 6, 0], [0, 1, 2, 3, 0]]}
    assert check(enc, a).values == encode(enc, b).values
    assert enc.canonicalize(a) == enc.canonicalize(b)


def test_mixed_modes(tmp_path):
    enc = make(tmp_path, 'MixedVectorEncoder', {'mode': 'd049_layers', 'key': 'layers', 'max_layers': 7,
               'materials': ['Al2O3', 'HfO2', 'SiC', 'SiO2', 'SiN', 'MgF2', 'TiO2']})
    assert check(enc, {'layers': [{'material': 'MgF2', 'thickness_nm': 3}]}).values[:8] == (6, 0, 0, 0, 0, 0, 0, 3)
    assert enc.dimension == 23
    enc = make(tmp_path, 'MixedVectorEncoder', {'mode': 'd830_acopf',
        'continuous_fields': [{'key': 'a', 'length': 2}, {'key': 'b', 'length': 1}],
        'discrete_fields': [{'key': 't', 'length': 2}]})
    assert check(enc, {'a': [1, 2], 'b': 3, 't': [4, 5]}).values == (4, 5, 1, 2, 3)
    enc = make(tmp_path, 'MixedVectorEncoder', {'mode': 'd903_starts', 'key': 'starts',
        'keys_source_file': 'public_spec.json', 'keys_source_path': ['baseline_candidate', 'starts']},
        {'public_spec.json': {'baseline_candidate': {'starts': {'b': 1, 'a': 2}}}})
    assert check(enc, {'starts': {'b': 1, 'a': 2}}).values[:2] == (2, 1)
    enc = make(tmp_path, 'MixedVectorEncoder', {'mode': 'd916_hospital', 'admissions_key': 'admissions',
        'n_patients': 37, 'staff_key': 'staff', 'n_staff': 42, 'n_shifts': 5})
    check(enc, {'admissions': [[1, 2, 0]] * 37, 'staff': [[0, 1, None, 2, 3]] * 42})
    assert enc.dimension == 146


def test_rna_and_protein(tmp_path):
    enc = make(tmp_path, 'RNASequenceEncoder', {'mode': 'nucleotide', 'seq_key': 'sequence', 'length': 6,
        'structure_file': 'target.json', 'structure_key': 'target_structure'},
        {'target.json': {'target_structure': '((..))'}})
    result = check(enc, {'sequence': 'ACGUGU'})
    assert result.values[-2:] == (1.0, 0.0)
    usage = ''.join(f'{codon},X,1\n' for codon in map(''.join, itertools.product('ACGU', repeat=3)))
    enc = make(tmp_path, 'RNASequenceEncoder', {'mode': 'synonymous_codon', 'seq_key': 'mrna_sequence',
        'length': 720, 'codon_usage_file': 'codons.csv'}, {'codons.csv': '\ufeff#,,\n' + usage})
    assert len(check(enc, {'mrna_sequence': 'AUG' * 240}).values) == 264
    enc = make(tmp_path, 'ProteinSequenceEncoder', {'seq_key': 'sequence_36', 'length': 36})
    assert len(check(enc, {'sequence_36': 'A' * 36}).values) == 761
    assert not encode(enc, {'sequence_36': 'A' * 35 + 'X'}).metadata['representable']


def test_subset_encoders(tmp_path):
    enc = make(tmp_path, 'DiscreteSubsetEncoder', {'mode': 'unsigned_ids', 'key': 'sites', 'universe_size': 4,
        'min_count': 2, 'max_count': 2})
    assert check(enc, {'sites': [3, 1]}).values == (0, 1, 0, 1)
    assert enc.canonicalize({'sites': [1, 3]}) == enc.canonicalize({'sites': [3, 1]})
    enc = make(tmp_path, 'DiscreteSubsetEncoder', {'mode': 'unsigned_names', 'key': 'knockouts',
        'vocab_file': 'vocab.json', 'vocab_key': 'items', 'min_count': 1, 'max_count': 2},
        {'vocab.json': {'items': [{'id': 'a'}, {'id': 'b'}]}})
    check(enc, {'knockouts': ['a']})
    enc = make(tmp_path, 'DiscreteSubsetEncoder', {'mode': 'signed_regulation', 'ko_key': 'ko', 'up_key': 'up',
        'down_key': 'down', 'vocab_file': 'vocab.json', 'vocab_key': 'items', 'max_total': 5},
        {'vocab.json': {'items': ['a', 'b', 'c']}})
    result = check(enc, {'ko': ['a'], 'up': ['b'], 'down': ['c']})
    assert result.values == (1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 3)
    assert not encode(enc, {'ko': ['a'], 'up': ['a'], 'down': []}).metadata['representable']


def test_structures_and_permutation(tmp_path):
    enc = make(tmp_path, 'BinaryStructureEncoder', {'mode': 'pump_bitstrings',
        'keys': ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B2b'], 'bits_per_key': 24})
    assert len(check(enc, {key: '01' * 12 for key in enc.params['keys']}).values) == 182
    enc = make(tmp_path, 'BinaryStructureEncoder', {'mode': 'photonics_grid', 'bands_key': 'bands',
        'grid_key': 'grid', 'height': 160, 'width': 160, 'block_grid': 16})
    bands = {'bands': [[160, 0, [60, 40, 60]]]}
    grid = {'grid': [[0] * 60 + [1] * 40 + [0] * 60 for _ in range(160)]}
    assert check(enc, bands).values == encode(enc, grid).values
    assert enc.canonicalize(bands) == enc.canonicalize(grid)
    enc = make(tmp_path, 'PermutationEncoder', {'key': 'order', 'length': 100,
        'workloads_file': 'jobs.json', 'n_buckets': 20}, {'jobs.json': [[i, 1, 2, 3] for i in range(100)]})
    assert len(check(enc, {'order': list(range(1, 101))}).values) == 120
    assert not encode(enc, {'order': [1] * 100}).metadata['representable']


def test_molecules_and_permutation_invariance(tmp_path):
    pytest.importorskip('rdkit')
    base = {'fp_bits': 512, 'fp_radius': 2}
    enc = make(tmp_path, 'MolecularSMILESEncoder', {**base, 'mode': 'single', 'smiles_key': 'smiles'})
    check(enc, {'smiles': 'CCO'})
    assert enc.canonicalize({'smiles': 'CCO'}) == enc.canonicalize({'smiles': 'OCC'})
    assert enc.canonicalize({'smiles': 'not smiles'}) is None
    enc = make(tmp_path, 'MolecularSMILESEncoder', {**base, 'mode': 'smiles_process', 'smiles_key': 'smiles',
        'process_keys': ['t_cond_K', 't_evap_K', 'dt_superheat_K']})
    assert enc.continuous_groups == (tuple(range(512, 524)), tuple(range(524, 527)))
    a = {'smiles': 'CCO', 't_cond_K': 300, 't_evap_K': 400, 'dt_superheat_K': 2}
    check(enc, a)
    assert enc.canonicalize(a) != enc.canonicalize({**a, 't_cond_K': 301})
    enc = make(tmp_path, 'MolecularSMILESEncoder', {**base, 'mode': 'binary_mixture',
        'smiles_pair_key': 'smiles_pair', 'mole_fraction_key': 'mole_fraction_1',
        'process_keys': ['p_cond_bar', 'p_evap_bar', 'dt_superheat_K', 'mole_fraction_1']})
    assert enc.continuous_groups == (tuple(range(512, 536)), tuple(range(536, 540)))
    a = {'smiles_pair': ['CCO', 'CCC'], 'mole_fraction_1': 0.3, 'p_cond_bar': 1,
         'p_evap_bar': 3, 'dt_superheat_K': 2}
    b = {**a, 'smiles_pair': ['CCC', 'CCO'], 'mole_fraction_1': 0.7}
    assert check(enc, a).values == encode(enc, b).values
    assert enc.canonicalize(a) == enc.canonicalize(b)


def perturb(enc, candidate):
    doc = json.loads(json.dumps(candidate))
    p = enc.params
    mode = p.get('mode')
    if mode in ('flat_list', 'concat_lists'):
        key = p['key'] if mode == 'flat_list' else p['fields'][0]['key']
        values = doc[key]
        while isinstance(values[0], list):
            values = values[0]
        values[0] += 0.001
    elif mode == 'nested_dict_keys':
        doc[p['root_key']][p['outer_keys'][0]][p['inner_keys'][0]] += 0.001
    elif mode == 'd218_iss':
        doc[p['outer_keys'][0]][p['scalar_keys'][0]] += 0.001
    elif mode == 'fourier_2d':
        doc[p['r_key']][0][0] += 0.001
    elif mode == 'd049_layers':
        doc[p['key']][0]['thickness_nm'] += 0.001
    elif mode == 'd830_acopf':
        doc[p['continuous_fields'][0]['key']][0] += 0.001
    elif mode == 'd903_starts':
        key = sorted(doc[p['key']])[0]
        doc[p['key']][key] = 1 if doc[p['key']][key] != 1 else 2
    elif mode == 'd916_hospital':
        doc[p['admissions_key']][0][0] = (doc[p['admissions_key']][0][0] + 1) % 14
    elif mode in ('single', 'smiles_process'):
        if mode == 'single':
            doc[p['smiles_key']] = 'CCN' if doc[p['smiles_key']] == 'CCO' else 'CCO'
        else:
            doc[p['process_keys'][0]] += 0.001
    elif mode == 'binary_mixture':
        doc[p['process_keys'][0]] += 0.001
    elif mode == 'nucleotide':
        key = p['seq_key']
        doc[key] = ('A' if doc[key][0] != 'A' else 'C') + doc[key][1:]
    elif mode == 'synonymous_codon':
        key = p['seq_key']
        seq = doc[key]
        for i in range(0, len(seq), 3):
            codon = seq[i:i + 3]
            alternatives = [c for c in enc.usage if c != codon and enc.usage[c][0] == enc.usage[codon][0]]
            if alternatives:
                doc[key] = seq[:i] + alternatives[0] + seq[i + 3:]
                break
    elif type(enc).__name__ == 'ProteinSequenceEncoder':
        key = p['seq_key']
        doc[key] = ('A' if doc[key][0] != 'A' else 'C') + doc[key][1:]
    elif mode in ('unsigned_ids', 'unsigned_names'):
        key = p['key']
        doc[key][0] = next(x for x in enc.vocab if x not in doc[key])
    elif mode == 'signed_regulation':
        key = next(k for k in (p['ko_key'], p['up_key'], p['down_key']) if doc[k])
        doc[key].pop()
    elif mode == 'pump_bitstrings':
        key = p['keys'][0]
        doc[key] = ('0' if doc[key][0] == '1' else '1') + doc[key][1:]
    elif mode == 'photonics_grid':
        bands = json.loads(enc.canonicalize(doc)[0])[p['bands_key']]
        grid = []
        for height, first, runs in bands:
            row = []
            for i, run in enumerate(runs):
                row.extend([(first + i) % 2] * run)
            grid.extend([row.copy() for _ in range(height)])
        grid[0][0] ^= 1
        doc = {p['grid_key']: grid}
    else:
        order = doc[p['key']]
        order[0], order[1] = order[1], order[0]
    return doc


def test_photonics_canonical_bands_are_scorer_compatible(tmp_path):
    enc = make(tmp_path, 'BinaryStructureEncoder', {'mode': 'photonics_grid', 'bands_key': 'bands',
        'grid_key': 'grid', 'height': 160, 'width': 160, 'block_grid': 16})
    bands = {'bands': [[30, 0, [60, 40, 60]], [50, 0, [60, 40, 60]], [80, 1, [160]]]}
    canonical = json.loads(enc.canonicalize(bands)[0])
    assert canonical == {'bands': [[80, 0, [60, 40, 60]], [80, 1, [160]]]}
    # Check the same integer and coverage constraints as the scorer's band decoder.
    assert set(canonical) == {'bands'}
    height = 0
    for rows, first, runs in canonical['bands']:
        assert type(rows) is int and 1 <= rows <= 160
        assert type(first) is int and first in (0, 1)
        assert all(type(run) is int and run > 0 for run in runs)
        assert sum(runs) == 160
        height += rows
    assert height == 160
    assert enc.canonicalize(canonical) == enc.canonicalize(bands)
    # Upstream D684 score.py strictly requires JSON ints (not floats like 40.0).
    assert enc.canonicalize('{"bands":[[30.0,0,[60,40,60]],[50,0,[60,40,60]],[80,1,[160]]]}') is None
    assert enc.canonicalize('{"bands":[[30,0.0,[60,40,60]],[50,0,[60,40,60]],[80,1,[160]]]}') is None
    assert enc.canonicalize('{"bands":[[30,0,[60.0,40,60]],[50,0,[60,40,60]],[80,1,[160]]]}') is None


def test_d218_three_filters(tmp_path):
    enc = make(tmp_path, 'ContinuousVectorEncoder', {'mode': 'd218_iss', 'outer_keys': ['ISS1', 'ISS2', 'ISS3'],
        'scalar_keys': ['damping', 'stiffness'], 'filters_key': 'filters', 'max_filters': 2})
    candidate = {k: {'damping': 1, 'stiffness': 2, 'filters': [[1, 2], [3, 4], [5, 6]]}
                 for k in ['ISS1', 'ISS2', 'ISS3']}
    assert encode(enc, candidate).metadata['representable']
    candidate['ISS1']['filters'].append([1, 2])
    assert enc.canonicalize(candidate) is None


def test_d901_id_start_and_d767_nonempty(tmp_path):
    enc = make(tmp_path, 'DiscreteSubsetEncoder', {'mode': 'unsigned_ids', 'key': 'sites', 'universe_size': 79,
        'id_start': 1, 'min_count': 1, 'max_count': 2})
    assert encode(enc, {'sites': [79]}).values[-1] == 1
    assert enc.canonicalize({'sites': [0]}) is None
    default = make(tmp_path, 'DiscreteSubsetEncoder', {'mode': 'unsigned_ids', 'key': 'sites',
        'universe_size': 79, 'min_count': 1, 'max_count': 2})
    assert default.canonicalize({'sites': [0]}) is not None
    assert default.canonicalize({'sites': [79]}) is None
    enc = make(tmp_path, 'DiscreteSubsetEncoder', {'mode': 'signed_regulation', 'ko_key': 'ko', 'up_key': 'up',
        'down_key': 'down', 'vocab_file': 'vocab.json', 'vocab_key': 'items', 'max_total': 5},
        {'vocab.json': {'items': ['a']}})
    assert enc.canonicalize({'ko': [], 'up': [], 'down': []}) is None
    assert enc.canonicalize({'ko': [], 'up': ['a'], 'down': []}) is not None


def test_d916_delayed_patient_sentinel(tmp_path):
    enc = make(tmp_path, 'MixedVectorEncoder', {'mode': 'd916_hospital', 'admissions_key': 'admissions',
        'n_patients': 2, 'staff_key': 'staff', 'n_staff': 1, 'n_shifts': 5})
    candidate = {'admissions': [None, [1, 2, 0]], 'staff': [[0, 1, None, 2, 3]]}
    result = check(enc, candidate)
    assert result.values[:6] == (-1, -1, -1, 1, 2, 0)
    assert sum(result.values[6:20]) == 1
    assert json.loads(enc.canonicalize(candidate)[0]) == candidate
    assert enc.canonicalize({**candidate, 'admissions': [[-1, 0, 0], [1, 2, 0]]}) is None


def test_numeric_canonicalization_and_integer_rules(tmp_path):
    enc = make(tmp_path, 'ContinuousVectorEncoder', {'mode': 'flat_list', 'key': 'x', 'length': 2})
    a = enc.canonicalize('{"x":[3,-0.0]}')
    b = enc.canonicalize('{"x":[3.0,0]}')
    assert a == b
    assert json.loads(a[0]) == {'x': [3.0, 0.0]}
    assert b'-0.0' not in a[0]
    enc = make(tmp_path, 'MixedVectorEncoder', {'mode': 'd903_starts', 'key': 'starts',
        'keys_source_file': 'public_spec.json', 'keys_source_path': ['baseline_candidate', 'starts']},
        {'public_spec.json': {'baseline_candidate': {'starts': {'a': 1}}}})
    assert enc.canonicalize('{"starts":{"a":1}}') == enc.canonicalize('{"starts":{"a":1.0}}')
    assert json.loads(enc.canonicalize('{"starts":{"a":1.0}}')[0]) == {'starts': {'a': 1}}
    assert enc.canonicalize('{"starts":{"a":1.00000000000000001}}') is None
    assert enc.canonicalize({'starts': {'a': True}}) is None

    enc = make(tmp_path, 'DiscreteSubsetEncoder', {'mode': 'unsigned_ids', 'key': 'sites',
        'universe_size': 79, 'id_start': 1, 'min_count': 1, 'max_count': 3})
    assert enc.canonicalize('{"sites":[1,2]}') == enc.canonicalize('{"sites":[1.0,2.0]}')
    assert json.loads(enc.canonicalize('{"sites":[2.0,1.0]}')[0]) == {'sites': [1, 2]}
    assert enc.canonicalize('{"sites":[1,1.0]}') is None
    assert enc.canonicalize('{"sites":[1.00000000000000001]}') is None

    enc = make(tmp_path, 'MixedVectorEncoder', {'mode': 'd916_hospital', 'admissions_key': 'admissions',
        'n_patients': 2, 'staff_key': 'staff', 'n_staff': 1, 'n_shifts': 5})
    assert enc.canonicalize('{"admissions":[null,[7,2,0]],"staff":[[0,1,null,2,3]]}') == (
        enc.canonicalize('{"admissions":[null,[7.0,2.0,0.0]],"staff":[[0.0,1.0,null,2.0,3.0]]}')
    )
    assert enc.canonicalize('{"admissions":[null,[7.00000000000000001,2,0]],"staff":[[0,1,null,2,3]]}') is None

    enc = make(tmp_path, 'PermutationEncoder', {'key': 'order', 'length': 3,
        'workloads_file': 'jobs.json', 'n_buckets': 2}, {'jobs.json': [[1, 1, 1, 1]] * 3})
    assert enc.canonicalize('{"order":[1,2,3]}') == enc.canonicalize('{"order":[1.0,2.0,3.0]}')
    assert json.loads(enc.canonicalize('{"order":[1.0,2,3]}')[0]) == {'order': [1, 2, 3]}
    assert enc.canonicalize('{"order":[1.00000000000000001,2,3]}') is None
    assert enc.canonicalize({'order': [1.1, 2, 3]}) is None
    assert enc.canonicalize({'order': [True, 2, 3]}) is None


def test_fourier_raw_shapes_must_match_and_be_in_range(tmp_path):
    enc = make(tmp_path, 'ContinuousVectorEncoder', {'mode': 'fourier_2d', 'nfp_key': 'n_field_periods',
        'r_key': 'r_cos', 'z_key': 'z_sin', 'allowed_nfp': [2, 3, 4, 5], 'm_max': 7, 'n_max': 6})
    base = {'n_field_periods': 3, 'r_cos': [[0] * 9 for _ in range(5)],
            'z_sin': [[0] * 9 for _ in range(5)]}
    assert enc.canonicalize(base) is not None
    assert enc.canonicalize(json.dumps({**base, 'n_field_periods': 3.0})) is None
    assert enc.canonicalize({**base, 'n_field_periods': 3.0}) is None
    assert enc.canonicalize({**base, 'r_cos': [[0] * 11 for _ in range(5)]}) is None
    assert enc.canonicalize({**base, 'r_cos': [[0] * 9 for _ in range(8)],
                             'z_sin': [[0] * 9 for _ in range(8)]}) is None
    assert enc.canonicalize({**base, 'r_cos': [[0] for _ in range(2)],
                             'z_sin': [[0] for _ in range(2)]}) is None


def test_smiles_whitespace_and_d956_lowercase(tmp_path):
    pytest.importorskip('rdkit')
    base = {'fp_bits': 512, 'fp_radius': 2}
    for mode, params, doc in [
        ('single', {'smiles_key': 'smiles'}, {'smiles': 'CCO'}),
        ('smiles_process', {'smiles_key': 'smiles', 'process_keys': ['temperature']},
         {'smiles': 'CCO', 'temperature': 2}),
        ('binary_mixture', {'smiles_pair_key': 'smiles_pair', 'mole_fraction_key': 'x',
                            'process_keys': ['x']}, {'smiles_pair': ['CCO', 'CCC'], 'x': 0.5}),
    ]:
        enc = make(tmp_path, 'MolecularSMILESEncoder', {**base, 'mode': mode, **params})
        bad = dict(doc)
        if mode == 'binary_mixture':
            bad['smiles_pair'] = ['CCO', 'CCC\t']
        else:
            bad['smiles'] = 'CCO '
        assert enc.canonicalize(doc) is not None
        assert enc.canonicalize(bad) is None
        assert not encode(enc, bad).metadata['representable']
    usage = ''.join(f'{codon},X,1\n' for codon in map(''.join, itertools.product('ACGU', repeat=3)))
    enc = make(tmp_path, 'RNASequenceEncoder', {'mode': 'synonymous_codon', 'seq_key': 'mrna_sequence',
        'length': 720, 'codon_usage_file': 'codons.csv'}, {'codons.csv': usage})
    assert enc.canonicalize({'mrna_sequence': ' aug' + 'aug' * 239 + ' \n'}) == enc.canonicalize(
        {'mrna_sequence': 'AUG' * 240})
    assert encode(enc, {'mrna_sequence': 'aug' * 240}).values == encode(
        enc, {'mrna_sequence': 'AUG' * 240}).values


def test_d830_slack_must_be_scalar(tmp_path):
    enc = make(tmp_path, 'MixedVectorEncoder', {'mode': 'd830_acopf',
        'continuous_fields': [{'key': 'slack_vm_pu', 'length': 1}],
        'discrete_fields': [{'key': 't', 'length': 1}]})
    assert enc.canonicalize({'slack_vm_pu': 1.0, 't': [0]}) is not None
    assert enc.canonicalize({'slack_vm_pu': [1.0], 't': [0]}) is None
    assert enc.canonicalize('{"slack_vm_pu":1.0,"t":[0.0]}') is None
    assert enc.canonicalize({'slack_vm_pu': 1.0, 't': [0.0]}) is None


def test_new_continuous_contracts(tmp_path):
    p = {'mode': 'flat_list', 'key': 'x', 'length': 2, 'bounds': [-10, 10], 'bounds_strict': True,
         'scale_invariant_unit_max': True, 'groups': [[0], [1]]}
    enc = make(tmp_path, 'ContinuousVectorEncoder', p)
    assert enc.canonicalize({'x': [1, -2]}) == enc.canonicalize({'x': [2, -4]})
    assert enc.canonicalize({'x': [0, 0]}) is None
    assert enc.canonicalize({'x': [11, 0]}) is None
    enc = make(tmp_path, 'ContinuousVectorEncoder', {'mode': 'flat_list', 'key': 'x', 'length': 2,
        'window_height_pairs': [[0, 1]], 'groups': [[0, 1], [2]]})
    assert check(enc, {'x': [2, 5]}).values == (2, 5, 3)
    enc = make(tmp_path, 'ContinuousVectorEncoder', {'mode': 'concat_lists', 'group_by_field': True,
        'fields': [{'key': 'aoa', 'length': 1, 'scalar': True, 'bounds': [0, 1], 'bound_tol': 1e-12}]})
    assert check(enc, {'aoa': 0.5}).values == (0.5,)
    assert enc.canonicalize({'aoa': [0.5]}) is None
    assert enc.canonicalize({'aoa': 1.01}) is None
    params = {'mode': 'flat_dict', 'wrapper_key': 'params', 'param_names': ['P1', 'LSPHE', 'LSPHS'],
              'bounds': {'P1': [100, 500], 'LSPHE': [0, 5], 'LSPHS': [0, 5]}, 'formatter': 'dssat5',
              'ordering_constraints': [['LSPHE', 'LSPHS', -1e-9]]}
    enc = make(tmp_path, 'ContinuousVectorEncoder', params)
    a = {'params': {'P1': 400, 'LSPHE': 3, 'LSPHS': 2}}
    b = {'params': {**a['params'], 'P1': 400.01}}
    assert enc.canonicalize(a) == enc.canonicalize(b)
    assert enc.canonicalize({'params': {**a['params'], 'LSPHE': 1}}) is None
    ordered = make(tmp_path, 'ContinuousVectorEncoder', {'mode': 'flat_dict', 'wrapper_key': 'params',
        'param_names': ['LSPHE', 'LSPHS', 'TDPHE', 'TDPHS'],
        'bounds': {k: [0, 10] for k in ('LSPHE', 'LSPHS', 'TDPHE', 'TDPHS')},
        'ordering_constraints': [['LSPHE', 'LSPHS', -1e-9], ['TDPHE', 'TDPHS', -1e-9]]})
    assert ordered.canonicalize({'params': {'LSPHE': 1, 'LSPHS': 2, 'TDPHE': 4, 'TDPHS': 3}}) is None
    assert ordered.canonicalize({'params': {'LSPHE': 4, 'LSPHS': 3, 'TDPHE': 1, 'TDPHS': 2}}) is None
    with pytest.raises(ValueError, match='positive'):
        make(tmp_path, 'ContinuousVectorEncoder', {**params, 'log_keys': ['LSPHE']})


def test_new_discrete_and_grid_contracts(tmp_path):
    enc = make(tmp_path, 'DiscreteSubsetEncoder', {'mode': 'unsigned_ids', 'key': 'sites',
        'universe_size': 4, 'max_count': 4, 'strict_int': True, 'append_count_feature': True})
    assert check(enc, {'sites': [1, 2]}).values[-1] == 0.5
    assert enc.canonicalize({'sites': [1.0]}) is None
    enc = make(tmp_path, 'RNASequenceEncoder', {'mode': 'nucleotide', 'seq_key': 'sequence', 'length': 4,
        'structure_file': 'target.json', 'structure_key': 'structure', 'require_legal_pairs': True},
        {'target.json': {'structure': '(..)'}})
    assert enc.canonicalize({'sequence': 'AAAA'}) is None
    assert enc.canonicalize({'sequence': 'AAAU'}) is not None
    enc = make(tmp_path, 'BinaryStructureEncoder', {'mode': 'continuous_rle_grid', 'bands_key': 'bands',
        'height': 200, 'width': 100, 'block_rows': 10, 'block_cols': 5})
    a = {'bands': [[200, [[100, 0.5]]]]}
    b = {'bands': [[100, [[50, 0.5], [50, 0.5]]], [100, [[100, 0.5]]]]}
    assert enc.canonicalize(a) == enc.canonicalize(b)
    assert len(check(enc, a).values) == 66
    assert enc.canonicalize({'bands': [[200.0, [[100, 0.5]]]]}) is None
    enc = make(tmp_path, 'BinaryStructureEncoder', {'mode': 'mirror_half_grid', 'key': 'half_grid',
        'height': 118, 'half_width': 23, 'block_rows': 8, 'block_cols': 4})
    assert len(check(enc, {'half_grid': ['0' * 23] * 118}).values) == 48


def test_new_mixed_contracts_and_raw_limits(tmp_path):
    from ldm_rl.cases.db.domain import DiscoveryBenchDomain

    oven = make(tmp_path, 'MixedVectorEncoder', {'mode': 'd018_oven', 'key': 'segments',
        'max_segments': 5, 'max_raw_bytes': 8192})
    doc = {'segments': [{'end_C': 320, 'rate_C_per_min': 52, 'hold_min': 15}]}
    assert len(check(oven, doc).values) == 35
    padded = json.dumps(doc) + ' ' * 8192
    assert oven.canonicalize(padded) is None
    domain = DiscoveryBenchDomain(SimpleNamespace(candidate={'max_bytes': 8192}), oven)
    proposal = SimpleNamespace(payload=padded, source='test')
    assert domain.admit(proposal).reason == 'invalid_candidate'
    zones = make(tmp_path, 'MixedVectorEncoder', {'mode': 'd294_zones', 'cap_key': 'cap',
        'zones_key': 'zones', 'max_doublets': 64, 'max_raw_bytes': 8192})
    a = {'cap': 0.7, 'zones': [[2, 0.2, 0.3]]}
    b = {'cap': 0.7, 'zones': [[1, 0.2, 0.3], [1, 0.2, 0.3]]}
    assert zones.canonicalize(a) == zones.canonicalize(b)
    assert len(check(zones, a).values) == 45
    assert zones.canonicalize(json.dumps(a) + ' ' * 8192) is None
    domain = DiscoveryBenchDomain(SimpleNamespace(candidate={'max_bytes': 8192}), zones)
    assert domain.admit(SimpleNamespace(payload=json.dumps(a) + ' ' * 8192, source='test')).reason == 'invalid_candidate'
    assert zones.canonicalize({'cap': 0.7, 'zones': [[2.0, 0.2, 0.3]]}) is None
    laminate = make(tmp_path, 'MixedVectorEncoder', {'mode': 'd822_laminate', 'key': 'half_stack',
        'length': 27, 'alphabet': [-60, -45, -30, 0, 30, 45, 60, 90]})
    half = [0] + [45] * 26
    values = check(laminate, {'half_stack': half}).values
    outer_weight = 1 - (26 / 27) ** 3
    assert outer_weight > (1 / 27) ** 3
    assert sum(((27 - k) / 27) ** 3 - ((26 - k) / 27) ** 3 for k in range(27)) == pytest.approx(1)
    assert values[31] == pytest.approx(outer_weight)
    assert values[-1] == pytest.approx(52 / 54)
    half = [0, 45] * 12 + [0, 90, 90]
    assert encode(laminate, {'half_stack': half}).values[-1] == pytest.approx(4 / 54)
    assert laminate.canonicalize({'half_stack': [0.0] * 27}) is None
    assert laminate.canonicalize({'half_stack': [1] * 27}) is None


def test_fourier_symmetry_admission(tmp_path):
    enc = make(tmp_path, 'ContinuousVectorEncoder', {'mode': 'fourier_2d', 'nfp_key': 'nfp',
        'r_key': 'r', 'z_key': 'z', 'allowed_nfp': [3], 'm_max': 5, 'n_max': 2,
        'check_symmetry': True, 'group_by_mode_order': True})
    r = [[0, 0, 1, 0, 0], [0, 0, 0.1, 0, 0]]
    z = [[0, 0, 0, 0, 0], [0, 0, 0.1, 0, 0]]
    good = {'nfp': 3, 'r': r, 'z': z}
    check(enc, good)
    assert sorted(i for g in enc.continuous_groups for i in g) == list(range(enc.dimension))
    assert enc.canonicalize({**good, 'r': [[0.1, 0, 1, 0, 0], r[1]]}) is None
    assert enc.canonicalize({**good, 'z': [z[0], [0, 0, 0, 0, 0]]}) is None


def test_grain_boundary_and_stormwater(tmp_path):
    enc = make(tmp_path, 'MixedVectorEncoder', {'mode': 'd813_gb', 'lx': 31.85956105, 'ly': 2.9305,
        'dz_bounds': [33.5, 37.5], 'z_lo': 26., 'z_hi_offset': 9., 'n_min': 65, 'n_max': 115})
    atoms = [[i * 0.3, (i % 3) * 0.8, 28 + i * 0.1] for i in range(65)]
    a = {'dx': 0.125, 'dy': 0., 'dz_sep': 35., 'core_atoms': atoms}
    b = {**a, 'dx': a['dx'] + enc.params['lx'], 'core_atoms': atoms[::-1]}
    assert enc.canonicalize(a) == enc.canonicalize(b)
    tied = [[0., 0., 28.], [0.000000001, 0., 28.]] + atoms[2:]
    assert enc.canonicalize({**a, 'core_atoms': tied}) == enc.canonicalize({**a, 'core_atoms': tied[::-1]})
    assert len(check(enc, a).values) == 38
    assert enc.canonicalize({**a, 'core_atoms': [[0, 0, 25.75]] + atoms[1:]}) is None
    enc = make(tmp_path, 'MixedVectorEncoder', {'mode': 'd561_stormwater', 'lower': [0.] * 10,
        'upper': [2.] * 10, 'max_raw_bytes': 65536})
    assert check(enc, {'policy': 'all_open'}).values == (0,) + (1.,) * 10
    assert check(enc, {'policy': 'constant_flow', 'params': [1.] * 10}).values == (1,) + (0.5,) * 10
    assert enc.canonicalize({'policy': 'all_open', 'params': []}) is None


def test_sram_and_well_equivalence(tmp_path):
    cats = [f'model{i}' for i in range(10)]
    widths = ['pu_width', 'pd_width', 'pg_width', 'cell_length', 'sa_p_width', 'sa_n_width', 'sa_length',
              'wld_nand_p_width', 'wld_inv_p_width', 'wld_nand_n_width', 'wld_inv_n_width', 'wld_length',
              'prc_p_width', 'prc_length']
    groups = [list(range(10, 14)), list(range(14, 17)), list(range(17, 22)), list(range(22, 24)),
              list(range(24, 28))]
    enc = make(tmp_path, 'MixedVectorEncoder', {'mode': 'd821_sram', 'cat_keys': cats,
        'cat_choices': {k: ['low', 'high'] for k in cats}, 'cont_keys': widths,
        'cont_bounds': {k: [1e-8, 1e-6] for k in widths}, 'cont_groups': groups})
    doc = {**dict.fromkeys(cats, 'low'), **dict.fromkeys(widths, 1e-7)}
    assert len(check(enc, doc).values) == 28
    assert enc.continuous_groups == tuple(map(tuple, groups))
    spec = {'existing_extraction_wells': {'2': {'row': 76, 'col': 41, 'layers': [2]}},
            'existing_injection_wells': {}, 'min_rate_cfd': 1, 'max_rate_cfd': 999999.99,
            'max_entries_per_period': 3, 'fixed_ne_well': {'layers': [1, 2]}}
    enc = make(tmp_path, 'MixedVectorEncoder', {'mode': 'd860_wells', 'n_periods': 7, 'nr': 165,
        'nc': 99, 'nl': 4, 'rate_bounds': [1., 2000000.], 'spec_file': 'spec.json'}, {'spec.json': spec})
    well = {'type': 'extraction', 'id': 2, 'rate_cfd': 100.}
    a = {'periods': [{'wells': [well]}] + [{'wells': []} for _ in range(6)]}
    b = {'periods': [{'wells': [{**well, 'row': 76, 'col': 41, 'layers': [2]}]}] + a['periods'][1:]}
    assert enc.canonicalize(a) == enc.canonicalize(b)
    c = {'periods': [{'wells': [{**well, 'rate_cfd': 100.004}]}] + a['periods'][1:]}
    assert enc.canonicalize(a) == enc.canonicalize(c)
    d = {'periods': [{'wells': [{**well, 'layer_rates_cfd': [100.001]}]}] + a['periods'][1:]}
    e = {'periods': [{'wells': [{**well, 'layer_rates_cfd': [100.004]}]}] + a['periods'][1:]}
    assert enc.canonicalize(d) == enc.canonicalize(e)
    assert len(check(enc, a).values) == 70
    assert enc.canonicalize({'periods': [{'wells': [{**well, 'rate_cfd': 1000000}]}] + a['periods'][1:]}) is None
    spec['max_entries_per_period'] = 2
    limited = make(tmp_path, 'MixedVectorEncoder', enc.params, {'spec.json': spec})
    assert limited.canonicalize(a) is None  # the fixed well already consumes the two entries
    bad = {'periods': [{'wells': [{**well, 'id': 17}]}] + a['periods'][1:]}
    assert enc.canonicalize(bad) is None


# Public parameter metadata for standalone DB87 fixtures.
_PUBLIC_NEW_SPECS = json.loads('''\
{"D772":{"bounds":{"P_0_Pa":[100000.0,1000000.0],"t_ads_s":[5.0,1000.0],"alpha":[0.01,0.99],"v_0_m_s":[0.1,2.0],"beta":[0.01,1.0],"P_l_Pa":[10000.0,50000.0]}},"D773":{"bounds":{"P_0_Pa":[100000.0,1000000.0],"t_ads_s":[5.0,1000.0],"alpha":[0.01,0.99],"v_0_m_s":[0.1,2.0],"beta":[0.01,1.0],"P_l_Pa":[10000.0,50000.0]}},"D854":{"bounds":{"gNaTs2_tbar_NaTs2_t.apical":[0.0,0.04],"gSKv3_1bar_SKv3_1.apical":[0.0,0.04],"gImbar_Im.apical":[0.0,0.001],"gNaTa_tbar_NaTa_t.axonal":[0.0,4.0],"gNap_Et2bar_Nap_Et2.axonal":[0.0,4.0],"gK_Pstbar_K_Pst.axonal":[0.0,1.0],"gK_Tstbar_K_Tst.axonal":[0.0,0.1],"gSK_E2bar_SK_E2.axonal":[0.0,0.1],"gSKv3_1bar_SKv3_1.axonal":[0.0,2.0],"gCa_HVAbar_Ca_HVA.axonal":[0.0,0.001],"gCa_LVAstbar_Ca_LVAst.axonal":[0.0,0.01],"gamma_CaDynamics_E2.axonal":[0.0005,0.05],"decay_CaDynamics_E2.axonal":[20.0,1000.0],"gNaTs2_tbar_NaTs2_t.somatic":[0.0,1.0],"gSKv3_1bar_SKv3_1.somatic":[0.0,1.0],"gSK_E2bar_SK_E2.somatic":[0.0,0.1],"gCa_HVAbar_Ca_HVA.somatic":[0.0,0.001],"gCa_LVAstbar_Ca_LVAst.somatic":[0.0,0.01],"gamma_CaDynamics_E2.somatic":[0.0005,0.05],"decay_CaDynamics_E2.somatic":[20.0,1000.0]},"baseline":{"gNaTs2_tbar_NaTs2_t.apical":0.021389,"gSKv3_1bar_SKv3_1.apical":0.000261,"gImbar_Im.apical":6.75e-05,"gNaTa_tbar_NaTa_t.axonal":3.89618,"gNap_Et2bar_Nap_Et2.axonal":0.00172,"gK_Pstbar_K_Pst.axonal":0.959296,"gK_Tstbar_K_Tst.axonal":0.0812,"gSK_E2bar_SK_E2.axonal":0.0441,"gSKv3_1bar_SKv3_1.axonal":0.766,"gCa_HVAbar_Ca_HVA.axonal":0.000992,"gCa_LVAstbar_Ca_LVAst.axonal":0.000343,"gamma_CaDynamics_E2.axonal":0.00291,"decay_CaDynamics_E2.axonal":287.198731,"gNaTs2_tbar_NaTs2_t.somatic":0.983955,"gSKv3_1bar_SKv3_1.somatic":0.766,"gSK_E2bar_SK_E2.somatic":0.0441,"gCa_HVAbar_Ca_HVA.somatic":0.000992,"gCa_LVAstbar_Ca_LVAst.somatic":0.000343,"gamma_CaDynamics_E2.somatic":0.000501,"decay_CaDynamics_E2.somatic":460.0}},"D855":{"bounds":[[0.8,1.25],[1.35,2.2],[0.8,1.25],[1.35,2.2],[0.8,1.25],[1.35,2.2],[0.8,1.25],[1.35,2.2],[12.0,18.0],[13.0,21.0],[13.0,21.0],[24.0,36.0],[24.0,36.0]]},"D856":{"bounds":{"VV0000":[0.0,26.4],"VV0001":[-65079.0,0.0],"VV0002":[-5.48762,0.0],"VV0003":[0.0,16472.6],"VV0004":[0.0,9.78392],"VV0005":[-29350.0,0.0],"VV0006":[-48882.4,0.0],"VV0007":[0.0,40299.2],"VV0008":[-31.002,0.0],"VV0009":[0.0,93000.0],"VV0010":[0.0,31.44],"VV0011":[-79182.6,0.0],"VV0012":[-69.438,0.0],"VV0013":[0.0,208320.0],"VV0014":[-13.998,0.0],"VV0015":[0.0,42000.0],"VV0016":[0.0,35544.0],"VV0017":[0.0,42480.0],"VV0018":[0.0,10.21288],"VV0019":[-17441.06,0.0],"VV0020":[0.0,22.8564],"VV0021":[-68875.2,0.0]},"baseline":{"VV0000":13.2,"VV0001":-32539.5,"VV0002":-2.74381,"VV0003":8236.3,"VV0004":4.89196,"VV0005":-14675.0,"VV0006":-24441.2,"VV0007":20149.6,"VV0008":-15.501,"VV0009":46500.0,"VV0010":15.72,"VV0011":-39591.3,"VV0012":-34.719,"VV0013":104160.0,"VV0014":-6.999,"VV0015":21000.0,"VV0016":17772.0,"VV0017":21240.0,"VV0018":5.10644,"VV0019":-8720.53,"VV0020":11.4282,"VV0021":-34437.6}},"D857":{"bounds":{"omegabh2":[0.005,0.1],"omegach2":[0.001,0.99],"theta_MC_100":[0.5,10.0],"tau":[0.01,0.8],"logA":[1.61,3.91],"ns":[0.8,1.2],"A_planck":[0.9,1.1],"calib_100T":[0.0,3.0],"calib_217T":[0.0,3.0],"A_cib_217":[0.0,200.0],"xi_sz_cib":[0.0,1.0],"A_sz":[0.0,10.0],"ksz_norm":[0.0,10.0],"ps_A_100_100":[0.0,400.0],"ps_A_143_143":[0.0,400.0],"ps_A_143_217":[0.0,400.0],"ps_A_217_217":[0.0,400.0],"gal545_A_100":[0.0,50.0],"gal545_A_143":[0.0,50.0],"gal545_A_143_217":[0.0,100.0],"gal545_A_217":[0.0,400.0],"galf_TE_A_100":[0.0,10.0],"galf_TE_A_100_143":[0.0,10.0],"galf_TE_A_100_217":[0.0,10.0],"galf_TE_A_143":[0.0,10.0],"galf_TE_A_143_217":[0.0,10.0],"galf_TE_A_217":[0.0,10.0]},"baseline":{"omegabh2":0.0221,"omegach2":0.12,"theta_MC_100":1.0411,"tau":0.06,"logA":3.1,"ns":0.96,"A_planck":1.0,"calib_100T":1.0002,"calib_217T":0.99805,"A_cib_217":67.0,"xi_sz_cib":0.0,"A_sz":7.0,"ksz_norm":0.0,"ps_A_100_100":257.0,"ps_A_143_143":47.0,"ps_A_143_217":40.0,"ps_A_217_217":104.0,"gal545_A_100":7.0,"gal545_A_143":9.0,"gal545_A_143_217":21.0,"gal545_A_217":80.0,"galf_TE_A_100":0.13,"galf_TE_A_100_143":0.13,"galf_TE_A_100_217":0.46,"galf_TE_A_143":0.207,"galf_TE_A_143_217":0.69,"galf_TE_A_217":1.938}},"D858":{"bounds":{"KD_EGFR_CET":[-3.0,3.0],"KD_EGFR_EGF":[-3.0,3.0],"KD_METinh":[-5.0,3.0],"d_AKTtotal__MKN1_2_HS746T":[-3.0,3.0],"d_AKTtotal__fm_2_hm":[-3.0,3.0],"d_MAPKtotal__MKN1_2_HS746T":[-3.0,3.0],"d_MAPKtotal__fm_2_hm":[-3.0,3.0],"d_MPI3Ktotal__fm_2_hm":[-3.0,3.0],"d_PI3Ktotal__fm_2_hm":[-3.0,3.0],"d_RAStotal__MKN1_2_HS746T":[-3.0,3.0],"d_RAStotal__fm_2_hm":[-3.0,3.0],"d_kdeg_membran__MKN1_2_HS746T":[-3.0,3.0],"d_kdeg_pEGFR_EGF_2_i__MKN1_2_HS746T":[-3.0,3.0],"d_kexp_pEGFR_EGF_2_i__MKN1_2_HS746T":[-3.0,3.0],"d_kimp_pEGFR_EGF_2__MKN1_2_HS746T":[-3.0,3.0],"d_ksyn_EGFR__MKN1_2_HS746T":[-3.0,3.0],"d_ksyn_EGFR__fm_2_hm":[-3.0,3.0],"d_ksyn_MMET__fm_2_hm":[-3.0,3.0],"ka_AKT__MKN1":[-5.0,3.0],"ka_MAPK__MKN1":[-5.0,3.0],"ka_PI3K__basal":[-5.0,3.0],"ka_PI3K__pEGFR_EGF_2":[-5.0,3.0],"ka_RAS__basal__MKN1":[-5.0,3.0],"ka_RAS__pEGFR_EGF_2__MKN1":[-5.0,3.0],"kbin_EGFR_CET":[-5.0,3.0],"kbin_EGFR_EGF":[-5.0,3.0],"kdeg_membran__MKN1":[-5.0,3.0],"kdeg_pEGFR_EGF_2_i__MKN1":[-5.0,3.0],"kdim_EGFR_EGF":[-5.0,3.0],"kdim_MMET":[-5.0,3.0],"kdim_MMET_EGFR":[-5.0,3.0],"kdim_MMETinh":[-5.0,3.0],"kexp_pEGFR_EGF_2_i__MKN1":[-5.0,3.0],"ki_AKT__MKN1":[-5.0,3.0],"ki_MAPK":[-5.0,3.0],"ki_PI3K__MKN1":[-5.0,3.0],"ki_RAS__MKN1":[-5.0,3.0],"kimp_pEGFR_EGF_2__MKN1":[-3.0,3.0],"kpho_EGFR_EGF":[-5.0,3.0],"kpho_MMET":[-5.0,3.0],"kpho_MMET_EGFR":[-5.0,3.0],"ksyn_MMET__HS746T_fm":[-5.0,3.0],"s_EGFR_ID10_HS746T_FM_EGF":[-5.0,3.0],"s_EGFR_ID10_HS746T_FM_EGF_CET":[-5.0,3.0],"s_EGFR_ID12_MKN1_FM_HM":[-5.0,3.0],"s_EGFR_ID3_HS746T_FM":[-5.0,3.0],"s_EGFR_ID3_MKN1_FM":[-5.0,3.0],"s_EGFR_ID4_HS746T_HM_3min":[-5.0,3.0],"s_EGFR_ID4_MKN1_HM_3min":[-5.0,3.0],"s_MMET_ID10_HS746T_FM_EGF":[-5.0,3.0],"s_MMET_ID10_HS746T_FM_EGF_CET":[-5.0,3.0],"s_pAKT_ID12_MKN1_FM_HM":[-5.0,3.0],"s_pAKT_ID2_HS746T_HM":[-5.0,3.0],"s_pAKT_ID2_MKN1_HM":[-5.0,3.0],"s_pAKT_ID5_MKN1_FM_15min":[-5.0,3.0],"s_pAKT_ID5_MKN1_FM_1min":[-5.0,3.0],"s_pAKT_ID5_MKN1_FM_240min":[-5.0,3.0],"s_pAKT_ID5_MKN1_FM_3min":[-5.0,3.0],"s_pAKT_ID7_HS746T_FM_15min":[-5.0,3.0],"s_pAKT_ID7_HS746T_FM_1min":[-5.0,3.0],"s_pAKT_ID7_HS746T_FM_240min":[-5.0,3.0],"s_pAKT_ID7_HS746T_FM_3min":[-5.0,3.0],"s_pAKT_ID8_HS746T_HM_15min":[-5.0,3.0],"s_pAKT_ID8_HS746T_HM_1min":[-5.0,3.0],"s_pAKT_ID8_HS746T_HM_240min":[-5.0,3.0],"s_pAKT_ID8_HS746T_HM_3min":[-5.0,3.0],"s_pAKT_ID9_HS746T_FM":[-5.0,3.0],"s_pAKT_ID9_HS746T_HM_30EGF":[-5.0,3.0],"s_pAKT_ID9_HS746T_HM_5EGF":[-5.0,3.0],"s_pEGFR_ID10_HS746T_FM_EGF":[-5.0,3.0],"s_pEGFR_ID10_HS746T_FM_EGF_CET":[-5.0,3.0],"s_pEGFR_ID12_MKN1_FM_HM":[-5.0,3.0],"s_pEGFR_ID2_HS746T_HM":[-5.0,3.0],"s_pEGFR_ID2_MKN1_HM":[-5.0,3.0],"s_pEGFR_ID3_HS746T_FM":[-5.0,3.0],"s_pEGFR_ID3_MKN1_FM":[-5.0,3.0],"s_pEGFR_ID4_HS746T_HM_3min":[-5.0,3.0],"s_pEGFR_ID4_MKN1_HM_3min":[-5.0,3.0],"s_pEGFR_ID5_MKN1_FM_15min":[-5.0,3.0],"s_pEGFR_ID5_MKN1_FM_1min":[-5.0,3.0],"s_pEGFR_ID5_MKN1_FM_240min":[-5.0,3.0],"s_pEGFR_ID5_MKN1_FM_3min":[-5.0,3.0],"s_pEGFR_ID6_MKN1_HM_15min":[-5.0,3.0],"s_pEGFR_ID6_MKN1_HM_1min":[-5.0,3.0],"s_pEGFR_ID6_MKN1_HM_240min":[-5.0,3.0],"s_pEGFR_ID6_MKN1_HM_3min":[-5.0,3.0],"s_pEGFR_ID7_HS746T_FM_15min":[-5.0,3.0],"s_pEGFR_ID7_HS746T_FM_1min":[-5.0,3.0],"s_pEGFR_ID7_HS746T_FM_240min":[-5.0,3.0],"s_pEGFR_ID7_HS746T_FM_3min":[-5.0,3.0],"s_pEGFR_ID8_HS746T_HM_15min":[-5.0,3.0],"s_pEGFR_ID8_HS746T_HM_1min":[-5.0,3.0],"s_pEGFR_ID8_HS746T_HM_240min":[-5.0,3.0],"s_pEGFR_ID8_HS746T_HM_3min":[-5.0,3.0],"s_pEGFR_ID9_HS746T_FM":[-5.0,3.0],"s_pEGFR_ID9_HS746T_HM_30EGF":[-5.0,3.0],"s_pEGFR_ID9_HS746T_HM_5EGF":[-5.0,3.0],"s_pEGFR_ID9b_MKN1_HM_1EGF":[-5.0,3.0],"s_pEGFR_ID9b_MKN1_HM_5EGF":[-5.0,3.0],"s_pMAPK_ID10_HS746T_FM_EGF":[-5.0,3.0],"s_pMAPK_ID10_HS746T_FM_EGF_CET":[-5.0,3.0],"s_pMAPK_ID12_MKN1_FM_HM":[-5.0,3.0],"s_pMAPK_ID2_HS746T_HM":[-5.0,3.0],"s_pMAPK_ID2_MKN1_HM":[-5.0,3.0],"s_pMAPK_ID5_MKN1_FM_15min":[-5.0,3.0],"s_pMAPK_ID5_MKN1_FM_1min":[-5.0,3.0],"s_pMAPK_ID5_MKN1_FM_240min":[-5.0,3.0],"s_pMAPK_ID5_MKN1_FM_3min":[-5.0,3.0],"s_pMAPK_ID7_HS746T_FM_15min":[-5.0,3.0],"s_pMAPK_ID7_HS746T_FM_1min":[-5.0,3.0],"s_pMAPK_ID7_HS746T_FM_240min":[-5.0,3.0],"s_pMAPK_ID7_HS746T_FM_3min":[-5.0,3.0],"s_pMAPK_ID8_HS746T_HM_15min":[-5.0,3.0],"s_pMAPK_ID8_HS746T_HM_1min":[-5.0,3.0],"s_pMAPK_ID8_HS746T_HM_240min":[-5.0,3.0],"s_pMAPK_ID8_HS746T_HM_3min":[-5.0,3.0],"s_pMAPK_ID9_HS746T_FM":[-5.0,3.0],"s_pMAPK_ID9_HS746T_HM_30EGF":[-5.0,3.0],"s_pMAPK_ID9_HS746T_HM_5EGF":[-5.0,3.0],"s_pMAPK_ID9b_MKN1_HM_1EGF":[-5.0,3.0],"s_pMAPK_ID9b_MKN1_HM_5EGF":[-5.0,3.0],"xi_ka_PI3K_pMMET_2":[-3.0,3.0],"xi_ka_PI3K_pMMET_pEGFR":[-3.0,3.0],"xi_ka_RAS_pMMET_2":[-3.0,3.0],"xi_ka_RAS_pMMET_pEGFR":[-3.0,3.0],"xi_kdeg_pMMET_2_i":[-3.0,3.0],"xi_kdeg_pMMET_pEGFR_i":[-3.0,3.0],"xi_kdim_MMET":[-3.0,3.0],"xi_kdim_MMET_EGFR":[-3.0,3.0],"xi_kexp_pMMET_2_i":[-3.0,3.0],"xi_kexp_pMMET_pEGFR_i":[-3.0,3.0],"xi_ki_MPI3K":[-3.0,0.0],"xi_kimp_pMMET_2":[-3.0,3.0],"xi_kimp_pMMET_pEGFR":[-3.0,3.0],"xi_kpho_MMET":[-5.0,3.0],"xi_kpho_MMET_EGFR":[-5.0,3.0]},"baseline":{"KD_EGFR_CET":-0.4089,"KD_EGFR_EGF":0.301,"KD_METinh":0.0,"d_AKTtotal__MKN1_2_HS746T":0.0,"d_AKTtotal__fm_2_hm":0.0,"d_MAPKtotal__MKN1_2_HS746T":0.0,"d_MAPKtotal__fm_2_hm":0.0,"d_MPI3Ktotal__fm_2_hm":0.0,"d_PI3Ktotal__fm_2_hm":0.0,"d_RAStotal__MKN1_2_HS746T":0.0,"d_RAStotal__fm_2_hm":0.0,"d_kdeg_membran__MKN1_2_HS746T":0.0,"d_kdeg_pEGFR_EGF_2_i__MKN1_2_HS746T":0.0,"d_kexp_pEGFR_EGF_2_i__MKN1_2_HS746T":0.0,"d_kimp_pEGFR_EGF_2__MKN1_2_HS746T":0.0,"d_ksyn_EGFR__MKN1_2_HS746T":0.0,"d_ksyn_EGFR__fm_2_hm":0.0,"d_ksyn_MMET__fm_2_hm":0.0,"ka_AKT__MKN1":0.0,"ka_MAPK__MKN1":0.0,"ka_PI3K__basal":0.0,"ka_PI3K__pEGFR_EGF_2":0.0,"ka_RAS__basal__MKN1":0.0,"ka_RAS__pEGFR_EGF_2__MKN1":0.0,"kbin_EGFR_CET":0.0,"kbin_EGFR_EGF":0.0,"kdeg_membran__MKN1":0.0,"kdeg_pEGFR_EGF_2_i__MKN1":0.0,"kdim_EGFR_EGF":0.0,"kdim_MMET":0.0,"kdim_MMET_EGFR":0.0,"kdim_MMETinh":0.0,"kexp_pEGFR_EGF_2_i__MKN1":0.0,"ki_AKT__MKN1":1.9542,"ki_MAPK":0.0,"ki_PI3K__MKN1":0.0,"ki_RAS__MKN1":0.0,"kimp_pEGFR_EGF_2__MKN1":-0.6021,"kpho_EGFR_EGF":0.0,"kpho_MMET":0.0,"kpho_MMET_EGFR":0.0,"ksyn_MMET__HS746T_fm":0.0,"s_EGFR_ID10_HS746T_FM_EGF":0.0,"s_EGFR_ID10_HS746T_FM_EGF_CET":0.0,"s_EGFR_ID12_MKN1_FM_HM":0.0,"s_EGFR_ID3_HS746T_FM":0.0,"s_EGFR_ID3_MKN1_FM":0.0,"s_EGFR_ID4_HS746T_HM_3min":0.0,"s_EGFR_ID4_MKN1_HM_3min":0.0,"s_MMET_ID10_HS746T_FM_EGF":0.0,"s_MMET_ID10_HS746T_FM_EGF_CET":0.0,"s_pAKT_ID12_MKN1_FM_HM":0.0,"s_pAKT_ID2_HS746T_HM":0.0,"s_pAKT_ID2_MKN1_HM":0.0,"s_pAKT_ID5_MKN1_FM_15min":0.0,"s_pAKT_ID5_MKN1_FM_1min":0.0,"s_pAKT_ID5_MKN1_FM_240min":0.0,"s_pAKT_ID5_MKN1_FM_3min":0.0,"s_pAKT_ID7_HS746T_FM_15min":0.0,"s_pAKT_ID7_HS746T_FM_1min":0.0,"s_pAKT_ID7_HS746T_FM_240min":0.0,"s_pAKT_ID7_HS746T_FM_3min":0.0,"s_pAKT_ID8_HS746T_HM_15min":0.0,"s_pAKT_ID8_HS746T_HM_1min":0.0,"s_pAKT_ID8_HS746T_HM_240min":0.0,"s_pAKT_ID8_HS746T_HM_3min":0.0,"s_pAKT_ID9_HS746T_FM":0.0,"s_pAKT_ID9_HS746T_HM_30EGF":0.0,"s_pAKT_ID9_HS746T_HM_5EGF":0.0,"s_pEGFR_ID10_HS746T_FM_EGF":0.0,"s_pEGFR_ID10_HS746T_FM_EGF_CET":0.0,"s_pEGFR_ID12_MKN1_FM_HM":0.0,"s_pEGFR_ID2_HS746T_HM":0.0,"s_pEGFR_ID2_MKN1_HM":0.0,"s_pEGFR_ID3_HS746T_FM":0.0,"s_pEGFR_ID3_MKN1_FM":0.0,"s_pEGFR_ID4_HS746T_HM_3min":0.0,"s_pEGFR_ID4_MKN1_HM_3min":0.0,"s_pEGFR_ID5_MKN1_FM_15min":0.0,"s_pEGFR_ID5_MKN1_FM_1min":0.0,"s_pEGFR_ID5_MKN1_FM_240min":0.0,"s_pEGFR_ID5_MKN1_FM_3min":0.0,"s_pEGFR_ID6_MKN1_HM_15min":0.0,"s_pEGFR_ID6_MKN1_HM_1min":0.0,"s_pEGFR_ID6_MKN1_HM_240min":0.0,"s_pEGFR_ID6_MKN1_HM_3min":0.0,"s_pEGFR_ID7_HS746T_FM_15min":0.0,"s_pEGFR_ID7_HS746T_FM_1min":0.0,"s_pEGFR_ID7_HS746T_FM_240min":0.0,"s_pEGFR_ID7_HS746T_FM_3min":0.0,"s_pEGFR_ID8_HS746T_HM_15min":0.0,"s_pEGFR_ID8_HS746T_HM_1min":0.0,"s_pEGFR_ID8_HS746T_HM_240min":0.0,"s_pEGFR_ID8_HS746T_HM_3min":0.0,"s_pEGFR_ID9_HS746T_FM":0.0,"s_pEGFR_ID9_HS746T_HM_30EGF":0.0,"s_pEGFR_ID9_HS746T_HM_5EGF":0.0,"s_pEGFR_ID9b_MKN1_HM_1EGF":0.0,"s_pEGFR_ID9b_MKN1_HM_5EGF":0.0,"s_pMAPK_ID10_HS746T_FM_EGF":0.0,"s_pMAPK_ID10_HS746T_FM_EGF_CET":0.0,"s_pMAPK_ID12_MKN1_FM_HM":0.0,"s_pMAPK_ID2_HS746T_HM":0.0,"s_pMAPK_ID2_MKN1_HM":0.0,"s_pMAPK_ID5_MKN1_FM_15min":0.0,"s_pMAPK_ID5_MKN1_FM_1min":0.0,"s_pMAPK_ID5_MKN1_FM_240min":0.0,"s_pMAPK_ID5_MKN1_FM_3min":0.0,"s_pMAPK_ID7_HS746T_FM_15min":0.0,"s_pMAPK_ID7_HS746T_FM_1min":0.0,"s_pMAPK_ID7_HS746T_FM_240min":0.0,"s_pMAPK_ID7_HS746T_FM_3min":0.0,"s_pMAPK_ID8_HS746T_HM_15min":0.0,"s_pMAPK_ID8_HS746T_HM_1min":0.0,"s_pMAPK_ID8_HS746T_HM_240min":0.0,"s_pMAPK_ID8_HS746T_HM_3min":0.0,"s_pMAPK_ID9_HS746T_FM":0.0,"s_pMAPK_ID9_HS746T_HM_30EGF":0.0,"s_pMAPK_ID9_HS746T_HM_5EGF":0.0,"s_pMAPK_ID9b_MKN1_HM_1EGF":0.0,"s_pMAPK_ID9b_MKN1_HM_5EGF":0.0,"xi_ka_PI3K_pMMET_2":0.0,"xi_ka_PI3K_pMMET_pEGFR":0.0,"xi_ka_RAS_pMMET_2":0.0,"xi_ka_RAS_pMMET_pEGFR":0.0,"xi_kdeg_pMMET_2_i":0.0,"xi_kdeg_pMMET_pEGFR_i":0.0,"xi_kdim_MMET":0.0,"xi_kdim_MMET_EGFR":0.0,"xi_kexp_pMMET_2_i":0.0,"xi_kexp_pMMET_pEGFR_i":0.0,"xi_ki_MPI3K":-1.0,"xi_kimp_pMMET_2":0.0,"xi_kimp_pMMET_pEGFR":0.0,"xi_kpho_MMET":0.0,"xi_kpho_MMET_EGFR":0.0}},"D859":{"bounds":{"par_x01":[0.0,1.0],"par_x02":[0.1,3.0],"par_x03":[0.5,3.0],"par_x04":[-5.0,-1.0],"par_x05":[0.0,100.0],"par_x06":[0.5,2.0],"par_x07":[5.0,10.0],"par_x08":[0.0,3.0],"par_x09":[0.0,0.05],"par_x10":[0.0,0.45],"par_x11":[-5.0,-2.0],"par_x12":[0.5,2.0],"par_x13":[0.0,0.1],"par_x14":[0.01,0.3],"par_x15":[0.005,0.1],"par_x16":[-5.0,2.0],"par_x17":[0.0,1.0],"par_x18":[0.0,5.0],"par_x19":[0.0,0.4],"par_x20":[0.3,20.0],"par_x21":[0.01,5.0],"par_x22":[0.5,13.0],"par_x23":[0.15,1.5],"par_x24":[1.5,3.0],"par_x25":[0.0,5.0],"par_x26":[-1.0,1.0],"par_x27":[0.01,0.2],"par_x28":[1e-05,0.02],"par_x29":[0.0,0.5],"par_x30":[0.0,2.0],"par_x31":[-3.0,3.0],"par_x32":[0.5,4.0],"par_x33":[0.8,1.2],"par_x34":[0.8,1.2],"par_x36":[0.0,1.0],"par_x37":[0.0,1.0],"par_x38":[0.0,1.0],"par_x39":[0.0,1.0],"par_x40":[0.0,1.0],"par_x41":[0.0,1.0],"par_x42":[0.0,1.0],"par_x43":[0.0,1.0]},"baseline":{"par_x01":0.5,"par_x02":0.5,"par_x03":0.5,"par_x04":-2.0,"par_x05":0.5,"par_x06":0.5,"par_x07":7.5,"par_x08":0.0,"par_x09":0.01,"par_x10":0.45,"par_x11":-3.0,"par_x12":0.5,"par_x13":0.0,"par_x14":0.01,"par_x15":0.005,"par_x16":0.0,"par_x17":1.0,"par_x18":1.0,"par_x19":0.0,"par_x20":1.0,"par_x21":1.0,"par_x22":1.0,"par_x23":1.0,"par_x24":1.5,"par_x25":1.0,"par_x26":0.0,"par_x27":0.1,"par_x28":0.01,"par_x29":0.1,"par_x30":0.1,"par_x31":0.0,"par_x32":1.0,"par_x33":1.0,"par_x34":1.0,"par_x36":0.5556,"par_x37":0.5,"par_x38":0.5556,"par_x39":0.5,"par_x40":0.5,"par_x41":0.5,"par_x42":0.5556,"par_x43":0.5}},"D861":{"bounds":{"sfscale":[0.7,1.4],"sdscale":[0.7,1.4],"ksdm1l":[-3.0,3.0],"ksdm1r":[-3.0,3.0],"ksdy1l":[-3.0,3.0],"ksdy1r":[-3.0,3.0],"ksfm2l":[-3.0,3.0],"ksfm2r":[-3.0,3.0],"ksfx1l":[-3.0,3.0],"ksfx1r":[-3.0,3.0],"ksf3il":[-3.0,3.0],"ksf3ir":[-3.0,3.0],"ksf3ml":[-3.0,3.0],"ksf3mr":[-3.0,3.0],"koc3fl":[-25.0,25.0],"koc3fr":[-25.0,25.0],"koc3il":[-25.0,25.0],"koc3ir":[-25.0,25.0],"koct1l":[-25.0,25.0],"koct1r":[-25.0,25.0],"koct2l":[-25.0,25.0],"koct2r":[-25.0,25.0],"kocx1l":[-25.0,25.0],"kocx1r":[-25.0,25.0],"kocy1l":[-25.0,25.0],"kocy1r":[-25.0,25.0],"dkocx2l":[-25.0,25.0],"dkocx2r":[-25.0,25.0],"dkocy2l":[-25.0,25.0],"dkocy2r":[-25.0,25.0],"kdec1l":[-2500.0,2500.0],"kdec1r":[-2500.0,2500.0],"kdecdl":[-2500.0,2500.0],"kdecdr":[-2500.0,2500.0],"kdecfl":[-2500.0,2500.0],"kdecfr":[-2500.0,2500.0]},"baseline":{"sfscale":1.052161,"sdscale":1.0392505,"ksdm1l":-0.207755089,"ksdm1r":-0.280777183,"ksdy1l":-1.547069903212,"ksdy1r":-1.151015273056,"ksfm2l":0.241754781,"ksfm2r":0.517040171,"ksfx1l":1.102112444655,"ksfx1r":0.40764140818,"ksf3il":0.118,"ksf3ir":0.118,"ksf3ml":0.255,"ksf3mr":0.255,"koc3fl":0.0,"koc3fr":0.0,"koc3il":0.0,"koc3ir":0.0,"koct1l":0.0,"koct1r":0.0,"koct2l":0.0,"koct2r":0.0,"kocx1l":0.0,"kocx1r":0.0,"kocy1l":0.0,"kocy1r":0.0,"dkocx2l":0.0,"dkocx2r":0.0,"dkocy2l":0.0,"dkocy2r":0.0,"kdec1l":0.0,"kdec1r":0.0,"kdecdl":0.0,"kdecdr":0.0,"kdecfl":0.0,"kdecfr":0.0}},"D862":{"bounds":{"delta":[-45.0,45.0],"epsilon":[0.5,1.2],"n":[0.0,2.0],"log_kappa_day":[-4.0,2.0],"log_gamma_day":[-4.0,1.0],"log_f_day":[-4.0,1.0],"T_int_day":[100.0,1000.0],"log_kappa_night":[-4.0,2.0],"log_gamma_night":[-4.0,1.0],"log_f_night":[-4.0,1.0],"T_int_night":[100.0,1000.0],"log_vmr_H2O":[-10.0,-2.0],"log_vmr_CO2":[-10.0,-2.0],"log_vmr_CO":[-10.0,-2.0],"log_vmr_CH4":[-10.0,-2.0],"log_vmr_NH3":[-10.0,-2.0]},"baseline":{"delta":0.0,"epsilon":1.0,"n":1.0,"log_kappa_day":-2.0,"log_gamma_day":-0.5,"log_f_day":-0.301,"T_int_day":200.0,"log_kappa_night":-2.0,"log_gamma_night":-0.5,"log_f_night":-1.0,"T_int_night":200.0,"log_vmr_H2O":-3.3,"log_vmr_CO2":-6.0,"log_vmr_CO":-3.3,"log_vmr_CH4":-6.0,"log_vmr_NH3":-6.0}},"D863":{"bounds":{"r_s":[4500.0,6500.0],"z_s":[50.0,90.0],"c_p1":[1450.0,1550.0],"c_p2":[1500.0,1600.0],"c_b":[1550.0,1650.0],"H_w":[127.0,128.0],"z_r1":[111.0,113.0],"rho_s":[1.5,2.0],"rho_b":[1.7,2.2],"alpha_s":[0.0,0.4],"alpha_b":[0.0,0.4],"h_s":[0.0,10.0]},"baseline":{"r_s":6500.0,"z_s":50.0,"c_p1":1520.0,"c_p2":1580.0,"c_b":1600.0,"H_w":127.0,"z_r1":112.72,"rho_s":1.75,"rho_b":1.8,"alpha_s":0.13,"alpha_b":0.15,"h_s":2.5}},"D864":{"bounds":{"tr_lit2soil":[1e-05,0.01],"f_auto":[0.2,0.8],"f_foliar":[0.01,0.5],"f_root":[0.01,1.0],"t_foliar":[1.001,8.0],"t_wood":[2.5e-05,0.001],"t_root":[0.0001,0.01],"t_lit":[0.0001,0.01],"t_soil":[1e-07,0.001],"temp_factor":[0.018,0.08],"canopy_eff":[5.0,50.0],"Bday":[365.25,1461.0],"f_lab":[0.01,0.5],"labile_rel":[30.4375,100.0],"Fday":[365.25,1461.0],"leaf_fall":[30.4375,150.0],"LCMA":[5.0,200.0],"i_labile":[1.0,2000.0],"i_foliar":[1.0,2000.0],"i_root":[1.0,2000.0],"i_wood":[1.0,100000.0],"i_lit":[1.0,2000.0],"i_som":[1.0,200000.0],"uWUE":[0.5,30.0],"PAW_Qmax":[1.0,100000.0],"wilting":[1.0,10000.0],"i_PAW":[1.0,10000.0],"cf_foliar":[0.01,1.0],"cf_ligneous":[0.01,1.0],"cf_DOM":[0.01,1.0],"resilience":[0.01,1.0],"t_labile":[1.001,8.0],"moisture":[0.01,1.0],"h2o_xfer":[0.01,1.0],"PUW_Qmax":[1.0,100000.0],"i_PUW":[1.0,10000.0],"boese_r":[0.01,0.3]},"baseline":{"tr_lit2soil":0.0006418513235579917,"f_auto":0.6190035797387976,"f_foliar":0.018246146837042423,"f_root":0.04617124508258705,"t_foliar":4.633658761092375,"t_wood":7.316316027268651e-05,"t_root":0.0013925791890750535,"t_lit":0.0005278858993804018,"t_soil":1.0649793932733347e-05,"temp_factor":0.06427101369083993,"canopy_eff":7.3190691045105485,"Bday":755.5583571112282,"f_lab":0.10075286770957648,"labile_rel":44.81913600598827,"Fday":974.394463729862,"leaf_fall":111.05919878879986,"LCMA":118.72028406394725,"i_labile":59.06416880073788,"i_foliar":346.0751495820194,"i_root":584.4927874143136,"i_wood":5.717112180262715,"i_lit":471.7298743915229,"i_som":1028.3725396046973,"uWUE":11.987069803387074,"PAW_Qmax":56519.94935884737,"wilting":1.3165522955992248,"i_PAW":350.4936249876339,"cf_foliar":0.3716877708257737,"cf_ligneous":0.020562181522251723,"cf_DOM":0.18541522518524628,"resilience":0.020131293607371942,"t_labile":3.4032143241453,"moisture":0.45320191693836315,"h2o_xfer":0.010225154434693113,"PUW_Qmax":2438.8771363693,"i_PUW":6.990282058389755,"boese_r":0.02261033708719296}},"D865":{"bounds":{"sigma":[0.02,3.0],"CLint_hat":[300.0,5000.0],"KbBR":[0.5,15.0],"KbMU":[0.2,10.0],"KbAD":[1.0,30.0],"KbBO":[0.2,8.0],"KbRB":[0.2,10.0],"omega":[0.01,1.0],"eta_01":[-4.5,4.5],"eta_02":[-4.5,4.5],"eta_03":[-4.5,4.5],"eta_04":[-4.5,4.5],"eta_05":[-4.5,4.5],"eta_06":[-4.5,4.5],"eta_07":[-4.5,4.5],"eta_08":[-4.5,4.5],"eta_09":[-4.5,4.5],"eta_10":[-4.5,4.5],"eta_11":[-4.5,4.5],"eta_12":[-4.5,4.5],"eta_13":[-4.5,4.5],"eta_14":[-4.5,4.5],"eta_15":[-4.5,4.5],"eta_16":[-4.5,4.5],"eta_17":[-4.5,4.5],"eta_18":[-4.5,4.5],"eta_19":[-4.5,4.5],"eta_20":[-4.5,4.5]},"baseline":{"sigma":0.5,"CLint_hat":1211.9670744925763,"KbBR":3.0041660239464334,"KbMU":1.3498588075760032,"KbAD":7.38905609893065,"KbBO":1.030454533953517,"KbRB":1.3498588075760032,"omega":0.5,"eta_01":0.0,"eta_02":0.0,"eta_03":0.0,"eta_04":0.0,"eta_05":0.0,"eta_06":0.0,"eta_07":0.0,"eta_08":0.0,"eta_09":0.0,"eta_10":0.0,"eta_11":0.0,"eta_12":0.0,"eta_13":0.0,"eta_14":0.0,"eta_15":0.0,"eta_16":0.0,"eta_17":0.0,"eta_18":0.0,"eta_19":0.0,"eta_20":0.0}},"D866":{"bounds":{"P1":[100.0,500.0],"P2FR1":[0.0,0.6],"P2":[100.0,500.0],"P3":[100.0,500.0],"P4FR1":[0.15,0.35],"P4FR2":[0.05,0.5],"P4":[100.0,500.0],"VEFF":[0.0,1.0],"PARUE":[1.0,6.0],"PARU2":[1.0,6.0],"PHL2":[4.0,200.0],"PHF3":[1.0,1.6],"LA1S":[1.0,20.0],"LAFV":[0.01,0.8],"LAFR":[0.1,3.0],"SLAS":[100.0,600.0],"LSPHS":[4.0,5.7],"LSPHE":[5.5,6.5],"TIL#S":[2.3,7.0],"TIPHE":[1.95,4.0],"TIFAC":[0.5,2.0],"TDPHS":[1.5,4.0],"TDPHE":[2.0,6.0],"TDFAC":[0.0,20.0],"RDGS":[1.0,5.0],"HTSTD":[60.0,150.0],"AWNS":[0.0,10.0],"KCAN":[0.65,0.95],"RS%S":[10.0,60.0],"GN%S":[1.0,3.5],"GN%MN":[0.0,6.0],"TKFH":[-25.0,-10.0]},"baseline":{"P1":400.0,"P2FR1":0.25,"P2":280.0,"P3":200.0,"P4FR1":0.25,"P4FR2":0.1,"P4":260.0,"VEFF":0.6,"PARUE":2.0,"PARU2":2.5,"PHL2":13.0,"PHF3":1.0,"LA1S":10.0,"LAFV":0.3,"LAFR":0.4,"SLAS":350.0,"LSPHS":5.4,"LSPHE":6.1,"TIL#S":2.3,"TIPHE":1.95,"TIFAC":2.0,"TDPHS":2.8,"TDPHE":6.0,"TDFAC":4.0,"RDGS":3.0,"HTSTD":100.0,"AWNS":5.0,"KCAN":0.85,"RS%S":30.0,"GN%S":2.2,"GN%MN":1.9,"TKFH":-20.0}},"D526":{"target":".(((.(((...(((.(((...))).(((....))).)))...(((.(((....))).(((...))).)))...(((.(((....))).(((...))).)))...))).(((...))).))).."},"D561":{"lower":[0,5,5,5,5,0,0.45,0.1,0.25,0.1],"upper":[2,30,30,30,30,0.1,0.6,0.25,0.4,0.25]},"D821":{"continuous_bounds_m":{"pu_width":[7.2e-08,1.08e-07],"pd_width":[1.64e-07,2.46e-07],"pg_width":[1.08e-07,1.62e-07],"cell_length":[5e-08,6e-08],"sa_p_width":[4.32e-07,6.48e-07],"sa_n_width":[2.16e-07,3.24e-07],"sa_length":[5e-08,6e-08],"wld_nand_p_width":[2.16e-07,3.24e-07],"wld_inv_p_width":[2.16e-07,3.24e-07],"wld_nand_n_width":[1.44e-07,2.16e-07],"wld_inv_n_width":[7.2e-08,1.08e-07],"wld_length":[5e-08,6e-08],"prc_p_width":[2.16e-07,3.24e-07],"prc_length":[5e-08,6e-08]},"categorical_choices":{"pu_model":["PMOS_VTL","PMOS_VTG","PMOS_VTH"],"pd_model":["NMOS_VTL","NMOS_VTG","NMOS_VTH"],"pg_model":["NMOS_VTL","NMOS_VTG","NMOS_VTH"],"sa_p_model":["PMOS_VTL","PMOS_VTG","PMOS_VTH"],"sa_n_model":["NMOS_VTL","NMOS_VTG","NMOS_VTH"],"wld_nand_p_model":["PMOS_VTL","PMOS_VTG","PMOS_VTH"],"wld_inv_p_model":["PMOS_VTL","PMOS_VTG","PMOS_VTH"],"wld_nand_n_model":["NMOS_VTL","NMOS_VTG","NMOS_VTH"],"wld_inv_n_model":["NMOS_VTL","NMOS_VTG","NMOS_VTH"],"prc_p_model":["PMOS_VTL","PMOS_VTG","PMOS_VTH"]}},"D860":{"existing_extraction_wells":{"1":{"row":63,"col":48,"layers":[2]},"2":{"row":76,"col":41,"layers":[2]},"3":{"row":77,"col":41,"layers":[3]},"4":{"row":88,"col":49,"layers":[1,2]},"5":{"row":88,"col":48,"layers":[3]},"6":{"row":102,"col":37,"layers":[2]},"7":{"row":104,"col":45,"layers":[2]},"8":{"row":115,"col":37,"layers":[2,3]},"9":{"row":109,"col":45,"layers":[2,3]},"10":{"row":94,"col":48,"layers":[2,3,4]},"11":{"row":95,"col":53,"layers":[3]},"12":{"row":57,"col":45,"layers":[2]},"14":{"row":84,"col":28,"layers":[2]},"15":{"row":90,"col":32,"layers":[2,3]},"16":{"row":64,"col":34,"layers":[2,3]}},"existing_injection_wells":{"1":{"row":72,"col":65,"layers":[2]},"2":{"row":62,"col":61,"layers":[2,3]},"3":{"row":58,"col":60,"layers":[2]},"4":{"row":53,"col":58,"layers":[2]},"5":{"row":45,"col":56,"layers":[2]},"6":{"row":40,"col":54,"layers":[2,3]},"7":{"row":35,"col":49,"layers":[2,3]},"8":{"row":32,"col":43,"layers":[2]},"9":{"row":31,"col":37,"layers":[2,3]},"10":{"row":37,"col":33,"layers":[2,3]},"11":{"row":42,"col":28,"layers":[2]},"12":{"row":48,"col":20,"layers":[2]},"13":{"row":54,"col":15,"layers":[2,3]}}}}
''')


# Frozen inline encoder configurations; no generated case tree is needed.
_NEW_CONFIGS = json.loads('''\
{"D018":{"name":"MixedVectorEncoder","version":"db87-d018-v1","params":{"mode":"d018_oven","key":"segments","max_segments":5,"max_raw_bytes":8192}},"D043":{"name":"ContinuousVectorEncoder","version":"db87-d043-v1","params":{"mode":"flat_list","key":"thickness_nm","length":46,"bounds":[30.0,250.0],"bounds_strict":true,"groups":[[0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,38,40,42,44],[1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31,33,35,37,39,41,43,45]],"max_raw_bytes":32768}},"D294":{"name":"MixedVectorEncoder","version":"db87-d294-v1","params":{"mode":"d294_zones","cap_key":"cap","zones_key":"zones","max_doublets":64,"max_raw_bytes":8192}},"D526":{"name":"RNASequenceEncoder","version":"db87-d526-v1","params":{"mode":"nucleotide","seq_key":"sequence","length":123,"structure_file":"public_spec.json","structure_key":"target","require_legal_pairs":true,"max_raw_bytes":65536}},"D561":{"name":"MixedVectorEncoder","version":"db87-d561-v1","params":{"mode":"d561_stormwater","lower":[0.0,5.0,5.0,5.0,5.0,0.0,0.45,0.1,0.25,0.1],"upper":[2.0,30.0,30.0,30.0,30.0,0.1,0.6,0.25,0.4,0.25],"max_raw_bytes":65536}},"D660":{"name":"MolecularSMILESEncoder","version":"db87-d660-v1","params":{"mode":"single","smiles_key":"smiles","fp_bits":512,"fp_radius":2}},"D669":{"name":"MolecularSMILESEncoder","version":"db87-d669-v1","params":{"mode":"single","smiles_key":"smiles","fp_bits":512,"fp_radius":2}},"D772":{"name":"ContinuousVectorEncoder","version":"db87-d772-v1","params":{"mode":"flat_dict","wrapper_key":null,"bound_tol":1e-12,"derived_mode":"psa_physics","max_raw_bytes":65536,"param_names":["P_0_Pa","t_ads_s","alpha","v_0_m_s","beta","P_l_Pa"],"bounds":{"P_0_Pa":[100000.0,1000000.0],"t_ads_s":[5.0,1000.0],"alpha":[0.01,0.99],"v_0_m_s":[0.1,2.0],"beta":[0.01,1.0],"P_l_Pa":[10000.0,50000.0]},"log_keys":["P_0_Pa","t_ads_s","alpha","v_0_m_s","beta","P_l_Pa"]}},"D773":{"name":"ContinuousVectorEncoder","version":"db87-d773-v1","params":{"mode":"flat_dict","wrapper_key":null,"bound_tol":1e-12,"derived_mode":"psa_physics","max_raw_bytes":65536,"param_names":["P_0_Pa","t_ads_s","alpha","v_0_m_s","beta","P_l_Pa"],"bounds":{"P_0_Pa":[100000.0,1000000.0],"t_ads_s":[5.0,1000.0],"alpha":[0.01,0.99],"v_0_m_s":[0.1,2.0],"beta":[0.01,1.0],"P_l_Pa":[10000.0,50000.0]},"log_keys":["P_0_Pa","t_ads_s","alpha","v_0_m_s","beta","P_l_Pa"]}},"D777":{"name":"BinaryStructureEncoder","version":"db87-d777-v1","params":{"mode":"continuous_rle_grid","bands_key":"bands","height":200,"width":100,"block_rows":10,"block_cols":5}},"D789":{"name":"ContinuousVectorEncoder","version":"db87-d789-v1","params":{"mode":"flat_list","key":"fourier_coeffs","length":95,"bounds":[-10.0,10.0],"bounds_strict":true,"scale_invariant_unit_max":true,"groups":[[0,1,2,3,4,5,6,19,20,21,22,23,38,39,40,41,42,57],[7,8,9,10,11,12,24,25,26,27,28,29,43,44,45,46,47,48,58,59,60,61,62,63,64,65,66,67,76,77,78,79,80,81,82,83,84],[13,14,15,16,17,18,30,31,32,33,34,35,36,37,49,50,51,52,53,54,55,56,68,69,70,71,72,73,74,75,85,86,87,88,89,90,91,92,93,94]]}},"D790":{"name":"MolecularSMILESEncoder","version":"db87-d790-v1","params":{"mode":"single","smiles_key":"smiles","fp_bits":512,"fp_radius":2}},"D797":{"name":"ContinuousVectorEncoder","version":"db87-d797-v1","params":{"mode":"fourier_2d","nfp_key":"n_field_periods","r_key":"r_cos","z_key":"z_sin","allowed_nfp":[2,3,4,5],"m_max":10,"n_max":10,"check_symmetry":true,"group_by_mode_order":true,"max_raw_bytes":131072}},"D811":{"name":"DiscreteSubsetEncoder","version":"db87-d811-v1","params":{"mode":"unsigned_ids","key":"open_lines","id_start":1,"universe_size":186,"min_count":0,"max_count":90,"strict_int":true,"append_count_feature":true}},"D812":{"name":"ContinuousVectorEncoder","version":"db87-d812-v1","params":{"mode":"flat_list","key":"injection_rates","length":80,"bounds":[0.0,150.0],"bounds_strict":true,"groups":[[0,8,16,24,32,40,48,56,64,72],[1,9,17,25,33,41,49,57,65,73],[2,10,18,26,34,42,50,58,66,74],[3,11,19,27,35,43,51,59,67,75],[4,12,20,28,36,44,52,60,68,76],[5,13,21,29,37,45,53,61,69,77],[6,14,22,30,38,46,54,62,70,78],[7,15,23,31,39,47,55,63,71,79]]}},"D813":{"name":"MixedVectorEncoder","version":"db87-d813-v1","params":{"mode":"d813_gb","lx":31.85956105,"ly":2.9305,"dz_bounds":[33.5,37.5],"z_lo":26.0,"z_hi_offset":9.0,"n_min":65,"n_max":115}},"D814":{"name":"MolecularSMILESEncoder","version":"db87-d814-v1","params":{"mode":"single","smiles_key":"smiles","fp_bits":512,"fp_radius":2}},"D815":{"name":"ContinuousVectorEncoder","version":"db87-d815-v1","params":{"mode":"concat_lists","group_by_field":true,"fields":[{"key":"aoa","length":1,"scalar":true,"bounds":[0.0,10.0]},{"key":"twist","length":5,"bounds":[-10.0,10.0]},{"key":"shape","length":120,"bounds":[-1.0,1.0]}]}},"D816":{"name":"BinaryStructureEncoder","version":"db87-d816-v1","params":{"mode":"mirror_half_grid","key":"half_grid","height":118,"half_width":23,"block_rows":8,"block_cols":4}},"D817":{"name":"ContinuousVectorEncoder","version":"db87-d817-v1","params":{"mode":"concat_lists","group_by_field":true,"fields":[{"key":"sol_days","length":5,"bounds":[0.0,5.0]},{"key":"wat_days","length":5,"bounds":[0.0,5.0]},{"key":"nof_days","length":5,"bounds":[0.0,6.0]}]}},"D819":{"name":"ContinuousVectorEncoder","version":"db87-d819-v1","params":{"mode":"concat_lists","group_by_field":true,"bound_tol":1e-12,"fields":[{"key":"shapexUpper","length":27,"bounds":[-0.04,0.04]},{"key":"shapeyUpper","length":27,"bounds":[-0.04,0.04]},{"key":"shapezUpper","length":27,"bounds":[-0.04,0.04]},{"key":"shapexLower","length":27,"bounds":[-0.04,0.04]},{"key":"shapeyLower","length":27,"bounds":[-0.04,0.04]},{"key":"shapezLower","length":27,"bounds":[-0.04,0.04]}]}},"D821":{"name":"MixedVectorEncoder","version":"db87-d821-v1","params":{"mode":"d821_sram","cont_groups":[[10,11,12,13],[14,15,16],[17,18,19,20,21],[22,23],[24,25,26,27]],"cat_keys":["pu_model","pd_model","pg_model","sa_p_model","sa_n_model","wld_nand_p_model","wld_inv_p_model","wld_nand_n_model","wld_inv_n_model","prc_p_model"],"cat_choices":{"pu_model":["PMOS_VTL","PMOS_VTG","PMOS_VTH"],"pd_model":["NMOS_VTL","NMOS_VTG","NMOS_VTH"],"pg_model":["NMOS_VTL","NMOS_VTG","NMOS_VTH"],"sa_p_model":["PMOS_VTL","PMOS_VTG","PMOS_VTH"],"sa_n_model":["NMOS_VTL","NMOS_VTG","NMOS_VTH"],"wld_nand_p_model":["PMOS_VTL","PMOS_VTG","PMOS_VTH"],"wld_inv_p_model":["PMOS_VTL","PMOS_VTG","PMOS_VTH"],"wld_nand_n_model":["NMOS_VTL","NMOS_VTG","NMOS_VTH"],"wld_inv_n_model":["NMOS_VTL","NMOS_VTG","NMOS_VTH"],"prc_p_model":["PMOS_VTL","PMOS_VTG","PMOS_VTH"]},"cont_keys":["pu_width","pd_width","pg_width","cell_length","sa_p_width","sa_n_width","sa_length","wld_nand_p_width","wld_inv_p_width","wld_nand_n_width","wld_inv_n_width","wld_length","prc_p_width","prc_length"],"cont_bounds":{"pu_width":[7.2e-08,1.08e-07],"pd_width":[1.64e-07,2.46e-07],"pg_width":[1.08e-07,1.62e-07],"cell_length":[5e-08,6e-08],"sa_p_width":[4.32e-07,6.48e-07],"sa_n_width":[2.16e-07,3.24e-07],"sa_length":[5e-08,6e-08],"wld_nand_p_width":[2.16e-07,3.24e-07],"wld_inv_p_width":[2.16e-07,3.24e-07],"wld_nand_n_width":[1.44e-07,2.16e-07],"wld_inv_n_width":[7.2e-08,1.08e-07],"wld_length":[5e-08,6e-08],"prc_p_width":[2.16e-07,3.24e-07],"prc_length":[5e-08,6e-08]}}},"D822":{"name":"MixedVectorEncoder","version":"db87-d822-v1","params":{"mode":"d822_laminate","key":"half_stack","length":27,"alphabet":[-60,-45,-30,0,30,45,60,90]}},"D823":{"name":"ContinuousVectorEncoder","version":"db87-d823-v1","params":{"mode":"flat_list","key":"delta_kJ_mol","length":10,"bounds":[-30.0,30.0],"bounds_strict":true}},"D854":{"name":"ContinuousVectorEncoder","version":"db87-d854-v1","params":{"mode":"flat_dict","wrapper_key":"params","log_keys":["gamma_CaDynamics_E2.axonal","decay_CaDynamics_E2.axonal","gamma_CaDynamics_E2.somatic","decay_CaDynamics_E2.somatic"],"bound_tol":1e-12,"param_names":["gNaTs2_tbar_NaTs2_t.apical","gSKv3_1bar_SKv3_1.apical","gImbar_Im.apical","gNaTa_tbar_NaTa_t.axonal","gNap_Et2bar_Nap_Et2.axonal","gK_Pstbar_K_Pst.axonal","gK_Tstbar_K_Tst.axonal","gSK_E2bar_SK_E2.axonal","gSKv3_1bar_SKv3_1.axonal","gCa_HVAbar_Ca_HVA.axonal","gCa_LVAstbar_Ca_LVAst.axonal","gamma_CaDynamics_E2.axonal","decay_CaDynamics_E2.axonal","gNaTs2_tbar_NaTs2_t.somatic","gSKv3_1bar_SKv3_1.somatic","gSK_E2bar_SK_E2.somatic","gCa_HVAbar_Ca_HVA.somatic","gCa_LVAstbar_Ca_LVAst.somatic","gamma_CaDynamics_E2.somatic","decay_CaDynamics_E2.somatic"],"bounds":{"gNaTs2_tbar_NaTs2_t.apical":[0.0,0.04],"gSKv3_1bar_SKv3_1.apical":[0.0,0.04],"gImbar_Im.apical":[0.0,0.001],"gNaTa_tbar_NaTa_t.axonal":[0.0,4.0],"gNap_Et2bar_Nap_Et2.axonal":[0.0,4.0],"gK_Pstbar_K_Pst.axonal":[0.0,1.0],"gK_Tstbar_K_Tst.axonal":[0.0,0.1],"gSK_E2bar_SK_E2.axonal":[0.0,0.1],"gSKv3_1bar_SKv3_1.axonal":[0.0,2.0],"gCa_HVAbar_Ca_HVA.axonal":[0.0,0.001],"gCa_LVAstbar_Ca_LVAst.axonal":[0.0,0.01],"gamma_CaDynamics_E2.axonal":[0.0005,0.05],"decay_CaDynamics_E2.axonal":[20.0,1000.0],"gNaTs2_tbar_NaTs2_t.somatic":[0.0,1.0],"gSKv3_1bar_SKv3_1.somatic":[0.0,1.0],"gSK_E2bar_SK_E2.somatic":[0.0,0.1],"gCa_HVAbar_Ca_HVA.somatic":[0.0,0.001],"gCa_LVAstbar_Ca_LVAst.somatic":[0.0,0.01],"gamma_CaDynamics_E2.somatic":[0.0005,0.05],"decay_CaDynamics_E2.somatic":[20.0,1000.0]},"groups":[[0,1,2],[3,4,5,6,7,8,9,10,11,12],[13,14,15,16,17,18,19]]}},"D855":{"name":"ContinuousVectorEncoder","version":"db87-d855-v1","params":{"mode":"flat_list","key":"x","length":13,"bounds_strict":true,"bound_tol":1e-12,"window_height_pairs":[[0,1],[2,3],[4,5],[6,7]],"groups":[[0,1,2,3,4,5,6,7],[13,14,15,16],[8,9,10,11,12]],"bounds":[[0.8,1.25],[1.35,2.2],[0.8,1.25],[1.35,2.2],[0.8,1.25],[1.35,2.2],[0.8,1.25],[1.35,2.2],[12.0,18.0],[13.0,21.0],[13.0,21.0],[24.0,36.0],[24.0,36.0]]}},"D856":{"name":"ContinuousVectorEncoder","version":"db87-d856-v1","params":{"mode":"flat_dict","wrapper_key":"params","log_keys":[],"bound_tol":1e-12,"param_names":["VV0000","VV0001","VV0002","VV0003","VV0004","VV0005","VV0006","VV0007","VV0008","VV0009","VV0010","VV0011","VV0012","VV0013","VV0014","VV0015","VV0016","VV0017","VV0018","VV0019","VV0020","VV0021"],"bounds":{"VV0000":[0.0,26.4],"VV0001":[-65079.0,0.0],"VV0002":[-5.48762,0.0],"VV0003":[0.0,16472.6],"VV0004":[0.0,9.78392],"VV0005":[-29350.0,0.0],"VV0006":[-48882.4,0.0],"VV0007":[0.0,40299.2],"VV0008":[-31.002,0.0],"VV0009":[0.0,93000.0],"VV0010":[0.0,31.44],"VV0011":[-79182.6,0.0],"VV0012":[-69.438,0.0],"VV0013":[0.0,208320.0],"VV0014":[-13.998,0.0],"VV0015":[0.0,42000.0],"VV0016":[0.0,35544.0],"VV0017":[0.0,42480.0],"VV0018":[0.0,10.21288],"VV0019":[-17441.06,0.0],"VV0020":[0.0,22.8564],"VV0021":[-68875.2,0.0]},"groups":[[0,1],[2,3,4,5],[6,7],[8,9,10,11,12,13,14,15,16,17],[18,19,20,21]]}},"D857":{"name":"ContinuousVectorEncoder","version":"db87-d857-v1","params":{"mode":"flat_dict","wrapper_key":"params","log_keys":["omegach2","tau"],"bound_tol":1e-12,"param_names":["omegabh2","omegach2","theta_MC_100","tau","logA","ns","A_planck","calib_100T","calib_217T","A_cib_217","xi_sz_cib","A_sz","ksz_norm","ps_A_100_100","ps_A_143_143","ps_A_143_217","ps_A_217_217","gal545_A_100","gal545_A_143","gal545_A_143_217","gal545_A_217","galf_TE_A_100","galf_TE_A_100_143","galf_TE_A_100_217","galf_TE_A_143","galf_TE_A_143_217","galf_TE_A_217"],"bounds":{"omegabh2":[0.005,0.1],"omegach2":[0.001,0.99],"theta_MC_100":[0.5,10.0],"tau":[0.01,0.8],"logA":[1.61,3.91],"ns":[0.8,1.2],"A_planck":[0.9,1.1],"calib_100T":[0.0,3.0],"calib_217T":[0.0,3.0],"A_cib_217":[0.0,200.0],"xi_sz_cib":[0.0,1.0],"A_sz":[0.0,10.0],"ksz_norm":[0.0,10.0],"ps_A_100_100":[0.0,400.0],"ps_A_143_143":[0.0,400.0],"ps_A_143_217":[0.0,400.0],"ps_A_217_217":[0.0,400.0],"gal545_A_100":[0.0,50.0],"gal545_A_143":[0.0,50.0],"gal545_A_143_217":[0.0,100.0],"gal545_A_217":[0.0,400.0],"galf_TE_A_100":[0.0,10.0],"galf_TE_A_100_143":[0.0,10.0],"galf_TE_A_100_217":[0.0,10.0],"galf_TE_A_143":[0.0,10.0],"galf_TE_A_143_217":[0.0,10.0],"galf_TE_A_217":[0.0,10.0]},"groups":[[0,1,2,3,4,5],[6,7,8],[9,10,11,12,13,14,15,16],[17,18,19,20],[21,22,23,24,25,26]]}},"D858":{"name":"ContinuousVectorEncoder","version":"db87-d858-v1","params":{"mode":"flat_dict","wrapper_key":"params","log_keys":[],"bound_tol":1e-12,"param_names":["KD_EGFR_CET","KD_EGFR_EGF","KD_METinh","d_AKTtotal__MKN1_2_HS746T","d_AKTtotal__fm_2_hm","d_MAPKtotal__MKN1_2_HS746T","d_MAPKtotal__fm_2_hm","d_MPI3Ktotal__fm_2_hm","d_PI3Ktotal__fm_2_hm","d_RAStotal__MKN1_2_HS746T","d_RAStotal__fm_2_hm","d_kdeg_membran__MKN1_2_HS746T","d_kdeg_pEGFR_EGF_2_i__MKN1_2_HS746T","d_kexp_pEGFR_EGF_2_i__MKN1_2_HS746T","d_kimp_pEGFR_EGF_2__MKN1_2_HS746T","d_ksyn_EGFR__MKN1_2_HS746T","d_ksyn_EGFR__fm_2_hm","d_ksyn_MMET__fm_2_hm","ka_AKT__MKN1","ka_MAPK__MKN1","ka_PI3K__basal","ka_PI3K__pEGFR_EGF_2","ka_RAS__basal__MKN1","ka_RAS__pEGFR_EGF_2__MKN1","kbin_EGFR_CET","kbin_EGFR_EGF","kdeg_membran__MKN1","kdeg_pEGFR_EGF_2_i__MKN1","kdim_EGFR_EGF","kdim_MMET","kdim_MMET_EGFR","kdim_MMETinh","kexp_pEGFR_EGF_2_i__MKN1","ki_AKT__MKN1","ki_MAPK","ki_PI3K__MKN1","ki_RAS__MKN1","kimp_pEGFR_EGF_2__MKN1","kpho_EGFR_EGF","kpho_MMET","kpho_MMET_EGFR","ksyn_MMET__HS746T_fm","s_EGFR_ID10_HS746T_FM_EGF","s_EGFR_ID10_HS746T_FM_EGF_CET","s_EGFR_ID12_MKN1_FM_HM","s_EGFR_ID3_HS746T_FM","s_EGFR_ID3_MKN1_FM","s_EGFR_ID4_HS746T_HM_3min","s_EGFR_ID4_MKN1_HM_3min","s_MMET_ID10_HS746T_FM_EGF","s_MMET_ID10_HS746T_FM_EGF_CET","s_pAKT_ID12_MKN1_FM_HM","s_pAKT_ID2_HS746T_HM","s_pAKT_ID2_MKN1_HM","s_pAKT_ID5_MKN1_FM_15min","s_pAKT_ID5_MKN1_FM_1min","s_pAKT_ID5_MKN1_FM_240min","s_pAKT_ID5_MKN1_FM_3min","s_pAKT_ID7_HS746T_FM_15min","s_pAKT_ID7_HS746T_FM_1min","s_pAKT_ID7_HS746T_FM_240min","s_pAKT_ID7_HS746T_FM_3min","s_pAKT_ID8_HS746T_HM_15min","s_pAKT_ID8_HS746T_HM_1min","s_pAKT_ID8_HS746T_HM_240min","s_pAKT_ID8_HS746T_HM_3min","s_pAKT_ID9_HS746T_FM","s_pAKT_ID9_HS746T_HM_30EGF","s_pAKT_ID9_HS746T_HM_5EGF","s_pEGFR_ID10_HS746T_FM_EGF","s_pEGFR_ID10_HS746T_FM_EGF_CET","s_pEGFR_ID12_MKN1_FM_HM","s_pEGFR_ID2_HS746T_HM","s_pEGFR_ID2_MKN1_HM","s_pEGFR_ID3_HS746T_FM","s_pEGFR_ID3_MKN1_FM","s_pEGFR_ID4_HS746T_HM_3min","s_pEGFR_ID4_MKN1_HM_3min","s_pEGFR_ID5_MKN1_FM_15min","s_pEGFR_ID5_MKN1_FM_1min","s_pEGFR_ID5_MKN1_FM_240min","s_pEGFR_ID5_MKN1_FM_3min","s_pEGFR_ID6_MKN1_HM_15min","s_pEGFR_ID6_MKN1_HM_1min","s_pEGFR_ID6_MKN1_HM_240min","s_pEGFR_ID6_MKN1_HM_3min","s_pEGFR_ID7_HS746T_FM_15min","s_pEGFR_ID7_HS746T_FM_1min","s_pEGFR_ID7_HS746T_FM_240min","s_pEGFR_ID7_HS746T_FM_3min","s_pEGFR_ID8_HS746T_HM_15min","s_pEGFR_ID8_HS746T_HM_1min","s_pEGFR_ID8_HS746T_HM_240min","s_pEGFR_ID8_HS746T_HM_3min","s_pEGFR_ID9_HS746T_FM","s_pEGFR_ID9_HS746T_HM_30EGF","s_pEGFR_ID9_HS746T_HM_5EGF","s_pEGFR_ID9b_MKN1_HM_1EGF","s_pEGFR_ID9b_MKN1_HM_5EGF","s_pMAPK_ID10_HS746T_FM_EGF","s_pMAPK_ID10_HS746T_FM_EGF_CET","s_pMAPK_ID12_MKN1_FM_HM","s_pMAPK_ID2_HS746T_HM","s_pMAPK_ID2_MKN1_HM","s_pMAPK_ID5_MKN1_FM_15min","s_pMAPK_ID5_MKN1_FM_1min","s_pMAPK_ID5_MKN1_FM_240min","s_pMAPK_ID5_MKN1_FM_3min","s_pMAPK_ID7_HS746T_FM_15min","s_pMAPK_ID7_HS746T_FM_1min","s_pMAPK_ID7_HS746T_FM_240min","s_pMAPK_ID7_HS746T_FM_3min","s_pMAPK_ID8_HS746T_HM_15min","s_pMAPK_ID8_HS746T_HM_1min","s_pMAPK_ID8_HS746T_HM_240min","s_pMAPK_ID8_HS746T_HM_3min","s_pMAPK_ID9_HS746T_FM","s_pMAPK_ID9_HS746T_HM_30EGF","s_pMAPK_ID9_HS746T_HM_5EGF","s_pMAPK_ID9b_MKN1_HM_1EGF","s_pMAPK_ID9b_MKN1_HM_5EGF","xi_ka_PI3K_pMMET_2","xi_ka_PI3K_pMMET_pEGFR","xi_ka_RAS_pMMET_2","xi_ka_RAS_pMMET_pEGFR","xi_kdeg_pMMET_2_i","xi_kdeg_pMMET_pEGFR_i","xi_kdim_MMET","xi_kdim_MMET_EGFR","xi_kexp_pMMET_2_i","xi_kexp_pMMET_pEGFR_i","xi_ki_MPI3K","xi_kimp_pMMET_2","xi_kimp_pMMET_pEGFR","xi_kpho_MMET","xi_kpho_MMET_EGFR"],"bounds":{"KD_EGFR_CET":[-3.0,3.0],"KD_EGFR_EGF":[-3.0,3.0],"KD_METinh":[-5.0,3.0],"d_AKTtotal__MKN1_2_HS746T":[-3.0,3.0],"d_AKTtotal__fm_2_hm":[-3.0,3.0],"d_MAPKtotal__MKN1_2_HS746T":[-3.0,3.0],"d_MAPKtotal__fm_2_hm":[-3.0,3.0],"d_MPI3Ktotal__fm_2_hm":[-3.0,3.0],"d_PI3Ktotal__fm_2_hm":[-3.0,3.0],"d_RAStotal__MKN1_2_HS746T":[-3.0,3.0],"d_RAStotal__fm_2_hm":[-3.0,3.0],"d_kdeg_membran__MKN1_2_HS746T":[-3.0,3.0],"d_kdeg_pEGFR_EGF_2_i__MKN1_2_HS746T":[-3.0,3.0],"d_kexp_pEGFR_EGF_2_i__MKN1_2_HS746T":[-3.0,3.0],"d_kimp_pEGFR_EGF_2__MKN1_2_HS746T":[-3.0,3.0],"d_ksyn_EGFR__MKN1_2_HS746T":[-3.0,3.0],"d_ksyn_EGFR__fm_2_hm":[-3.0,3.0],"d_ksyn_MMET__fm_2_hm":[-3.0,3.0],"ka_AKT__MKN1":[-5.0,3.0],"ka_MAPK__MKN1":[-5.0,3.0],"ka_PI3K__basal":[-5.0,3.0],"ka_PI3K__pEGFR_EGF_2":[-5.0,3.0],"ka_RAS__basal__MKN1":[-5.0,3.0],"ka_RAS__pEGFR_EGF_2__MKN1":[-5.0,3.0],"kbin_EGFR_CET":[-5.0,3.0],"kbin_EGFR_EGF":[-5.0,3.0],"kdeg_membran__MKN1":[-5.0,3.0],"kdeg_pEGFR_EGF_2_i__MKN1":[-5.0,3.0],"kdim_EGFR_EGF":[-5.0,3.0],"kdim_MMET":[-5.0,3.0],"kdim_MMET_EGFR":[-5.0,3.0],"kdim_MMETinh":[-5.0,3.0],"kexp_pEGFR_EGF_2_i__MKN1":[-5.0,3.0],"ki_AKT__MKN1":[-5.0,3.0],"ki_MAPK":[-5.0,3.0],"ki_PI3K__MKN1":[-5.0,3.0],"ki_RAS__MKN1":[-5.0,3.0],"kimp_pEGFR_EGF_2__MKN1":[-3.0,3.0],"kpho_EGFR_EGF":[-5.0,3.0],"kpho_MMET":[-5.0,3.0],"kpho_MMET_EGFR":[-5.0,3.0],"ksyn_MMET__HS746T_fm":[-5.0,3.0],"s_EGFR_ID10_HS746T_FM_EGF":[-5.0,3.0],"s_EGFR_ID10_HS746T_FM_EGF_CET":[-5.0,3.0],"s_EGFR_ID12_MKN1_FM_HM":[-5.0,3.0],"s_EGFR_ID3_HS746T_FM":[-5.0,3.0],"s_EGFR_ID3_MKN1_FM":[-5.0,3.0],"s_EGFR_ID4_HS746T_HM_3min":[-5.0,3.0],"s_EGFR_ID4_MKN1_HM_3min":[-5.0,3.0],"s_MMET_ID10_HS746T_FM_EGF":[-5.0,3.0],"s_MMET_ID10_HS746T_FM_EGF_CET":[-5.0,3.0],"s_pAKT_ID12_MKN1_FM_HM":[-5.0,3.0],"s_pAKT_ID2_HS746T_HM":[-5.0,3.0],"s_pAKT_ID2_MKN1_HM":[-5.0,3.0],"s_pAKT_ID5_MKN1_FM_15min":[-5.0,3.0],"s_pAKT_ID5_MKN1_FM_1min":[-5.0,3.0],"s_pAKT_ID5_MKN1_FM_240min":[-5.0,3.0],"s_pAKT_ID5_MKN1_FM_3min":[-5.0,3.0],"s_pAKT_ID7_HS746T_FM_15min":[-5.0,3.0],"s_pAKT_ID7_HS746T_FM_1min":[-5.0,3.0],"s_pAKT_ID7_HS746T_FM_240min":[-5.0,3.0],"s_pAKT_ID7_HS746T_FM_3min":[-5.0,3.0],"s_pAKT_ID8_HS746T_HM_15min":[-5.0,3.0],"s_pAKT_ID8_HS746T_HM_1min":[-5.0,3.0],"s_pAKT_ID8_HS746T_HM_240min":[-5.0,3.0],"s_pAKT_ID8_HS746T_HM_3min":[-5.0,3.0],"s_pAKT_ID9_HS746T_FM":[-5.0,3.0],"s_pAKT_ID9_HS746T_HM_30EGF":[-5.0,3.0],"s_pAKT_ID9_HS746T_HM_5EGF":[-5.0,3.0],"s_pEGFR_ID10_HS746T_FM_EGF":[-5.0,3.0],"s_pEGFR_ID10_HS746T_FM_EGF_CET":[-5.0,3.0],"s_pEGFR_ID12_MKN1_FM_HM":[-5.0,3.0],"s_pEGFR_ID2_HS746T_HM":[-5.0,3.0],"s_pEGFR_ID2_MKN1_HM":[-5.0,3.0],"s_pEGFR_ID3_HS746T_FM":[-5.0,3.0],"s_pEGFR_ID3_MKN1_FM":[-5.0,3.0],"s_pEGFR_ID4_HS746T_HM_3min":[-5.0,3.0],"s_pEGFR_ID4_MKN1_HM_3min":[-5.0,3.0],"s_pEGFR_ID5_MKN1_FM_15min":[-5.0,3.0],"s_pEGFR_ID5_MKN1_FM_1min":[-5.0,3.0],"s_pEGFR_ID5_MKN1_FM_240min":[-5.0,3.0],"s_pEGFR_ID5_MKN1_FM_3min":[-5.0,3.0],"s_pEGFR_ID6_MKN1_HM_15min":[-5.0,3.0],"s_pEGFR_ID6_MKN1_HM_1min":[-5.0,3.0],"s_pEGFR_ID6_MKN1_HM_240min":[-5.0,3.0],"s_pEGFR_ID6_MKN1_HM_3min":[-5.0,3.0],"s_pEGFR_ID7_HS746T_FM_15min":[-5.0,3.0],"s_pEGFR_ID7_HS746T_FM_1min":[-5.0,3.0],"s_pEGFR_ID7_HS746T_FM_240min":[-5.0,3.0],"s_pEGFR_ID7_HS746T_FM_3min":[-5.0,3.0],"s_pEGFR_ID8_HS746T_HM_15min":[-5.0,3.0],"s_pEGFR_ID8_HS746T_HM_1min":[-5.0,3.0],"s_pEGFR_ID8_HS746T_HM_240min":[-5.0,3.0],"s_pEGFR_ID8_HS746T_HM_3min":[-5.0,3.0],"s_pEGFR_ID9_HS746T_FM":[-5.0,3.0],"s_pEGFR_ID9_HS746T_HM_30EGF":[-5.0,3.0],"s_pEGFR_ID9_HS746T_HM_5EGF":[-5.0,3.0],"s_pEGFR_ID9b_MKN1_HM_1EGF":[-5.0,3.0],"s_pEGFR_ID9b_MKN1_HM_5EGF":[-5.0,3.0],"s_pMAPK_ID10_HS746T_FM_EGF":[-5.0,3.0],"s_pMAPK_ID10_HS746T_FM_EGF_CET":[-5.0,3.0],"s_pMAPK_ID12_MKN1_FM_HM":[-5.0,3.0],"s_pMAPK_ID2_HS746T_HM":[-5.0,3.0],"s_pMAPK_ID2_MKN1_HM":[-5.0,3.0],"s_pMAPK_ID5_MKN1_FM_15min":[-5.0,3.0],"s_pMAPK_ID5_MKN1_FM_1min":[-5.0,3.0],"s_pMAPK_ID5_MKN1_FM_240min":[-5.0,3.0],"s_pMAPK_ID5_MKN1_FM_3min":[-5.0,3.0],"s_pMAPK_ID7_HS746T_FM_15min":[-5.0,3.0],"s_pMAPK_ID7_HS746T_FM_1min":[-5.0,3.0],"s_pMAPK_ID7_HS746T_FM_240min":[-5.0,3.0],"s_pMAPK_ID7_HS746T_FM_3min":[-5.0,3.0],"s_pMAPK_ID8_HS746T_HM_15min":[-5.0,3.0],"s_pMAPK_ID8_HS746T_HM_1min":[-5.0,3.0],"s_pMAPK_ID8_HS746T_HM_240min":[-5.0,3.0],"s_pMAPK_ID8_HS746T_HM_3min":[-5.0,3.0],"s_pMAPK_ID9_HS746T_FM":[-5.0,3.0],"s_pMAPK_ID9_HS746T_HM_30EGF":[-5.0,3.0],"s_pMAPK_ID9_HS746T_HM_5EGF":[-5.0,3.0],"s_pMAPK_ID9b_MKN1_HM_1EGF":[-5.0,3.0],"s_pMAPK_ID9b_MKN1_HM_5EGF":[-5.0,3.0],"xi_ka_PI3K_pMMET_2":[-3.0,3.0],"xi_ka_PI3K_pMMET_pEGFR":[-3.0,3.0],"xi_ka_RAS_pMMET_2":[-3.0,3.0],"xi_ka_RAS_pMMET_pEGFR":[-3.0,3.0],"xi_kdeg_pMMET_2_i":[-3.0,3.0],"xi_kdeg_pMMET_pEGFR_i":[-3.0,3.0],"xi_kdim_MMET":[-3.0,3.0],"xi_kdim_MMET_EGFR":[-3.0,3.0],"xi_kexp_pMMET_2_i":[-3.0,3.0],"xi_kexp_pMMET_pEGFR_i":[-3.0,3.0],"xi_ki_MPI3K":[-3.0,0.0],"xi_kimp_pMMET_2":[-3.0,3.0],"xi_kimp_pMMET_pEGFR":[-3.0,3.0],"xi_kpho_MMET":[-5.0,3.0],"xi_kpho_MMET_EGFR":[-5.0,3.0]},"groups":[[0,1,2],[3,4,5,6,7,8,9,10,11,12,13,14,15,16,17],[18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41],[42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95,96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119,120],[121,122,123,124,125,126,127,128,129,130,131,132,133,134,135]]}},"D859":{"name":"ContinuousVectorEncoder","version":"db87-d859-v1","params":{"mode":"flat_dict","wrapper_key":"params","log_keys":["par_x20","par_x21","par_x28"],"bound_tol":1e-12,"param_names":["par_x01","par_x02","par_x03","par_x04","par_x05","par_x06","par_x07","par_x08","par_x09","par_x10","par_x11","par_x12","par_x13","par_x14","par_x15","par_x16","par_x17","par_x18","par_x19","par_x20","par_x21","par_x22","par_x23","par_x24","par_x25","par_x26","par_x27","par_x28","par_x29","par_x30","par_x31","par_x32","par_x33","par_x34","par_x36","par_x37","par_x38","par_x39","par_x40","par_x41","par_x42","par_x43"],"bounds":{"par_x01":[0.0,1.0],"par_x02":[0.1,3.0],"par_x03":[0.5,3.0],"par_x04":[-5.0,-1.0],"par_x05":[0.0,100.0],"par_x06":[0.5,2.0],"par_x07":[5.0,10.0],"par_x08":[0.0,3.0],"par_x09":[0.0,0.05],"par_x10":[0.0,0.45],"par_x11":[-5.0,-2.0],"par_x12":[0.5,2.0],"par_x13":[0.0,0.1],"par_x14":[0.01,0.3],"par_x15":[0.005,0.1],"par_x16":[-5.0,2.0],"par_x17":[0.0,1.0],"par_x18":[0.0,5.0],"par_x19":[0.0,0.4],"par_x20":[0.3,20.0],"par_x21":[0.01,5.0],"par_x22":[0.5,13.0],"par_x23":[0.15,1.5],"par_x24":[1.5,3.0],"par_x25":[0.0,5.0],"par_x26":[-1.0,1.0],"par_x27":[0.01,0.2],"par_x28":[1e-05,0.02],"par_x29":[0.0,0.5],"par_x30":[0.0,2.0],"par_x31":[-3.0,3.0],"par_x32":[0.5,4.0],"par_x33":[0.8,1.2],"par_x34":[0.8,1.2],"par_x36":[0.0,1.0],"par_x37":[0.0,1.0],"par_x38":[0.0,1.0],"par_x39":[0.0,1.0],"par_x40":[0.0,1.0],"par_x41":[0.0,1.0],"par_x42":[0.0,1.0],"par_x43":[0.0,1.0]},"groups":[[0,1,2,27,28,29],[3,4,5,6,10,11,19,20,21,22],[7,8,9],[12,13,14,15,16,17,18,23,24,25,26,30,31],[32,33],[34,35,36,37,38,39,40,41]]}},"D860":{"name":"MixedVectorEncoder","version":"db87-d860-v1","params":{"mode":"d860_wells","n_periods":7,"nr":165,"nc":99,"nl":4,"rate_bounds":[1.0,2000000.0],"spec_file":"public_spec.json"}},"D861":{"name":"ContinuousVectorEncoder","version":"db87-d861-v1","params":{"mode":"flat_dict","wrapper_key":"params","log_keys":[],"bound_tol":1e-12,"param_names":["sfscale","sdscale","ksdm1l","ksdm1r","ksdy1l","ksdy1r","ksfm2l","ksfm2r","ksfx1l","ksfx1r","ksf3il","ksf3ir","ksf3ml","ksf3mr","koc3fl","koc3fr","koc3il","koc3ir","koct1l","koct1r","koct2l","koct2r","kocx1l","kocx1r","kocy1l","kocy1r","dkocx2l","dkocx2r","dkocy2l","dkocy2r","kdec1l","kdec1r","kdecdl","kdecdr","kdecfl","kdecfr"],"bounds":{"sfscale":[0.7,1.4],"sdscale":[0.7,1.4],"ksdm1l":[-3.0,3.0],"ksdm1r":[-3.0,3.0],"ksdy1l":[-3.0,3.0],"ksdy1r":[-3.0,3.0],"ksfm2l":[-3.0,3.0],"ksfm2r":[-3.0,3.0],"ksfx1l":[-3.0,3.0],"ksfx1r":[-3.0,3.0],"ksf3il":[-3.0,3.0],"ksf3ir":[-3.0,3.0],"ksf3ml":[-3.0,3.0],"ksf3mr":[-3.0,3.0],"koc3fl":[-25.0,25.0],"koc3fr":[-25.0,25.0],"koc3il":[-25.0,25.0],"koc3ir":[-25.0,25.0],"koct1l":[-25.0,25.0],"koct1r":[-25.0,25.0],"koct2l":[-25.0,25.0],"koct2r":[-25.0,25.0],"kocx1l":[-25.0,25.0],"kocx1r":[-25.0,25.0],"kocy1l":[-25.0,25.0],"kocy1r":[-25.0,25.0],"dkocx2l":[-25.0,25.0],"dkocx2r":[-25.0,25.0],"dkocy2l":[-25.0,25.0],"dkocy2r":[-25.0,25.0],"kdec1l":[-2500.0,2500.0],"kdec1r":[-2500.0,2500.0],"kdecdl":[-2500.0,2500.0],"kdecdr":[-2500.0,2500.0],"kdecfl":[-2500.0,2500.0],"kdecfr":[-2500.0,2500.0]},"groups":[[0,1],[2,3,4,5,6,7,8,9],[10,11,12,13],[14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29],[30,31,32,33,34,35]]}},"D862":{"name":"ContinuousVectorEncoder","version":"db87-d862-v1","params":{"mode":"flat_dict","wrapper_key":"params","log_keys":[],"bound_tol":1e-12,"param_names":["delta","epsilon","n","log_kappa_day","log_gamma_day","log_f_day","T_int_day","log_kappa_night","log_gamma_night","log_f_night","T_int_night","log_vmr_H2O","log_vmr_CO2","log_vmr_CO","log_vmr_CH4","log_vmr_NH3"],"bounds":{"delta":[-45.0,45.0],"epsilon":[0.5,1.2],"n":[0.0,2.0],"log_kappa_day":[-4.0,2.0],"log_gamma_day":[-4.0,1.0],"log_f_day":[-4.0,1.0],"T_int_day":[100.0,1000.0],"log_kappa_night":[-4.0,2.0],"log_gamma_night":[-4.0,1.0],"log_f_night":[-4.0,1.0],"T_int_night":[100.0,1000.0],"log_vmr_H2O":[-10.0,-2.0],"log_vmr_CO2":[-10.0,-2.0],"log_vmr_CO":[-10.0,-2.0],"log_vmr_CH4":[-10.0,-2.0],"log_vmr_NH3":[-10.0,-2.0]},"groups":[[0,1,2],[3,4,5,6],[7,8,9,10],[11,12,13,14,15]]}},"D863":{"name":"ContinuousVectorEncoder","version":"db87-d863-v1","params":{"mode":"flat_dict","wrapper_key":"params","log_keys":[],"bound_tol":1e-12,"param_names":["r_s","z_s","c_p1","c_p2","c_b","H_w","z_r1","rho_s","rho_b","alpha_s","alpha_b","h_s"],"bounds":{"r_s":[4500.0,6500.0],"z_s":[50.0,90.0],"c_p1":[1450.0,1550.0],"c_p2":[1500.0,1600.0],"c_b":[1550.0,1650.0],"H_w":[127.0,128.0],"z_r1":[111.0,113.0],"rho_s":[1.5,2.0],"rho_b":[1.7,2.2],"alpha_s":[0.0,0.4],"alpha_b":[0.0,0.4],"h_s":[0.0,10.0]}}},"D864":{"name":"ContinuousVectorEncoder","version":"db87-d864-v1","params":{"mode":"flat_dict","wrapper_key":"params","bound_tol":1e-12,"param_names":["tr_lit2soil","f_auto","f_foliar","f_root","t_foliar","t_wood","t_root","t_lit","t_soil","temp_factor","canopy_eff","Bday","f_lab","labile_rel","Fday","leaf_fall","LCMA","i_labile","i_foliar","i_root","i_wood","i_lit","i_som","uWUE","PAW_Qmax","wilting","i_PAW","cf_foliar","cf_ligneous","cf_DOM","resilience","t_labile","moisture","h2o_xfer","PUW_Qmax","i_PUW","boese_r"],"bounds":{"tr_lit2soil":[1e-05,0.01],"f_auto":[0.2,0.8],"f_foliar":[0.01,0.5],"f_root":[0.01,1.0],"t_foliar":[1.001,8.0],"t_wood":[2.5e-05,0.001],"t_root":[0.0001,0.01],"t_lit":[0.0001,0.01],"t_soil":[1e-07,0.001],"temp_factor":[0.018,0.08],"canopy_eff":[5.0,50.0],"Bday":[365.25,1461.0],"f_lab":[0.01,0.5],"labile_rel":[30.4375,100.0],"Fday":[365.25,1461.0],"leaf_fall":[30.4375,150.0],"LCMA":[5.0,200.0],"i_labile":[1.0,2000.0],"i_foliar":[1.0,2000.0],"i_root":[1.0,2000.0],"i_wood":[1.0,100000.0],"i_lit":[1.0,2000.0],"i_som":[1.0,200000.0],"uWUE":[0.5,30.0],"PAW_Qmax":[1.0,100000.0],"wilting":[1.0,10000.0],"i_PAW":[1.0,10000.0],"cf_foliar":[0.01,1.0],"cf_ligneous":[0.01,1.0],"cf_DOM":[0.01,1.0],"resilience":[0.01,1.0],"t_labile":[1.001,8.0],"moisture":[0.01,1.0],"h2o_xfer":[0.01,1.0],"PUW_Qmax":[1.0,100000.0],"i_PUW":[1.0,10000.0],"boese_r":[0.01,0.3]},"groups":[[0,5,6,7,8,9],[1,2,3,12],[4,11,13,14,15,31],[10,16],[17,18,19,20,21,22],[23,24,25,26,32,33,34,35,36],[27,28,29,30]],"log_keys":["tr_lit2soil","f_foliar","f_root","t_root","t_lit","t_soil","f_lab","i_labile","i_foliar","i_root","i_wood","i_lit","i_som","uWUE","PAW_Qmax","wilting","i_PAW","cf_foliar","cf_ligneous","cf_DOM","resilience","moisture","h2o_xfer","PUW_Qmax","i_PUW"]}},"D865":{"name":"ContinuousVectorEncoder","version":"db87-d865-v1","params":{"mode":"flat_dict","wrapper_key":"params","log_keys":["sigma","CLint_hat","KbBR","KbMU","KbAD","KbBO","KbRB","omega"],"bound_tol":1e-12,"param_names":["sigma","CLint_hat","KbBR","KbMU","KbAD","KbBO","KbRB","omega","eta_01","eta_02","eta_03","eta_04","eta_05","eta_06","eta_07","eta_08","eta_09","eta_10","eta_11","eta_12","eta_13","eta_14","eta_15","eta_16","eta_17","eta_18","eta_19","eta_20"],"bounds":{"sigma":[0.02,3.0],"CLint_hat":[300.0,5000.0],"KbBR":[0.5,15.0],"KbMU":[0.2,10.0],"KbAD":[1.0,30.0],"KbBO":[0.2,8.0],"KbRB":[0.2,10.0],"omega":[0.01,1.0],"eta_01":[-4.5,4.5],"eta_02":[-4.5,4.5],"eta_03":[-4.5,4.5],"eta_04":[-4.5,4.5],"eta_05":[-4.5,4.5],"eta_06":[-4.5,4.5],"eta_07":[-4.5,4.5],"eta_08":[-4.5,4.5],"eta_09":[-4.5,4.5],"eta_10":[-4.5,4.5],"eta_11":[-4.5,4.5],"eta_12":[-4.5,4.5],"eta_13":[-4.5,4.5],"eta_14":[-4.5,4.5],"eta_15":[-4.5,4.5],"eta_16":[-4.5,4.5],"eta_17":[-4.5,4.5],"eta_18":[-4.5,4.5],"eta_19":[-4.5,4.5],"eta_20":[-4.5,4.5]},"groups":[[0],[1,7],[2,3,4,5,6],[8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27]]}},"D866":{"name":"ContinuousVectorEncoder","version":"db87-d866-v1","params":{"mode":"flat_dict","wrapper_key":"params","log_keys":["PHL2","LAFV"],"bound_tol":1e-12,"formatter":"dssat5","ordering_constraints":[["LSPHE","LSPHS",-1e-09],["TDPHE","TDPHS",-1e-09]],"param_names":["P1","P2FR1","P2","P3","P4FR1","P4FR2","P4","VEFF","PARUE","PARU2","PHL2","PHF3","LA1S","LAFV","LAFR","SLAS","LSPHS","LSPHE","TIL#S","TIPHE","TIFAC","TDPHS","TDPHE","TDFAC","RDGS","HTSTD","AWNS","KCAN","RS%S","GN%S","GN%MN","TKFH"],"bounds":{"P1":[100.0,500.0],"P2FR1":[0.0,0.6],"P2":[100.0,500.0],"P3":[100.0,500.0],"P4FR1":[0.15,0.35],"P4FR2":[0.05,0.5],"P4":[100.0,500.0],"VEFF":[0.0,1.0],"PARUE":[1.0,6.0],"PARU2":[1.0,6.0],"PHL2":[4.0,200.0],"PHF3":[1.0,1.6],"LA1S":[1.0,20.0],"LAFV":[0.01,0.8],"LAFR":[0.1,3.0],"SLAS":[100.0,600.0],"LSPHS":[4.0,5.7],"LSPHE":[5.5,6.5],"TIL#S":[2.3,7.0],"TIPHE":[1.95,4.0],"TIFAC":[0.5,2.0],"TDPHS":[1.5,4.0],"TDPHE":[2.0,6.0],"TDFAC":[0.0,20.0],"RDGS":[1.0,5.0],"HTSTD":[60.0,150.0],"AWNS":[0.0,10.0],"KCAN":[0.65,0.95],"RS%S":[10.0,60.0],"GN%S":[1.0,3.5],"GN%MN":[0.0,6.0],"TKFH":[-25.0,-10.0]},"groups":[[0,1,2,3,4,5,6,7],[8,9,10,11,12,13,14,15,16,17],[18,19,20,21,22,23],[24,25,26,27],[28,29,30,31]]}}}
''')


_NEW_IDS = (
    'D018 D043 D294 D526 D561 D660 D669 D772 D773 D777 D789 D790 D797 D811 D812 D813 '
    'D814 D815 D816 D817 D819 D821 D822 D823 D854 D855 D856 D857 D858 D859 D860 D861 '
    'D862 D863 D864 D865 D866'
).split()
_CASES_ROOT = Path(__file__).resolve().parents[1] / 'src/ldm_rl/cases'
_CONFIG_ROOT = _CASES_ROOT / ('db87' if (_CASES_ROOT / 'db87').is_dir() else 'db50')
_DB50_IDS = sorted(p.parent.name for p in _CONFIG_ROOT.glob('D*/case.yaml') if p.parent.name not in _NEW_IDS)


def _new_fixture(tmp_path, tid):
    """Construct each frozen public encoder contract and a deterministic candidate."""
    public = _PUBLIC_NEW_SPECS.get(tid, {})
    files = {}
    if tid == 'D018':
        name, p = 'MixedVectorEncoder', {'mode': 'd018_oven', 'key': 'segments', 'max_segments': 5,
                                        'max_raw_bytes': 8192}
        doc = {'segments': [{'end_C': 320, 'rate_C_per_min': 52, 'hold_min': 15}]}
    elif tid in ('D043', 'D789', 'D812', 'D823', 'D855'):
        name = 'ContinuousVectorEncoder'
        if tid == 'D043':
            p = {'key': 'thickness_nm', 'length': 46, 'bounds': [30, 250], 'bounds_strict': True,
                 'groups': [list(range(0, 46, 2)), list(range(1, 46, 2))], 'max_raw_bytes': 32768}
            values = [100.] * 46
        elif tid == 'D789':
            groups = [[], [], []]
            for ky in range(5):
                for kx in range(10):
                    group = 0 if math.hypot(kx, ky) <= 3 else 1 if math.hypot(kx, ky) <= 6 else 2
                    groups[group].extend([ky * 19] if kx == 0 else [ky * 19 + 2 * kx - 1, ky * 19 + 2 * kx])
            p = {'key': 'fourier_coeffs', 'length': 95, 'bounds': [-10, 10], 'bounds_strict': True,
                 'groups': groups, 'scale_invariant_unit_max': True}
            values = [1.] + [0.] * 94
        elif tid == 'D812':
            p = {'key': 'injection_rates', 'length': 80, 'bounds': [0, 150], 'bounds_strict': True,
                 'groups': [list(range(i, 80, 8)) for i in range(8)]}
            values = [80.] * 80
        elif tid == 'D823':
            p = {'key': 'delta_kJ_mol', 'length': 10, 'bounds': [-30, 30], 'bounds_strict': True}
            values = [0.] * 10
        else:
            p = {'key': 'x', 'length': 13, 'bounds': public['bounds'], 'bounds_strict': True,
                 'window_height_pairs': [[0, 1], [2, 3], [4, 5], [6, 7]],
                 'groups': [list(range(8)), list(range(8, 13)), list(range(13, 17))]}
            values = [(lo + hi) / 2 for lo, hi in p['bounds']]
        p['mode'] = 'flat_list'
        doc = {p['key']: values}
    elif tid == 'D294':
        name, p = 'MixedVectorEncoder', {'mode': 'd294_zones', 'cap_key': 'cap', 'zones_key': 'zones',
                                        'max_doublets': 64, 'max_raw_bytes': 8192}
        doc = {'cap': 0.7, 'zones': [[2, 0.2, 0.3]]}
    elif tid == 'D526':
        name, p = 'RNASequenceEncoder', {'mode': 'nucleotide', 'seq_key': 'sequence', 'length': 123,
            'structure_file': 'target.json', 'structure_key': 'target', 'require_legal_pairs': True,
            'max_raw_bytes': 65536}
        files['target.json'] = {'target': public['target']}
        files['public_spec.json'] = {'target': public['target']}
        seq = ['A'] * 123
        stack = []
        for i, ch in enumerate(public['target']):
            if ch == '(':
                stack.append(i)
            elif ch == ')':
                seq[stack.pop()], seq[i] = 'A', 'U'
        doc = {'sequence': ''.join(seq)}
    elif tid == 'D561':
        name, p = 'MixedVectorEncoder', {'mode': 'd561_stormwater', **public, 'max_raw_bytes': 65536}
        doc = {'policy': 'all_open'}
    elif tid in ('D660', 'D669', 'D790', 'D814'):
        name, p = 'MolecularSMILESEncoder', {'mode': 'single', 'smiles_key': 'smiles',
                                               'fp_bits': 512, 'fp_radius': 2}
        doc = {'smiles': 'CCO'}
    elif tid in ('D772', 'D773') or tid in {f'D{i}' for i in range(854, 867)} - {'D855', 'D860'}:
        bounds = public['bounds']
        names = list(bounds)
        if tid in ('D772', 'D773'):
            logs, wrapper = names, None
            sample = {k: math.sqrt(lo * hi) for k, (lo, hi) in bounds.items()}
        else:
            wrapper = 'params'
            logs = ([k for k in names if k.startswith(('gamma_CaDynamics', 'decay_CaDynamics'))]
                    if tid == 'D854' else ['omegach2', 'tau'] if tid == 'D857'
                    else ['par_x20', 'par_x21', 'par_x28'] if tid == 'D859'
                    else [k for k in names if bounds[k][0] > 0 and bounds[k][1] / bounds[k][0] >= 50]
                    if tid in ('D864', 'D865') else [])
            sample = public['baseline']
        p = {'mode': 'flat_dict', 'wrapper_key': wrapper, 'param_names': names, 'bounds': bounds,
             'log_keys': logs}
        if tid in ('D772', 'D773'):
            p.update(derived_mode='psa_physics', max_raw_bytes=65536)
        if tid == 'D866':
            p.update(formatter='dssat5', ordering_constraints=[['LSPHE', 'LSPHS', -1e-9],
                                                                ['TDPHE', 'TDPHS', -1e-9]])
        name, doc = 'ContinuousVectorEncoder', ({wrapper: sample} if wrapper else sample)
    elif tid == 'D777':
        name, p = 'BinaryStructureEncoder', {'mode': 'continuous_rle_grid', 'bands_key': 'bands',
                                              'height': 200, 'width': 100, 'block_rows': 10, 'block_cols': 5}
        doc = {'bands': [[200, [[100, 0.5]]]]}
    elif tid == 'D797':
        name, p = 'ContinuousVectorEncoder', {'mode': 'fourier_2d', 'nfp_key': 'n_field_periods',
            'r_key': 'r_cos', 'z_key': 'z_sin', 'allowed_nfp': [2, 3, 4, 5], 'm_max': 10, 'n_max': 10,
            'check_symmetry': True, 'group_by_mode_order': True, 'max_raw_bytes': 131072}
        doc = {'n_field_periods': 3, 'r_cos': [[0, 1, 0], [0, 0.1, 0]],
               'z_sin': [[0, 0, 0], [0, 0.1, 0]]}
    elif tid == 'D811':
        name, p = 'DiscreteSubsetEncoder', {'mode': 'unsigned_ids', 'key': 'open_lines', 'id_start': 1,
            'universe_size': 186, 'max_count': 90, 'strict_int': True, 'append_count_feature': True}
        doc = {'open_lines': [1, 2]}
    elif tid == 'D813':
        name, p = 'MixedVectorEncoder', {'mode': 'd813_gb', 'lx': 31.85956105, 'ly': 2.9305,
            'dz_bounds': [33.5, 37.5], 'z_lo': 26., 'z_hi_offset': 9., 'n_min': 65, 'n_max': 115}
        doc = {'dx': 0., 'dy': 0., 'dz_sep': 35., 'core_atoms': [[i * 0.3, 0., 28 + i * 0.1] for i in range(65)]}
    elif tid in ('D815', 'D817', 'D819'):
        name = 'ContinuousVectorEncoder'
        if tid == 'D815':
            fields = [{'key': 'twist', 'length': 5, 'bounds': [-10, 10]},
                      {'key': 'shape', 'length': 120, 'bounds': [-1, 1]},
                      {'key': 'aoa', 'length': 1, 'scalar': True, 'bounds': [0, 10]}]
            doc = {'twist': [0.] * 5, 'shape': [0.] * 120, 'aoa': 3.}
        elif tid == 'D817':
            fields = [{'key': k, 'length': 5, 'bounds': [0, hi]}
                      for k, hi in [('sol_days', 5), ('wat_days', 5), ('nof_days', 6)]]
            doc = {field['key']: [1.] * 5 for field in fields}
        else:
            fields = [{'key': f'shape{axis}{side}', 'length': 27, 'bounds': [-0.04, 0.04], 'bound_tol': 1e-12}
                      for side in ('Upper', 'Lower') for axis in 'xyz']
            doc = {field['key']: [0.] * 27 for field in fields}
        p = {'mode': 'concat_lists', 'fields': fields, 'group_by_field': True}
    elif tid == 'D816':
        name, p = 'BinaryStructureEncoder', {'mode': 'mirror_half_grid', 'key': 'half_grid', 'height': 118,
                                              'half_width': 23, 'block_rows': 8, 'block_cols': 4}
        doc = {'half_grid': ['01' * 11 + '0'] * 118}
    elif tid == 'D821':
        bounds, choices = public['continuous_bounds_m'], public['categorical_choices']
        p = {'mode': 'd821_sram', 'cat_keys': list(choices), 'cat_choices': choices, 'cont_keys': list(bounds),
             'cont_bounds': bounds, 'cont_groups': [list(range(10, 14)), list(range(14, 17)),
                 list(range(17, 22)), list(range(22, 24)), list(range(24, 28))]}
        name = 'MixedVectorEncoder'
        doc = {**{k: v[0] for k, v in choices.items()}, **{k: math.sqrt(v[0] * v[1]) for k, v in bounds.items()}}
    elif tid == 'D822':
        name, p = 'MixedVectorEncoder', {'mode': 'd822_laminate', 'key': 'half_stack', 'length': 27,
                                         'alphabet': [-60, -45, -30, 0, 30, 45, 60, 90]}
        doc = {'half_stack': [0, 45, -45, 90] * 6 + [0, 45, -45]}
    elif tid == 'D860':
        name, p = 'MixedVectorEncoder', {'mode': 'd860_wells', 'n_periods': 7, 'nr': 165, 'nc': 99,
                                         'nl': 4, 'rate_bounds': [1., 2000000.], 'spec_file': 'public_spec.json'}
        files['public_spec.json'] = {**public, 'min_rate_cfd': 1, 'max_rate_cfd': 999999.99,
                                     'max_entries_per_period': 500, 'fixed_ne_well': {'layers': [1, 2]}}
        doc = {'periods': [{'wells': [{'type': 'extraction', 'id': 2, 'rate_cfd': 100.}]}] * 7}
    else:
        raise AssertionError(tid)
    config = _NEW_CONFIGS[tid]
    assert name == config['name']
    return make(tmp_path, name, config['params'], files), doc


@pytest.mark.parametrize('tid', _NEW_IDS)
def test_db87_new_task_fixtures_standalone(tmp_path, tid):
    if tid in ('D660', 'D669', 'D790', 'D814'):
        pytest.importorskip('rdkit')
    enc, candidate = _new_fixture(tmp_path, tid)
    assert check(enc, candidate).values
    assert enc.canonicalize(json.loads(enc.canonicalize(candidate)[0])) == enc.canonicalize(candidate)
    assert sorted(enc.categorical_dims + enc.tanimoto_dims + enc.continuous_dims) == list(range(enc.dimension))
    if enc.continuous_groups:
        assert sorted(i for group in enc.continuous_groups for i in group) == list(enc.continuous_dims)
    if tid == 'D526':
        assert enc.canonicalize({'sequence': 'A' * 123}) is None


def _reference_root():
    explicit = os.environ.get('DB87_FIXTURE_ROOT') or os.environ.get('DB50_FIXTURE_ROOT')
    root = Path(explicit) if explicit else Path('/Aidata/shared/xingyulu/ldm-rl/cache/hf_db87_97314680/final/tasks')
    if not root.exists():
        if explicit:
            raise FileNotFoundError(f'fixture root does not exist: {root}')
        return None
    if (root / 'final/tasks').is_dir():
        root = root / 'final/tasks'
    return root


def test_fixture_id_coverage():
    assert len(_DB50_IDS) == 50
    assert len(_NEW_IDS) == 37
    assert len(set(_DB50_IDS + _NEW_IDS)) == 87


@pytest.mark.parametrize('tid', _DB50_IDS + _NEW_IDS)
def test_db87_real_reference_candidates(tmp_path, tid):
    root = _reference_root()
    if root is None:
        pytest.skip('DB87 fixture cache unavailable')
    legacy = (root / 'db50').is_dir() and (root / 'baselines').is_dir()
    if legacy and tid in _NEW_IDS:
        pytest.skip('legacy DB50 fixture bundle has no references for new DB87 tasks')
    import yaml

    path = _CONFIG_ROOT / tid / 'case.yaml'
    config = yaml.safe_load(path.read_text())
    enc = make_encoder(SimpleNamespace(root=path.parent, case_id=tid, bo=config['bo']))
    if type(enc).__name__ == 'MolecularSMILESEncoder':
        pytest.importorskip('rdkit')
    for label in (('baseline',) if legacy else ('baseline', 'incumbent')):
        path = root / tid / 'tests/_verifier_refs' / f'{label}.json'
        if not path.exists() and label == 'baseline' and (root / 'baselines').is_dir():
            path = root / 'baselines' / f'{tid}.json'
        candidate = json.loads(path.read_text())
        canonical = enc.canonicalize(candidate)
        assert canonical is not None, f'{tid} {label} rejected'
        vec = encode(enc, candidate)
        assert vec.metadata['representable'], f'{tid} {label} not representable'
        assert len(vec.values) == enc.dimension and np.isfinite(vec.values).all()
        assert enc.canonicalize(canonical[0]) == canonical, f'{tid} {label} canonical form is not stable'


def test_domain_checks_raw_and_canonical_byte_limits():
    from ldm_rl.cases.db.domain import DiscoveryBenchDomain

    class Encoder:
        def __init__(self):
            self.calls = 0
            self.data = b'{}'

        def canonicalize(self, raw):
            self.calls += 1
            return self.data, 'key'

    encoder = Encoder()
    domain = DiscoveryBenchDomain(SimpleNamespace(candidate={'max_bytes': 8}), encoder)
    for payload in ('{}' + ' ' * 8, b'{}' + b' ' * 8, bytearray(b'{}' + b' ' * 8), {'data': 'long'}):
        assert domain.admit(SimpleNamespace(payload=payload, source='test')).reason == 'invalid_candidate'
    assert encoder.calls == 0
    encoder.data = b'{' + b' ' * 8 + b'}'
    assert domain.admit(SimpleNamespace(payload='{}', source='test')).reason == 'invalid_candidate'
    assert encoder.calls == 1



def test_db87_equivalence_and_admission_regressions(tmp_path):
    from ldm_rl.cases.adapter import CaseAdapter
    from ldm_rl.cases.config import load_case

    # 1. D789: [1, 3, 0..] and [0.1, 0.3, 0..] must canonicalize identically without ULP drift.
    d789 = make_encoder(load_case('D789'))
    c1 = d789.canonicalize({'fourier_coeffs': [1.0, 3.0] + [0.0] * 93})
    c2 = d789.canonicalize({'fourier_coeffs': [0.1, 0.3] + [0.0] * 93})
    assert c1 is not None and c1 == c2

    # 2. D860: single-layer existing well E-2 with/without matching layer_rates_cfd canonicalizes identically.
    d860_case = load_case('D860')
    d860 = make_encoder(d860_case)
    base_spec = json.loads((d860_case.root / 'public/public_spec.json').read_text(encoding='utf-8'))
    cand_a = json.loads(json.dumps(base_spec['baseline_candidate']))
    cand_b = json.loads(json.dumps(base_spec['baseline_candidate']))
    e2 = next(w for w in cand_b['periods'][0]['wells'] if w['type'] == 'extraction' and w['id'] == 2)
    e2['layer_rates_cfd'] = [e2['rate_cfd']]
    assert d860.canonicalize(cand_a) == d860.canonicalize(cand_b)
    # One-cent discrepancy between rate_cfd and single-layer layer_rates_cfd uses layer_rates_cfd[0].
    cand_c = json.loads(json.dumps(base_spec['baseline_candidate']))
    e2c = next(w for w in cand_c['periods'][0]['wells'] if w['type'] == 'extraction' and w['id'] == 2)
    e2c['layer_rates_cfd'] = [e2c['rate_cfd']]
    e2c['rate_cfd'] = round(e2c['rate_cfd'] - 0.01, 2)
    assert d860.canonicalize(cand_a) == d860.canonicalize(cand_c)
    # Single-layer rate_cfd=1.0 with layer_rates_cfd=[0.99] remains representable on re-encode.
    cand_d = json.loads(json.dumps(base_spec['baseline_candidate']))
    cand_d['periods'][0]['wells'].append({'type': 'extraction', 'id': 1, 'rate_cfd': 1.0, 'layer_rates_cfd': [0.99]})
    d860_adapter = CaseAdapter(d860_case)
    p860 = tmp_path / 'd860_099.json'
    p860.write_text(json.dumps(cand_d), encoding='utf-8')
    res860 = d860_adapter.admit([p860], [])[0]
    assert res860['reason'] is None and res860['canonical_id'] is not None

    # 3. D813: dx=0 and exact POSCAR period 31.859561054101164 (and atom x + lx) canonicalize identically.
    d813_case = load_case('D813')
    d813 = make_encoder(d813_case)
    d813_spec = json.loads((d813_case.root / 'public/public_spec.json').read_text(encoding='utf-8'))
    gb0 = json.loads(json.dumps(d813_spec['baseline_candidate']))
    gb0['dx'] = 0.0
    gb1 = json.loads(json.dumps(gb0))
    gb1['dx'] = 31.859561054101164
    gb1['core_atoms'][0][0] = gb1['core_atoms'][0][0] + 31.859561054101164
    assert d813.canonicalize(gb0) == d813.canonicalize(gb1)

    # 3b. D218: >8192 raw bytes rejected even when compacted JSON is small.
    d218_case = load_case('D218')
    d218_adapter = CaseAdapter(d218_case)
    d218_cand = {
        k: {'damping': 2.74, 'stiffness': -32.31, 'filters': []}
        for k in ('ISS1', 'ISS2', 'ISS3')
    }
    p218 = tmp_path / 'd218_big.json'
    raw218 = json.dumps(d218_cand)
    p218.write_bytes(raw218.encode('utf-8') + b' ' * (8193 - len(raw218)))
    assert d218_adapter.admit([p218], [])[0]['reason'] == 'invalid_candidate_file'

    # 3c. D790 fake_campaign preserves syn-sesquinorbornene core across multiple indices.
    from ldm_rl.testing.fake_campaign import synthetic_db_candidate

    d790_case = load_case('D790')
    seen790 = {synthetic_db_candidate(d790_case, i)['smiles'] for i in range(6)}
    assert len(seen790) == 6 and all('C=C1C23C4CCC(C4)C12C1C=CC3C1(N)C' in s for s in seen790)

    # 4. D866: LAFR=0.99999 is admitted and re-encodes as representable (no .0000 lower-bound rejection).
    d866_case = load_case('D866')
    d866_adapter = CaseAdapter(d866_case)
    d866_spec = json.loads((d866_case.root / 'public/public_spec.json').read_text(encoding='utf-8'))
    cand866 = json.loads(json.dumps(d866_spec['baseline_candidate']))
    cand866['params']['LAFR'] = 0.99999
    p866 = tmp_path / 'd866.json'
    p866.write_text(json.dumps(cand866), encoding='utf-8')
    res866 = d866_adapter.admit([p866], [])[0]
    assert res866['reason'] is None and res866['canonical_id'] is not None

    # 5. D018 CRLF raw byte limit check via CaseAdapter.admit (>8192 bytes rejected despite universal newlines).
    d018_case = load_case('D018')
    d018_adapter = CaseAdapter(d018_case)
    d018_spec = json.loads((d018_case.root / 'public/public_spec.json').read_text(encoding='utf-8'))
    raw_d018 = json.dumps(d018_spec['starter_baseline_candidate'], separators=(',', ':')).encode('utf-8')
    padded_crlf = tmp_path / 'd018_crlf.json'
    padded_crlf.write_bytes(raw_d018 + b'\r\n' * 4000)
    assert padded_crlf.stat().st_size > 8192
    assert d018_adapter.admit([padded_crlf], [])[0]['reason'] == 'invalid_candidate_file'

    # 6. D862 65,537B rejected and D777 300,000B admitted (upstream raw byte parity).
    d862_case = load_case('D862')
    d862_adapter = CaseAdapter(d862_case)
    d862_spec = json.loads((d862_case.root / 'public/public_spec.json').read_text(encoding='utf-8'))
    raw_d862 = json.dumps(d862_spec['baseline_candidate'], separators=(',', ':')).encode('utf-8')
    p862 = tmp_path / 'd862_over.json'
    p862.write_bytes(raw_d862 + b' ' * (65537 - len(raw_d862)))
    assert d862_adapter.admit([p862], [])[0]['reason'] == 'invalid_candidate_file'

    d777_case = load_case('D777')
    d777_adapter = CaseAdapter(d777_case)
    d777_spec = json.loads((d777_case.root / 'public/public_spec.json').read_text(encoding='utf-8'))
    raw_d777 = json.dumps(d777_spec['baseline_candidate'], separators=(',', ':')).encode('utf-8')
    p777 = tmp_path / 'd777_300k.json'
    p777.write_bytes(raw_d777 + b' ' * (300000 - len(raw_d777)))
    assert d777_adapter.admit([p777], [])[0]['reason'] is None


def test_d790_trailing_whitespace_smiles_admitted():
    from ldm_rl.cases.config import load_case

    pytest.importorskip('rdkit')
    d790_case = load_case('D790')
    d790 = make_encoder(d790_case)
    d790_spec = json.loads((d790_case.root / 'public/public_spec.json').read_text(encoding='utf-8'))
    smi = d790_spec['baseline_smiles']
    assert d790.canonicalize({'smiles': smi}) == d790.canonicalize({'smiles': f' {smi} '})
