import itertools
import json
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


def test_real_baselines_when_fixture_supplied():
    fixture = os.environ.get('DB50_FIXTURE_ROOT')
    if not fixture:
        pytest.skip('DB50_FIXTURE_ROOT not supplied')
    import yaml

    root = Path(fixture)
    cases = sorted((root / 'db50').glob('D*/case.yaml'))
    assert len(cases) == 50
    errors = []
    for config_path in cases:
        try:
            doc = yaml.safe_load(config_path.read_text())
            case = SimpleNamespace(root=config_path.parent, case_id=doc['case_id'], bo=doc['bo'])
            enc = make_encoder(case)
            candidate = json.loads((root / 'baselines' / f'{config_path.parent.name}.json').read_text())
            result = encode(enc, candidate)
            assert result.metadata['representable']
            assert len(result.values) == enc.dimension
            assert np.isfinite(result.values).all()
            assert enc.canonicalize(candidate) is not None
            changed = perturb(enc, candidate)
            assert enc.canonicalize(changed) != enc.canonicalize(candidate)
            assert encode(enc, changed).metadata['representable']
        except Exception as exc:  # noqa: BLE001 - report all case failures in one remote run
            errors.append(f'{config_path.parent.name}: {type(exc).__name__}: {exc}')
    assert not errors, '\n'.join(errors)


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
