"""Fixed-dimensional Discovery-Bench candidate representations."""

import csv
import hashlib
import itertools
import json
import math
import re
from decimal import Decimal
from pathlib import Path

import numpy as np
from ldm_tts.contracts import SurrogateSpaceSpec
from ldm_tts.optimization.records import SurrogateVector

from ldm_rl.cases.d609.plugin import (
    _D609_AA_INDEX,
    _D609_BLOSUM62,
    _D609_HYDROPHOBIC,
    _D609_KYTE_DOOLITTLE,
    D609_AMINO_ACIDS,
)


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _constant(value):
    raise ValueError(f"invalid JSON constant {value}")


def _json(raw):
    if isinstance(raw, (str, bytes, bytearray)):
        doc = json.loads(raw, object_pairs_hook=_pairs, parse_constant=_constant, parse_float=Decimal)
    else:
        doc = raw
        if isinstance(doc, dict):
            json.dumps(doc, allow_nan=False)
    if not isinstance(doc, dict):
        raise ValueError("candidate must be an object")
    return doc


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError("expected finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("expected finite number")
    return 0.0 if number == 0 else number


def _exact_int(value):
    if isinstance(value, bool):
        raise ValueError("expected integer")
    if isinstance(value, int):
        return value
    if isinstance(value, Decimal):
        if not value.is_finite() or value != value.to_integral_value():
            raise ValueError("expected exact integer")
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError("expected exact integer")
        return int(value)
    raise ValueError("expected integer")


def _strict_int(value):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("expected JSON integer")
    return value


def _float_fields(value):
    """Normalize real-valued candidate fields without changing their shape."""
    if isinstance(value, dict):
        return {key: _float_fields(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_float_fields(item) for item in value]
    if isinstance(value, (int, float, Decimal)) and not isinstance(value, bool):
        number = _number(value)
        return 0.0 if number == 0 else number
    return value


def _vector(value, length, shape=None):
    array = np.asarray(value, dtype=object)
    if shape is not None and array.shape != tuple(shape):
        raise ValueError("wrong shape")
    if shape is None and array.shape != (length,):
        raise ValueError("wrong length")
    result = [_number(v) for v in array.flat]
    if len(result) != length:
        raise ValueError("wrong length")
    return result


def _read(root, name):
    return json.loads((Path(root) / 'public' / name).read_text(encoding='utf-8-sig'))


def _require_keys(doc, keys):
    if set(doc) != set(keys):
        raise ValueError("unexpected candidate fields")


class BaseDBEncoder:
    candidate_format = 'json'
    categorical_dims = ()
    tanimoto_dims = ()
    continuous_dims = ()
    continuous_groups = ()

    def __init__(self, case, params, version):
        self.root = case.root
        self.params = params
        self.version = version

    def _dims(self, cat=0, tan=0, cont=0, groups=()):
        self.categorical_dims = tuple(range(cat))
        self.tanimoto_dims = tuple(range(cat, cat + tan))
        self.continuous_dims = tuple(range(cat + tan, cat + tan + cont))
        self.continuous_groups = tuple(tuple(g) for g in groups)
        self.dimension = cat + tan + cont

    def describe(self):
        return SurrogateSpaceSpec(kind='vector', representation='DB50 features', dimension_policy='fixed',
                                  dimension=self.dimension, encoder=type(self).__name__, version=self.version)

    def canonicalize(self, raw):
        try:
            doc, values = self._transform(_json(raw))
            if len(values) != self.dimension or not np.isfinite(values).all():
                raise ValueError("invalid feature vector")
            data = json.dumps(doc, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
            return data, hashlib.sha256(data).hexdigest()
        except (ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError):
            return None

    def encode(self, candidate):
        try:
            doc = _json(candidate.payload)
            _, values = self._transform(doc)
            if len(values) != self.dimension or not np.isfinite(values).all():
                raise ValueError("invalid feature vector")
            return SurrogateVector(tuple(float(x) for x in values), self.version, candidate.candidate_id,
                                   {'representable': True})
        except (ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError):
            return SurrogateVector((), self.version, candidate.candidate_id, {'representable': False})


class ContinuousVectorEncoder(BaseDBEncoder):
    def __init__(self, case, params, version):
        super().__init__(case, params, version)
        p, mode = params, params['mode']
        groups = p.get('groups', [])
        if mode == 'flat_list':
            dimension = p['length']
        elif mode == 'concat_lists':
            dimension = sum(f['length'] for f in p['fields'])
            if p.get('group_by_field'):
                groups, offset = [], 0
                for f in p['fields']:
                    groups.append(list(range(offset, offset + f['length'])))
                    offset += f['length']
        elif mode == 'nested_dict_keys':
            dimension = len(p['outer_keys']) * len(p['inner_keys'])
            if p.get('group_by_inner'):
                groups = [list(range(i, dimension, len(p['inner_keys']))) for i in range(len(p['inner_keys']))]
        elif mode == 'd218_iss':
            dimension = len(p['outer_keys']) * (len(p['scalar_keys']) + 1)
        elif mode == 'fourier_2d':
            dimension = 1 + 2 * p['m_max'] * (2 * p['n_max'] + 1)
        else:
            raise ValueError(f'unknown continuous mode {mode!r}')
        self.bounds = _read(self.root, p['bounds_file']) if p.get('bounds_file') else None
        self._dims(cont=dimension, groups=groups)

    def _transform(self, doc):
        p, mode = self.params, self.params['mode']
        if mode == 'flat_list':
            _require_keys(doc, [p['key']])
            values = _vector(doc[p['key']], p['length'], p.get('shape'))
            for i in p.get('log_dims', []):
                values[i] = math.log10(values[i])
            if self.bounds:
                lb, ub = self.bounds['lb'], self.bounds['ub']
                values = [(v - lb[i]) / (ub[i] - lb[i]) for i, v in enumerate(values)]
        elif mode == 'concat_lists':
            _require_keys(doc, [f['key'] for f in p['fields']])
            values = []
            for f in p['fields']:
                part = _vector(doc[f['key']], f['length'], f.get('shape'))
                values.extend([math.log10(v) for v in part] if f.get('log') else part)
        elif mode == 'nested_dict_keys':
            _require_keys(doc, [p['root_key']])
            obj = doc[p['root_key']]
            _require_keys(obj, p['outer_keys'])
            values = []
            for outer in p['outer_keys']:
                _require_keys(obj[outer], p['inner_keys'])
                for inner in p['inner_keys']:
                    v = _number(obj[outer][inner])
                    values.append(math.log10(v) if inner in p.get('log_inner_keys', []) else v)
        elif mode == 'd218_iss':
            _require_keys(doc, p['outer_keys'])
            core, summaries = [], []
            for key in p['outer_keys']:
                unit = doc[key]
                _require_keys(unit, p['scalar_keys'] + [p['filters_key']])
                core.extend(_number(unit[k]) for k in p['scalar_keys'])
                filters = unit[p['filters_key']]
                if not isinstance(filters, list) or len(filters) > 3:
                    raise ValueError('invalid filters')
                # Fixed summary preserves filter count and numeric parameter magnitude.
                def numbers(item):
                    if isinstance(item, dict):
                        return sum((numbers(v) for v in item.values()), [])
                    if isinstance(item, list):
                        return sum((numbers(v) for v in item), [])
                    if isinstance(item, (int, float, Decimal)) and not isinstance(item, bool):
                        return [_number(item)]
                    return []
                summaries.append(float(len(filters)) + sum(abs(v) for v in numbers(filters)))
            values = core + summaries
        else:
            _require_keys(doc, [p['nfp_key'], p['r_key'], p['z_key']])
            nfp = _strict_int(doc[p['nfp_key']])
            if nfp not in p['allowed_nfp']:
                raise ValueError('invalid field periods')
            normalized = {p['nfp_key']: nfp}
            values = [nfp]
            matrices = [np.asarray(doc[key], dtype=object) for key in (p['r_key'], p['z_key'])]
            if (any(matrix.ndim != 2 for matrix in matrices) or matrices[0].shape != matrices[1].shape):
                raise ValueError('Fourier matrices must have the same two-dimensional shape')
            m, width = matrices[0].shape
            if not 2 <= m <= p['m_max'] or width % 2 != 1 or not 1 <= width // 2 <= p['n_max']:
                raise ValueError('Fourier shape outside allowed range')
            for key, matrix in zip((p['r_key'], p['z_key']), matrices, strict=True):
                m, width = matrix.shape
                n = width // 2
                result = np.zeros((p['m_max'], 2 * p['n_max'] + 1))
                for i in range(m):
                    for j in range(width):
                        v = _number(matrix[i, j])
                        col = p['n_max'] + j - n
                        if i < p['m_max'] and 0 <= col < result.shape[1]:
                            result[i, col] = v
                        elif v != 0:
                            raise ValueError('nonzero Fourier coefficient outside canonical box')
                normalized[key] = _float_fields(result.tolist())
                values.extend(result.ravel())
            return normalized, values
        return _float_fields(doc), values


class MixedVectorEncoder(BaseDBEncoder):
    def __init__(self, case, params, version):
        super().__init__(case, params, version)
        p, mode = params, params['mode']
        if mode == 'd049_layers':
            self._dims(cat=p['max_layers'], cont=p['max_layers'] + 2 + len(p['materials']))
        elif mode == 'd830_acopf':
            self._dims(cat=sum(f['length'] for f in p['discrete_fields']),
                       cont=sum(f['length'] for f in p['continuous_fields']))
        elif mode == 'd903_starts':
            source = _read(self.root, p['keys_source_file'])
            for key in p['keys_source_path']:
                source = source[key]
            self.keys = sorted(source)
            self._dims(cont=len(self.keys) + 4)
        elif mode == 'd916_hospital':
            self._dims(cat=p['n_patients'] * 3, cont=35)
        else:
            raise ValueError(f'unknown mixed mode {mode!r}')

    def _transform(self, doc):
        p, mode = self.params, self.params['mode']
        if mode == 'd049_layers':
            _require_keys(doc, [p['key']])
            layers = doc[p['key']]
            if not isinstance(layers, list) or not 1 <= len(layers) <= p['max_layers']:
                raise ValueError('invalid layers')
            cats, thickness, totals = [], [], [0.] * len(p['materials'])
            for layer in layers:
                _require_keys(layer, ['material', 'thickness_nm'])
                idx = p['materials'].index(layer['material'])
                value = _number(layer['thickness_nm'])
                if value <= 0:
                    raise ValueError('invalid thickness')
                cats.append(idx + 1)
                thickness.append(value)
                totals[idx] += value
            values = cats + [0] * (p['max_layers'] - len(cats))
            values += thickness + [0.] * (p['max_layers'] - len(thickness))
            values += [len(layers), sum(thickness)] + totals
            doc = {p['key']: [{'material': layer['material'], 'thickness_nm': value}
                              for layer, value in zip(layers, thickness, strict=True)]}
        elif mode == 'd830_acopf':
            _require_keys(doc, [f['key'] for f in p['continuous_fields'] + p['discrete_fields']])
            cats, cont, normalized = [], [], {}
            for f in p['discrete_fields']:
                raw_disc = doc[f['key']]
                if not isinstance(raw_disc, list) or len(raw_disc) != f['length']:
                    raise ValueError('invalid discrete field')
                disc_vals = [_strict_int(v) for v in raw_disc]
                cats += disc_vals
                normalized[f['key']] = disc_vals
            for f in p['continuous_fields']:
                obj = doc[f['key']]
                cont += [_number(obj)] if f['length'] == 1 else _vector(obj, f['length'])
                normalized[f['key']] = _float_fields(obj)
            doc = normalized
            values = cats + cont
        elif mode == 'd903_starts':
            _require_keys(doc, [p['key']])
            starts = doc[p['key']]
            _require_keys(starts, self.keys)
            norm_starts = {k: _exact_int(starts[k]) for k in self.keys}
            values = [norm_starts[k] for k in self.keys]
            values += [min(values), max(values), float(np.mean(values)), float(np.std(values))]
            doc = {p['key']: norm_starts}
        else:
            _require_keys(doc, [p['admissions_key'], p['staff_key']])
            admissions = doc[p['admissions_key']]
            raw_staff = doc[p['staff_key']]
            staff = np.asarray(raw_staff, dtype=object)
            if (not isinstance(admissions, list) or len(admissions) != p['n_patients']
                    or not isinstance(raw_staff, list)
                    or staff.shape != (p['n_staff'], p['n_shifts'])):
                raise ValueError('invalid hospital shape')
            cats, admission_days, norm_admissions = [], [], []
            for row in admissions:
                if row is None:
                    cats.extend([-1, -1, -1])
                    norm_admissions.append(None)
                elif isinstance(row, list) and len(row) == 3:
                    codes = [_exact_int(x) for x in row]
                    if any(x < 0 for x in codes):
                        raise ValueError('negative hospital code')
                    cats.extend(codes)
                    admission_days.append(codes[0])
                    norm_admissions.append(codes)
                else:
                    raise ValueError('invalid admission')
            norm_staff = []
            staff_ids = []
            for row in raw_staff:
                if not isinstance(row, list) or len(row) != p['n_shifts']:
                    raise ValueError('invalid staff row')
                norm_row = []
                for x in row:
                    if x is None:
                        norm_row.append(None)
                    else:
                        code = _exact_int(x)
                        if code < 0:
                            raise ValueError('negative hospital code')
                        staff_ids.append(code)
                        norm_row.append(code)
                norm_staff.append(norm_row)
            # Fixed 14 admission-day bins, 13 staff assignment bins and 8 load summaries.
            days = np.bincount(np.clip(np.array(admission_days, dtype=int), 0, 13), minlength=14)
            assignments = np.bincount(np.clip(np.array(staff_ids, dtype=int), 0, 12), minlength=13)
            row_load = np.array([sum(v is not None for v in row) for row in norm_staff], dtype=float)
            loads = [float(np.mean(row_load)), float(np.std(row_load)), float(np.min(row_load)),
                     float(np.max(row_load)), float(np.mean(assignments)), float(np.std(assignments)),
                     float(np.min(assignments)), float(np.max(assignments))]
            values = cats + days.tolist() + assignments.tolist() + loads
            doc = {p['admissions_key']: norm_admissions, p['staff_key']: norm_staff}
        return doc, values


def _chem():
    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import QED, Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors
    except ImportError as exc:
        raise ImportError('MolecularSMILESEncoder requires rdkit') from exc
    return Chem, DataStructs, Descriptors, Lipinski, QED, rdMolDescriptors, rdFingerprintGenerator


class MolecularSMILESEncoder(BaseDBEncoder):
    def __init__(self, case, params, version):
        super().__init__(case, params, version)
        mode = params['mode']
        if mode not in ('single', 'smiles_process', 'binary_mixture'):
            raise ValueError(f'unknown molecular mode {mode!r}')
        extra = 12 if mode == 'binary_mixture' else 0
        extra += len(params.get('process_keys', []))
        bits = params.get('fp_bits', 512)
        desc_dims = 24 if mode == 'binary_mixture' else 12
        process_dims = len(params.get('process_keys', []))
        groups = (tuple(range(bits, bits + desc_dims)),
                  tuple(range(bits + desc_dims, bits + desc_dims + process_dims))) if process_dims else ()
        self._dims(tan=bits, cont=12 + extra, groups=groups)

    def _molecule(self, smiles):
        if not isinstance(smiles, str) or any(char.isspace() for char in smiles):
            raise ValueError('SMILES must be a string without whitespace')
        Chem, DataStructs, Descriptors, Lipinski, QED, rd, generator = _chem()
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or not mol.GetNumAtoms():
            raise ValueError('invalid SMILES')
        canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        fpgen = generator.GetMorganGenerator(radius=self.params.get('fp_radius', 2),
                                             fpSize=self.params.get('fp_bits', 512))
        fp = np.zeros(self.params.get('fp_bits', 512), dtype=float)
        DataStructs.ConvertToNumpyArray(fpgen.GetFingerprint(mol), fp)
        desc = np.array([Descriptors.MolWt(mol), Descriptors.MolLogP(mol), rd.CalcTPSA(mol),
                         Lipinski.NumHDonors(mol), Lipinski.NumHAcceptors(mol), Lipinski.NumRotatableBonds(mol),
                         rd.CalcNumAromaticRings(mol), QED.qed(mol), rd.CalcFractionCSP3(mol),
                         Lipinski.HeavyAtomCount(mol), rd.CalcNumRings(mol), Descriptors.BertzCT(mol)])
        return canonical, fp, desc

    def _transform(self, doc):
        p, mode = self.params, self.params['mode']
        keys = p.get('process_keys', [])
        if mode != 'binary_mixture':
            _require_keys(doc, [p['smiles_key']] + keys)
            smiles, fp, desc = self._molecule(doc[p['smiles_key']])
            normalized = {p['smiles_key']: smiles, **{k: _number(doc[k]) for k in keys}}
            return normalized, np.concatenate((fp, desc, [normalized[k] for k in keys]))
        pair_key, fraction_key = p['smiles_pair_key'], p['mole_fraction_key']
        _require_keys(doc, [pair_key] + keys + ([] if fraction_key in keys else [fraction_key]))
        pair = doc[pair_key]
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError('expected two molecules')
        s1, fp1, d1 = self._molecule(pair[0])
        s2, fp2, d2 = self._molecule(pair[1])
        fraction = Decimal(str(_number(doc[fraction_key])))
        if not 0 <= fraction <= 1:
            raise ValueError('invalid mole fraction')
        if s1 > s2 or (s1 == s2 and fraction < Decimal('0.5')):
            s1, s2, fp1, fp2, d1, d2 = s2, s1, fp2, fp1, d2, d1
            fraction = Decimal(1) - fraction
        x = float(fraction)
        normalized = {pair_key: [s1, s2], **{k: _number(doc[k]) for k in keys}}
        normalized[fraction_key] = x
        values = np.concatenate((x * fp1 + (1 - x) * fp2, x * d1 + (1 - x) * d2,
                                 np.abs(d1 - d2), [normalized[k] for k in keys]))
        return normalized, values


_RNA = 'ACGU'
_KMERS = {n: tuple(''.join(x) for x in itertools.product(_RNA, repeat=n)) for n in (1, 2, 3)}


def _frequencies(seq, n):
    counts = dict.fromkeys(_KMERS[n], 0)
    for i in range(len(seq) - n + 1):
        counts[seq[i:i + n]] += 1
    denom = max(len(seq) - n + 1, 1)
    return [counts[k] / denom for k in _KMERS[n]]


def _homopolymer(seq):
    return max((len(m.group()) for m in re.finditer(r'(.)\1*', seq)), default=0)


class RNASequenceEncoder(BaseDBEncoder):
    def __init__(self, case, params, version):
        super().__init__(case, params, version)
        mode = params['mode']
        if mode == 'nucleotide':
            self._dims(cat=params['length'], cont=88)
            self.structure = None
            if params.get('structure_file'):
                self.structure = _read(self.root, params['structure_file'])[params['structure_key']]
        elif mode == 'synonymous_codon':
            if params['length'] % 3:
                raise ValueError('codon sequence length must be divisible by three')
            self._dims(cat=params['length'] // 3, cont=24)
            self.usage = {}
            with (Path(self.root) / 'public' / params['codon_usage_file']).open(encoding='utf-8-sig', newline='') as f:
                for row in csv.reader(f):
                    if len(row) == 3 and len(row[0]) == 3 and set(row[0]) <= set(_RNA):
                        self.usage[row[0]] = (row[1], float(row[2]))
            self.maximum = {aa: max(freq for _, (a, freq) in self.usage.items() if a == aa)
                            for aa, _ in self.usage.values()}
        else:
            raise ValueError(f'unknown RNA mode {mode!r}')

    def _transform(self, doc):
        p = self.params
        _require_keys(doc, [p['seq_key']])
        seq = doc[p['seq_key']]
        if isinstance(seq, str) and p['mode'] == 'synonymous_codon':
            seq = seq.strip().upper()
            doc = {p['seq_key']: seq}
        if not isinstance(seq, str) or len(seq) != p['length'] or not set(seq) <= set(_RNA):
            raise ValueError('invalid RNA sequence')
        gc = (seq.count('G') + seq.count('C')) / len(seq)
        if p['mode'] == 'nucleotide':
            cat = [_RNA.index(c) for c in seq]
            valid, invalid, stack = 0, 0, []
            if self.structure is not None:
                if len(self.structure) != len(seq):
                    raise ValueError('structure length mismatch')
                for i, ch in enumerate(self.structure):
                    if ch == '(':
                        stack.append(i)
                    elif ch == ')':
                        if not stack:
                            raise ValueError('unbalanced structure')
                        pair = seq[stack.pop()] + seq[i]
                        if pair in ('AU', 'UA', 'GC', 'CG', 'GU', 'UG'):
                            valid += 1
                        else:
                            invalid += 1
                if stack:
                    raise ValueError('unbalanced structure')
            denom = max(valid + invalid, 1)
            values = cat + _frequencies(seq, 1) + _frequencies(seq, 2) + _frequencies(seq, 3)
            values += [gc, _homopolymer(seq), valid / denom, invalid / denom]
        else:
            codons = [seq[i:i + 3] for i in range(0, len(seq), 3)]
            cat = [_KMERS[3].index(c) for c in codons]
            gc3 = sum(c[2] in 'GC' for c in codons) / len(codons)
            ratios = [self.usage[c][1] / self.maximum[self.usage[c][0]] for c in codons]
            cai = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
            values = cat + _frequencies(seq, 1) + _frequencies(seq, 2) + [gc, gc3, _homopolymer(seq), cai]
        return doc, values


class ProteinSequenceEncoder(BaseDBEncoder):
    def __init__(self, case, params, version):
        super().__init__(case, params, version)
        self._dims(cat=params['length'], cont=params['length'] * 20 + 5)

    def _transform(self, doc):
        p = self.params
        _require_keys(doc, [p['seq_key']])
        seq = doc[p['seq_key']]
        if not isinstance(seq, str) or len(seq) != p['length'] or any(c not in D609_AMINO_ACIDS for c in seq):
            raise ValueError('invalid protein sequence')
        indices = [_D609_AA_INDEX[c] for c in seq]
        profile = [v for idx in indices for v in _D609_BLOSUM62[idx]]
        descriptors = [sum(seq.count(a) for a in 'KR') - sum(seq.count(a) for a in 'DE'),
                       sum(_D609_KYTE_DOOLITTLE[a] for a in seq) / len(seq),
                       sum(seq.count(a) for a in 'FWY'),
                       max((len(x) for x in re.findall(f'[{_D609_HYDROPHOBIC}]+', seq)), default=0),
                       sum(seq.count(a) for a in _D609_HYDROPHOBIC) / len(seq)]
        return doc, indices + profile + descriptors


class DiscreteSubsetEncoder(BaseDBEncoder):
    def __init__(self, case, params, version):
        super().__init__(case, params, version)
        p, mode = params, params['mode']
        if mode == 'unsigned_ids':
            start = p.get('id_start', 0)
            self.vocab = list(range(start, start + p['universe_size']))
        elif mode in ('unsigned_names', 'signed_regulation'):
            vocab = _read(self.root, p['vocab_file'])[p['vocab_key']]
            self.vocab = [x['id'] if isinstance(x, dict) else x for x in vocab]
        else:
            raise ValueError(f'unknown subset mode {mode!r}')
        if len(set(self.vocab)) != len(self.vocab):
            raise ValueError('duplicate vocabulary entries')
        self.index = {value: i for i, value in enumerate(self.vocab)}
        self._dims(tan=len(self.vocab) * (3 if mode == 'signed_regulation' else 1),
                   cont=4 if mode == 'signed_regulation' else 0)

    def _transform(self, doc):
        p, mode = self.params, self.params['mode']
        keys = [p['ko_key'], p['up_key'], p['down_key']] if mode == 'signed_regulation' else [p['key']]
        _require_keys(doc, keys)
        values, normalized, seen, counts = [], {}, set(), []
        for key in keys:
            items = doc[key]
            if not isinstance(items, list):
                raise ValueError('invalid subset')
            if mode == 'unsigned_ids':
                items = [_exact_int(x) for x in items]
            if len(items) != len(set(items)):
                raise ValueError('invalid subset')
            if any(x not in self.index for x in items) or seen.intersection(items):
                raise ValueError('unknown or repeated subset item')
            seen.update(items)
            counts.append(len(items))
            normalized[key] = sorted(items)
            arr = [0.] * len(self.vocab)
            for item in items:
                arr[self.index[item]] = 1.
            values += arr
        if mode == 'signed_regulation':
            if not 1 <= sum(counts) <= p['max_total']:
                raise ValueError('invalid number of interventions')
            values += counts + [sum(counts)]
        elif not p.get('min_count', 0) <= counts[0] <= p.get('max_count', len(self.vocab)):
            raise ValueError('invalid subset size')
        return normalized, values


class BinaryStructureEncoder(BaseDBEncoder):
    def __init__(self, case, params, version):
        super().__init__(case, params, version)
        if params['mode'] == 'pump_bitstrings':
            n = len(params['keys'])
            self._dims(tan=n * params['bits_per_key'], cont=2 * n)
        elif params['mode'] == 'photonics_grid':
            self._dims(tan=params['block_grid'] ** 2, cont=16)
        else:
            raise ValueError('unknown binary structure mode')

    def _transform(self, doc):
        p = self.params
        if p['mode'] == 'pump_bitstrings':
            _require_keys(doc, p['keys'])
            bits, duty, switches = [], [], []
            for key in p['keys']:
                s = doc[key]
                if not isinstance(s, str) or len(s) != p['bits_per_key'] or set(s) - {'0', '1'}:
                    raise ValueError('invalid pump schedule')
                bits.extend(int(x) for x in s)
                duty.append(s.count('1') / len(s))
                switches.append(sum(a != b for a, b in zip(s, s[1:])))
            return doc, bits + duty + switches
        h, w, blocks = p['height'], p['width'], p['block_grid']
        if set(doc) == {p['grid_key']}:
            grid = np.asarray(doc[p['grid_key']], dtype=object)
            if grid.shape != (h, w) or any(type(x) is not int or x not in (0, 1) for x in grid.flat):
                raise ValueError('invalid grid')
            grid = grid.astype(float)
        elif set(doc) == {p['bands_key']}:
            rows = []
            for band in doc[p['bands_key']]:
                if not isinstance(band, list) or len(band) != 3:
                    raise ValueError('invalid band')
                height, start, runs = band
                height, start = _strict_int(height), _strict_int(start)
                if height <= 0 or start not in (0, 1) or not isinstance(runs, list):
                    raise ValueError('invalid band')
                row, bit = [], start
                for run in runs:
                    run = _strict_int(run)
                    if run <= 0:
                        raise ValueError('invalid run')
                    row.extend([bit] * run)
                    bit = 1 - bit
                if len(row) != w:
                    raise ValueError('invalid band width')
                rows.extend([row] * height)
            if len(rows) != h:
                raise ValueError('invalid band height')
            grid = np.asarray(rows, dtype=float)
        else:
            raise ValueError('expected grid or bands')
        if h % blocks or w % blocks:
            raise ValueError('grid must divide evenly into blocks')
        density = grid.reshape(blocks, h // blocks, blocks, w // blocks).mean(axis=(1, 3)).ravel()
        fft = np.abs(np.fft.rfft2(grid)) ** 2 / (h * w) ** 2
        # Thirteen low-frequency energies plus occupancy and boundary lengths.
        energy = [float(fft[i, j]) for i in range(3) for j in range(5) if (i, j) not in ((0, 0), (0, 1))]
        stats = [float(grid.mean()), float(np.abs(np.diff(grid, axis=0)).sum()),
                 float(np.abs(np.diff(grid, axis=1)).sum())] + energy
        bands = []
        for row in grid.astype(int).tolist():
            runs = [len(list(group)) for _, group in itertools.groupby(row)]
            if bands and bands[-1][1:] == [row[0], runs]:
                bands[-1][0] += 1
            else:
                bands.append([1, row[0], runs])
        normalized = {p['bands_key']: bands}
        return normalized, density.tolist() + stats


class PermutationEncoder(BaseDBEncoder):
    def __init__(self, case, params, version):
        super().__init__(case, params, version)
        workloads = np.asarray(_read(self.root, params['workloads_file']), dtype=float)
        if workloads.shape != (params['length'], 4) or not np.isfinite(workloads).all():
            raise ValueError('invalid workload table')
        self.workloads = workloads.sum(axis=1)
        self._dims(cont=params['length'] + params['n_buckets'])

    def _transform(self, doc):
        p = self.params
        _require_keys(doc, [p['key']])
        order = doc[p['key']]
        if not isinstance(order, list):
            raise ValueError('invalid permutation')
        order = [_exact_int(x) for x in order]
        if sorted(order) != list(range(1, p['length'] + 1)):
            raise ValueError('invalid permutation')
        ranks = [0.] * p['length']
        for i, job in enumerate(order):
            ranks[job - 1] = i / max(p['length'] - 1, 1)
        cumulative = np.cumsum(self.workloads[np.asarray(order) - 1])
        positions = np.linspace(1, p['length'], p['n_buckets'], dtype=int) - 1
        curve = cumulative[positions] / cumulative[-1] if cumulative[-1] else np.zeros(p['n_buckets'])
        return {p['key']: order}, ranks + curve.tolist()


def make_encoder(case):
    config = case.bo['encoder']
    classes = {cls.__name__: cls for cls in (
        ContinuousVectorEncoder, MixedVectorEncoder, MolecularSMILESEncoder, RNASequenceEncoder,
        ProteinSequenceEncoder, DiscreteSubsetEncoder, BinaryStructureEncoder, PermutationEncoder,
    )}
    try:
        cls = classes[config['name']]
    except KeyError as exc:
        raise ValueError(f"unknown DB50 encoder {config.get('name')!r}") from exc
    return cls(case, config['params'], config['version'])
