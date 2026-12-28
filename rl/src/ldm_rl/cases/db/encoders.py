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


def _dssat5(value):
    if abs(value) < 1e-12:
        return 0.0
    if 0 < value < 1:
        return float(f'{value:.4f}'[1:][:5])
    for precision in (3, 2, 1, 0):
        formatted = f'{value:.{precision}f}'
        if len(formatted) <= 5:
            return float(formatted)
    return float(f' {value:5.1f}'[:6])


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
        return SurrogateSpaceSpec(kind='vector', representation='DB36 features', dimension_policy='fixed',
                                  dimension=self.dimension, encoder=type(self).__name__, version=self.version)

    def canonicalize(self, raw):
        try:
            limit = self.params.get('max_raw_bytes')
            if limit is not None:
                if isinstance(raw, str):
                    size = len(raw.encode('utf-8'))
                elif isinstance(raw, (bytes, bytearray)):
                    size = len(raw)
                else:
                    size = len(json.dumps(raw, allow_nan=False).encode('utf-8'))
                if size > limit:
                    raise ValueError('candidate exceeds raw byte limit')
            doc, values = self._transform(_json(raw))
            if len(values) != self.dimension or not np.isfinite(values).all():
                raise ValueError("invalid feature vector")
            data = json.dumps(doc, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
            return data, hashlib.sha256(data).hexdigest()
        except (ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError, UnicodeError):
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
            dimension = p['length'] + len(p.get('window_height_pairs', []))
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
            if p.get('group_by_mode_order'):
                width = 2 * p['n_max'] + 1
                groups = [[0], [], []]
                for matrix in range(2):
                    for m in range(p['m_max']):
                        groups[1 if m <= 3 else 2].extend(
                            range(1 + matrix * p['m_max'] * width + m * width,
                                  1 + matrix * p['m_max'] * width + (m + 1) * width))
        elif mode == 'flat_dict':
            dimension = len(p['param_names']) + (2 if p.get('derived_mode') == 'psa_physics' else 0)
            if any(p['bounds'][key][0] <= 0 for key in p.get('log_keys', [])):
                raise ValueError('log bounds must be positive')
        else:
            raise ValueError(f'unknown continuous mode {mode!r}')
        self.bounds = _read(self.root, p['bounds_file']) if p.get('bounds_file') else None
        self._dims(cont=dimension, groups=groups)

    def _transform(self, doc):
        p, mode = self.params, self.params['mode']
        if mode == 'flat_list':
            _require_keys(doc, [p['key']])
            values = _vector(doc[p['key']], p['length'], p.get('shape'))
            bounds = p.get('bounds')
            if bounds:
                bounds = [bounds] * len(values) if isinstance(bounds[0], (int, float)) else bounds
                if len(bounds) != len(values):
                    raise ValueError('wrong bounds length')
                tol = p.get('bound_tol', 0.0)
                if p.get('bounds_strict') and any(v < lo - tol or v > hi + tol
                                                  for v, (lo, hi) in zip(values, bounds, strict=True)):
                    raise ValueError('out of bounds')
            if p.get('scale_invariant_unit_max'):
                if math.hypot(*values) < 1e-6:
                    raise ValueError('zero vector')
                dec_vals = [Decimal(str(v)) for v in values]
                max_abs = max(abs(d) for d in dec_vals)
                values = [round(float(d / max_abs), 12) for d in dec_vals]
                values = [0.0 if v == 0 else v for v in values]
                doc = {p['key']: values}
            raw_values = values[:]
            for i in p.get('log_dims', []):
                values[i] = math.log10(values[i])
            if self.bounds:
                lb, ub = self.bounds['lb'], self.bounds['ub']
                values = [(v - lb[i]) / (ub[i] - lb[i]) for i, v in enumerate(values)]
            elif bounds and not p.get('scale_invariant_unit_max'):
                values = [(v - lo) / (hi - lo) for v, (lo, hi) in zip(values, bounds, strict=True)]
            values.extend(raw_values[hi] - raw_values[lo] for lo, hi in p.get('window_height_pairs', []))
        elif mode == 'concat_lists':
            _require_keys(doc, [f['key'] for f in p['fields']])
            values = []
            for f in p['fields']:
                part = ([_number(doc[f['key']])] if f.get('scalar') and f['length'] == 1
                        else _vector(doc[f['key']], f['length'], f.get('shape')))
                if f.get('bounds'):
                    lo, hi = f['bounds']
                    tol = f.get('bound_tol', p.get('bound_tol', 0.0))
                    if any(v < lo - tol or v > hi + tol for v in part):
                        raise ValueError('out of bounds')
                    part = [min(hi, max(lo, v)) for v in part]
                    doc[f['key']] = part[0] if f.get('scalar') else part
                values.extend([math.log10(v) for v in part] if f.get('log') else part)
        elif mode == 'flat_dict':
            wrapper = p.get('wrapper_key')
            if wrapper is not None:
                _require_keys(doc, [wrapper])
            obj = doc[wrapper] if wrapper is not None else doc
            _require_keys(obj, p['param_names'])
            clean = {}
            for key in p['param_names']:
                lo, hi = p['bounds'][key]
                value = _number(obj[key])
                tol = p.get('bound_tol', 1e-12)
                if value < lo - tol or value > hi + tol:
                    raise ValueError('out of bounds')
                clean[key] = min(hi, max(lo, value))
            for hi_key, lo_key, tol in p.get('ordering_constraints', []):
                if clean[hi_key] <= clean[lo_key] + tol:
                    raise ValueError('invalid ordering')
            if p.get('formatter') == 'dssat5':
                formatted_clean = {}
                for key, value in clean.items():
                    # Unpatched upstream D866 score.py _fmt_dssat5 slices f"{v:.4f}"[1:],
                    # turning [0.99995, 1.0) into ".0000" (0.0); reject that wraparound sliver.
                    if 0 < value < 1 and f'{value:.4f}'.startswith('1.'):
                        raise ValueError('dssat5 formatter wraps [0.99995, 1.0) to 0.0')
                    lo, hi = p['bounds'][key]
                    fv = _dssat5(value)
                    formatted_clean[key] = fv if lo <= fv <= hi else value
                clean = formatted_clean
            values = []
            for key in p['param_names']:
                lo, hi = p['bounds'][key]
                v = clean[key]
                if key in p.get('log_keys', []):
                    v, lo, hi = math.log10(v), math.log10(lo), math.log10(hi)
                values.append((v - lo) / (hi - lo))
            if p.get('derived_mode') == 'psa_physics':
                values.extend([math.log10(clean['P_0_Pa'] / clean['P_l_Pa']),
                               math.log10(clean['v_0_m_s'] * clean['t_ads_s'])])
            return ({wrapper: clean} if wrapper is not None else clean), values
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
            if p.get('check_symmetry'):
                r, z = (np.array([[_number(v) for v in row] for row in matrix]) for matrix in matrices)
                n = width // 2
                if (np.max(np.abs(r[0, :n])) > 1e-12 or np.max(np.abs(z[0, :n + 1])) > 1e-12
                        or not 0.5 <= r[0, n] <= 2.0 or abs(r[1, n]) < 1e-3 or abs(z[1, n]) < 1e-3
                        or np.max(np.abs(np.concatenate((r.ravel()[:n], r.ravel()[n + 1:], z.ravel())))) > 1 + 1e-9):
                    raise ValueError('invalid Fourier symmetry or coefficients')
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
        elif mode == 'd910_pesp':
            import csv as _csv
            csv_path = Path(self.root) / 'public' / p['activities_file']
            lowers, uppers = [], []
            with csv_path.open(encoding='utf-8', newline='') as fh:
                for row in _csv.DictReader(fh):
                    lowers.append(int(row['lower']))
                    uppers.append(int(row['upper']))
            if len(lowers) != int(p['length']):
                raise ValueError(f"expected {p['length']} activities, got {len(lowers)}")
            self.pesp_lower = np.asarray(lowers, dtype=np.int64)
            self.pesp_upper = np.asarray(uppers, dtype=np.int64)
            self.pesp_flex = np.flatnonzero(self.pesp_upper > self.pesp_lower)
            self.pesp_span = (self.pesp_upper[self.pesp_flex] - self.pesp_lower[self.pesp_flex]).astype(float)
            self.pesp_buckets = np.array_split(np.arange(len(self.pesp_flex)), int(p.get('n_buckets', 64)))
            self._dims(cont=len(self.pesp_buckets) + 4)
        elif mode == 'd018_oven':
            self._dims(cont=35, groups=[range(16), range(16, 20), range(20, 35)])
        elif mode == 'd294_zones':
            self._dims(cont=45, groups=[range(13), range(13, 29), range(29, 45)])
        elif mode == 'd561_stormwater':
            self._dims(cat=1, cont=10, groups=[range(1, 6), range(6, 11)])
        elif mode == 'd822_laminate':
            self._dims(cat=p['length'], cont=18)
        elif mode == 'd813_gb':
            self._dims(cont=38, groups=[range(6), range(6, 22), range(22, 38)])
        elif mode == 'd821_sram':
            self._dims(cat=10, cont=18, groups=p['cont_groups'])
        elif mode == 'd860_wells':
            spec = _read(self.root, p['spec_file'])
            self.existing = {kind: {int(k): v for k, v in spec[f'existing_{kind}_wells'].items()}
                             for kind in ('extraction', 'injection')}
            self.well_rate_bounds = (max(p['rate_bounds'][0], spec.get('min_rate_cfd', p['rate_bounds'][0])),
                                     min(p['rate_bounds'][1], spec.get('max_rate_cfd', p['rate_bounds'][1])))
            self.max_well_entries = spec.get('max_entries_per_period')
            self.fixed_well_entries = len(spec.get('fixed_ne_well', {}).get('layers', []))
            self._dims(cont=70, groups=[range(56), range(56, 70)])
        else:
            raise ValueError(f'unknown mixed mode {mode!r}')

    def _transform(self, doc):
        p, mode = self.params, self.params['mode']
        if mode in ('d018_oven', 'd294_zones', 'd561_stormwater', 'd822_laminate', 'd813_gb', 'd821_sram',
                    'd860_wells'):
            return self._new_transform(doc)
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
        elif mode == 'd910_pesp':
            _require_keys(doc, [p['key']])
            raw = doc[p['key']]
            if not isinstance(raw, list) or len(raw) != len(self.pesp_lower):
                raise ValueError('invalid durations length')
            norm_durs = [_exact_int(x) for x in raw]
            arr = np.asarray(norm_durs, dtype=np.int64)
            if bool(np.any(arr < self.pesp_lower)) or bool(np.any(arr > self.pesp_upper)):
                raise ValueError('duration out of bounds')
            slack = arr - self.pesp_lower
            flex_slack = slack[self.pesp_flex]
            rel = flex_slack / self.pesp_span
            bucket_means = [float(rel[b].mean()) if len(b) else 0.0 for b in self.pesp_buckets]
            total_slack = float(slack.sum())
            mean_rel = float(rel.mean()) if len(rel) else 0.0
            frac_pos = float(np.mean(flex_slack > 0)) if len(flex_slack) else 0.0
            frac_hi = float(np.mean(arr[self.pesp_flex] == self.pesp_upper[self.pesp_flex])) if len(flex_slack) else 0.0
            values = bucket_means + [total_slack / 60000.0, mean_rel, frac_pos, frac_hi]
            doc = {p['key']: norm_durs}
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

    def _new_transform(self, doc):
        p, mode = self.params, self.params['mode']
        if mode == 'd018_oven':
            key = p['key']
            _require_keys(doc, [key])
            rows = doc[key]
            if not isinstance(rows, list) or not 1 <= len(rows) <= p['max_segments']:
                raise ValueError('invalid segments')
            points, clean, ramps, holds = [(0., 60.), (5., 60.)], [], [], []
            for row in rows:
                _require_keys(row, ['end_C', 'rate_C_per_min', 'hold_min'])
                end, rate, hold = (_number(row[k]) for k in ('end_C', 'rate_C_per_min', 'hold_min'))
                t, temp = points[-1]
                if not temp < end <= 320 or not 6.5 <= rate <= 52 or not 0 <= hold <= 15:
                    raise ValueError('invalid segment')
                ramp = (end - temp) / rate
                if t + ramp <= t or (hold and t + ramp + hold <= t + ramp):
                    raise ValueError('invalid duration')
                points.append((t + ramp, end))
                if hold:
                    points.append((t + ramp + hold, end))
                clean.append({'end_C': end, 'rate_C_per_min': rate, 'hold_min': hold})
                ramps.append(ramp)
                holds.append(hold)
            if end != 320 or hold != 15 or points[-1][0] > 60 + 1e-9:
                raise ValueError('invalid final segment')
            curve = np.interp(np.linspace(5, 55, 16), *zip(*points)).tolist()
            padded = [v for row in clean for v in (row['end_C'], math.log10(row['rate_C_per_min']), row['hold_min'])]
            padded += [0.] * (15 - len(padded))
            return {key: clean}, curve + [len(clean), sum(ramps), sum(holds), points[-1][0]] + padded
        if mode == 'd294_zones':
            cap_key, zones_key = p['cap_key'], p['zones_key']
            _require_keys(doc, [cap_key, zones_key])
            cap, zones = _number(doc[cap_key]), doc[zones_key]
            if not 0.5 <= cap <= 1 or not isinstance(zones, list) or not 1 <= len(zones) <= 64:
                raise ValueError('invalid zones')
            merged, expanded = [], []
            for row in zones:
                if not isinstance(row, list) or len(row) != 3:
                    raise ValueError('invalid zone')
                count, a, b = _strict_int(row[0]), _number(row[1]), _number(row[2])
                if not 1 <= count <= 64 or not 1e-4 <= a <= 1 or not 1e-4 <= b <= 1:
                    raise ValueError('invalid zone')
                if merged and merged[-1][1:] == [a, b]:
                    merged[-1][0] += count
                else:
                    merged.append([count, a, b])
                expanded.extend([(a, b)] * count)
            if len(expanded) > p['max_doublets']:
                raise ValueError('too many doublets')
            arr = np.asarray(expanded)
            stats = [cap, len(expanded), len(merged), *arr.sum(axis=0), arr[:, 0].mean(), arr[:, 0].std(),
                     arr[:, 1].mean(), arr[:, 1].std(), *arr[0], *arr[-1]]
            indices = np.minimum((np.arange(16) + 0.5) * len(arr) // 16, len(arr) - 1).astype(int)
            profiles = [arr[indices, i].tolist() for i in range(2)]
            return {cap_key: cap, zones_key: merged}, stats + profiles[0] + profiles[1]
        if mode == 'd561_stormwater':
            if doc == {'policy': 'all_open'}:
                return doc, [0] + [1.] * 10
            _require_keys(doc, ['policy', 'params'])
            if doc['policy'] != 'constant_flow':
                raise ValueError('invalid policy')
            vals = _vector(doc['params'], 10)
            if any(not lo <= v <= hi for v, lo, hi in zip(vals, p['lower'], p['upper'], strict=True)):
                raise ValueError('invalid policy parameters')
            features = [(v - lo) / (hi - lo) for v, lo, hi in zip(vals, p['lower'], p['upper'], strict=True)]
            return {'policy': 'constant_flow', 'params': vals}, [1] + features
        if mode == 'd813_gb':
            _require_keys(doc, ['dx', 'dy', 'dz_sep', 'core_atoms'])
            lx, ly = p['lx'], p['ly']
            poscar = Path(self.root) / 'public' / 'POSCAR_SUBSTRATE_1'
            if poscar.is_file():
                ls = [ln.strip() for ln in poscar.read_text(encoding='utf-8').splitlines() if ln.strip()]
                sc = float(ls[1])
                lx = 2.0 * float(ls[2].split()[0]) * sc
                ly = float(ls[3].split()[1]) * sc
            def _wrap10(val, period):
                w = round(val % period, 10)
                return 0.0 if w >= period or period - w < 5e-11 else w

            dx, dy, dz = _wrap10(_number(doc['dx']), lx), _wrap10(_number(doc['dy']), ly), _number(doc['dz_sep'])
            atoms = doc['core_atoms']
            if not p['dz_bounds'][0] <= dz <= p['dz_bounds'][1] or not isinstance(atoms, list):
                raise ValueError('invalid geometry')
            if not p['n_min'] <= len(atoms) <= p['n_max']:
                raise ValueError('invalid atom count')
            clean = []
            for atom in atoms:
                if not isinstance(atom, list) or len(atom) != 3:
                    raise ValueError('invalid atom')
                x, y, z = map(_number, atom)
                if not p['z_lo'] <= z <= dz + p['z_hi_offset']:
                    raise ValueError('invalid z')
                clean.append([_wrap10(x, lx), _wrap10(y, ly), round(z, 10)])
            clean.sort(key=lambda a: (round(a[2], 8), round(a[0], 8), round(a[1], 8), a[2], a[0], a[1]))
            xyz = np.asarray(clean)
            delta = np.abs(xyz[:, None, :] - xyz[None, :, :])
            delta[:, :, 0] = np.minimum(delta[:, :, 0], lx - delta[:, :, 0])
            delta[:, :, 1] = np.minimum(delta[:, :, 1], ly - delta[:, :, 1])
            dist = np.linalg.norm(delta, axis=2)
            xy_dist = np.linalg.norm(delta[:, :, :2], axis=2)
            upper = np.triu_indices(len(clean), 1)
            rdf = np.histogram(xy_dist[upper], bins=16, range=(1.8, 5.8))[0] / len(clean)
            zhist = np.histogram(xyz[:, 2], bins=8, range=(p['z_lo'], dz + p['z_hi_offset']))[0] / len(clean)
            coordination = ((dist < 3.5) & (dist > 0)).sum(axis=1)
            z_values = xyz[:, 2]
            stats = [coordination.mean(), coordination.std(), coordination.min(), coordination.max(),
                     dist[upper].min(), np.diff(z_values).max(), z_values.mean(), z_values.std()]
            head = [math.sin(2 * math.pi * dx / lx), math.cos(2 * math.pi * dx / lx),
                    math.sin(2 * math.pi * dy / ly), math.cos(2 * math.pi * dy / ly),
                    (dz - p['dz_bounds'][0]) / (p['dz_bounds'][1] - p['dz_bounds'][0]),
                    (len(clean) - p['n_min']) / (p['n_max'] - p['n_min'])]
            return {'dx': dx, 'dy': dy, 'dz_sep': dz, 'core_atoms': clean}, head + rdf.tolist() + zhist.tolist() + stats
        if mode == 'd821_sram':
            _require_keys(doc, p['cat_keys'] + p['cont_keys'])
            clean, cats, cont = {}, [], []
            for key in p['cat_keys']:
                value = doc[key]
                if not isinstance(value, str) or value not in p['cat_choices'][key]:
                    raise ValueError('invalid model')
                clean[key] = value
                cats.append(p['cat_choices'][key].index(value))
            for key in p['cont_keys']:
                lo, hi = p['cont_bounds'][key]
                value = _number(doc[key])
                if value < lo - 1e-15 or value > hi + 1e-15:
                    raise ValueError('invalid size')
                clean[key] = min(hi, max(lo, value))
                cont.append((math.log10(clean[key]) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)))
            ratios = [('pd_width', 'pu_width'), ('pg_width', 'pu_width'),
                      ('sa_p_width', 'sa_n_width'), ('wld_inv_p_width', 'wld_inv_n_width')]
            return clean, cats + cont + [math.log10(clean[a] / clean[b]) for a, b in ratios]
        if mode == 'd860_wells':
            return self._wells(doc)
        key, n, alphabet = p['key'], p['length'], p['alphabet']
        _require_keys(doc, [key])
        half = doc[key]
        if not isinstance(half, list) or len(half) != n:
            raise ValueError('invalid laminate')
        half = [_strict_int(v) for v in half]
        if any(v not in alphabet for v in half):
            raise ValueError('invalid angle')
        angles = np.radians(half)
        terms = np.array([np.cos(2 * angles), np.cos(4 * angles), np.sin(2 * angles), np.sin(4 * angles)])
        weights = np.array([((n - k) / n) ** 3 - ((n - k - 1) / n) ** 3 for k in range(n)])
        full = half + half[::-1]
        fractions = [full.count(a) / len(full) for a in alphabet]
        change = sum(a != b for a, b in zip(full, full[1:])) / (len(full) - 1)
        run = max(len(list(group)) for _, group in itertools.groupby(full)) / len(full)
        return {key: half}, [alphabet.index(a) for a in half] + terms.mean(axis=1).tolist() + (terms @ weights).tolist() + fractions + [change, run]

    def _wells(self, doc):
        p = self.params
        _require_keys(doc, ['periods'])
        periods = doc['periods']
        if not isinstance(periods, list) or len(periods) != p['n_periods']:
            raise ValueError('invalid periods')
        geometries, normalized, features, all_wells = {}, [], [], []
        for period in periods:
            _require_keys(period, ['wells'])
            if not isinstance(period['wells'], list):
                raise ValueError('invalid wells')
            seen, clean, period_wells = set(), [], []
            for well in period['wells']:
                if not isinstance(well, dict) or not {'type', 'id', 'rate_cfd'} <= set(well) or (
                        set(well) - {'type', 'id', 'rate_cfd', 'row', 'col', 'layers', 'layer_rates_cfd'}):
                    raise ValueError('invalid well')
                kind, wid = well['type'], _strict_int(well['id'])
                if kind not in self.existing or (kind, wid) in seen or (kind == 'extraction' and wid == 17):
                    raise ValueError('invalid well identity')
                seen.add((kind, wid))
                existing = self.existing[kind].get(wid)
                if existing is not None:
                    row, col, layers = existing['row'], existing['col'], existing['layers']
                    for key, ref in (('row', row), ('col', col), ('layers', layers)):
                        if key in well:
                            value = well[key]
                            if key == 'layers':
                                if not isinstance(value, list):
                                    raise ValueError('invalid layers')
                                value = [_strict_int(v) for v in value]
                            else:
                                value = _strict_int(value)
                            if value != ref:
                                raise ValueError('existing well geometry differs')
                else:
                    if not (18 if kind == 'extraction' else 14) <= wid <= 500:
                        raise ValueError('invalid new well id')
                    row, col = _strict_int(well['row']), _strict_int(well['col'])
                    layers = well['layers']
                    if not isinstance(layers, list):
                        raise ValueError('invalid layers')
                    layers = [_strict_int(v) for v in layers]
                    if (not 1 <= row <= p['nr'] or not 1 <= col <= p['nc'] or not layers
                            or sorted(set(layers)) != layers or any(not 1 <= v <= p['nl'] for v in layers)):
                        raise ValueError('invalid geometry')
                    geom = (row, col, tuple(layers))
                    if geometries.setdefault((kind, wid), geom) != geom:
                        raise ValueError('new well geometry changed')
                rate = _number(well['rate_cfd'])
                if not self.well_rate_bounds[0] <= rate <= self.well_rate_bounds[1]:
                    raise ValueError('invalid rate')
                out = {'type': kind, 'id': wid, 'rate_cfd': round(rate, 2)}
                if existing is None:
                    out.update(row=row, col=col, layers=layers)
                if 'layer_rates_cfd' in well:
                    lr = well['layer_rates_cfd']
                    if not isinstance(lr, list) or len(lr) != len(layers):
                        raise ValueError('invalid layer rates')
                    lr = [round(_number(v), 2) for v in lr]
                    if any(v <= 0 or v > self.well_rate_bounds[1] for v in lr) or abs(sum(lr) - rate) > 0.0101 * len(lr):
                        raise ValueError('invalid layer rates')
                    lo, hi = self.well_rate_bounds
                    if len(layers) == 1 and lr[0] >= lo:
                        out['rate_cfd'] = lr[0]
                    elif len(layers) == 1:
                        out['rate_cfd'] = lo
                        out['layer_rates_cfd'] = lr
                    else:
                        out['rate_cfd'] = max(lo, min(hi, round(sum(lr), 2)))
                        out['layer_rates_cfd'] = lr
                record = (kind, wid, row, col, layers, out['rate_cfd'], existing is None)
                clean.append(out)
                period_wells.append(record)
                all_wells.append(record)
            if (self.max_well_entries is not None
                    and self.fixed_well_entries + sum(len(w[4]) for w in period_wells) > self.max_well_entries):
                raise ValueError('too many well entries')
            clean.sort(key=lambda w: (w['type'], w['id']))
            normalized.append({'wells': clean})
            grouped = [[w for w in period_wells if w[0] == kind] for kind in ('extraction', 'injection')]
            totals = [sum(w[5] for w in group) for group in grouped]
            features.extend([v / 1e6 for v in totals] + [len(group) / 20 for group in grouped])
            for group, total in zip(grouped, totals, strict=True):
                features.extend([sum(w[2] * w[5] for w in group) / total / p['nr'] if total else 0.,
                                 sum(w[3] * w[5] for w in group) / total / p['nc'] if total else 0.])
        groups = [[w for w in all_wells if w[0] == kind] for kind in ('extraction', 'injection')]
        features.extend([len({w[1] for w in group if w[6]}) / 10 for group in groups])
        features.extend([sum(w[5] for w in group) / 1e7 for group in groups])
        for group in groups:
            for index, scale in ((2, p['nr']), (3, p['nc'])):
                vals = [w[index] / scale for w in group]
                features.extend([float(np.mean(vals)), float(np.std(vals))] if vals else [0., 0.])
        total = sum(w[5] for w in all_wells)
        features.extend([sum(w[5] / len(w[4]) for w in all_wells if layer in w[4]) / total if total else 0.
                         for layer in (1, 2)])
        return {'periods': normalized}, features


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
        if not isinstance(smiles, str):
            raise ValueError('SMILES must be a string without whitespace')
        max_len = self.params.get('max_smiles_len')
        if max_len is not None and len(smiles) > max_len:
            raise ValueError('SMILES exceeds maximum length')
        if self.params.get('strip_whitespace'):
            smiles = smiles.strip()
        if not smiles or any(char.isspace() for char in smiles):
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
            if p.get('require_legal_pairs') and (self.structure is None or invalid):
                raise ValueError('invalid base pairs')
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


def _check_protein_constraints(seq: str, params: dict) -> None:
    """Enforce optional protein sequence constraints when configured in params."""
    max_cys = params.get('max_cysteine')
    if max_cys is not None and seq.count('C') > int(max_cys):
        raise ValueError(f'cysteine count exceeds {int(max_cys)}')

    max_hrun = params.get('max_hydrophobic_run')
    if max_hrun is not None:
        h_alpha = str(params.get('hydrophobic_residues') or _D609_HYDROPHOBIC)
        longest = max((len(x) for x in re.findall(f'[{re.escape(h_alpha)}]+', seq)), default=0)
        if longest > int(max_hrun):
            raise ValueError(f'hydrophobic run exceeds {int(max_hrun)}')

    max_arom = params.get('max_aromatic')
    if max_arom is not None:
        a_alpha = str(params.get('aromatic_residues') or 'FWY')
        arom_count = sum(1 for ch in seq if ch in a_alpha)
        if arom_count > int(max_arom):
            raise ValueError(f'aromatic count exceeds {int(max_arom)}')

    charge_rng = params.get('net_charge_range')
    if charge_rng is not None:
        lo, hi = float(charge_rng[0]), float(charge_rng[1])
        charge = round(
            sum(1.0 if ch in 'RK' else 0.1 if ch == 'H' else -1.0 if ch in 'DE' else 0.0 for ch in seq),
            6,
        )
        if charge < lo or charge > hi:
            raise ValueError(f'net charge {charge} outside [{lo}, {hi}]')

    forbid = params.get('forbid_regex')
    if forbid:
        for pat in forbid:
            if re.search(str(pat), seq):
                raise ValueError(f'sequence matches forbidden motif {pat!r}')


_PROT_HELIX = dict(zip(
    D609_AMINO_ACIDS,
    (1.42, 0.98, 0.67, 1.01, 0.70, 1.11, 1.51, 0.57, 1.00, 1.08,
     1.21, 1.16, 1.45, 1.13, 0.57, 0.77, 0.83, 1.08, 0.69, 1.06),
    strict=True,
))
_PROT_SHEET = dict(zip(
    D609_AMINO_ACIDS,
    (0.83, 0.93, 0.89, 0.54, 1.19, 1.10, 0.37, 0.75, 0.87, 1.60,
     1.30, 0.74, 1.05, 1.38, 0.55, 0.75, 1.19, 1.37, 1.47, 1.70),
    strict=True,
))
_PROT_TURN = dict(zip(
    D609_AMINO_ACIDS,
    (0.66, 0.95, 1.56, 1.46, 1.19, 0.98, 0.74, 1.56, 0.95, 0.47,
     0.59, 1.01, 0.60, 0.60, 1.52, 1.43, 0.96, 0.96, 1.14, 0.50),
    strict=True,
))
_PROT_CHARGE = {
    a: (1.0 if a in 'KR' else (-1.0 if a in 'DE' else (0.1 if a == 'H' else 0.0)))
    for a in D609_AMINO_ACIDS
}
_PROT_AROM = {a: (1.0 if a in 'FWY' else 0.0) for a in D609_AMINO_ACIDS}
_PROT_RED7 = {
    a: i
    for i, grp in enumerate(('ILVM', 'FWY', 'AGSTNQ', 'KRH', 'DE', 'P', 'C'))
    for a in grp
}


class ProteinSequenceEncoder(BaseDBEncoder):
    def __init__(self, case, params, version):
        super().__init__(case, params, version)
        mode = params.get('mode', 'fixed')
        if mode == 'fixed':
            self._dims(cat=params['length'], cont=params['length'] * 20 + 5)
        elif mode == 'variable_length':
            min_length = int(params['min_length'])
            max_length = int(params['max_length'])
            if min_length < 1 or max_length < min_length:
                raise ValueError('invalid protein length bounds')
            rep = str(params.get('representation', 'compact'))
            if rep not in ('compact', 'spectrum_v2'):
                raise ValueError(f'unknown variable_length representation {rep!r}')
            self._min_length = min_length
            self._max_length = max_length
            self._representation = rep
            if rep == 'compact':
                self._dims(cont=30)
            else:
                self._dims(tan=743, cont=120)
        else:
            raise ValueError(f'unknown protein mode {mode!r}')

    def _transform(self, doc):
        p = self.params
        _require_keys(doc, [p['seq_key']])
        seq = doc[p['seq_key']]
        mode = p.get('mode', 'fixed')
        if mode == 'variable_length':
            if (not isinstance(seq, str) or not seq
                    or not self._min_length <= len(seq) <= self._max_length
                    or any(c not in D609_AMINO_ACIDS for c in seq)):
                raise ValueError('invalid protein sequence')
            _check_protein_constraints(seq, p)
            length = len(seq)
            aa_freqs = [seq.count(aa) / length for aa in D609_AMINO_ACIDS]
            norm_len = (length - self._min_length) / max(self._max_length - self._min_length, 1)
            net_charge = (sum(seq.count(a) for a in 'KR') - sum(seq.count(a) for a in 'DE')) / length
            mean_kd = sum(_D609_KYTE_DOOLITTLE[a] for a in seq) / length
            aromatic_frac = sum(seq.count(a) for a in 'FWY') / length
            if self._representation == 'compact':
                c1, c2 = length // 3, (2 * length) // 3
                segments = (seq[:c1] or seq, seq[c1:c2] or seq, seq[c2:] or seq)
                seg_kd = [sum(_D609_KYTE_DOOLITTLE[a] for a in seg) / len(seg) for seg in segments]
                seg_charge = [
                    (sum(seg.count(a) for a in 'KR') - sum(seg.count(a) for a in 'DE')) / len(seg)
                    for seg in segments
                ]
                return doc, aa_freqs + [norm_len, net_charge, mean_kd, aromatic_frac] + seg_kd + seg_charge

            # spectrum_v2: 743 Tanimoto (400 exact 2-mers + 343 reduced-7 3-mers) + 120 continuous
            tan_2mer = [0.0] * 400
            if length >= 2:
                inv2 = 1.0 / (length - 1)
                for i in range(length - 1):
                    tan_2mer[_D609_AA_INDEX[seq[i]] * 20 + _D609_AA_INDEX[seq[i + 1]]] += inv2
            tan_red3 = [0.0] * 343
            if length >= 3:
                inv3 = 1.0 / (length - 2)
                for i in range(length - 2):
                    idx3 = (_PROT_RED7[seq[i]] * 49
                            + _PROT_RED7[seq[i + 1]] * 7
                            + _PROT_RED7[seq[i + 2]])
                    tan_red3[idx3] += inv3
            aa_indices = [_D609_AA_INDEX[a] for a in seq]
            blosum_mean = [
                sum(_D609_BLOSUM62[idx][j] for idx in aa_indices) / length
                for j in range(20)
            ]
            cont_comp = aa_freqs + blosum_mean
            pos = sum(seq.count(a) for a in 'KR') / length
            neg = sum(seq.count(a) for a in 'DE') / length
            hydrophobic_frac = sum(seq.count(a) for a in _D609_HYDROPHOBIC) / length
            polar_frac = sum(seq.count(a) for a in 'STNQH') / length
            pro_gly_frac = sum(seq.count(a) for a in 'PG') / length
            cys_frac = seq.count('C') / length
            max_hrun = max((len(x) for x in re.findall(f'[{_D609_HYDROPHOBIC}]+', seq)), default=0)
            mean_helix = sum(_PROT_HELIX[a] for a in seq) / length
            mean_sheet = sum(_PROT_SHEET[a] for a in seq) / length
            cont_global = [
                norm_len, pos - neg, pos + neg, mean_kd, aromatic_frac, hydrophobic_frac,
                polar_frac, pro_gly_frac, cys_frac, max_hrun / length, mean_helix, mean_sheet,
            ]
            cont_seg6: list[float] = []
            for k in range(6):
                a_i = (k * length) // 6
                b_i = max(a_i + 1, ((k + 1) * length) // 6)
                sub = seq[a_i:b_i] or seq
                sub_len = len(sub)
                kd_vals = [_D609_KYTE_DOOLITTLE[a] for a in sub]
                seg_mkd = sum(kd_vals) / sub_len
                seg_skd = math.sqrt(sum((v - seg_mkd) ** 2 for v in kd_vals) / sub_len)
                seg_chg = (sum(sub.count(a) for a in 'KR') - sum(sub.count(a) for a in 'DE')) / sub_len
                seg_arom = sum(sub.count(a) for a in 'FWY') / sub_len
                seg_hyd = sum(sub.count(a) for a in _D609_HYDROPHOBIC) / sub_len
                seg_hel = sum(_PROT_HELIX[a] for a in sub) / sub_len
                seg_sht = sum(_PROT_SHEET[a] for a in sub) / sub_len
                seg_trn = sum(_PROT_TURN[a] for a in sub) / sub_len
                cont_seg6.extend((seg_mkd, seg_skd, seg_chg, seg_arom, seg_hyd, seg_hel, seg_sht, seg_trn))
            cont_ac: list[float] = []
            for pmap in (_D609_KYTE_DOOLITTLE, _PROT_CHARGE, _PROT_HELIX, _PROT_SHEET, _PROT_AROM):
                vals = [pmap[a] for a in seq]
                mu = sum(vals) / length
                var = sum((v - mu) ** 2 for v in vals) / length
                for lag in (1, 2, 3, 4):
                    if length > lag:
                        cov = sum((vals[i] - mu) * (vals[i + lag] - mu) for i in range(length - lag))
                        cont_ac.append(cov / ((length - lag) * (var + 1e-6)))
                    else:
                        cont_ac.append(0.0)
            return doc, tan_2mer + tan_red3 + cont_comp + cont_global + cont_seg6 + cont_ac
        if not isinstance(seq, str) or len(seq) != p['length'] or any(c not in D609_AMINO_ACIDS for c in seq):
            raise ValueError('invalid protein sequence')
        _check_protein_constraints(seq, p)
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
                   cont=4 if mode == 'signed_regulation' else int(bool(p.get('append_count_feature'))))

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
                convert = _strict_int if p.get('strict_int') else _exact_int
                items = [convert(x) for x in items]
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
        elif p.get('append_count_feature'):
            values.append(counts[0] / max(p.get('max_count', len(self.vocab)), 1))
        return normalized, values


class BinaryStructureEncoder(BaseDBEncoder):
    def __init__(self, case, params, version):
        super().__init__(case, params, version)
        if params['mode'] == 'pump_bitstrings':
            n = len(params['keys'])
            self._dims(tan=n * params['bits_per_key'], cont=2 * n)
        elif params['mode'] == 'photonics_grid':
            self._dims(tan=params['block_grid'] ** 2, cont=16)
        elif params['mode'] == 'continuous_rle_grid':
            n = params['block_rows'] * params['block_cols']
            self._dims(cont=n + 16, groups=[range(n), range(n, n + 7), range(n + 7, n + 16)])
        elif params['mode'] == 'mirror_half_grid':
            self._dims(tan=params['block_rows'] * params['block_cols'], cont=16)
        else:
            raise ValueError('unknown binary structure mode')

    def _transform(self, doc):
        p = self.params
        if p['mode'] in ('continuous_rle_grid', 'mirror_half_grid'):
            return self._grid_transform(doc)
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

    def _grid_transform(self, doc):
        p = self.params
        h = p['height']
        if p['mode'] == 'continuous_rle_grid':
            key, w = p['bands_key'], p['width']
            _require_keys(doc, [key])
            bands, rows = doc[key], []
            if not isinstance(bands, list) or not bands:
                raise ValueError('invalid bands')
            for band in bands:
                if not isinstance(band, list) or len(band) != 2:
                    raise ValueError('invalid band')
                count, runs = band
                count = _strict_int(count)
                if count <= 0 or len(rows) + count > h or not isinstance(runs, list) or not runs:
                    raise ValueError('invalid row count')
                row = []
                for run in runs:
                    if not isinstance(run, list) or len(run) != 2:
                        raise ValueError('invalid run')
                    length, value = _strict_int(run[0]), _number(run[1])
                    if length <= 0 or len(row) + length > w or not 0 <= value <= 1:
                        raise ValueError('invalid run')
                    row.extend([value] * length)
                if len(row) != w:
                    raise ValueError('invalid width')
                rows.extend([row] * count)
            if len(rows) != h:
                raise ValueError('invalid height')
            grid = np.asarray(rows, dtype=float)
            canonical = []
            for row in rows:
                runs = [[len(list(group)), value] for value, group in itertools.groupby(row)]
                if canonical and canonical[-1][1] == runs:
                    canonical[-1][0] += 1
                else:
                    canonical.append([1, runs])
            normalized = {key: canonical}
        else:
            key, w = p['key'], p['half_width']
            _require_keys(doc, [key])
            rows = doc[key]
            if (not isinstance(rows, list) or len(rows) != h
                    or any(not isinstance(row, str) or len(row) != w or set(row) - {'0', '1'} for row in rows)):
                raise ValueError('invalid half grid')
            grid = np.asarray([[int(v) for v in row + row[:-1][::-1]] for row in rows], dtype=float)
            normalized = doc
        blocks = [float(block.mean()) for row in np.array_split(grid, p['block_rows'], axis=0)
                  for block in np.array_split(row, p['block_cols'], axis=1)]
        tv_x = float(np.abs(np.diff(grid, axis=1)).mean())
        tv_y = float(np.abs(np.diff(grid, axis=0)).mean())
        fft = np.abs(np.fft.rfft2(grid)) ** 2 / grid.size ** 2
        if p['mode'] == 'continuous_rle_grid':
            stats = [float(grid.mean()), float((4 * grid * (1 - grid)).mean()), tv_x, tv_y,
                     float(grid[:20].mean()), float(grid[-20:].mean()), float(grid[:, -20:].mean())]
            energy = [float(fft[i, j]) for i in range(3) for j in range(3)]
        else:
            stats = [float(grid.mean()), tv_x, tv_y]
            energy = [float(fft[i, j]) for i in range(3) for j in range(5)
                      if (i, j) not in ((0, 0), (0, 1))]
        return normalized, blocks + stats + energy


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
