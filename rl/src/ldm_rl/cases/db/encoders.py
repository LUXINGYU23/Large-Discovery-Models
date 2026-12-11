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

from ldm_rl._util import strict_json_loads
from ldm_rl.cases.d609.plugin import D609_AMINO_ACIDS, protein_features

_ERRS = (ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError)
_RNA = "ACGU"
_KMERS = {n: tuple("".join(x) for x in itertools.product(_RNA, repeat=n)) for n in (1, 2, 3)}
_KMER_IDX = {n: {k: i for i, k in enumerate(ks)} for n, ks in _KMERS.items()}


def _check(cond, msg="invalid candidate"):
    if not cond:
        raise ValueError(msg)

def _number(v):
    _check(not isinstance(v, bool) and isinstance(v, (int, float, Decimal)) and math.isfinite(float(v)), "expected finite number")
    return 0.0 if (n := float(v)) == 0 else n

def _exact_int(v):
    _check(not isinstance(v, bool), "expected integer")
    if isinstance(v, int):
        return v
    if (isinstance(v, Decimal) and v.is_finite() and v == v.to_integral_value()) or (isinstance(v, float) and math.isfinite(v) and v.is_integer()):
        return int(v)
    raise ValueError("expected exact integer")

def _strict_int(v):
    _check(not isinstance(v, bool) and isinstance(v, int), "expected JSON integer")
    return v

def _float_fields(v):
    if isinstance(v, dict):
        return {k: _float_fields(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_float_fields(x) for x in v]
    return _number(v) if isinstance(v, (int, float, Decimal)) and not isinstance(v, bool) else v

def _vec(v, length, shape=None):
    arr = np.asarray(v, dtype=object)
    _check(arr.shape == (tuple(shape) if shape is not None else (length,)), "wrong shape")
    res = [_number(x) for x in arr.flat]
    _check(len(res) == length, "wrong length")
    return res

_read = lambda root, name: json.loads((Path(root) / "public" / name).read_text(encoding="utf-8-sig"))
_req_keys = lambda doc, keys: _check(isinstance(doc, dict) and set(doc) == set(keys), "unexpected candidate fields")
_nums = lambda it: [n for v in (it.values() if isinstance(it, dict) else it) for n in _nums(v)] if isinstance(it, (dict, list)) else ([_number(it)] if isinstance(it, (int, float, Decimal)) and not isinstance(it, bool) else [])


class BaseDBEncoder:
    candidate_format, categorical_dims, tanimoto_dims, continuous_dims, continuous_groups = "json", (), (), (), ()
    def __init__(self, case, params, version):
        self.root, self.params, self.version = case.root, params, version
    def _dims(self, cat=0, tan=0, cont=0, groups=()):
        self.categorical_dims, self.tanimoto_dims = tuple(range(cat)), tuple(range(cat, cat + tan))
        self.continuous_dims, self.continuous_groups, self.dimension = tuple(range(cat + tan, cat + tan + cont)), tuple(tuple(g) for g in groups), cat + tan + cont
    def describe(self):
        return SurrogateSpaceSpec("vector", "DB50 features", "fixed", self.dimension, type(self).__name__, self.version)
    def _eval(self, raw):
        doc, vals = self._transform(strict_json_loads(raw, parse_float=Decimal))
        _check(len(vals) == self.dimension and np.isfinite(vals).all(), "invalid feature vector")
        return doc, vals
    def canonicalize(self, raw):
        try:
            data = json.dumps(self._eval(raw)[0], sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
            return data, hashlib.sha256(data).hexdigest()
        except _ERRS:
            return None
    def encode(self, candidate):
        try:
            return SurrogateVector(tuple(float(x) for x in self._eval(candidate.payload)[1]), self.version, candidate.candidate_id, {"representable": True})
        except _ERRS:
            return SurrogateVector((), self.version, candidate.candidate_id, {"representable": False})


class ContinuousVectorEncoder(BaseDBEncoder):
    def __init__(self, case, params, version):
        super().__init__(case, params, version)
        p, mode, groups = params, params["mode"], params.get("groups", [])
        if mode == "flat_list":
            dim = p["length"]
        elif mode == "concat_lists":
            dim, off = sum(f["length"] for f in p["fields"]), 0
            if p.get("group_by_field"):
                groups = [list(range(off, (off := off + f["length"]))) for f in p["fields"]]
        elif mode == "nested_dict_keys":
            dim = len(p["outer_keys"]) * len(p["inner_keys"])
            if p.get("group_by_inner"):
                groups = [list(range(i, dim, len(p["inner_keys"]))) for i in range(len(p["inner_keys"]))]
        elif mode == "d218_iss":
            dim = len(p["outer_keys"]) * (len(p["scalar_keys"]) + 1)
        elif mode == "fourier_2d":
            dim = 1 + 2 * p["m_max"] * (2 * p["n_max"] + 1)
        else:
            raise ValueError(f"unknown continuous mode {mode!r}")
        self.bounds = _read(self.root, p["bounds_file"]) if p.get("bounds_file") else None
        self._dims(cont=dim, groups=groups)

    def _transform(self, doc):
        p, mode = self.params, self.params["mode"]
        if mode == "flat_list":
            _req_keys(doc, [p["key"]])
            vals = _vec(doc[p["key"]], p["length"], p.get("shape"))
            for i in p.get("log_dims", []):
                vals[i] = math.log10(vals[i])
            if self.bounds:
                lb, ub = self.bounds["lb"], self.bounds["ub"]
                vals = [(v - lb[i]) / (ub[i] - lb[i]) for i, v in enumerate(vals)]
        elif mode == "concat_lists":
            _req_keys(doc, [f["key"] for f in p["fields"]])
            vals = [math.log10(v) if f.get("log") else v for f in p["fields"] for v in _vec(doc[f["key"]], f["length"], f.get("shape"))]
        elif mode == "nested_dict_keys":
            _req_keys(doc, [p["root_key"]])
            obj, lk = doc[p["root_key"]], set(p.get("log_inner_keys", []))
            _req_keys(obj, p["outer_keys"])
            vals = []
            for o in p["outer_keys"]:
                _req_keys(obj[o], p["inner_keys"])
                vals.extend(math.log10(_number(obj[o][k])) if k in lk else _number(obj[o][k]) for k in p["inner_keys"])
        elif mode == "d218_iss":
            _req_keys(doc, p["outer_keys"])
            core, sums = [], []
            for k in p["outer_keys"]:
                u = doc[k]
                _req_keys(u, p["scalar_keys"] + [p["filters_key"]])
                core.extend(_number(u[s]) for s in p["scalar_keys"])
                _check(isinstance(flts := u[p["filters_key"]], list) and len(flts) <= 3, "invalid filters")
                sums.append(float(len(flts)) + sum(abs(v) for v in _nums(flts)))
            vals = core + sums
        else:
            _req_keys(doc, [p["nfp_key"], p["r_key"], p["z_key"]])
            _check((nfp := _strict_int(doc[p["nfp_key"]])) in p["allowed_nfp"], "invalid field periods")
            norm, vals, mats = {p["nfp_key"]: nfp}, [nfp], [np.asarray(doc[k], dtype=object) for k in (p["r_key"], p["z_key"])]
            _check(all(m.ndim == 2 for m in mats) and mats[0].shape == mats[1].shape, "Fourier shape mismatch")
            rows, w = mats[0].shape
            _check(2 <= rows <= p["m_max"] and w % 2 == 1 and 1 <= w // 2 <= p["n_max"], "Fourier shape out of range")
            for key, mat in zip((p["r_key"], p["z_key"]), mats, strict=True):
                box = np.zeros((p["m_max"], 2 * p["n_max"] + 1))
                for i in range(rows):
                    for j in range(w):
                        v, col = _number(mat[i, j]), p["n_max"] + j - w // 2
                        if i < p["m_max"] and 0 <= col < box.shape[1]:
                            box[i, col] = v
                        else:
                            _check(v == 0, "nonzero Fourier coefficient outside box")
                norm[key] = _float_fields(box.tolist())
                vals.extend(box.ravel())
            return norm, vals
        return _float_fields(doc), vals


class MixedVectorEncoder(BaseDBEncoder):
    def __init__(self, case, params, version):
        super().__init__(case, params, version)
        p, mode = params, params["mode"]
        if mode == "d049_layers":
            self._dims(cat=p["max_layers"], cont=p["max_layers"] + 2 + len(p["materials"]))
        elif mode == "d830_acopf":
            self._dims(cat=sum(f["length"] for f in p["discrete_fields"]), cont=sum(f["length"] for f in p["continuous_fields"]))
        elif mode == "d903_starts":
            src = _read(self.root, p["keys_source_file"])
            for k in p["keys_source_path"]:
                src = src[k]
            self.keys = sorted(src)
            self._dims(cont=len(self.keys) + 4)
        elif mode == "d916_hospital":
            self._dims(cat=p["n_patients"] * 3, cont=35)
        else:
            raise ValueError(f"unknown mixed mode {mode!r}")

    def _transform(self, doc):
        p, mode = self.params, self.params["mode"]
        if mode == "d049_layers":
            _req_keys(doc, [p["key"]])
            _check(isinstance(layers := doc[p["key"]], list) and 1 <= len(layers) <= p["max_layers"], "invalid layers")
            cats, thick, totals = [], [], [0.0] * len(p["materials"])
            for l in layers:
                _req_keys(l, ["material", "thickness_nm"])
                idx, v = p["materials"].index(l["material"]), _number(l["thickness_nm"])
                _check(v > 0, "invalid thickness")
                cats.append(idx + 1)
                thick.append(v)
                totals[idx] += v
            pad = p["max_layers"] - len(cats)
            return {p["key"]: [{"material": l["material"], "thickness_nm": v} for l, v in zip(layers, thick, strict=True)]}, cats + [0] * pad + thick + [0.0] * pad + [len(layers), sum(thick)] + totals
        if mode == "d830_acopf":
            _req_keys(doc, [f["key"] for f in p["continuous_fields"] + p["discrete_fields"]])
            cats, cont, norm = [], [], {}
            for f in p["discrete_fields"]:
                _check(isinstance(raw := doc[f["key"]], list) and len(raw) == f["length"], "invalid discrete field")
                norm[f["key"]] = [_strict_int(v) for v in raw]
                cats += norm[f["key"]]
            for f in p["continuous_fields"]:
                obj = doc[f["key"]]
                cont += [_number(obj)] if f["length"] == 1 else _vec(obj, f["length"])
                norm[f["key"]] = _float_fields(obj)
            return norm, cats + cont
        if mode == "d903_starts":
            _req_keys(doc, [p["key"]])
            _req_keys(doc[p["key"]], self.keys)
            ns = {k: _exact_int(doc[p["key"]][k]) for k in self.keys}
            vals = [ns[k] for k in self.keys]
            return {p["key"]: ns}, vals + [min(vals), max(vals), float(np.mean(vals)), float(np.std(vals))]
        _req_keys(doc, [p["admissions_key"], p["staff_key"]])
        adms, raw_s = doc[p["admissions_key"]], doc[p["staff_key"]]
        _check(isinstance(adms, list) and len(adms) == p["n_patients"] and isinstance(raw_s, list) and np.asarray(raw_s, dtype=object).shape == (p["n_staff"], p["n_shifts"]), "invalid hospital shape")
        cats, adm_days, n_adms, n_staff, s_ids = [], [], [], [], []
        for row in adms:
            if row is None:
                cats.extend([-1, -1, -1])
                n_adms.append(None)
            else:
                _check(isinstance(row, list) and len(row) == 3, "invalid admission")
                codes = [_exact_int(x) for x in row]
                _check(all(x >= 0 for x in codes), "negative hospital code")
                cats.extend(codes)
                adm_days.append(codes[0])
                n_adms.append(codes)
        for row in raw_s:
            _check(isinstance(row, list) and len(row) == p["n_shifts"], "invalid staff row")
            nrow = [None if x is None else _exact_int(x) for x in row]
            _check(all(x is None or x >= 0 for x in nrow), "negative hospital code")
            s_ids.extend(x for x in nrow if x is not None)
            n_staff.append(nrow)
        days, asg = np.bincount(np.clip(np.array(adm_days, dtype=int), 0, 13), minlength=14), np.bincount(np.clip(np.array(s_ids, dtype=int), 0, 12), minlength=13)
        rload = np.array([sum(v is not None for v in r) for r in n_staff], dtype=float)
        return {p["admissions_key"]: n_adms, p["staff_key"]: n_staff}, cats + days.tolist() + asg.tolist() + [float(f(a)) for a in (rload, asg) for f in (np.mean, np.std, np.min, np.max)]


class MolecularSMILESEncoder(BaseDBEncoder):
    def __init__(self, case, params, version):
        super().__init__(case, params, version)
        _check((mode := params["mode"]) in ("single", "smiles_process", "binary_mixture"), f"unknown molecular mode {mode!r}")
        bits, p_dims, d_dims = params.get("fp_bits", 512), len(params.get("process_keys", [])), 24 if mode == "binary_mixture" else 12
        self._dims(tan=bits, cont=d_dims + p_dims, groups=(tuple(range(bits, bits + d_dims)), tuple(range(bits + d_dims, bits + d_dims + p_dims))) if p_dims else ())

    def _mol(self, smiles):
        _check(isinstance(smiles, str) and not any(ch.isspace() for ch in smiles), "invalid SMILES")
        try:
            from rdkit import Chem, DataStructs
            from rdkit.Chem import QED, Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors
        except ImportError as exc:
            raise ImportError("MolecularSMILESEncoder requires rdkit") from exc
        _check((mol := Chem.MolFromSmiles(smiles)) is not None and mol.GetNumAtoms() > 0, "invalid SMILES")
        bits = self.params.get("fp_bits", 512)
        fp = np.zeros(bits, dtype=float)
        DataStructs.ConvertToNumpyArray(rdFingerprintGenerator.GetMorganGenerator(radius=self.params.get("fp_radius", 2), fpSize=bits).GetFingerprint(mol), fp)
        desc = np.array([Descriptors.MolWt(mol), Descriptors.MolLogP(mol), rdMolDescriptors.CalcTPSA(mol), Lipinski.NumHDonors(mol), Lipinski.NumHAcceptors(mol),
                         Lipinski.NumRotatableBonds(mol), rdMolDescriptors.CalcNumAromaticRings(mol), QED.qed(mol), rdMolDescriptors.CalcFractionCSP3(mol),
                         Lipinski.HeavyAtomCount(mol), rdMolDescriptors.CalcNumRings(mol), Descriptors.BertzCT(mol)])
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True), fp, desc

    def _transform(self, doc):
        p, keys = self.params, self.params.get("process_keys", [])
        if p["mode"] != "binary_mixture":
            _req_keys(doc, [p["smiles_key"]] + keys)
            s, fp, desc = self._mol(doc[p["smiles_key"]])
            norm = {p["smiles_key"]: s, **{k: _number(doc[k]) for k in keys}}
            return norm, np.concatenate((fp, desc, [norm[k] for k in keys]))
        pk, fk = p["smiles_pair_key"], p["mole_fraction_key"]
        _req_keys(doc, [pk] + keys + ([] if fk in keys else [fk]))
        _check(isinstance(pair := doc[pk], list) and len(pair) == 2, "expected two molecules")
        (s1, fp1, d1), (s2, fp2, d2) = self._mol(pair[0]), self._mol(pair[1])
        _check(0 <= (frac := Decimal(str(_number(doc[fk])))) <= 1, "invalid mole fraction")
        if s1 > s2 or (s1 == s2 and frac < Decimal("0.5")):
            s1, s2, fp1, fp2, d1, d2, frac = s2, s1, fp2, fp1, d2, d1, Decimal(1) - frac
        x = float(frac)
        norm = {pk: [s1, s2], **{k: _number(doc[k]) for k in keys}, fk: x}
        return norm, np.concatenate((x * fp1 + (1 - x) * fp2, x * d1 + (1 - x) * d2, np.abs(d1 - d2), [norm[k] for k in keys]))


def _freqs(seq, n):
    counts, denom = dict.fromkeys(_KMERS[n], 0), max(len(seq) - n + 1, 1)
    for i in range(len(seq) - n + 1):
        counts[seq[i:i + n]] += 1
    return [counts[k] / denom for k in _KMERS[n]]


class RNASequenceEncoder(BaseDBEncoder):
    def __init__(self, case, params, version):
        super().__init__(case, params, version)
        if (mode := params["mode"]) == "nucleotide":
            self._dims(cat=params["length"], cont=88)
            self.structure = _read(self.root, params["structure_file"])[params["structure_key"]] if params.get("structure_file") else None
        elif mode == "synonymous_codon":
            _check(params["length"] % 3 == 0, "codon length must be divisible by 3")
            self._dims(cat=params["length"] // 3, cont=24)
            with (Path(self.root) / "public" / params["codon_usage_file"]).open(encoding="utf-8-sig", newline="") as f:
                self.usage = {r[0]: (r[1], float(r[2])) for r in csv.reader(f) if len(r) == 3 and len(r[0]) == 3 and set(r[0]) <= set(_RNA)}
            self.maximum = {aa: max(f for a, f in self.usage.values() if a == aa) for aa, _ in self.usage.values()}
        else:
            raise ValueError(f"unknown RNA mode {mode!r}")

    def _transform(self, doc):
        p = self.params
        _req_keys(doc, [p["seq_key"]])
        seq = doc[p["seq_key"]]
        if isinstance(seq, str) and p["mode"] == "synonymous_codon":
            seq, doc = seq.strip().upper(), {p["seq_key"]: seq.strip().upper()}
        _check(isinstance(seq, str) and len(seq) == p["length"] and set(seq) <= set(_RNA), "invalid RNA sequence")
        gc, homo = (seq.count("G") + seq.count("C")) / len(seq), max((len(m.group()) for m in re.finditer(r"(.)\1*", seq)), default=0)
        if p["mode"] == "nucleotide":
            cat, valid, invalid = [_RNA.index(c) for c in seq], 0, 0
            if self.structure is not None:
                _check(len(self.structure) == len(seq), "structure length mismatch")
                stack = []
                for i, ch in enumerate(self.structure):
                    if ch == "(":
                        stack.append(i)
                    elif ch == ")":
                        _check(stack, "unbalanced structure")
                        valid += seq[stack.pop()] + seq[i] in ("AU", "UA", "GC", "CG", "GU", "UG")
                _check(not stack, "unbalanced structure")
                invalid = self.structure.count("(") - valid
            denom = max(valid + invalid, 1)
            return doc, cat + _freqs(seq, 1) + _freqs(seq, 2) + _freqs(seq, 3) + [gc, homo, valid / denom, invalid / denom]
        codons = [seq[i:i + 3] for i in range(0, len(seq), 3)]
        cai = math.exp(sum(math.log(self.usage[c][1] / self.maximum[self.usage[c][0]]) for c in codons) / len(codons))
        return doc, [_KMER_IDX[3][c] for c in codons] + _freqs(seq, 1) + _freqs(seq, 2) + [gc, sum(c[2] in "GC" for c in codons) / len(codons), homo, cai]


class ProteinSequenceEncoder(BaseDBEncoder):
    def __init__(self, case, params, version):
        super().__init__(case, params, version)
        self._dims(cat=params["length"], cont=params["length"] * 20 + 5)
    def _transform(self, doc):
        _req_keys(doc, [self.params["seq_key"]])
        _check(isinstance(seq := doc[self.params["seq_key"]], str) and len(seq) == self.params["length"] and all(c in D609_AMINO_ACIDS for c in seq), "invalid protein")
        return doc, list(protein_features(seq))


class DiscreteSubsetEncoder(BaseDBEncoder):
    def __init__(self, case, params, version):
        super().__init__(case, params, version)
        p, mode = params, params["mode"]
        if mode == "unsigned_ids":
            self.vocab = list(range(p.get("id_start", 0), p.get("id_start", 0) + p["universe_size"]))
        elif mode in ("unsigned_names", "signed_regulation"):
            self.vocab = [x["id"] if isinstance(x, dict) else x for x in _read(self.root, p["vocab_file"])[p["vocab_key"]]]
        else:
            raise ValueError(f"unknown subset mode {mode!r}")
        _check(len(set(self.vocab)) == len(self.vocab), "duplicate vocabulary")
        self.index = {v: i for i, v in enumerate(self.vocab)}
        self._dims(tan=len(self.vocab) * (3 if mode == "signed_regulation" else 1), cont=4 if mode == "signed_regulation" else 0)

    def _transform(self, doc):
        p, mode = self.params, self.params["mode"]
        keys = [p["ko_key"], p["up_key"], p["down_key"]] if mode == "signed_regulation" else [p["key"]]
        _req_keys(doc, keys)
        vals, norm, seen, counts = [], {}, set(), []
        for k in keys:
            _check(isinstance(items := doc[k], list), "invalid subset")
            items = [_exact_int(x) for x in items] if mode == "unsigned_ids" else items
            _check(len(items) == len(set(items)) and all(x in self.index for x in items) and not seen.intersection(items), "invalid subset item")
            seen.update(items)
            counts.append(len(items))
            norm[k] = sorted(items)
            arr = [0.0] * len(self.vocab)
            for item in items:
                arr[self.index[item]] = 1.0
            vals += arr
        if mode == "signed_regulation":
            _check(1 <= sum(counts) <= p["max_total"], "invalid number of interventions")
            vals += counts + [sum(counts)]
        else:
            _check(p.get("min_count", 0) <= counts[0] <= p.get("max_count", len(self.vocab)), "invalid subset size")
        return norm, vals


class BinaryStructureEncoder(BaseDBEncoder):
    def __init__(self, case, params, version):
        super().__init__(case, params, version)
        if params["mode"] == "pump_bitstrings":
            self._dims(tan=len(params["keys"]) * params["bits_per_key"], cont=2 * len(params["keys"]))
        elif params["mode"] == "photonics_grid":
            self._dims(tan=params["block_grid"] ** 2, cont=16)
        else:
            raise ValueError("unknown binary structure mode")

    def _transform(self, doc):
        p = self.params
        if p["mode"] == "pump_bitstrings":
            _req_keys(doc, p["keys"])
            bits, duty, sw = [], [], []
            for k in p["keys"]:
                _check(isinstance(s := doc[k], str) and len(s) == p["bits_per_key"] and not (set(s) - {"0", "1"}), "invalid pump schedule")
                bits.extend(int(x) for x in s)
                duty.append(s.count("1") / len(s))
                sw.append(sum(a != b for a, b in zip(s, s[1:])))
            return doc, bits + duty + sw
        h, w, blocks = p["height"], p["width"], p["block_grid"]
        _check(h % blocks == 0 and w % blocks == 0, "grid must divide evenly into blocks")
        if set(doc) == {p["grid_key"]}:
            grid = np.asarray(doc[p["grid_key"]], dtype=object)
            _check(grid.shape == (h, w) and all(type(x) is int and x in (0, 1) for x in grid.flat), "invalid grid")
            grid = grid.astype(float)
        elif set(doc) == {p["bands_key"]}:
            rows = []
            for band in doc[p["bands_key"]]:
                _check(isinstance(band, list) and len(band) == 3, "invalid band")
                bh, start, runs = _strict_int(band[0]), _strict_int(band[1]), band[2]
                _check(bh > 0 and start in (0, 1) and isinstance(runs, list), "invalid band")
                row, bit = [], start
                for r in runs:
                    _check((r := _strict_int(r)) > 0, "invalid run")
                    row.extend([bit] * r)
                    bit = 1 - bit
                _check(len(row) == w, "invalid band width")
                rows.extend([row] * bh)
            _check(len(rows) == h, "invalid band height")
            grid = np.asarray(rows, dtype=float)
        else:
            raise ValueError("expected grid or bands")
        density = grid.reshape(blocks, h // blocks, blocks, w // blocks).mean(axis=(1, 3)).ravel()
        fft = np.abs(np.fft.rfft2(grid)) ** 2 / (h * w) ** 2
        energy = [float(fft[i, j]) for i in range(3) for j in range(5) if (i, j) not in ((0, 0), (0, 1))]
        stats = [float(grid.mean()), float(np.abs(np.diff(grid, axis=0)).sum()), float(np.abs(np.diff(grid, axis=1)).sum())] + energy
        bands = []
        for row in grid.astype(int).tolist():
            runs = [len(list(g)) for _, g in itertools.groupby(row)]
            if bands and bands[-1][1:] == [row[0], runs]:
                bands[-1][0] += 1
            else:
                bands.append([1, row[0], runs])
        return {p["bands_key"]: bands}, density.tolist() + stats


class PermutationEncoder(BaseDBEncoder):
    def __init__(self, case, params, version):
        super().__init__(case, params, version)
        wl = np.asarray(_read(self.root, params["workloads_file"]), dtype=float)
        _check(wl.shape == (params["length"], 4) and np.isfinite(wl).all(), "invalid workload table")
        self.workloads = wl.sum(axis=1)
        self._dims(cont=params["length"] + params["n_buckets"])
    def _transform(self, doc):
        p = self.params
        _req_keys(doc, [p["key"]])
        _check(isinstance(doc[p["key"]], list), "invalid permutation")
        order = [_exact_int(x) for x in doc[p["key"]]]
        _check(sorted(order) == list(range(1, p["length"] + 1)), "invalid permutation")
        ranks, denom = [0.0] * p["length"], max(p["length"] - 1, 1)
        for i, job in enumerate(order):
            ranks[job - 1] = i / denom
        cum, pos = np.cumsum(self.workloads[np.asarray(order) - 1]), np.linspace(1, p["length"], p["n_buckets"], dtype=int) - 1
        return {p["key"]: order}, ranks + (cum[pos] / cum[-1] if cum[-1] else np.zeros(p["n_buckets"])).tolist()


_ENCODERS = {c.__name__: c for c in (ContinuousVectorEncoder, MixedVectorEncoder, MolecularSMILESEncoder, RNASequenceEncoder,
                                     ProteinSequenceEncoder, DiscreteSubsetEncoder, BinaryStructureEncoder, PermutationEncoder)}
def make_encoder(case):
    cfg = case.bo["encoder"]
    try:
        return _ENCODERS[cfg["name"]](case, cfg["params"], cfg["version"])
    except KeyError as exc:
        raise ValueError(f"unknown DB50 encoder {cfg.get('name')!r}") from exc
