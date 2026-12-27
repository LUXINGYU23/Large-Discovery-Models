"""Scripted Responses upstream for d085, d609, and Discovery-Bench smoke tests."""

import argparse
import copy
import csv
import json
import re
import socket
from pathlib import Path

from aiohttp import web

from ldm_rl.cases.config import load_case
from ldm_rl.testing.fake_model import _events, _response

_DRUGLIKE_SMILES = (
    "CC(=O)Nc1ccc(O)cc1",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "COc1ccc2cc(C(C)C(=O)O)ccc2c1",
    "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "CCOc1ccc(NC(C)=O)cc1",
    "CCN(CC)CC(=O)Nc1c(C)cccc1C",
    "CCOC(=O)c1ccc(N)cc1",
    "CC(C)NCC(O)COc1cccc2ccccc12",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CC(C(=O)O)c1ccc(-c2ccccc2)c(F)c1",
    "CC(C(=O)O)c1cccc(C(=O)c2ccccc2)c1",
    "Cc1ccc(C(=O)Nc2ccccc2)cc1",
    "COc1ccc(C(=O)Nc2ccccc2)cc1",
    "Fc1ccc(C(=O)Nc2ccccc2)cc1",
    "Clc1ccc(C(=O)Nc2ccccc2)cc1",
    "CCc1ccc(C(=O)Nc2ccccc2)cc1",
    "Cc1ccc(NC(=O)c2ccc(C)cc2)cc1",
    "COc1ccc(NC(=O)c2ccc(F)cc2)cc1",
    "CC(C)c1ccc(C(=O)Nc2ccccc2)cc1",
    "O=C(Nc1ccccc1)c1ccc2ccccc2c1",
    "Cc1ccc(C(=O)NCc2ccccc2)cc1",
    "COc1ccc(C(=O)NCc2ccccc2)cc1",
    "Fc1ccc(C(=O)NCc2ccccc2)cc1",
    "O=C(NCc1ccccc1)c1ccncc1",
    "Cc1ccnc(NC(=O)c2ccccc2)c1",
    "COc1ccc(CNc2ccccc2)cc1",
    "O=C(c1ccccc1)N1CCOCC1",
    "Cc1ccc(C(=O)N2CCOCC2)cc1",
    "COc1ccc(C(=O)N2CCOCC2)cc1",
    "Fc1ccc(C(=O)N2CCOCC2)cc1",
    "Clc1ccc(C(=O)N2CCOCC2)cc1",
    "O=C(c1ccccc1)N1CCCCC1",
    "Cc1ccc(C(=O)N2CCCCC2)cc1",
    "COc1ccc(C(=O)N2CCCCC2)cc1",
    "Fc1ccc(C(=O)N2CCCCC2)cc1",
    "O=C(c1ccncc1)N1CCCCC1",
)

_NEUTRAL_AAS = "AGILMVSTNQ"
_RNA_BASES = "ACGU"


def d609_peptide(index):
    """Encode a unique counter as a hydrophilic synthetic peptide."""
    alphabet = "GNQST"
    if not 0 <= index < len(alphabet) ** 11:
        raise ValueError("synthetic peptide counter exhausted")
    chars = []
    for _ in range(11):
        chars.append(alphabet[index % len(alphabet)])
        index //= len(alphabet)
    return "".join(chars)


def _read_public_json(case, filename):
    path = Path(case.root) / "public" / filename
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _starter_from_spec(spec):
    for key in (
        "starter_baseline_candidate",
        "baseline_candidate",
        "baseline_starting_point",
        "baseline_candidate_x_S0",
        "reference_baseline_candidate",
        "starter_baseline",
    ):
        val = spec.get(key)
        if isinstance(val, dict):
            if isinstance(val.get("candidate"), dict):
                return copy.deepcopy(val["candidate"])
            return copy.deepcopy(val)
    anchors = spec.get("anchors")
    if isinstance(anchors, dict) and isinstance(anchors.get("baseline_candidate"), dict):
        return copy.deepcopy(anchors["baseline_candidate"])
    baseline = spec.get("baseline")
    if isinstance(baseline, dict):
        if isinstance(baseline.get("candidate"), dict):
            return copy.deepcopy(baseline["candidate"])
        if "mrna_sequence" in baseline:
            return {"mrna_sequence": baseline["mrna_sequence"]}
        if "smiles" in baseline and len(baseline) > 1:
            return {"smiles": baseline["smiles"]}
        return copy.deepcopy(baseline)
    for spec_key, cand_key in (
        ("baseline_fourier_coeffs", "fourier_coeffs"),
        ("baseline_smiles", "smiles"),
        ("baseline_half_stack", "half_stack"),
        ("baseline_delta_kJ_mol", "delta_kJ_mol"),
    ):
        if spec_key in spec:
            return {cand_key: copy.deepcopy(spec[spec_key])}
    return None


def _step_within_bounds(val, lo, hi, step):
    """Move val by +step or -step while staying strictly inside [lo, hi]."""
    v = float(val)
    lo_f, hi_f = float(lo), float(hi)
    if v + step <= hi_f:
        return v + step
    if v - step >= lo_f:
        return v - step
    span = hi_f - lo_f
    return lo_f + ((v - lo_f + step) % span) if span > 0 else lo_f


def _perturb_nested_list(arr, index, eps=1e-3, bounds=None):
    """Apply a tiny deterministic perturbation to a 1D or 2D numeric list."""
    out = copy.deepcopy(arr)
    if not out:
        return out
    if isinstance(out[0], list):
        rows, cols = len(out), len(out[0])
        total = rows * cols
        pos = index % total
        r, c = divmod(pos, cols)
        step = ((index // total) + 1) * eps
        if bounds is not None and isinstance(bounds[0], (int, float)):
            out[r][c] = _step_within_bounds(out[r][c], bounds[0], bounds[1], step)
        else:
            out[r][c] = float(out[r][c]) + step
        return out
    pos = index % len(out)
    step = ((index // len(out)) + 1) * eps
    if bounds is not None:
        lo, hi = (bounds[0], bounds[1]) if isinstance(bounds[0], (int, float)) else bounds[pos]
        out[pos] = _step_within_bounds(out[pos], lo, hi, step)
    else:
        out[pos] = float(out[pos]) + step
    return out


def _synthetic_continuous(case, params, spec, index):
    mode = params.get("mode", "flat_list")
    starter = _starter_from_spec(spec)
    if mode == "flat_list":
        key = params["key"]
        inline_bounds = params.get("bounds")
        if starter is not None and key in starter:
            if index == 0:
                return {key: copy.deepcopy(starter[key])}
            doc = {key: copy.deepcopy(starter[key])}
            if params.get("scale_invariant_unit_max"):
                vec = [float(v) for v in doc[key]]
                max_idx = max(range(len(vec)), key=lambda i: abs(vec[i]))
                free = [i for i in range(len(vec)) if i != max_idx] or list(range(len(vec)))
                pos = free[(index - 1) % len(free)]
                step = 0.05 * (((index - 1) // len(free)) + 1)
                lo, hi = (inline_bounds[0], inline_bounds[1]) if inline_bounds else (-10.0, 10.0)
                vec[pos] = round(_step_within_bounds(vec[pos], lo, hi, step), 6)
                doc[key] = vec
                return doc
            if params.get("window_height_pairs"):
                vec = [float(v) for v in doc[key]]
                paired = {idx for pair in params["window_height_pairs"] for idx in pair}
                free = [i for i in range(len(vec)) if i not in paired] or list(range(len(vec)))
                pos = free[(index - 1) % len(free)]
                lo, hi = inline_bounds[pos] if inline_bounds else (vec[pos] - 1.0, vec[pos] + 1.0)
                step = 0.05 * (hi - lo) * (((index - 1) // len(free)) + 1)
                vec[pos] = round(_step_within_bounds(vec[pos], lo, hi, step), 6)
                doc[key] = vec
                return doc
            eps = 1e-4 if case.case_id in ("d517", "d518", "d689", "d793", "d801") else 1e-3
            doc[key] = _perturb_nested_list(doc[key], index, eps=eps, bounds=inline_bounds)
            return doc
        bounds = _read_public_json(case, params["bounds_file"]) if params.get("bounds_file") else {}
        lb, ub = bounds.get("lb"), bounds.get("ub")
        length = params["length"]
        if inline_bounds and not (lb and ub):
            if isinstance(inline_bounds[0], (int, float)):
                lb, ub = [float(inline_bounds[0])] * length, [float(inline_bounds[1])] * length
            else:
                lb = [float(b[0]) for b in inline_bounds]
                ub = [float(b[1]) for b in inline_bounds]
        if lb and ub and len(lb) == length:
            vals = [
                float(lo) + ((0.2 + 0.6 * (((index * 7 + j * 13) % 97) / 96.0)) * (float(hi) - float(lo)))
                for j, (lo, hi) in enumerate(zip(lb, ub, strict=True))
            ]
        else:
            vals = [0.1 * ((index + j) % 19) for j in range(length)]
        return {key: vals}
    if mode == "concat_lists":
        fields = params["fields"]
        if starter is not None and all(f["key"] in starter for f in fields):
            if index == 0:
                return {f["key"]: copy.deepcopy(starter[f["key"]]) for f in fields}
            doc = {f["key"]: copy.deepcopy(starter[f["key"]]) for f in fields}
            if case.case_id == "d562":
                # Preserve strictly increasing times_min in (0, 60) and nondecreasing methanol_pct in [10, 30].
                delta_t = 0.25 * ((index % 8) + 1)
                delta_m = 0.2 * (((index // 8) % 8) + 1)
                doc["times_min"] = [round(float(t) + delta_t, 4) for t in doc["times_min"]]
                doc["methanol_pct"] = [min(30.0, round(float(m) + delta_m, 4)) for m in doc["methanol_pct"]]
                return doc
            first_field = fields[0]
            first_key = first_field["key"]
            if first_field.get("scalar"):
                lo, hi = first_field.get("bounds", [0.0, 10.0])
                doc[first_key] = round(_step_within_bounds(doc[first_key], lo, hi, 0.05 * index), 6)
            else:
                doc[first_key] = _perturb_nested_list(
                    doc[first_key], index, eps=1e-3, bounds=first_field.get("bounds")
                )
            return doc
        out = {}
        for f in fields:
            b = f.get("bounds")
            if f.get("scalar"):
                lo, hi = b if b else (0.0, 1.0)
                out[f["key"]] = round(float(lo) + (0.2 + 0.05 * (index % 15)) * (float(hi) - float(lo)), 6)
            elif b:
                lo, hi = float(b[0]), float(b[1])
                out[f["key"]] = [
                    round(lo + (0.2 + 0.6 * (((index * 7 + j * 11) % 97) / 96.0)) * (hi - lo), 6)
                    for j in range(f["length"])
                ]
            else:
                out[f["key"]] = [0.05 * ((index + j) % 11) for j in range(f["length"])]
        return out
    if mode == "flat_dict":
        wrapper = params.get("wrapper_key")
        names = params["param_names"]
        bounds_map = params["bounds"]
        if starter is not None:
            raw_inner = starter.get(wrapper) if wrapper else starter
            if isinstance(raw_inner, dict) and all(k in raw_inner for k in names):
                inner = {k: float(raw_inner[k]) for k in names}
            else:
                inner = {k: 0.5 * (float(bounds_map[k][0]) + float(bounds_map[k][1])) for k in names}
        else:
            inner = {k: 0.5 * (float(bounds_map[k][0]) + float(bounds_map[k][1])) for k in names}
        if index > 0:
            constrained = {k for rule in params.get("ordering_constraints", ()) for k in rule[:2]}
            free = [k for k in names if k not in constrained] or list(names)
            target = free[(index - 1) % len(free)]
            lo, hi = float(bounds_map[target][0]), float(bounds_map[target][1])
            step = (hi - lo) * min(0.35, 0.02 * (((index - 1) // len(free)) + 1))
            inner[target] = round(_step_within_bounds(inner[target], lo, hi, step), 8)
        return {wrapper: inner} if wrapper else inner
    if mode == "nested_dict_keys":
        root_key = params["root_key"]
        outer_keys = params["outer_keys"]
        inner_keys = params["inner_keys"]
        schema_units = (spec.get("candidate_schema") or {}).get(root_key) or {}
        units = {}
        for o_idx, outer in enumerate(outer_keys):
            bounds_map = schema_units.get(outer, {})
            entry = {}
            for i_idx, inner in enumerate(inner_keys):
                lo, hi = bounds_map.get(inner, [0.1, 1.0])
                if inner == "K":
                    val = float(lo) + (0.25 + 0.02 * ((index + o_idx) % 25)) * (float(hi) - float(lo))
                else:
                    val = float(lo) + (0.15 + 0.01 * ((index + i_idx) % 20)) * (float(hi) - float(lo))
                entry[inner] = round(val, 6)
            units[outer] = entry
        return {root_key: units}
    if mode == "d218_iss":
        doc = copy.deepcopy(starter) if starter is not None else {
            k: {"damping": 2.5, "stiffness": -20.0, "filters": []} for k in params["outer_keys"]
        }
        if index > 0:
            target = params["outer_keys"][index % len(params["outer_keys"])]
            doc[target]["damping"] = round(float(doc[target]["damping"]) + 0.05 * (index // 3 + 1), 4)
        return doc
    if mode == "fourier_2d":
        if starter is not None:
            if index == 0:
                return starter
            doc = copy.deepcopy(starter)
            r_cos = doc[params["r_key"]]
            center = len(r_cos[0]) // 2
            r_cos[1][center] = float(r_cos[1][center]) + 1e-4 * index
            return doc
        m_max, n_max = params["m_max"], params["n_max"]
        r_cos = [[0.0] * (2 * n_max + 1) for _ in range(m_max)]
        z_sin = [[0.0] * (2 * n_max + 1) for _ in range(m_max)]
        r_cos[0][n_max] = 1.0
        r_cos[1][n_max] = 0.1 + 1e-4 * index
        z_sin[1][n_max] = 0.1
        return {params["nfp_key"]: params["allowed_nfp"][0], params["r_key"]: r_cos, params["z_key"]: z_sin}
    raise ValueError(f"unsupported continuous mode {mode!r}")


def _synthetic_mixed(case, params, spec, index):
    mode = params["mode"]
    starter = _starter_from_spec(spec)
    if mode == "d049_layers":
        doc = copy.deepcopy(starter) if starter is not None else {
            params["key"]: [{"material": params["materials"][0], "thickness_nm": 500.0}]
        }
        if index > 0:
            layers = doc[params["key"]]
            pos = index % len(layers)
            layers[pos]["thickness_nm"] = round(float(layers[pos]["thickness_nm"]) + 1.5 * ((index // len(layers)) + 1), 3)
        return doc
    if mode == "d018_oven":
        key = params.get("key", "segments")
        doc = {key: copy.deepcopy(starter[key])} if (starter and key in starter) else {
            key: [
                {"end_C": 160.0, "rate_C_per_min": 20.0, "hold_min": 2.0},
                {"end_C": 320.0, "rate_C_per_min": 20.0, "hold_min": 15.0},
            ]
        }
        if index > 0:
            segs = doc[key]
            last = segs[-1]
            # Increasing the final ramp rate strictly reduces total oven cycle time (always <= 60 min).
            base_rate = float(last["rate_C_per_min"])
            new_rate = round(min(52.0, base_rate + 0.5 * index), 4)
            if new_rate == base_rate and len(segs) > 1:
                segs[0]["hold_min"] = round(max(0.0, float(segs[0]["hold_min"]) - 0.05 * index), 4)
            else:
                last["rate_C_per_min"] = new_rate
        return doc
    if mode == "d294_zones":
        cap_key = params.get("cap_key", "cap")
        zones_key = params.get("zones_key", "zones")
        if starter and cap_key in starter and zones_key in starter:
            cap = float(starter[cap_key])
            zones = [[int(z[0]), float(z[1]), float(z[2])] for z in starter[zones_key]]
        else:
            cap = 0.55
            zones = [[19, 0.21, 0.28]]
        if index > 0:
            cap = round(_step_within_bounds(cap, 0.5, 1.0, 0.015 * index), 6)
        return {cap_key: cap, zones_key: zones}
    if mode == "d561_stormwater":
        if index == 0:
            return {"policy": "all_open"}
        lower = params["lower"]
        upper = params["upper"]
        vals = [
            round(
                float(lo) + (0.2 + 0.6 * (((index * 7 + j * 11) % 97) / 96.0)) * (float(hi) - float(lo)),
                6,
            )
            for j, (lo, hi) in enumerate(zip(lower, upper, strict=True))
        ]
        return {"policy": "constant_flow", "params": vals}
    if mode == "d813_gb":
        lx = float(params.get("lx", 31.85956105))
        ly = float(params.get("ly", 2.9305))
        doc = copy.deepcopy(starter) if starter is not None else {
            "dx": 0.0,
            "dy": 0.0,
            "dz_sep": 35.0,
            "core_atoms": [[(i * 0.45) % lx, (i * 0.13) % ly, 27.0 + (i % 15) * 0.9] for i in range(70)],
        }
        if index > 0:
            doc["dx"] = round((float(doc["dx"]) + 0.37 * index) % lx, 6)
            doc["dy"] = round((float(doc["dy"]) + 0.19 * index) % ly, 6)
        return doc
    if mode == "d821_sram":
        cat_keys = params["cat_keys"]
        cat_choices = params["cat_choices"]
        cont_keys = params["cont_keys"]
        cont_bounds = params["cont_bounds"]
        if starter and all(k in starter for k in cat_keys + cont_keys):
            doc = {k: starter[k] for k in cat_keys}
            doc.update({k: float(starter[k]) for k in cont_keys})
        else:
            doc = {k: cat_choices[k][0] for k in cat_keys}
            doc.update({k: 0.5 * (float(cont_bounds[k][0]) + float(cont_bounds[k][1])) for k in cont_keys})
        if index > 0:
            ck = cont_keys[(index - 1) % len(cont_keys)]
            lo, hi = float(cont_bounds[ck][0]), float(cont_bounds[ck][1])
            step = (hi - lo) * min(0.35, 0.05 * (((index - 1) // len(cont_keys)) + 1))
            doc[ck] = _step_within_bounds(doc[ck], lo, hi, step)
            catk = cat_keys[(index - 1) % len(cat_keys)]
            choices = cat_choices[catk]
            cur_i = choices.index(doc[catk]) if doc[catk] in choices else 0
            doc[catk] = choices[(cur_i + 1) % len(choices)]
        return doc
    if mode == "d822_laminate":
        key = params.get("key", "half_stack")
        length = int(params.get("length", 27))
        alphabet = [int(a) for a in params["alphabet"]]
        stack = [int(x) for x in starter[key]] if (starter and key in starter) else [alphabet[0]] * length
        if index > 0:
            pos = (index - 1) % length
            cur_i = alphabet.index(stack[pos]) if stack[pos] in alphabet else 0
            stack[pos] = alphabet[(cur_i + 1 + ((index - 1) // length)) % len(alphabet)]
        return {key: stack}
    if mode == "d830_acopf":
        doc = copy.deepcopy(starter)
        if index > 0:
            vms = doc["gen_vm_pu"]
            pos = index % len(vms)
            vms[pos] = round(min(1.055, max(0.945, float(vms[pos]) + 1e-4 * ((index // len(vms)) + 1))), 6)
        return doc
    if mode == "d860_wells":
        doc = copy.deepcopy(starter)
        if index > 0 and doc and doc.get("periods"):
            periods = doc["periods"]
            p_idx = (index - 1) % len(periods)
            wells = periods[p_idx].get("wells") or []
            if wells:
                well = wells[0]
                lo, hi = params.get("rate_bounds", [1.0, 2000000.0])
                old_rate = float(well["rate_cfd"])
                step = 25.0 * (((index - 1) // len(periods)) + 1)
                new_rate = round(_step_within_bounds(old_rate, lo, hi, step), 2)
                well["rate_cfd"] = new_rate
                if "layer_rates_cfd" in well and old_rate > 0:
                    ratio = new_rate / old_rate
                    well["layer_rates_cfd"] = [round(float(r) * ratio, 2) for r in well["layer_rates_cfd"]]
        return doc
    if mode == "d903_starts":
        doc = copy.deepcopy(starter)
        if index > 0:
            cal = _read_public_json(case, "calendar.json")
            interventions = cal.get("Interventions", {})
            keys = sorted(doc[params["key"]])
            key = keys[index % len(keys)]
            cur = int(doc[params["key"]][key])
            tmax = int(interventions.get(key, {}).get("tmax", max(cur, 52)))
            nxt = cur + 1 if cur < tmax else max(1, cur - 1)
            doc[params["key"]][key] = nxt
        return doc
    if mode == "d916_hospital":
        doc = copy.deepcopy(starter)
        if index > 0:
            adms = doc[params["admissions_key"]]
            pos = index % len(adms)
            adms[pos][0] = (int(adms[pos][0]) + 1) % 14
        return doc
    if mode == "d910_pesp":
        doc = copy.deepcopy(starter)
        if index > 0:
            csv_path = Path(case.root) / "public" / params["activities_file"]
            durs = list(doc[params["key"]])
            flex = []
            with csv_path.open(encoding="utf-8", newline="") as fh:
                for i, row in enumerate(csv.DictReader(fh)):
                    lo, hi = int(row["lower"]), int(row["upper"])
                    if hi > lo:
                        flex.append((i, lo, hi))
            pos, lo, hi = flex[(index - 1) % len(flex)]
            cur = int(durs[pos])
            durs[pos] = cur + 1 if cur < hi else lo
            doc[params["key"]] = durs
        return doc
    raise ValueError(f"unsupported mixed mode {mode!r}")


def _synthetic_smiles(params, spec, index):
    mode = params["mode"]
    starter = _starter_from_spec(spec)
    if mode == "single":
        skey = params["smiles_key"]
        if index == 0 and starter is not None and skey in starter:
            return {skey: starter[skey]}
        if (
            starter is not None
            and isinstance(starter.get(skey), str)
            and starter[skey].endswith("c1ccccc1")
            and spec.get("constraints", {}).get("must_preserve_syn_sesquinorbornene_core")
        ):
            base = starter[skey][:-len("c1ccccc1")]
            subs = (
                "c1ccc(C)cc1",
                "c1ccc(F)cc1",
                "c1ccc(CC)cc1",
                "c1ccc(OC)cc1",
                "c1ccc(Cl)cc1",
                "c1cc(C)ccc1",
                "c1cc(F)ccc1",
                "c1ccc(CCC)cc1",
                "c1cc(OC)ccc1",
                "c1ccc(C(C)C)cc1",
                "c1cc(Cl)ccc1",
                "c1ccc(OCC)cc1",
            )
            return {skey: base + subs[(index - 1) % len(subs)]}
        idx = index - 1 if (starter is not None and skey in starter) else index
        if idx < len(_DRUGLIKE_SMILES):
            return {skey: _DRUGLIKE_SMILES[idx]}
        extra = idx - len(_DRUGLIKE_SMILES) + 1
        return {skey: f"{'C' * min(extra, 12)}c1ccc(C(=O)Nc2ccccc2)cc1"}
    allowed = spec.get("allowed_canonical_smiles") or ["CCCC", "CCC", "CCCCC", "CC(C)C", "C=CCC"]
    if mode == "smiles_process":
        smiles = allowed[index % len(allowed)]
        t_cond = round(318.0 + (index % 7) * 1.5, 4)
        t_evap = round(398.0 + ((index // 7) % 7) * 1.5, 4)
        dt_sh = round(2.0 + (index % 5) * 0.5, 4)
        return {params["smiles_key"]: smiles, "t_cond_K": t_cond, "t_evap_K": t_evap, "dt_superheat_K": dt_sh}
    if mode == "binary_mixture":
        n = len(allowed)
        i = index % n
        j = (i + 1 + (index // n) % max(n - 1, 1)) % n
        return {
            params["smiles_pair_key"]: [allowed[i], allowed[j]],
            "p_cond_bar": round(2.0 + (index % 5) * 0.3, 4),
            "p_evap_bar": round(14.0 + (index % 7) * 0.5, 4),
            "dt_superheat_K": round(2.0 + (index % 4) * 0.5, 4),
            params["mole_fraction_key"]: round(0.25 + 0.05 * (index % 11), 4),
        }
    raise ValueError(f"unsupported SMILES mode {mode!r}")


def _synthetic_rna(case, params, spec, index):
    mode = params["mode"]
    seq_key = params["seq_key"]
    starter = _starter_from_spec(spec)
    if starter is not None and seq_key in starter:
        base_seq = starter[seq_key]
    elif isinstance(spec.get("baseline"), str):
        base_seq = spec["baseline"]
    else:
        base_seq = "ACGU" * (params["length"] // 4) + "ACGU"[: params["length"] % 4]
    if index == 0:
        return {seq_key: base_seq}
    if mode == "synonymous_codon":
        usage_path = Path(case.root) / "public" / params["codon_usage_file"]
        by_aa: dict[str, list[str]] = {}
        codon_to_aa: dict[str, str] = {}
        with usage_path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.reader(stream):
                if len(row) == 3 and len(row[0]) == 3 and set(row[0]) <= set(_RNA_BASES):
                    codon, aa, freq = row[0], row[1], float(row[2])
                    codon_to_aa[codon] = aa
                    if freq >= 0.2:
                        by_aa.setdefault(aa, []).append(codon)
        codons = [base_seq[i : i + 3] for i in range(0, len(base_seq), 3)]
        mutable = [i for i, c in enumerate(codons[:-1]) if len(by_aa.get(codon_to_aa.get(c, ""), ())) > 1]
        if mutable:
            slot = mutable[index % len(mutable)]
            alts = [c for c in by_aa[codon_to_aa[codons[slot]]] if c != codons[slot]]
            codons[slot] = alts[(index // len(mutable)) % len(alts)]
            if index >= len(mutable):
                slot2 = mutable[(index * 7 + 3) % len(mutable)]
                alts2 = [c for c in by_aa[codon_to_aa[codons[slot2]]] if c != codons[slot2]]
                codons[slot2] = alts2[0]
        return {seq_key: "".join(codons)}
    template = spec.get("sequence_template")
    forbidden = tuple(spec.get("forbidden_motifs") or ())
    mutable = [i for i, ch in enumerate(template) if ch == "N"] if isinstance(template, str) else list(range(len(base_seq)))
    if params.get("require_legal_pairs") and params.get("structure_file"):
        structure = _read_public_json(case, params["structure_file"]).get(params["structure_key"])
        if isinstance(structure, str) and len(structure) == len(base_seq):
            unpaired = [i for i in mutable if structure[i] == "."]
            if unpaired:
                mutable = unpaired
    chars = list(base_seq)
    if mutable:
        pos = mutable[index % len(mutable)]
        orig = chars[pos]
        for offset in range(1, 4):
            cand_base = _RNA_BASES[(_RNA_BASES.index(orig) + offset + (index // len(mutable))) % 4]
            chars[pos] = cand_base
            candidate_seq = "".join(chars)
            if not any(motif in candidate_seq for motif in forbidden):
                break
        if index >= len(mutable):
            pos2 = mutable[(index * 5 + 1) % len(mutable)]
            orig2 = chars[pos2]
            for offset in range(1, 4):
                chars[pos2] = _RNA_BASES[(_RNA_BASES.index(orig2) + offset) % 4]
                candidate_seq = "".join(chars)
                if not any(motif in candidate_seq for motif in forbidden):
                    break
    return {seq_key: "".join(chars)}


_VHH_FRAMEWORK_PREFIX = (
    "QVQLVESGGGLVQAGGSLRLSCAASGRTFSSYAMGWFRQAPGKEREFVAAISWSGGSTYY"
    "ADSVKGRFTISRDNAKNTVYLQMNSLKPEDTAVYYCAA"
)
_VHH_FRAMEWORK_SUFFIX = "WGQGTQVTVSS"


def _encode_base_alphabet(index: int, length: int, alphabet: str) -> str:
    chars = []
    val = abs(int(index))
    base = len(alphabet)
    for _ in range(length):
        chars.append(alphabet[val % base])
        val //= base
    return "".join(chars)


def _synthetic_protein(params, spec, index, *, case=None):
    seq_key = params["seq_key"]
    mode = params.get("mode", "fixed")
    if mode == "variable_length":
        min_len = int(params.get("min_length", 40))
        max_len = int(params.get("max_length", 100))
        meta = (getattr(case, "metadata", None) or {}) if case is not None else {}
        scaffold = str(params.get("scaffold") or meta.get("scaffold") or "").strip().lower()
        is_vhh = scaffold == "vhh"
        if is_vhh:
            cdr3_len = 12
            if len(_VHH_FRAMEWORK_PREFIX) + cdr3_len + len(_VHH_FRAMEWORK_SUFFIX) < min_len:
                cdr3_len = min_len - len(_VHH_FRAMEWORK_PREFIX) - len(_VHH_FRAMEWORK_SUFFIX)
            if len(_VHH_FRAMEWORK_PREFIX) + cdr3_len + len(_VHH_FRAMEWORK_SUFFIX) > max_len:
                cdr3_len = max(1, max_len - len(_VHH_FRAMEWORK_PREFIX) - len(_VHH_FRAMEWORK_SUFFIX))
            cdr3 = _encode_base_alphabet(index, cdr3_len, "GRYDTASV")
            return {seq_key: _VHH_FRAMEWORK_PREFIX + cdr3 + _VHH_FRAMEWORK_SUFFIX}
        target_len = min(max(60, min_len), max_len)
        base_seq = ("AELKRVDTGQSIPN" * ((target_len // 14) + 1))[:target_len]
        if index == 0:
            return {seq_key: base_seq}
        chars = list(base_seq)
        pos = index % len(chars)
        alts = [aa for aa in _NEUTRAL_AAS if aa != chars[pos]]
        chars[pos] = alts[(index // len(chars)) % len(alts)]
        if index >= len(chars):
            pos2 = (index * 7 + 3) % len(chars)
            alts2 = [aa for aa in _NEUTRAL_AAS if aa != chars[pos2]]
            chars[pos2] = alts2[(index // len(chars)) % len(alts2)]
        return {seq_key: "".join(chars)}
    starter = _starter_from_spec(spec)
    length = int(params["length"])
    if starter is not None and seq_key in starter:
        base_seq = starter[seq_key]
        if index == 0:
            return {seq_key: base_seq}
        chars = list(base_seq)
        neutral_positions = [i for i, aa in enumerate(chars) if aa not in "KRDE"]
        pos = neutral_positions[index % len(neutral_positions)]
        alts = [aa for aa in _NEUTRAL_AAS if aa != chars[pos]]
        chars[pos] = alts[(index // len(neutral_positions)) % len(alts)]
        return {seq_key: "".join(chars)}
    # Guarantee 0 Cys, 0 aromatic, 0 hydrophobic run, net charge 0.0, and 0 N[^P][ST] motif.
    return {seq_key: _encode_base_alphabet(index, length, "GQPST")}


def _synthetic_subset(case, params, spec, index):
    mode = params["mode"]
    starter = _starter_from_spec(spec)
    if mode == "unsigned_ids":
        key = params["key"]
        id_min = params.get("id_start", params.get("id_min", 1))
        universe = params.get("universe_size", 79)
        id_max = id_min + universe - 1
        base = list(starter[key]) if (starter and key in starter) else list(range(id_min, id_min + params.get("min_count", 61)))
        if index == 0:
            return {key: base}
        selected = list(base)
        if not selected:
            first = id_min + ((index - 1) % universe)
            if index <= universe:
                return {key: [first]}
            second = id_min + ((index - 1 + ((index - 1) // universe)) % universe)
            if second == first:
                second = id_min + ((first - id_min + 1) % universe)
            return {key: sorted([first, second])}
        unselected = [i for i in range(id_min, id_max + 1) if i not in set(selected)]
        s_idx = index % len(selected)
        u_idx = (index // len(selected)) % len(unselected)
        selected[s_idx] = unselected[u_idx]
        if index >= len(selected) * len(unselected):
            s_idx2 = (index + 1) % len(selected)
            u_idx2 = (u_idx + 1) % len(unselected)
            selected[s_idx2] = unselected[u_idx2]
        return {key: sorted(selected)}
    if mode == "unsigned_names":
        key = params["key"]
        if "allowed_reactions" in spec:
            pool = list(spec["allowed_reactions"])
        elif "candidate_reactions" in spec:
            pool = [r["id"] if isinstance(r, dict) else r for r in spec["candidate_reactions"]]
        else:
            pool = list(starter[key]) if starter else ["R1", "R2"]
        if index == 0 and starter and key in starter:
            return starter
        chosen = list(starter[key]) if (starter and key in starter) else [pool[0]]
        pool_set = set(chosen)
        alts = [r for r in pool if r not in pool_set]
        if alts:
            pos = index % len(chosen)
            chosen[pos] = alts[index % len(alts)]
        return {key: chosen}
    if mode == "signed_regulation":
        vocab_doc = _read_public_json(case, params.get("vocab_file", "candidates_etoh.json"))
        pool = list(vocab_doc.get("candidate_ids", []))
        if index == 0 and starter is not None:
            return starter
        ko = list((starter or {}).get(params.get("ko_key", "knockouts"), []))
        up = list((starter or {}).get(params.get("up_key", "up_regulations"), []))
        down = list((starter or {}).get(params.get("down_key", "down_regulations"), []))
        used = set(ko) | set(up) | set(down)
        alts = [r for r in pool if r not in used]
        if alts:
            alt = alts[index % len(alts)]
            if len(ko) + len(up) + len(down) < params.get("max_total", 5):
                down = [alt]
            elif ko:
                ko[0] = alt
            else:
                ko = [alt]
        return {
            params.get("ko_key", "knockouts"): ko,
            params.get("up_key", "up_regulations"): up,
            params.get("down_key", "down_regulations"): down,
        }
    raise ValueError(f"unsupported subset mode {mode!r}")


def _synthetic_binary(params, spec, index):
    mode = params["mode"]
    starter = _starter_from_spec(spec)
    if mode == "pump_bitstrings":
        keys = params["keys"]
        doc = copy.deepcopy(starter) if starter is not None else {k: "1" * params.get("bits_per_key", 24) for k in keys}
        if index > 0:
            bits_per = params.get("bits_per_key", 24)
            k_idx, b_idx = divmod(index % (len(keys) * bits_per), bits_per)
            key = keys[k_idx]
            bits = list(doc[key])
            bits[b_idx] = "0" if bits[b_idx] == "1" else "1"
            doc[key] = "".join(bits)
        return doc
    if mode == "photonics_grid":
        if index == 0 and starter is not None:
            return starter
        w1 = 20 + ((index * 2) % 60)
        w2 = 100 - w1
        top_w = 56 + ((index // 30) % 5) * 2
        return {"bands": [[40, 0, [top_w, 40, 120 - top_w]], [80, 0, [w1, 60, w2]], [40, 0, [top_w, 40, 120 - top_w]]]}
    if mode == "continuous_rle_grid":
        bands_key = params.get("bands_key", "bands")
        h = int(params.get("height", 200))
        w = int(params.get("width", 100))
        if index == 0 and starter is not None and bands_key in starter:
            return {bands_key: copy.deepcopy(starter[bands_key])}
        fluid_w = 10 + ((index * 5) % (w - 20))
        top_h = 50 + ((index * 13) % (h - 100))
        val = round(0.2 + 0.05 * (index % 15), 4)
        return {
            bands_key: [
                [top_h, [[w - fluid_w, 0.0], [fluid_w, 1.0]]],
                [h - top_h, [[w - fluid_w, 0.0], [fluid_w, val]]],
            ]
        }
    if mode == "mirror_half_grid":
        key = params.get("key", "half_grid")
        h = int(params.get("height", 118))
        hw = int(params.get("half_width", 23))
        if index == 0:
            return {key: ["1" * hw] * 53 + ["0" * hw] * (h - 53)}
        cut = 40 + ((index * 3) % 45)
        rows = ["1" * hw] * cut + ["0" * hw] * (h - cut)
        r_idx = (index * 7) % h
        c_idx = (index * 5) % hw
        chars = list(rows[r_idx])
        chars[c_idx] = "0" if chars[c_idx] == "1" else "1"
        rows[r_idx] = "".join(chars)
        return {key: rows}
    raise ValueError(f"unsupported binary mode {mode!r}")


def _synthetic_permutation(params, spec, index):
    key = params["key"]
    starter = _starter_from_spec(spec)
    order = list(starter[key]) if (starter and key in starter) else list(range(1, params["length"] + 1))
    if index > 0:
        n = len(order)
        i = (index - 1) % (n - 1)
        j = (i + 1 + ((index - 1) // (n - 1))) % n
        if i == j:
            j = (i + 1) % n
        order[i], order[j] = order[j], order[i]
    return {key: order}


def synthetic_db_candidate(case, index: int) -> dict:
    """Build a deterministic, schema-valid synthetic candidate for a discovery_bench case."""
    spec = _read_public_json(case, "public_spec.json")
    enc_cfg = case.bo["encoder"]
    name = enc_cfg["name"]
    params = enc_cfg.get("params", {})
    if name == "ContinuousVectorEncoder":
        return _synthetic_continuous(case, params, spec, index)
    if name == "MixedVectorEncoder":
        return _synthetic_mixed(case, params, spec, index)
    if name == "MolecularSMILESEncoder":
        return _synthetic_smiles(params, spec, index)
    if name == "RNASequenceEncoder":
        return _synthetic_rna(case, params, spec, index)
    if name == "ProteinSequenceEncoder":
        return _synthetic_protein(params, spec, index, case=case)
    if name == "DiscreteSubsetEncoder":
        return _synthetic_subset(case, params, spec, index)
    if name == "BinaryStructureEncoder":
        return _synthetic_binary(params, spec, index)
    if name == "PermutationEncoder":
        return _synthetic_permutation(params, spec, index)
    raise ValueError(f"unsupported discovery_bench encoder {name!r}")


def _match_case_from_message(app, message_text: str):
    cases_by_id = app.get("cases_by_id") or {}
    if cases_by_id:
        lower_msg = message_text.lower()
        for cid in sorted(cases_by_id, key=len, reverse=True):
            if re.search(rf"\b{re.escape(cid)}\b", lower_msg):
                return cases_by_id[cid]
    return app.get("case_config")


async def response(request):
    body = await request.json()
    model = body.get("model")
    episodes = Path(request.app["data_root"]) / "episodes/inject"
    finished = any(episodes.rglob(f"{model}/p0-a0/record.json")) if model else False
    if model in ("retry-provider", "retry-throttled") and not finished:
        status = 500 if model == "retry-provider" else 429
        return web.json_response(
            {"error": {"message": "injected failure", "type": "server_error"}},
            status=status,
            headers={"Retry-After": "0"},
        )
    if model == "no-retry-long":
        return web.json_response(
            {
                "error": {
                    "message": "This model's maximum context length has been exceeded.",
                    "type": "invalid_request_error",
                    "code": "context_length_exceeded",
                }
            },
            status=400,
        )
    messages = body["input"]
    latest = max(i for i, item in enumerate(messages) if item.get("role") == "user")
    after = messages[latest + 1 :]
    main = any(tool.get("name") == "submit_research" for tool in body["tools"])
    if any(item.get("type") == "function_call" for item in after):
        turn = {"text": "Done."}
    elif main:
        turn = {"function_calls": [{"name": "submit_research", "arguments": {"brief": "Explore."}}]}
    else:
        content = json.dumps(messages[latest])
        start = 1.25 if "Round 1 of 2" in content else 0.5
        base = {
            "model_weights": [1, 1, 1],
            "memory": 1,
            "penetration": 1,
            "surface_share": 0,
            "mix": 1,
            "wind_power": 1,
            "strat": 1,
            "mix_depth": 1,
            "weather": 0,
        }
        case_config = _match_case_from_message(request.app, content)
        if request.app["case"] == "d609" and case_config is None:
            # The counter is shared by all requests to produce distinct synthetic peptides.
            number = request.app["counter"]
            request.app["counter"] += 1
            payloads = [{"peptide_11": d609_peptide(number * 2 + offset)} for offset in range(2)]
        elif case_config is not None and case_config.backend == "discovery_bench":
            counters = request.app["case_counters"]
            number = counters.get(case_config.case_id, 0)
            counters[case_config.case_id] = number + 1
            payloads = [synthetic_db_candidate(case_config, number * 2 + offset) for offset in range(2)]
        else:
            payloads = [{**base, "model_share": start + i * 0.25} for i in range(2)]
        calls = [
            {"name": "write", "arguments": {"path": f"c{i}.json", "content": json.dumps(payloads[i])}}
            for i in range(2)
        ]
        calls.append({"name": "submit_candidates", "arguments": {"candidates": ["c0.json", "c1.json"]}})
        turn = {"function_calls": calls}
    result = _response(turn, body.get("model", "fake"))
    stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await stream.prepare(request)
    for event in _events(result):
        await stream.write(f'event: {event["type"]}\ndata: {json.dumps(event)}\n\n'.encode())
    await stream.write(b"data: [DONE]\n\n")
    await stream.write_eof()
    return stream


def main():
    parser = argparse.ArgumentParser(description="Fake Responses upstream for campaigns")
    parser.add_argument("--port-file", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--case", default="d085", help="Case ID (d085, d609, d304, ...) or path to case.yaml")
    parser.add_argument("--cases-dir", type=Path, default=None, help="Directory of materialized case subdirectories for multi-case serving")
    parser.add_argument("--listen", default="0.0.0.0")
    args = parser.parse_args()
    app = web.Application()
    app["data_root"] = args.data_root
    app["case"] = args.case
    app["case_config"] = None
    app["cases_by_id"] = {}
    app["case_counters"] = {}
    if args.cases_dir is not None:
        cases_root = args.cases_dir.expanduser().resolve()
        for yaml_path in sorted(cases_root.glob("*/case.yaml")):
            loaded = load_case(yaml_path, m=1)
            app["cases_by_id"][loaded.case_id.lower()] = loaded
    elif args.case not in ("d085", "d609"):
        loaded = load_case(args.case, m=1)
        if loaded.case_id == "d609":
            app["case"] = "d609"
        elif loaded.case_id == "dev_d085":
            app["case"] = "d085"
        else:
            app["case"] = loaded.case_id
            app["case_config"] = loaded
    app["counter"] = 0
    app.router.add_post("/v1/responses", response)
    sock = socket.socket()
    sock.bind((args.listen, 0))
    sock.listen()
    args.port_file.write_text(str(sock.getsockname()[1]))
    web.run_app(app, sock=sock, print=None, access_log=None)


if __name__ == "__main__":
    main()
