"""Scripted Responses upstream for d085, d609, and Discovery-Bench smoke tests."""
import argparse
import csv
import json
import socket
from pathlib import Path

from aiohttp import web

from ldm_rl.cases.config import load_case
from ldm_rl.testing.fake_model import _events, _response

_SMILES = ("CC(=O)Nc1ccc(O)cc1 CC(C)Cc1ccc(C(C)C(=O)O)cc1 COc1ccc2cc(C(C)C(=O)O)ccc2c1 "
           "Cn1c(=O)c2c(ncn2C)n(C)c1=O CCOc1ccc(NC(C)=O)cc1 CCN(CC)CC(=O)Nc1c(C)cccc1C "
           "CCOC(=O)c1ccc(N)cc1 CC(C)NCC(O)COc1cccc2ccccc12 CC(=O)Oc1ccccc1C(=O)O").split()
_SKEYS = ("starter_baseline_candidate", "baseline_candidate", "baseline_starting_point",
          "baseline_candidate_x_S0", "reference_baseline_candidate", "starter_baseline")
_D085 = {"model_weights": [1, 1, 1], "memory": 1, "penetration": 1, "surface_share": 0,
         "mix": 1, "wind_power": 1, "strat": 1, "mix_depth": 1, "weather": 0}
_pub = lambda c, n: json.loads(p.read_text("utf-8-sig")) if (p := Path(c.root) / "public" / n).is_file() else {}
_cp = lambda v: json.loads(json.dumps(v))
def d609_peptide(index):
    if not 0 <= index < 5 ** 11:
        raise ValueError("synthetic peptide counter exhausted")
    return "".join("GNQST"[(index // 5 ** i) % 5] for i in range(11))
def _starter(spec):
    v = next((spec[k] for k in _SKEYS if isinstance(spec.get(k), dict)), None) or (
        a.get("baseline_candidate") if isinstance(a := spec.get("anchors"), dict) else None)
    if isinstance(v, dict):
        return _cp(v)
    if isinstance(b := spec.get("baseline"), dict):
        return {"mrna_sequence": b["mrna_sequence"]} if "mrna_sequence" in b else _cp(b)
    return None
def _perturb(arr, idx, eps=1e-3):
    out = _cp(arr)
    if out and isinstance(out[0], list):
        n, (r, c) = len(out) * len(out[0]), divmod(idx % (len(out) * len(out[0])), len(out[0]))
        out[r][c] = float(out[r][c]) + ((idx // n) + 1) * eps
    elif out:
        out[idx % len(out)] = float(out[idx % len(out)]) + ((idx // len(out)) + 1) * eps
    return out
def _syn_rna(c, p, spec, st, idx):
    sk = p["seq_key"]
    base = (st[sk] if st and sk in st else spec["baseline"] if isinstance(spec.get("baseline"), str)
            else ("ACGU" * (p["length"] // 4 + 1))[: p["length"]])
    if idx == 0:
        return {sk: base}
    if p["mode"] == "synonymous_codon":
        by_aa, c2a = {}, {}
        with (Path(c.root) / "public" / p["codon_usage_file"]).open(encoding="utf-8-sig", newline="") as f:
            for r in (r for r in csv.reader(f) if len(r) == 3 and len(r[0]) == 3 and set(r[0]) <= set("ACGU")):
                c2a[r[0]] = r[1]
                float(r[2]) >= 0.2 and by_aa.setdefault(r[1], []).append(r[0])
        cods = [base[i : i + 3] for i in range(0, len(base), 3)]
        if mut := [i for i, cd in enumerate(cods[:-1]) if len(by_aa.get(c2a.get(cd, ""), ())) > 1]:
            s1 = mut[idx % len(mut)]
            alts = [cd for cd in by_aa[c2a[cods[s1]]] if cd != cods[s1]]
            cods[s1] = alts[(idx // len(mut)) % len(alts)]
        return {sk: "".join(cods)}
    tpl, forb, ch = spec.get("sequence_template"), tuple(spec.get("forbidden_motifs") or ()), list(base)
    if mut := [i for i, b in enumerate(tpl) if b == "N"] if isinstance(tpl, str) else list(range(len(base))):
        pos, orig = mut[idx % len(mut)], ch[mut[idx % len(mut)]]
        for off in range(1, 4):
            ch[pos] = "ACGU"[("ACGU".index(orig) + off + idx // len(mut)) % 4]
            if not any(m in "".join(ch) for m in forb):
                break
    return {sk: "".join(ch)}
def _syn_cont(c, p, spec, st, idx):
    m = p.get("mode", "flat_list")
    if m == "flat_list":
        k = p["key"]
        if st and k in st:
            eps = 1e-4 if c.case_id in ("d517", "d518", "d689", "d793", "d801") else 1e-3
            return {**st, k: _perturb(st[k], idx, eps)}
        b, n = _pub(c, p["bounds_file"]) if p.get("bounds_file") else {}, p["length"]
        lb, ub = b.get("lb"), b.get("ub")
        return {k: [float(lo) + (0.2 + 0.6 * (((idx * 7 + j * 13) % 97) / 96.0)) * (float(hi) - float(lo))
                    for j, (lo, hi) in enumerate(zip(lb, ub, strict=True))]
                if lb and ub and len(lb) == n else [0.1 * ((idx + j) % 19) for j in range(n)]}
    if m == "concat_lists":
        if not st:
            return {f["key"]: [0.05 * ((idx + j) % 11) for j in range(f["length"])] for f in p["fields"]}
        if c.case_id == "d562":
            dt, dm = 0.25 * ((idx % 8) + 1), 0.2 * (((idx // 8) % 8) + 1)
            return {**st, "times_min": [round(float(t) + dt, 4) for t in st["times_min"]],
                    "methanol_pct": [min(30.0, round(float(x) + dm, 4)) for x in st["methanol_pct"]]}
        return {**st, p["fields"][0]["key"]: _perturb(st[p["fields"][0]["key"]], idx)}
    if m == "fourier_2d":
        if st:
            rc = st[p["r_key"]]
            rc[1][len(rc[0]) // 2] = float(rc[1][len(rc[0]) // 2]) + 1e-4 * idx
            return st
        mm, nm = p["m_max"], p["n_max"]
        rc, zs = [[0.0] * (2 * nm + 1) for _ in range(mm)], [[0.0] * (2 * nm + 1) for _ in range(mm)]
        rc[0][nm], rc[1][nm] = 1.0, 0.1 + 1e-4 * idx
        return {p["nfp_key"]: p["allowed_nfp"][0], p["r_key"]: rc, p["z_key"]: zs}
    if m == "d218_iss":
        doc = st or {k: {"damping": 2.5, "stiffness": -20.0, "filters": []} for k in p["outer_keys"]}
        t = p["outer_keys"][idx % len(p["outer_keys"])]
        doc[t]["damping"] = round(float(doc[t]["damping"]) + 0.05 * (idx // 3 + 1), 4)
        return doc
    rk, su = p["root_key"], (spec.get("candidate_schema") or {}).get(p["root_key"]) or {}
    return {rk: {ok: {ik: round(float(lo) + ((0.25 + 0.02 * ((idx + oi) % 25)) if ik == "K"
        else (0.15 + 0.01 * ((idx + ii) % 20))) * (float(hi) - float(lo)), 6)
        for ii, ik in enumerate(p["inner_keys"]) for lo, hi in (su.get(ok, {}).get(ik, [0.1, 1.0]),)}
        for oi, ok in enumerate(p["outer_keys"])}}
def _syn_mixed(c, p, spec, st, idx):
    m = p["mode"]
    if m == "d049_layers":
        doc = st or {p["key"]: [{"material": p["materials"][0], "thickness_nm": 500.0}]}
        ls = doc[p["key"]]
        ls[idx % len(ls)]["thickness_nm"] = round(
            float(ls[idx % len(ls)]["thickness_nm"]) + 1.5 * ((idx // len(ls)) + 1), 3)
        return doc
    if m == "d830_acopf":
        vs, i = st["gen_vm_pu"], idx % len(st["gen_vm_pu"])
        vs[i] = round(min(1.055, max(0.945, float(vs[i]) + 1e-4 * ((idx // len(vs)) + 1))), 6)
        return st
    if m == "d903_starts":
        iv, ks = _pub(c, "calendar.json").get("Interventions", {}), sorted(st[p["key"]])
        k, cur = ks[idx % len(ks)], int(st[p["key"]][ks[idx % len(ks)]])
        st[p["key"]][k] = cur + 1 if cur < int(iv.get(k, {}).get("tmax", max(cur, 52))) else max(1, cur - 1)
        return st
    ad = st[p["admissions_key"]]
    ad[idx % len(ad)][0] = (int(ad[idx % len(ad)][0]) + 1) % 14
    return st
def _syn_subset(c, p, spec, st, idx):
    m = p["mode"]
    if m == "unsigned_ids":
        k, lo = p["key"], p.get("id_start", p.get("id_min", 1))
        sel = list(st[k]) if st and k in st else list(range(lo, lo + p.get("min_count", 61)))
        uns = [i for i in range(lo, lo + p.get("universe_size", 79)) if i not in set(sel)]
        sel[idx % len(sel)] = uns[(idx // len(sel)) % len(uns)]
        return {k: sorted(sel)}
    if m == "unsigned_names":
        k = p["key"]
        pool = (list(spec["allowed_reactions"]) if "allowed_reactions" in spec else
                [r["id"] if isinstance(r, dict) else r for r in spec["candidate_reactions"]]
                if "candidate_reactions" in spec else list(st[k]) if st else ["R1", "R2"])
        ch = list(st[k]) if st and k in st else [pool[0]]
        if alts := [r for r in pool if r not in set(ch)]:
            ch[idx % len(ch)] = alts[idx % len(alts)]
        return {k: ch}
    pool = list(_pub(c, p.get("vocab_file", "candidates_etoh.json")).get("candidate_ids", []))
    ks = (p.get("ko_key", "knockouts"), p.get("up_key", "up_regulations"), p.get("down_key", "down_regulations"))
    ko, up, dn = [list((st or {}).get(k, [])) for k in ks]
    if alts := [r for r in pool if r not in set(ko) | set(up) | set(dn)]:
        alt = alts[idx % len(alts)]
        under = len(ko) + len(up) + len(dn) < p.get("max_total", 5)
        ko, dn = (ko, [alt]) if under else ([alt, *ko[1:]] if ko else [alt], dn)
    return dict(zip(ks, (ko, up, dn)))
_DISPATCH = {"ContinuousVectorEncoder": _syn_cont, "MixedVectorEncoder": _syn_mixed,
             "RNASequenceEncoder": _syn_rna, "DiscreteSubsetEncoder": _syn_subset}
def synthetic_db_candidate(case, index: int) -> dict:
    spec, enc = _pub(case, "public_spec.json"), case.bo["encoder"]
    name, p, st = enc["name"], enc.get("params", {}), _starter(spec)
    m = p.get("mode")
    if index == 0 and st is not None and m not in ("nested_dict_keys", "smiles_process", "binary_mixture"):
        return st
    if fn := _DISPATCH.get(name):
        return fn(case, p, spec, st, index)
    if name == "MolecularSMILESEncoder":
        if m == "single":
            sk, i = p["smiles_key"], index - 1 if (st and p["smiles_key"] in st) else index
            return {sk: _SMILES[i] if i < len(_SMILES)
                    else f"{'C' * min(i - len(_SMILES) + 1, 12)}c1ccc(C(=O)Nc2ccccc2)cc1"}
        al = spec.get("allowed_canonical_smiles") or ["CCCC", "CCC", "CCCCC", "CC(C)C", "C=CCC"]
        if m == "smiles_process":
            return {p["smiles_key"]: al[index % len(al)], "t_cond_K": round(318.0 + (index % 7) * 1.5, 4),
                    "t_evap_K": round(398.0 + ((index // 7) % 7) * 1.5, 4),
                    "dt_superheat_K": round(2.0 + (index % 5) * 0.5, 4)}
        n, i = len(al), index % len(al)
        return {p["smiles_pair_key"]: [al[i], al[(i + 1 + (index // n) % max(n - 1, 1)) % n]],
                "p_cond_bar": round(2.0 + (index % 5) * 0.3, 4), "p_evap_bar": round(14.0 + (index % 7) * 0.5, 4),
                "dt_superheat_K": round(2.0 + (index % 4) * 0.5, 4),
                p["mole_fraction_key"]: round(0.25 + 0.05 * (index % 11), 4)}
    if name == "ProteinSequenceEncoder":
        sk, ch = p["seq_key"], list(st[p["seq_key"]] if st and p["seq_key"] in st else "A" * p["length"])
        np = [i for i, aa in enumerate(ch) if aa not in "KRDE"]
        pos = np[index % len(np)]
        ch[pos] = [aa for aa in "AGILMVSTNQ" if aa != ch[pos]][(index // len(np)) % 9]
        return {sk: "".join(ch)}
    if name == "BinaryStructureEncoder":
        if m == "pump_bitstrings":
            ks, bp = p["keys"], p.get("bits_per_key", 24)
            doc, (ki, bi) = st or {k: "1" * bp for k in ks}, divmod(index % (len(ks) * bp), bp)
            bs = list(doc[ks[ki]])
            bs[bi] = "0" if bs[bi] == "1" else "1"
            return {**doc, ks[ki]: "".join(bs)}
        w1, tw = 20 + ((index * 2) % 60), 56 + ((index // 30) % 5) * 2
        return {"bands": [[40, 0, [tw, 40, 120 - tw]], [80, 0, [w1, 60, 100 - w1]], [40, 0, [tw, 40, 120 - tw]]]}
    if name == "PermutationEncoder":
        k, od = p["key"], list(st[p["key"]]) if st and p["key"] in st else list(range(1, p["length"] + 1))
        n, i = len(od), (index - 1) % (len(od) - 1)
        j = (i + 1 + ((index - 1) // (n - 1))) % n
        od[i], od[(i + 1) % n if i == j else j] = od[(i + 1) % n if i == j else j], od[i]
        return {k: od}
    raise ValueError(f"unsupported discovery_bench encoder {name!r}")
async def response(request):
    body = await request.json()
    m, eps = body.get("model"), Path(request.app["data_root"]) / "episodes/inject"
    if m in ("retry-provider", "retry-throttled") and not any(eps.rglob(f"{m}/p0-a0/record.json")):
        return web.json_response({"error": {"message": "injected failure", "type": "server_error"}},
                                 status=500 if m == "retry-provider" else 429, headers={"Retry-After": "0"})
    if m == "no-retry-long":
        return web.json_response({"error": {"message": "This model's maximum context length has been exceeded.",
            "type": "invalid_request_error", "code": "context_length_exceeded"}}, status=400)
    msgs = body["input"]
    latest = max(i for i, it in enumerate(msgs) if it.get("role") == "user")
    if any(it.get("type") == "function_call" for it in msgs[latest + 1 :]):
        turn = {"text": "Done."}
    elif any(t.get("name") == "submit_research" for t in body["tools"]):
        turn = {"function_calls": [{"name": "submit_research", "arguments": {"brief": "Explore."}}]}
    else:
        cfg = request.app.get("case_config")
        if request.app["case"] == "d609" or (cfg and cfg.backend == "discovery_bench"):
            n, request.app["counter"] = request.app["counter"], request.app["counter"] + 1
            ps = ([{"peptide_11": d609_peptide(n * 2 + o)} for o in range(2)] if request.app["case"] == "d609"
                  else [synthetic_db_candidate(cfg, n * 2 + o) for o in range(2)])
        else:
            st = 1.25 if "Round 1 of 2" in json.dumps(msgs[latest]) else 0.5
            ps = [{**_D085, "model_share": st + i * 0.25} for i in range(2)]
        turn = {"function_calls": [
            *({"name": "write", "arguments": {"path": f"c{i}.json", "content": json.dumps(ps[i])}}
              for i in range(2)), {"name": "submit_candidates", "arguments": {"candidates": ["c0.json", "c1.json"]}}]}
    await (stream := web.StreamResponse(headers={"Content-Type": "text/event-stream"})).prepare(request)
    for ev in _events(_response(turn, m or "fake")):
        await stream.write(f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n".encode())
    return (await stream.write(b"data: [DONE]\n\n")) or (await stream.write_eof()) or stream
def main():
    p = argparse.ArgumentParser(description="Fake Responses upstream for campaigns")
    for a, kw in (("--port-file", {"type": Path, "required": True}), ("--data-root", {"type": Path, "required": True}),
                  ("--case", {"default": "d085"}), ("--listen", {"default": "0.0.0.0"})):
        p.add_argument(a, **kw)
    a = p.parse_args()
    ld = None if a.case in ("d085", "d609") else load_case(a.case, m=1)
    cid = {"d609": "d609", "dev_d085": "d085"}.get(ld.case_id, ld.case_id) if ld else a.case
    app, sock = web.Application(), socket.socket()
    app.update(data_root=a.data_root, case=cid, counter=0,
               case_config=ld if ld and cid not in ("d085", "d609") else None)
    app.router.add_post("/v1/responses", response)
    sock.bind((a.listen, 0))
    sock.listen()
    a.port_file.write_text(str(sock.getsockname()[1]))
    web.run_app(app, sock=sock, print=None, access_log=None)
if __name__ == "__main__":
    main()
