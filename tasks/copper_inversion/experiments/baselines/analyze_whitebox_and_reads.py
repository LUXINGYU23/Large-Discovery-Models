#!/usr/bin/env python3
"""Read-only analysis on H20:
1. White-box structural summary of the 8 base-workspace finalists:
   - M1/ldm4geo-s101..s104 (standard feedback, 0.483)
   - OR/ldm4geo-oracle-s401..s404 (oracle feedback, 0.511)
2. Post-reset `evidence/sources/<sha12>.py` read rank distribution across
   all 4 LDM4Geo regimes (M1 std, N25 noisy, OR oracle, WS with baselines;
   4 seeds x 3 post-reset epochs x 4 branches = 48 sessions/regime, 192 total).
"""
from __future__ import annotations
import ast, collections, difflib, json, re
from pathlib import Path
import numpy as np

R = Path("/Aidata/shared/xingyulu/rsi4geo")
RUNS_MAIN = R / "runs/rsi-r2-h12-1bdf3e674e9143e8"
RUNS_WSL  = R / "runs/rsi-r2-h12-529b4364ed6f09a2"
SEL_MAIN  = R / "private/rsi-r2-h12-1bdf3e674e9143e8/selection"
REF_DIR   = R / "code/dev-wsl/tasks/copper_inversion/resources/reference_solvers"

# Load 9 reference solvers for max line similarity (same method as analyze_wsl.py)
REF_LINES = {}
if REF_DIR.is_dir():
    for p in sorted(REF_DIR.glob("*.py")):
        REF_LINES[p.stem] = p.read_text(errors="replace").splitlines()

SRC_RE = re.compile(r"evidence/sources/([0-9a-f]{12})\.py")


def max_ref_sim(code: str) -> tuple[float, str]:
    lines = code.splitlines()
    best_s, best_n = 0.0, ""
    for name, rlines in REF_LINES.items():
        s = difflib.SequenceMatcher(None, lines, rlines).ratio()
        if s > best_s:
            best_s, best_n = s, name
    return best_s, best_n


def summarize_code(code: str) -> dict:
    lines = code.splitlines()
    funcs = []
    imports = []
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                funcs.append(f"{node.name}({len(node.args.args)})")
            elif isinstance(node, ast.Import):
                for a in node.names:
                    imports.append(a.name)
            elif isinstance(node, ast.ImportFrom):
                imports.append(f"{node.module}:{','.join(a.name for a in node.names[:4])}")
    except Exception as e:
        funcs.append(f"PARSE_ERR:{e}")

    kws = {
        "loho_cv": bool(re.search(r"loho|leave.?one.?hole|group.*fold|hole_fold|cv_fold|cross.?val", code, re.I)),
        "rbf_tps": bool(re.search(r"rbf|thin_plate|tps|polyharmonic|radial|multiquadric", code, re.I)),
        "horizon_2p5d": bool(re.search(r"horizon|z_top|z_bot|top_z|bot_z|thickness|layer|roof|floor", code, re.I)),
        "ellipsoid_cov": bool(re.search(r"ellipsoid|mahalanobis|covar|eigen|pca|svd", code, re.I)),
        "multilobe_clust": bool(re.search(r"kmeans|k_means|cluster|lobe|component|connected|dbscan|gmm|mixture", code, re.I)),
        "knn_idw": bool(re.search(r"knn|idw|k_nearest|nearest|inverse_dist|cdist", code, re.I)),
        "krr_ridge_poly": bool(re.search(r"ridge|krr|kernel_ridge|lstsq|cholesky|poly|linear_model|logistic", code, re.I)),
        "gp_kriging": bool(re.search(r"kriging|variogram|matern|gaussian_process|gp_laplace", code, re.I)),
        "svm": bool(re.search(r"\bsvm\b|support_vector|hinge", code, re.I)),
        "denoise_smooth": bool(re.search(r"denoise|median_filter|gaussian_filter|morph|binary_closing|binary_opening|smooth", code, re.I)),
        "ensemble_blend": bool(re.search(r"ensemble|blend|vote|voting|weight|stack|meta|pool|family|model_list|candidates", code, re.I)),
        "thresh_vol_cal": bool(re.search(r"quantile|threshold|share|volume|vol_frac|calibrat|prior", code, re.I)),
        "aniso_sz": bool(re.search(r"z_scale|s_z|sz|aniso|stretch", code, re.I)),
        "outcrop_special": bool(re.search(r"outcrop", code, re.I)),
    }
    sim, sim_name = max_ref_sim(code)
    return {
        "lines": len(lines),
        "max_sim": round(sim, 4),
        "max_sim_ref": sim_name,
        "imports": sorted(set(imports)),
        "funcs": funcs,
        "features": [k for k, v in kws.items() if v],
    }


def analyze_whitebox():
    print("=" * 80)
    print("PART 1: WHITE-BOX SUMMARY OF BASE-WORKSPACE FINALISTS (M1 STD + OR ORACLE)")
    print("=" * 80)
    groups = [
        ("Standard (base workspace, 0.483)", RUNS_MAIN / "M1", SEL_MAIN / "M1",
         ["ldm4geo-s101", "ldm4geo-s102", "ldm4geo-s103", "ldm4geo-s104"]),
        ("Oracle (base workspace, 0.511)", RUNS_MAIN / "OR", SEL_MAIN / "OR",
         ["ldm4geo-oracle-s401", "ldm4geo-oracle-s402", "ldm4geo-oracle-s403", "ldm4geo-oracle-s404"]),
    ]
    for gname, run_root, sel_root, runs in groups:
        print(f"\n--- {gname} ---")
        for run in runs:
            rdir = run_root / run
            ledger = [json.loads(l) for l in (rdir / "ledger.jsonl").read_text().splitlines() if l.strip()]
            valid = [e for e in ledger if e.get("status") == "valid" and e.get("risk") is not None]
            valid.sort(key=lambda e: float(e["risk"]))
            top1 = valid[0]
            top1_sha = top1["program_id"]

            # Also check validation-selected finalist
            sel_sha = None
            sel_json = sel_root / run / "full" / "selection.json"
            if sel_json.is_file():
                sel_sha = json.loads(sel_json.read_text()).get("selected_sha256")
            else:
                # check directly under sel_root / run
                for p in (sel_root / run).rglob("selection.json"):
                    sel_sha = json.loads(p.read_text()).get("selected_sha256")
                    break

            top1_rank_of_sel = next((i + 1 for i, e in enumerate(valid) if e["program_id"] == sel_sha), None)

            # Read both top1 and val-selected solver.py
            for tag, sha in [("TOP1_TRAIN", top1_sha), ("VAL_SEL", sel_sha)]:
                if not sha:
                    continue
                if tag == "VAL_SEL" and sha == top1_sha:
                    print(f"  [{run}] VAL_SEL == TOP1_TRAIN (rank 1)")
                    continue
                cand_p = rdir / "candidates" / sha / "solver.py"
                if not cand_p.is_file():
                    cand_p = sel_root / run / "full" / "candidates" / sha / "solver.py"
                code = cand_p.read_text(errors="replace")
                entry = next((e for e in valid if e["program_id"] == sha), {})
                st = summarize_code(code)
                print(
                    f"  [{run} | {tag} | sha={sha[:12]} | r={entry.get('round')} | "
                    f"risk={entry.get('risk', 0):.4f} | val_sel_train_rank={top1_rank_of_sel}]"
                )
                print(f"    lines={st['lines']} max_sim={st['max_sim']} ({st['max_sim_ref']}) features={st['features']}")
                print(f"    imports={st['imports']}")
                print(f"    funcs={st['funcs'][:25]}")
                # Print compact snippet of solve() body (first 35 non-empty lines)
                solve_idx = code.find("def solve(")
                if solve_idx >= 0:
                    snippet = [ln for ln in code[solve_idx:].splitlines() if ln.strip()][:28]
                    print("    --- solve() head ---")
                    for ln in snippet:
                        print("      " + ln[:110])


def extract_tool_calls_from_pi_session(jsonl_path: Path) -> list[tuple[str, str]]:
    """Return list of (tool_name, args_str) for assistant tool calls in a pi-session jsonl."""
    calls = []
    for line in jsonl_path.read_text(errors="replace").splitlines():
        if "evidence/sources/" not in line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        # Handle pi-session format: {"type":"message","message":{"role":"assistant","content":[...]}}
        msg = obj.get("message") if isinstance(obj, dict) else None
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            for blk in msg.get("content", []):
                if isinstance(blk, dict) and blk.get("type") in ("toolCall", "tool_use", "function_call"):
                    tname = str(blk.get("name", ""))
                    args = blk.get("arguments", blk.get("input", ""))
                    calls.append((tname, json.dumps(args) if not isinstance(args, str) else args))
        elif isinstance(obj, dict) and obj.get("type") == "function_call":
            calls.append((str(obj.get("name", "")), str(obj.get("arguments", ""))))
    return calls


def analyze_post_reset_reads():
    print("\n" + "=" * 80)
    print("PART 2: POST-RESET evidence/sources/*.py READ RANK DISTRIBUTION")
    print("=" * 80)

    regimes = [
        ("Standard (base)", RUNS_MAIN / "M1", ["ldm4geo-s101", "ldm4geo-s102", "ldm4geo-s103", "ldm4geo-s104"]),
        ("Noisy-25% (base)", RUNS_MAIN / "N25", ["ldm4geo-noisy25-s301", "ldm4geo-noisy25-s302", "ldm4geo-noisy25-s303", "ldm4geo-noisy25-s304"]),
        ("Oracle (base)", RUNS_MAIN / "OR", ["ldm4geo-oracle-s401", "ldm4geo-oracle-s402", "ldm4geo-oracle-s403", "ldm4geo-oracle-s404"]),
        ("With baselines (std)", RUNS_WSL / "WS", ["ldm4geo-s801", "ldm4geo-s802", "ldm4geo-s803", "ldm4geo-s804"]),
    ]

    all_buckets_global = collections.Counter()
    total_sessions_global = 0
    sessions_read_any_global = 0
    sessions_read_non1_global = 0
    sessions_read_ge2_global = 0
    unique_reads_per_sess_global = []

    for rname, rroot, runs in regimes:
        buckets = collections.Counter()
        raw_calls_buckets = collections.Counter()
        n_sess = 0
        sess_any = 0
        sess_non1 = 0
        sess_ge2 = 0
        sess_failed = 0
        uniq_counts = []
        ranks_all = []
        cross_branch_hits = 0
        cross_branch_total = 0

        for run in runs:
            rdir = rroot / run
            ledger = [json.loads(l) for l in (rdir / "ledger.jsonl").read_text().splitlines() if l.strip()]
            a0_sha12 = ledger[0]["program_id"][:12]

            for ep in (1, 2, 3):  # post-reset epochs (rounds 6, 11, 16)
                # Build live leaderboard at start of epoch `ep` (all entries from epochs < ep)
                prior_all = [e for e in ledger if int(e.get("epoch", 0)) < ep]
                prior_valid = {}
                prior_status = {}
                prior_branch = {}
                for e in prior_all:
                    sh12 = e["program_id"][:12]
                    prior_status[sh12] = e.get("status", "")
                    prior_branch[sh12] = int(e.get("branch", -1))
                    if e.get("status") == "valid" and e.get("risk") is not None:
                        if sh12 not in prior_valid or float(e["risk"]) < prior_valid[sh12]:
                            prior_valid[sh12] = float(e["risk"])
                ranked = sorted(prior_valid.items(), key=lambda kv: kv[1])
                rank_map = {sh12: idx + 1 for idx, (sh12, _) in enumerate(ranked)}

                ep_dir = rdir / "harness" / f"epoch_{ep:02d}"
                if not ep_dir.is_dir():
                    continue
                for br in range(4):
                    br_dir = ep_dir / f"branch_{br}"
                    pi_files = list((br_dir / "sessions").rglob("pi-session/*.jsonl"))
                    if not pi_files:
                        continue
                    n_sess += 1
                    total_sessions_global += 1
                    seen_in_sess = set()
                    for pf in pi_files:
                        for tname, args in extract_tool_calls_from_pi_session(pf):
                            for sh12 in SRC_RE.findall(args):
                                # Classify bucket
                                if sh12 in rank_map:
                                    rk = rank_map[sh12]
                                    if rk == 1:
                                        b = "rank_1"
                                    elif rk <= 3:
                                        b = "rank_2_3"
                                    elif rk <= 5:
                                        b = "rank_4_5"
                                    elif rk <= 10:
                                        b = "rank_6_10"
                                    else:
                                        b = "rank_gt10"
                                elif sh12 in prior_status:
                                    b = "invalid_or_failed"
                                else:
                                    b = "same_epoch_or_unknown"
                                raw_calls_buckets[b] += 1
                                if sh12 not in seen_in_sess:
                                    seen_in_sess.add(sh12)
                                    buckets[b] += 1
                                    all_buckets_global[b] += 1
                                    if sh12 in rank_map:
                                        ranks_all.append(rank_map[sh12])
                                    if sh12 in prior_branch and prior_branch[sh12] >= 0:
                                        cross_branch_total += 1
                                        if prior_branch[sh12] != br:
                                            cross_branch_hits += 1

                    # Exclude same_epoch_or_unknown for clean prior-archive stats
                    prior_seen = [sh for sh in seen_in_sess if sh in rank_map or sh in prior_status]
                    uniq_counts.append(len(prior_seen))
                    unique_reads_per_sess_global.append(len(prior_seen))
                    if prior_seen:
                        sess_any += 1
                        sessions_read_any_global += 1
                    if len(prior_seen) >= 2:
                        sess_ge2 += 1
                        sessions_read_ge2_global += 1
                    if any((sh in rank_map and rank_map[sh] >= 2) or (sh not in rank_map and sh in prior_status) for sh in prior_seen):
                        sess_non1 += 1
                        sessions_read_non1_global += 1
                    if any(sh not in rank_map and sh in prior_status for sh in prior_seen):
                        sess_failed += 1

        tot_u = sum(buckets[k] for k in ("rank_1", "rank_2_3", "rank_4_5", "rank_6_10", "rank_gt10", "invalid_or_failed"))
        non1_u = tot_u - buckets["rank_1"]
        pct = lambda x: (100.0 * x / tot_u) if tot_u else 0.0
        print(f"\n[{rname}] sessions={n_sess}, read_any={sess_any}/{n_sess} ({100*sess_any/max(1,n_sess):.1f}%), "
              f"read>=2={sess_ge2}/{n_sess} ({100*sess_ge2/max(1,n_sess):.1f}%), "
              f"read_non_rank1={sess_non1}/{n_sess} ({100*sess_non1/max(1,n_sess):.1f}%), "
              f"mean_uniq={np.mean(uniq_counts):.2f}, med_rank={np.median(ranks_all) if ranks_all else 0:.1f}")
        print(f"  Unique prior-program reads (N={tot_u}): "
              f"R1={buckets['rank_1']} ({pct(buckets['rank_1']):.1f}%) | "
              f"R2-3={buckets['rank_2_3']} ({pct(buckets['rank_2_3']):.1f}%) | "
              f"R4-5={buckets['rank_4_5']} ({pct(buckets['rank_4_5']):.1f}%) | "
              f"R6-10={buckets['rank_6_10']} ({pct(buckets['rank_6_10']):.1f}%) | "
              f"R>10={buckets['rank_gt10']} ({pct(buckets['rank_gt10']):.1f}%) | "
              f"Invalid/Fail={buckets['invalid_or_failed']} ({pct(buckets['invalid_or_failed']):.1f}%) | "
              f"Non-R1={non1_u}/{tot_u} ({pct(non1_u):.1f}%)")
        print(f"  Cross-branch reads: {cross_branch_hits}/{cross_branch_total} ({100*cross_branch_hits/max(1,cross_branch_total):.1f}%)")
        print(f"  Raw tool calls (incl. repeat reads): {dict(raw_calls_buckets)}")

    tot_g = sum(all_buckets_global[k] for k in ("rank_1", "rank_2_3", "rank_4_5", "rank_6_10", "rank_gt10", "invalid_or_failed"))
    non1_g = tot_g - all_buckets_global["rank_1"]
    print(f"\n=== POOLED ACROSS ALL {total_sessions_global} POST-RESET SESSIONS (4 regimes x 4 seeds x 3 resets x 4 branches) ===")
    print(f"  read_any={sessions_read_any_global}/{total_sessions_global} ({100*sessions_read_any_global/total_sessions_global:.1f}%), "
          f"read>=2={sessions_read_ge2_global}/{total_sessions_global} ({100*sessions_read_ge2_global/total_sessions_global:.1f}%), "
          f"read_non_rank1={sessions_read_non1_global}/{total_sessions_global} ({100*sessions_read_non1_global/total_sessions_global:.1f}%), "
          f"mean_uniq={np.mean(unique_reads_per_sess_global):.2f}")
    print(f"  Unique reads N={tot_g}: "
          f"R1={all_buckets_global['rank_1']} ({100*all_buckets_global['rank_1']/tot_g:.1f}%), "
          f"R2-3={all_buckets_global['rank_2_3']} ({100*all_buckets_global['rank_2_3']/tot_g:.1f}%), "
          f"R4-5={all_buckets_global['rank_4_5']} ({100*all_buckets_global['rank_4_5']/tot_g:.1f}%), "
          f"R6-10={all_buckets_global['rank_6_10']} ({100*all_buckets_global['rank_6_10']/tot_g:.1f}%), "
          f"R>10={all_buckets_global['rank_gt10']} ({100*all_buckets_global['rank_gt10']/tot_g:.1f}%), "
          f"Invalid={all_buckets_global['invalid_or_failed']} ({100*all_buckets_global['invalid_or_failed']/tot_g:.1f}%), "
          f"Total Non-R1={non1_g}/{tot_g} ({100*non1_g/tot_g:.1f}%)")


if __name__ == "__main__":
    analyze_whitebox()
    analyze_post_reset_reads()
