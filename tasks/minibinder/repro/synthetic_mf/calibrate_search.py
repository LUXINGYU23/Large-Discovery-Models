"""Calibrate mock v2 on full-budget compute-only runs, then validate on disjoint worlds."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, ndtr
from scipy.stats import spearmanr

from ldm_tts.engine.run_store import atomic_json_write
from tasks.minibinder.core.schedule import AFFINITY

from tasks.minibinder.repro.synthetic_mf.screening import threshold_hit
from tasks.minibinder.repro.synthetic_mf.search import run
from tasks.minibinder.simulation.world import PKD_MEASUREMENT_NOISE, MockOracleV2, V2_SCENARIOS, random_families

DEVELOPMENT_SEEDS = list(range(12001, 12007))
VALIDATION_SEEDS = list(range(12011, 12017))


def candidates(runs, number):
    return [(run["seed"], row["sequence"]) for run in runs for row in run["rounds"][number - 1]["wet"]]


def fit(runs, scenario):
    worlds = {row["seed"]: MockOracleV2(row["seed"], scenario) for row in runs}
    hidden = np.array([worlds[seed].signals(x)[0] for seed, x in candidates(runs, 4)])
    low, center_guess, high = np.quantile(hidden, [.1, .7, .9])
    scale = min(4.0, 1.0 / max(high - center_guess, center_guess - low, .05))
    center = brentq(lambda x: ndtr(scale * (hidden - x) / PKD_MEASUREMENT_NOISE).mean() - .30, -4, 4)
    fast_logits = np.array([1.5 * scale * (worlds[seed].signals(x)[0] - center) + worlds[seed].signals(x)[3]
                            for seed, x in candidates(runs, 1)])
    offset = brentq(lambda x: expit(fast_logits + x).mean() - .15, -20, 20)
    return {"mock_world": {"version": 2, "pkd_center": center, "pkd_scale": scale},
            "fast_logit_offset": offset, "expected_rate": float(expit(fast_logits + offset).mean()),
            "expected_quantitative_hit_rate": float(ndtr(scale * (hidden - center) / PKD_MEASUREMENT_NOISE).mean())}


def validate(runs, profile, scenario, database):
    par = {k: v for k, v in profile["mock_world"].items() if k != "version"}
    oracles = {run["seed"]: MockOracleV2(run["seed"], scenario, **par) for run in runs}
    fast = [expit(oracles[seed].fast_logit(x) + profile["fast_logit_offset"]) for seed, x in candidates(runs, 1)]
    quant = [oracles[seed].measurement(x, AFFINITY)["kd"] for seed, x in candidates(runs, 4)]
    whole, searched, tail = [], [], []
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for seed, oracle in oracles.items():
            broad = [(value, oracle.signals(row.sequence)[0])
                     for row in random_families(seed + 88031, 320, rounds=1)
                     if (value := oracle.compute(row.sequence)) is not None]
            whole.append(float(spearmanr(*np.array(broad).T).statistic))
            scored = []
            for spec, result in db.execute('''SELECT e.spec, e.result FROM experiments e
                JOIN hub_bindings b USING (experiment_id) WHERE b.session_id = ?
                AND e.kind = 'minibinder.compute' AND e.state = 'SUCCEEDED' ''', (f"{scenario}-{seed}-compute-only",)):
                value = json.loads(result).get("compute_score")
                if value is not None:
                    scored.append((value, oracle.signals(json.loads(spec)["sequence"])[0]))
            data = np.array(sorted(scored))
            searched.append(float(spearmanr(*data.T).statistic))
            tail.append(float(spearmanr(*data[-len(data)//4:].T).statistic))
    return {"first_fast_expected": float(np.mean(fast)),
            "first_quant_hit_rate": float(np.mean([threshold_hit(kd, 1e-7) is True for kd in quant])),
            "first_quant_exact_rate": float(np.mean([kd["relation"] == "eq" for kd in quant])),
            "compute_rank_correlation": float(np.mean(whole)), "compute_search_rank_correlation": float(np.mean(searched)),
            "compute_top_quartile_rank_correlation": float(np.mean(tail))}


def read_reference_runs(root, seeds, scenarios=V2_SCENARIOS):
    runs = []
    for case in scenarios:
        for seed in seeds:
            path = root / f"{case}-{seed}-compute-only" / "observations.json"
            rounds = json.loads(path.read_text(encoding="utf-8"))
            if ([r["cumulative_compute"] for r in rounds] != [256, 288, 320, 352, 384, 416]
                    or any(len(r["wet"]) != 32 for r in rounds)):
                raise ValueError(f"incomplete full-budget calibration replay: {path}")
            runs.append({"scenario": case, "seed": seed, "rounds": rounds})
    return runs


def freeze_profile(root, budgets, moderate_root=None):
    roots = {"moderate": moderate_root or root, "proxy_bias": root}
    development = read_reference_runs(roots["moderate"] / "development", DEVELOPMENT_SEEDS, ("moderate",))
    fitted = fit(development, "moderate")
    # Only the publicly visible computation changes in the proxy stress case.
    # Wet feedback and hidden affinity stay identical for matched sequences.
    calibrations = {case: {**fitted, "calibration_scenario": "moderate"} for case in V2_SCENARIOS}
    gates = {case: validate(read_reference_runs(roots[case] / "validation", VALIDATION_SEEDS, (case,)),
                            calibrations[case], case, roots[case] / "validation" / "hub" / "hub.sqlite3")
             for case in V2_SCENARIOS}
    main_case, stress = gates["moderate"], gates["proxy_bias"]
    checks = {"fast": .10 <= main_case["first_fast_expected"] <= .20,
              "quantitative_hits": .15 <= main_case["first_quant_hit_rate"] <= .45,
              "quantitative_exact": main_case["first_quant_exact_rate"] >= .50,
              "main_proxy_has_signal": .15 <= main_case["compute_rank_correlation"] <= .75,
              "stress_proxy_has_signal": stress["compute_rank_correlation"] > .05,
              "stress_proxy_tail_is_worse": (stress["compute_top_quartile_rank_correlation"]
                                             <= main_case["compute_top_quartile_rank_correlation"] - .04)}
    return {"budget": budgets, "development_seeds": DEVELOPMENT_SEEDS, "validation_seeds": VALIDATION_SEEDS,
            "scenarios": calibrations, "validation": gates, "checks": checks, "accepted": bool(all(checks.values()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sessions", type=int, default=6)
    parser.add_argument("--compute-workers", type=int, default=16)
    parser.add_argument("--assay-workers", type=int, default=16)
    parser.add_argument("--fit-existing", action="store_true", help="refit saved full-budget calibration searches")
    parser.add_argument("--resume", action="store_true", help="reuse any completed reference-search stages")
    parser.add_argument("--reuse-moderate", type=Path, help="reuse the unaffected moderate searches from another directory")
    args = parser.parse_args()
    if min(args.sessions, args.compute_workers, args.assay_workers) < 1:
        parser.error("worker counts must be positive")
    budgets = dict(warmup=32, between=4, compute_batch=8, quota=32)
    # Compute-only search and shortlist never fit to wet feedback. Neutral readouts
    # therefore produce the exact same nominations as the calibrated readouts.
    signals = {s: {"mock_world": {"version": 2, "pkd_center": 0., "pkd_scale": 1.},
                   "fast_logit_offset": 0.} for s in V2_SCENARIOS}
    if not args.fit_existing:
        scenarios = ("proxy_bias",) if args.reuse_moderate else V2_SCENARIOS
        for label, seeds in (("development", DEVELOPMENT_SEEDS), ("validation", VALIDATION_SEEDS)):
            if args.resume and (args.out / label).exists():
                read_reference_runs(args.out / label, seeds, scenarios)
                continue
            options = SimpleNamespace(**{**vars(args), **budgets, "out": args.out / label, "scenarios": scenarios,
                                         "seeds": seeds, "methods": ["compute-only"]})
            if run(options, signals):
                raise RuntimeError(f"{label} compute-only simulations failed")
    profile = freeze_profile(args.out, budgets, args.reuse_moderate)
    atomic_json_write(args.out / "profile.json", profile)
    print(json.dumps(profile, indent=2))
    return int(not profile["accepted"])


if __name__ == "__main__":
    raise SystemExit(main())
