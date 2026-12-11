"""Six-round scalar-function diagnostic for an optional-computation stopping rule."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr

from tasks.minibinder.repro.synthetic_mf.numeric_information import Information, best_query
from tasks.minibinder.bo.modeling.gp import BINARY, COMPUTE, DTYPE, TARGET, fit, inputs


DEFAULT_CEILING = 100_000


def observe(x, channel, phase, rng):
    f = math.sin(6 * x + phase) + 0.5 * math.cos(13 * x - phase)
    low, high = -math.inf, math.inf
    if channel == COMPUTE:
        value = 0.65 * f + 0.35 * math.sin(10 * x - phase) + rng.normal(scale=0.2)
    elif channel == BINARY:
        value = float(rng.uniform() < ndtr(f))
    else:
        value = f + rng.normal(scale=0.25)
        if value > 1.5:
            low, value = 1.5, math.nan
        elif value < -1.5:
            high, value = -1.5, math.nan
    return [x, channel, value, low, high]


def decision(gain, cost, threshold, used, ceiling):
    if used >= ceiling:
        return "compute_ceiling"
    if not math.isfinite(gain) or gain < 0 or not math.isfinite(cost) or cost <= 0:
        raise ValueError("invalid information estimate or evaluation cost")
    return "submit" if gain / cost > threshold else "below_information_threshold"


def run(args):
    torch.manual_seed(args.seed)
    # Separate development objective, used only to initialize covariance parameters.
    dev_rng = np.random.default_rng(73)
    dev = [observe(x, c, 1.8, dev_rng) for x in np.linspace(0, 1, 40) for c in range(3)]
    prior = fit(dev, args.components, args.fit_steps)
    history, trace = [], []
    used = 0
    for round_no in range(1, 7):
        seed = args.seed * 1000 + round_no
        gp = fit(history, args.components, args.fit_steps, development_gp=prior)
        counts = [sum(row[1] == c for row in history) for c in range(3)]
        strategy = args.strategy if args.strategy in {"mes", "pes"} else "local"
        proxy_rng = np.random.default_rng(seed + 100)
        extra, proposals = [], []
        stop_audit = None
        while True:
            if args.strategy == "zero":
                reason = "zero_compute_control"
                break
            if args.strategy == "fixed" and len(extra) == args.fixed_per_round:
                reason = "fixed_control_allocation"
                break
            if used == args.ceiling:
                reason = "compute_ceiling"
                break
            acq = Information(gp, strategy, seed, extra, samples=args.samples)
            x, gain = best_query(acq, seed + len(extra))
            reason = decision(gain, args.unit_cost, args.threshold, used, args.ceiling)
            if args.strategy == "fixed":
                reason = "submit"
            proposals.append({"x": x, "nats": gain, "decision": reason})
            if reason != "submit":
                with torch.no_grad():
                    grid = torch.linspace(0, 1, 129, dtype=DTYPE)[:, None, None]
                    best_grid_gain = max(acq(chunk).max().item() for chunk in grid.split(32))
                    stop_audit = {"enumerated_points": len(grid), "best_grid_nats": best_grid_gain,
                                  "grid_would_submit": best_grid_gain / args.unit_cost > args.threshold}
                    if strategy in {"mes", "pes"}:
                        point = grid.new_tensor([[[x]]])
                        estimates = [Information(gp, strategy, seed, extra, samples=args.samples,
                                                 draw_seed=seed + k * 10000)(point).item() for k in range(1, 9)]
                        stop_audit.update(mc_replicates=estimates, mc_sd=float(np.std(estimates, ddof=1)),
                                          mc_se_of_replicate_mean=float(np.std(estimates, ddof=1) / math.sqrt(len(estimates))))
                break
            row = observe(x, COMPUTE, 0.3, proxy_rng)
            extra.append((x, row[2]))
            history.append(row)
            used += 1
        # Freeze one 32-point mock batch. It can include points with no proxy.
        assay = BINARY if round_no <= 3 else TARGET
        candidates = torch.quasirandom.SobolEngine(1, scramble=True, seed=seed).draw(256).to(DTYPE).flatten()
        posterior = Information(gp, "local", seed, extra)
        with torch.no_grad():
            mu, cov = posterior.joint(inputs(candidates, assay))
            priority = mu if round_no == 6 else mu + cov.diagonal().clamp_min(0).sqrt()
        selected = candidates[priority.argsort(descending=True)[:32]].tolist()
        assay_rng = np.random.default_rng(seed + 200)
        wet = [observe(x, assay, 0.3, assay_rng) for x in selected]
        history.extend(wet)
        exact = [row[2] for row in history if row[1] == TARGET and math.isfinite(row[2])]
        trace.append({"round": round_no, "proxy_calls": len(extra), "total_calls": used,
                      "ceiling_remaining": args.ceiling - used, "stop_reason": reason, "stop_audit": stop_audit,
                      "trained_on": counts, "correlations": gp.correlations(), "decisions": proposals,
                      "mock_observations": len(wet), "binary_positives": sum(row[2] for row in wet) if assay == BINARY else None,
                      "best_exact_numeric_target_so_far": max(exact, default=None)})
    return {"domain": "non-biological scalar function on [0,1]", "seed": args.seed,
            "components": args.components, "strategy": args.strategy, "threshold_nats_per_cost": args.threshold,
            "cost_per_proxy": args.unit_cost, "session_ceiling": args.ceiling, "rounds": trace}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--strategy", choices=["local", "mes", "pes", "zero", "fixed"], default="local")
    parser.add_argument("--ceiling", type=int, default=DEFAULT_CEILING)
    parser.add_argument("--threshold", type=float, default=0.025)
    parser.add_argument("--unit-cost", type=float, default=1)
    parser.add_argument("--fixed-per-round", type=int, default=4)
    parser.add_argument("--components", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fit-steps", type=int, default=80)
    parser.add_argument("--samples", type=int, default=512)
    args = parser.parse_args()
    if (args.ceiling < 0 or args.fit_steps < 1 or args.samples < 16 or args.fixed_per_round < 0
            or not math.isfinite(args.unit_cost) or args.unit_cost <= 0
            or not math.isfinite(args.threshold) or args.threshold <= 0):
        parser.error("invalid cost, threshold, budget or inference settings")
    torch.set_num_threads(1)
    result = run(args)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
    print([(r["proxy_calls"], r["stop_reason"]) for r in result["rounds"]])


if __name__ == "__main__":
    main()
