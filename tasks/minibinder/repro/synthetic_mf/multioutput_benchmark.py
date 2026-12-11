"""Compare fixed and learned ICM and LMC on paired six-round mock campaigns."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from scipy.stats import rankdata

from tasks.minibinder.repro.legacy.acquisition import plan_batch
from tasks.minibinder.repro.legacy.coregionalization import Coregionalization
from tasks.minibinder.repro.legacy.coregionalization_fit import EvidenceWorld, fit_coregionalization
from tasks.minibinder.bo.modeling.kernels import SequenceKernel
from tasks.minibinder.repro.legacy.models import MixedSequenceGP, interval_likelihood
from tasks.minibinder.bo.modeling.observations import measurement_datum
from tasks.minibinder.core.schedule import AFFINITY, DEFAULT_ASSAYS
from tasks.minibinder.repro.synthetic_mf.benchmark import correlation, jsonl
from tasks.minibinder.simulation.world import MockOracle, SCENARIOS, random_families


LEARNED = {"learned_icm": (1,), "lmc_q2": (1, 2), "lmc_q3": (1, 2, 4)}
CONTROLS = {"independent": "independent", "calibrated": "calibrated", "fixed_icm": "shared"}
SHRINKAGE_GRID = (1.0, 8.0, 32.0)


class CampaignWorld:
    def __init__(self, seed, scenario, size, quota):
        self.seed, self.scenario, self.quota = seed, scenario, quota
        self.oracle = MockOracle(seed, scenario)
        rows = random_families(seed, size)
        self.panels = [[row for row in rows if row.round == i] for i in range(1, 7)]
        self.fast = self.fixed_receipts(range(3))
        self.scores = {row.sequence: score for row in rows if (score := self.oracle.compute(row.sequence)) is not None}
        self.kernel = SequenceKernel("kmer", {})

    def fixed_receipts(self, numbers):
        return [self.measure(row, DEFAULT_ASSAYS[i]) for i in numbers for row in self.panels[i][:self.quota]]

    def measure(self, row, assay):
        return measurement_datum(row.sequence, assay, self.oracle.measurement(row.sequence, assay))


def predictive_loss(world, profile):
    """Validation only: forecast the held-out quantitative receipts from fast and compute data."""
    gp = MixedSequenceGP("shared", world.kernel, world.scores, coregionalization=profile).fit(world.fast)
    observations = world.fixed_receipts(range(3, 6))
    means, variances = gp.predict([row.sequence for row in observations], AFFINITY)
    sigma = np.sqrt(variances + gp.affinity_noise ** 2)
    losses = [0.5 * ((row.value - mu) / sd) ** 2 + np.log(sd) if row.value is not None else
              -interval_likelihood(mu, row.lower, row.upper, sd)[0]
              for row, mu, sd in zip(observations, means, sigma)]
    return float(np.mean(losses))


def calibrate(fit_worlds, validation_worlds):
    profiles, audit = {}, []
    for name, powers in LEARNED.items():
        prior = Coregionalization.independent(powers)
        evidence = [EvidenceWorld(w.kernel, w.fixed_receipts(range(6)), w.scores, powers) for w in fit_worlds]
        choices = []
        for shrinkage in SHRINKAGE_GRID:
            started = perf_counter()
            fitted, evaluations = fit_coregionalization(evidence, prior, shrinkage)
            losses = [predictive_loss(w, fitted) for w in validation_worlds]
            validation_loss = mean(losses)
            choices.append((validation_loss, shrinkage, fitted))
            audit.append({"method": name, "shrinkage": shrinkage, "validation_loss": validation_loss,
                          "validation_loss_by_world": losses, "fit_seconds": perf_counter() - started,
                          "objective_evaluations": evaluations, "output_correlations": matrices(fitted),
                          "component_weights": fitted.component_weights})
        _, shrinkage, profile = min(choices, key=lambda item: item[0])
        profiles[name] = (shrinkage, profile)
        print(f"calibrated {name}: shrinkage={shrinkage:g}", flush=True)
    return profiles, audit


def matrices(profile):
    return [matrix.tolist() for matrix in profile.matrices()]


def run_world(world, profiles):
    results, details = [], []
    for name in (*CONTROLS, *LEARNED):
        shrinkage, prior = profiles.get(name, (None, None))
        profile = prior
        gp = MixedSequenceGP(CONTROLS.get(name, "shared"), world.kernel, world.scores,
                             coregionalization=profile)
        history = world.fast.copy()
        for number in range(4, 7):
            panel = world.panels[number - 1]
            sequences = [row.sequence for row in panel]
            references = [world.oracle.reference(x) for x in sequences]
            percentiles = 100 * (rankdata(references) - 1) / (len(panel) - 1)
            started = perf_counter()
            evaluations = 0
            if prior is not None and number > 4:
                current = EvidenceWorld(world.kernel, history, world.scores, prior.powers)
                profile, evaluations = fit_coregionalization([current], prior, shrinkage, initial=profile)
                gp.coregionalization = profile
            gp.fit(history)
            fit_seconds = perf_counter() - started
            ranks, _ = gp.predict(sequences, AFFINITY)
            policy = "mean" if number == 6 else "ucb"
            batch = plan_batch(gp, sequences, AFFINITY, world.quota, policy=policy,
                               families=[row.family for row in panel])
            available_correlations = (matrices(profile) if profile is not None else
                                      [gp.output_covariance.tolist()])
            results.append({"scenario": world.scenario, "world_seed": world.seed, "method": name,
                            "round": number, "n": len(batch), "affinity_history": (number - 4) * world.quota,
                            "visible_compute": len(world.scores), "cold_start": number == 4,
                            "mean_reference_percentile": mean(float(percentiles[row.index]) for row in batch),
                            "pre_batch_spearman": correlation(ranks, references), "fit_seconds": fit_seconds,
                            "online_objective_evaluations": evaluations})
            for row in batch:
                selected = panel[row.index]
                datum = world.measure(selected, AFFINITY)
                history.append(datum)
                details.append({"scenario": world.scenario, "world_seed": world.seed, "method": name,
                                "round": number, "candidate_id": selected.candidate_id,
                                "reference_percentile": float(percentiles[row.index]),
                                "reference_pkd": references[row.index], "posterior_pkd": row.mean,
                                "acquisition_score": row.score, "output_correlations": available_correlations,
                                "component_weights": profile.component_weights if profile is not None else (1.0,)})
    return results, details


def paired_results(rows):
    index = {(r["scenario"], r["world_seed"], r["round"], r["method"]): r["mean_reference_percentile"] for r in rows}
    preceding = {"learned_icm": "fixed_icm", "lmc_q2": "learned_icm", "lmc_q3": "lmc_q2"}
    for row in rows:
        key = (row["scenario"], row["world_seed"], row["round"])
        own = row["mean_reference_percentile"]
        row["paired_delta_vs_independent"] = own - index[(*key, "independent")]
        row["paired_delta_vs_fixed_icm"] = own - index[(*key, "fixed_icm")]
        previous = preceding.get(row["method"])
        row["paired_delta_vs_preceding_q"] = own - index[(*key, previous)] if previous else None
    return rows


def group_results(rows):
    groups = defaultdict(list)
    for row in rows:
        for period in (str(row["round"]), "4-6"):
            groups[(row["scenario"], row["method"], period)].append(row)
    result = []
    for (scenario, method, period), group in groups.items():
        metrics = {}
        for key in ("mean_reference_percentile", "paired_delta_vs_independent", "paired_delta_vs_fixed_icm",
                    "paired_delta_vs_preceding_q", "fit_seconds"):
            values = [row[key] for row in group if row[key] is not None]
            metrics[key] = mean(values) if values else None
        result.append({"scenario": scenario, "method": method, "round": period,
                       "n_worlds": len({row["world_seed"] for row in group}), **metrics})
    return result


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--dev-fit-seeds", type=int, nargs="+", default=[142, 143])
    parser.add_argument("--dev-val-seeds", type=int, nargs="+", default=[242, 243])
    parser.add_argument("--scenarios", choices=SCENARIOS, nargs="+", default=list(SCENARIOS))
    parser.add_argument("--pool-size", type=int, default=96)
    parser.add_argument("--quota", type=int, default=32)
    parser.add_argument("--dev-pool-size", type=int, default=48)
    parser.add_argument("--dev-quota", type=int, default=16)
    args = parser.parse_args(argv)
    seeds = args.seeds + args.dev_fit_seeds + args.dev_val_seeds
    if len(set(seeds)) != len(seeds) or min(seeds) < 0:
        parser.error("use unique, disjoint and nonnegative development and evaluation seeds")
    if len(set(args.scenarios)) != len(args.scenarios):
        parser.error("scenario names must be distinct")
    if not (1 <= args.quota < args.pool_size and 1 <= args.dev_quota < args.dev_pool_size):
        parser.error("quota must be positive and smaller than its candidate pool")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if any(args.out_dir.iterdir()):
        parser.error("use an empty output directory")
    dev_fit, dev_val = ([CampaignWorld(seed, scenario, args.dev_pool_size, args.dev_quota)
                         for scenario in args.scenarios for seed in split]
                        for split in (args.dev_fit_seeds, args.dev_val_seeds))
    profiles, audit = calibrate(dev_fit, dev_val)
    (args.out_dir / "calibration.json").write_text(json.dumps({
        "settings": {key: value for key, value in vars(args).items() if key != "out_dir"},
        "profiles": {key: {"shrinkage": lam, "powers": profile.powers, "partials": profile.partials,
                           "output_correlations": matrices(profile), "component_weights": profile.component_weights}
                     for key, (lam, profile) in profiles.items()},
        "trials": audit,
    }, allow_nan=False, indent=2), encoding="utf-8")
    results, details = [], []
    for scenario in args.scenarios:
        for seed in args.seeds:
            world_rows, decisions = run_world(CampaignWorld(seed, scenario, args.pool_size, args.quota), profiles)
            results.extend(world_rows)
            details.extend(decisions)
            print(f"{scenario} world {seed}: {len(CONTROLS) + len(LEARNED)} campaigns complete", flush=True)
    paired = paired_results(results)
    write_csv(args.out_dir / "paired-rounds.csv", paired)
    write_csv(args.out_dir / "summary.csv", group_results(paired))
    jsonl(args.out_dir / "affinity-decisions-private.jsonl", details)


if __name__ == "__main__":
    main()
