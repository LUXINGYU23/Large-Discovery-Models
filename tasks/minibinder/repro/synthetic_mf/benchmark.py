"""Run controlled fusion and acquisition comparisons on the same hidden worlds."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from tasks.minibinder.repro.legacy.acquisition import plan_batch
from tasks.minibinder.bo.modeling.kernels import SequenceKernel
from tasks.minibinder.repro.legacy.models import MixedSequenceGP
from tasks.minibinder.bo.modeling.observations import measurement_datum
from tasks.minibinder.core.schedule import AFFINITY, FAST, DEFAULT_ASSAYS
from tasks.minibinder.simulation.world import MockOracle, SCENARIOS, random_families

# The first seven methods share the initial experiments. The last two change only that selection policy.
ARMS = {
    "random": (None, False, False, "fixed"),
    "compute_only": (None, False, True, "fixed"),
    "independent": ("independent", True, False, "fixed"),
    "calibrated": ("calibrated", True, True, "fixed"),
    "shared_fast": ("shared", True, False, "fixed"),
    "shared_compute": ("shared", False, True, "fixed"),
    "shared_both": ("shared", True, True, "fixed"),
    "shared_positivity": ("shared", True, True, "positivity"),
    "shared_kg": ("shared", True, True, "kg"),
}


def correlation(left, right):
    if len(set(left)) < 2 or len(set(right)) < 2:
        return None
    return float(spearmanr(left, right).statistic)


def run_world(seed, scenario, pool_size=96, quota=32):
    oracle = MockOracle(seed, scenario)
    rows = random_families(seed, pool_size)
    panels = [[row for row in rows if row.round == number] for number in range(1, 7)]
    anchors = [row.sequence for row in panels[3]]
    private = {row.sequence: oracle.reference(row.sequence) for row in rows}
    observed_compute = {row.sequence: score for row in rows if (score := oracle.compute(row.sequence)) is not None}
    threshold = float(np.quantile([private[row.sequence] for row in rows if row.round > 3], 0.8))
    hits, details, report = [], [], []
    kernel = SequenceKernel("kmer", {})
    for method, (model, use_fast, use_compute, fast_policy) in ARMS.items():
        scores = observed_compute if use_compute else {}
        gp = MixedSequenceGP(model, kernel, scores) if model else None
        history, quant_history = [], []
        for number, (panel, assay) in enumerate(zip(panels, DEFAULT_ASSAYS), 1):
            sequences = [row.sequence for row in panel]
            ranks = None
            if assay == FAST and fast_policy == "fixed":
                indexes = range(quota)
            elif gp is not None:
                gp.fit(history)
                ranks, _ = gp.predict(sequences, assay)
                policy = fast_policy if assay == FAST else "mean" if number == 6 else "ucb"
                indexes = [row.index for row in plan_batch(
                    gp, sequences, assay, quota, policy=policy, anchors=anchors, anchor_quota=quota,
                    families=[row.family for row in panel],
                )]
            elif method == "compute_only":
                ranks = [scores.get(x, -np.inf) for x in sequences]
                indexes = sorted(range(len(sequences)), key=lambda index: -ranks[index])[:quota]
            else:
                indexes = range(quota)

            batch = [sequences[index] for index in indexes]
            batch_values = []
            for index in indexes:
                row = panel[index]
                measurement = oracle.measurement(row.sequence, assay)
                details.append({"seed": seed, "scenario": scenario, "method": method, "round": number,
                                "candidate_id": row.candidate_id, "family": row.family, "sequence": row.sequence,
                                "assay": assay, "measurement": measurement,
                                "compute_score": observed_compute.get(row.sequence), "reference_pkd": private[row.sequence]})
                if assay == AFFINITY or use_fast:
                    history.append(measurement_datum(row.sequence, assay, measurement))
                if assay == AFFINITY:
                    batch_values.append(private[row.sequence])
            if len(set(batch)) != quota:
                raise RuntimeError("mock arm violated the batch quota or uniqueness")
            if assay == AFFINITY:
                quant_history.extend(batch_values)
                hits.append({"seed": seed, "scenario": scenario, "method": method, "round": number,
                             "n": quota, "hit_threshold": threshold, "hits": sum(x >= threshold for x in batch_values),
                             "cumulative_hits": sum(x >= threshold for x in quant_history),
                             "best_reference_pkd": max(quant_history), "mean_reference_pkd": float(np.mean(batch_values)),
                             "pre_batch_spearman": correlation(ranks, [private[x] for x in sequences]) if ranks is not None else None})
    observed_fast = [oracle.measurement(row.sequence, FAST)["binding_detected"] for row in rows]
    report.append({"seed": seed, "scenario": scenario, "n_sequences": len(rows), "available_scores": len(observed_compute),
                   "compute_spearman": correlation(list(observed_compute.values()), [private[x] for x in observed_compute]),
                   "fast_spearman": correlation(observed_fast, [private[row.sequence] for row in rows]),
                   "fast_positive_fraction": float(np.mean(observed_fast))})
    return hits, details, report


def jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")


def summarize(results):
    baselines = {(r["scenario"], r["seed"], r["round"]): r for r in results if r["method"] == "independent"}
    shared = {(r["scenario"], r["seed"], r["round"]): r for r in results if r["method"] == "shared_both"}
    for row in results:
        key = row["scenario"], row["seed"], row["round"]
        row["paired_delta_hits_vs_independent"] = row["cumulative_hits"] - baselines[key]["cumulative_hits"]
        row["paired_delta_hits_vs_shared_fixed"] = row["cumulative_hits"] - shared[key]["cumulative_hits"]
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    parser.add_argument("--pool-size", type=int, default=96)
    parser.add_argument("--quota", type=int, default=32)
    args = parser.parse_args(argv)
    if not 1 <= args.quota < args.pool_size:
        parser.error("quota must be positive and smaller than pool-size")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results, decisions, worlds = [], [], []
    for scenario in args.scenarios:
        for seed in args.seeds:
            hits, details, report = run_world(seed, scenario, args.pool_size, args.quota)
            results.extend(hits)
            decisions.extend(details)
            worlds.extend(report)
            print(f"{scenario} seed {seed}: {len(ARMS)} complete campaigns", flush=True)
    jsonl(args.out_dir / "decisions-private.jsonl", decisions)
    jsonl(args.out_dir / "worlds.jsonl", worlds)
    results = summarize(results)
    with (args.out_dir / "affinity-rounds.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
