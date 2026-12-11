"""Interleaved six-round mock benchmark with one shared evaluation router."""

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from scipy.special import expit

from ldm_tts.engine.run_store import atomic_json_write
from ldm_tts.hub.service import HubService, preset
from tasks.minibinder.repro.legacy.acquisition import plan_batch
from tasks.minibinder.bo.modeling.features import SequenceFeatures
from tasks.minibinder.bo.modeling.kernels import SequenceKernel
from tasks.minibinder.bo.modeling.observations import COMPUTE, measurement_datum
from tasks.minibinder.repro.legacy.models import MixedSequenceGP
from tasks.minibinder.core.schedule import AFFINITY, FAST, Schedule

from tasks.minibinder.repro.synthetic_mf.screening import calibrate_supernatant, threshold_hit
from tasks.minibinder.simulation.world import ALPHABET, SCENARIOS, V2_SCENARIOS, oracle_from_config, random_families


@dataclass(frozen=True)
class Arm:
    pool: str = "hill"
    kernel: str = "kmer"
    batch: str = "sequential"
    model: str = "shared"
    use_compute: bool = True


ARMS = {
    "pool64": Arm(pool="fixed64"), "pool256": Arm(pool="fixed256"), "hill": Arm(),
    "hill-tk": Arm(kernel="kmer_tk"), "hill-subsequence": Arm(kernel="subsequence"),
    "hill-topk": Arm(batch="topk"), "hill-grouped": Arm(batch="grouped"),
    "compute-only": Arm(model="compute-only"), "independent": Arm(model="independent", use_compute=False),
    "no-compute": Arm(use_compute=False),
}


def target_id(scenario, seed):
    return f"synthetic-search-{scenario}-{seed}"


def batch_group(mode, quota):
    return {"topk": quota, "sequential": 1, "grouped": 4}[mode]


def rank_batch(gp, panel, channel, quota, policy, mode):
    indexes = plan_batch(gp, [row.sequence for row in panel], channel, quota, policy=policy,
                         families=[row.family for row in panel], fantasy_group=batch_group(mode, quota))
    return [panel[entry.index] for entry in indexes]


def budgets(warmup, between):
    return (warmup,) + (between,) * 5


def search_budget(args):
    return {key: getattr(args, key) for key in ("warmup", "between", "compute_batch", "quota")}


def load_calibration(path, args):
    profile = json.loads(path.read_text(encoding="utf-8"))
    if not profile.get("accepted") or profile.get("budget") != search_budget(args):
        raise ValueError("mock v2 requires an accepted profile calibrated for the exact search budget")
    if set(args.seeds) & set(profile["development_seeds"] + profile["validation_seeds"]):
        raise ValueError("evaluation seeds must be held out from mock v2 calibration and validation")
    return profile["scenarios"]


def mock_routes(pairs, calibrations):
    routes = []
    for scenario, seed in pairs:
        calibration = calibrations[scenario]
        for row in preset("mock")["routes"]:
            config = {"seed": seed, "scenario": scenario}
            if "mock_world" in calibration:
                config["mock_world"] = calibration["mock_world"]
            if row["evaluation"] == FAST:
                config["fast_logit_offset"] = calibration["fast_logit_offset"]
            routes.append({**row, "target": target_id(scenario, seed), "config": config})
    return routes


def shared_catalog(seed, total):
    rows = random_families(seed, 256, rounds=total)
    panels = [rows[i:i + 256] for i in range(0, len(rows), 256)]
    panels[0] = [row for row in panels[0] if int(row.candidate_id.rsplit("-", 1)[1]) < 64]
    return panels


class HubSession:
    """Logical session submits only; one Hub owns all evaluators and their queues."""

    def __init__(self, hub, sid, target, directory, plan, *, wait_seconds=180):
        self.hub, self.sid, self.target = hub, sid, target
        self.wait_seconds = wait_seconds
        self.hub.register_session({"id": sid, "method": sid, "run_dir": str(directory),
                                   "config": {"target": target, "compute_search_plan": plan,
                                              "compute_screen_budget": max(row["batches"] * row["size"] for row in plan)}})

    def evaluate(self, proposals, number, channel, batch):
        compute = channel == COMPUTE
        prefix = self.sid + (".compute" if compute else ".wet")
        ids = []
        for position, row in enumerate(proposals):
            eid = f"{prefix}.{batch:03d}.{position:03d}"
            spec = {"candidate_id": row.candidate_id, "sequence": row.sequence,
                    "target_construct_id": self.target, "round": number}
            if not compute:
                spec["assay"] = channel
            self.hub.submit(eid, {"campaign_id": self.sid + ".compute" if compute else self.sid,
                                  "kind": "minibinder.compute" if compute else "minibinder.assay",
                                  "kind_version": "1", "spec": spec})
            ids.append(eid)
        completed = {}
        deadline = time.monotonic() + self.wait_seconds
        while len(completed) < len(ids):
            for eid in ids:
                if eid not in completed:
                    result = self.hub.get(eid)
                    if result["state"] in {"SUCCEEDED", "FAILED", "CANCELED"}:
                        completed[eid] = result
            if len(completed) < len(ids):
                if time.monotonic() > deadline:
                    raise TimeoutError(f"{self.sid} batch {batch} still waiting for Hub results")
                time.sleep(.5 if self.wait_seconds > 180 else .035)
        return [completed[eid] for eid in ids]


def neighborhood(gp, parents, blocked, features, rng, batch):
    """Up to four independent ascending searches; neighbor scores are GP-only."""
    visited = []
    centers = list(parents)
    counts = [192 // len(centers) + (i < 192 % len(centers)) for i in range(len(centers))] if centers else []
    for step in range(3):
        regions = []
        for index, (parent, count) in enumerate(zip(centers, counts)):
            variants = []
            for _ in range(count // 3 + (step < count % 3)):
                while True:
                    sequence = list(parent.sequence)
                    for pos in rng.choice(len(sequence), size=rng.integers(1, 3), replace=False):
                        options = ALPHABET[ALPHABET != sequence[pos]]
                        sequence[pos] = str(rng.choice(options))
                    sequence = "".join(sequence)
                    if sequence not in blocked:
                        blocked.add(sequence)
                        break
                features[sequence] = SequenceFeatures(scaffold_id=parent.family, alignment=sequence)
                row = replace(parent, candidate_id=f"local-{batch:03d}-{len(visited):03d}", sequence=sequence)
                variants.append(row)
                visited.append(row)
            regions.append(variants)
        if not regions:
            break
        points = [*centers, *(row for region in regions for row in region)]
        means, variances = gp.predict([row.sequence for row in points], COMPUTE)
        scores = means + np.sqrt(variances)
        start = len(centers)
        for index, region in enumerate(regions):
            if region:
                best = int(np.argmax(scores[start:start + len(region)]))
                if scores[start + best] > scores[index]:
                    centers[index] = region[best]
            start += len(region)
    return visited


def diversity(panel):
    # Between families there is no position correspondence. Compare only within a family.
    families = defaultdict(list)
    for row in panel:
        families[row.family].append(row.sequence)
    closest = []
    for sequences in families.values():
        if len(sequences) > 1:
            matrix = np.array([list(sequence) for sequence in sequences])
            identity = (matrix[:, None, :] == matrix[None, :, :]).mean(axis=2)
            np.fill_diagonal(identity, 0)
            closest.extend(identity.max(axis=1))
    return {"family_count": len(families),
            "within_family_mean_nearest_identity": float(np.mean(closest)) if closest else None,
            "source_counts": dict(Counter("local" if row.candidate_id.startswith("local-") else "global" for row in panel))}


def run_session(hub, directory, scenario, seed, name, arm, catalog, args, *, target=None):
    directory.mkdir(parents=True, exist_ok=True)
    sid = f"{scenario}-{seed}-{name}"
    plan = [{"batches": count, "size": args.compute_batch} for count in budgets(args.warmup, args.between)]
    router = HubSession(hub, sid, target or target_id(scenario, seed), directory, plan,
                        wait_seconds=getattr(args, "batch_wait_seconds", 180))
    schedule = Schedule.load(None, args.quota)
    features = {row.sequence: SequenceFeatures(scaffold_id=row.family, alignment=row.sequence)
                for panel in catalog for row in panel}
    global_sequences = set(features)
    kernel = SequenceKernel(arm.kernel, features)
    history, scored, scores, wet_seen, records = [], {}, {}, set(), []
    profile = args.calibration[scenario] if target is None else None
    rng = np.random.default_rng(seed + 631)
    computation = 0
    for number, ((assay, quota), compute_steps) in enumerate(zip(schedule.rounds, budgets(args.warmup, args.between)), 1):
        batches = []
        gp_search_seconds = 0.0
        for _ in range(compute_steps):
            search_started = time.monotonic()
            search_gp = MixedSequenceGP("shared", kernel, scores).fit([] if arm.model == "compute-only" else history)
            panel = list(catalog[computation][:64 if arm.pool != "fixed256" else 256])
            if arm.pool == "hill" and scores:
                parents = {}
                for sequence in sorted(scores, key=scores.__getitem__, reverse=True):
                    parent = scored[sequence]
                    parents.setdefault(parent.family, parent)
                    if len(parents) == 4:
                        break
                panel.extend(neighborhood(search_gp, tuple(parents.values()), global_sequences | set(scored),
                                          features, rng, computation))
            panel = [row for row in panel if row.sequence not in scored]
            chosen = rank_batch(search_gp, panel, COMPUTE, args.compute_batch, "ucb", arm.batch)
            gp_search_seconds += time.monotonic() - search_started
            for row, receipt in zip(chosen, router.evaluate(chosen, number, COMPUTE, computation)):
                scored[row.sequence] = row
                score = (receipt.get("result") or {}).get("compute_score")
                if score is not None:
                    scores[row.sequence] = score
            batches.append({"batch": computation + 1, "candidate_count": len(panel),
                            "candidate_diversity": diversity(panel), "selected": diversity(chosen),
                            "candidate_ids": [row.candidate_id for row in chosen]})
            computation += 1
        search_started = time.monotonic()
        eligible = [row for x, row in scored.items() if x not in wet_seen and (target is None or x in scores)]
        if arm.model == "compute-only":
            chosen = sorted(eligible, key=lambda row: scores.get(row.sequence, -np.inf), reverse=True)[:quota]
        else:
            wet_gp = MixedSequenceGP(arm.model, kernel, scores if arm.use_compute else {}).fit(history)
            policy = "positivity" if assay == FAST else "mean" if number == 6 else "ucb"
            chosen = rank_batch(wet_gp, eligible, assay, quota, policy, arm.batch)
        gp_search_seconds += time.monotonic() - search_started
        if len(chosen) != quota:
            raise ValueError(f"{sid} round {number} cannot fill assay quota")
        wet = []
        for row, result in zip(chosen, router.evaluate(chosen, number, assay, number)):
            assert row.sequence not in wet_seen
            wet_seen.add(row.sequence)
            receipt = (result.get("result") or {}).get("receipt", {})
            measurement = receipt.get("measurement") if receipt.get("outcome") == "valid" else None
            if measurement is not None:
                history.append(measurement_datum(row.sequence, assay, measurement))
            wet.append({"candidate_id": row.candidate_id, "sequence": row.sequence, "family": row.family,
                        "experiment_id": result["experiment_id"], "measurement": measurement})
        records.append({"round": number, "assay": assay, "compute_batches": batches,
                        "gp_search_seconds": gp_search_seconds,
                        "cumulative_compute": len(scored), "cumulative_missing_compute": len(scored) - len(scores),
                        "selected": diversity(chosen), "wet": wet})
        atomic_json_write(directory / "observations.json", records)
    if len(scored) != args.compute_batch * sum(budgets(args.warmup, args.between)) or len(wet_seen) != args.quota * 6:
        raise RuntimeError(f"{sid} did not consume the contracted distinct-sequence budgets")
    return {"seed": seed, "scenario": scenario, "method": name, "config": asdict(arm),
            "calibration": profile, "rounds": records}


def grade(result, oracle):
    """Runs after all sessions are done. Private values never enter selection."""
    best = -float("inf")
    for row in result["rounds"]:
        wet = row["wet"]
        observed = [item["measurement"] for item in wet if item["measurement"] is not None]
        row["valid"] = len(observed)
        if row["assay"] == FAST:
            offset = result["calibration"]["fast_logit_offset"]
            row["expected_positive_rate"] = float(np.mean([expit(oracle.fast_logit(item["sequence"]) + offset) for item in wet]))
            row["positive"] = sum(item["binding_detected"] for item in observed)
        else:
            references = [oracle.reference(item["sequence"]) for item in wet]
            best = max(best, max(references))
            row["best_reference_pkd_so_far"] = best
            row["hidden_hits_pkd_at_least_7"] = int(sum(value >= 7 for value in references))
            row["observed_hits_at_most_100_nm"] = sum(threshold_hit(item["kd"], 1e-7) is True for item in observed)
            row["quantitative_exact"] = sum(item["kd"]["relation"] == "eq" for item in observed)
            row["quantitative_censored"] = len(observed) - row["quantitative_exact"]
    return result


def run(args, calibration=None):
    if calibration is None:
        path = getattr(args, "calibration_profile", None)
        if any(scenario in V2_SCENARIOS for scenario in args.scenarios) and path is None:
            raise ValueError("mock v2 scenarios require --calibration-profile")
        calibration = (load_calibration(path, args) if path else
                       {scenario: calibrate_supernatant(scenario, 64, 32, .15) for scenario in args.scenarios})
    args.calibration = calibration
    pairs = [(scenario, seed) for scenario in args.scenarios for seed in args.seeds]
    routes = mock_routes(pairs, calibration)
    args.out.mkdir(parents=True, exist_ok=False)
    catalogs = {seed: shared_catalog(seed, sum(budgets(args.warmup, args.between))) for seed in args.seeds}
    hub = HubService(args.out / "hub", compute_workers=args.compute_workers, external_workers=args.assay_workers)
    results, errors = [], []
    try:
        hub.apply_routes({"routes": routes, "mock_enabled": True})
        hub.start_background(.01)
        with ThreadPoolExecutor(max_workers=args.sessions) as workers:
            futures = [(scenario, seed, method, workers.submit(run_session, hub,
                        args.out / f"{scenario}-{seed}-{method}", scenario, seed, method, ARMS[method], catalogs[seed], args))
                       for scenario, seed in pairs for method in args.methods]
            for scenario, seed, method, future in futures:
                try:
                    results.append(future.result())
                    print(f"completed {scenario} seed={seed} {method}", flush=True)
                except Exception as error:
                    errors.append({"scenario": scenario, "seed": seed, "method": method, "error": repr(error)})
    finally:
        hub.close()
    worlds = {(scenario, seed): oracle_from_config(seed, scenario, calibration[scenario].get("mock_world"))
              for scenario, seed in pairs}
    for result in results:
        grade(result, worlds[result["scenario"], result["seed"]])
    atomic_json_write(args.out / "report-private.json", {"results": results, "errors": errors,
                      "workers": {"sessions": args.sessions, "compute": args.compute_workers, "assay": args.assay_workers}})
    return int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--scenarios", nargs="+", choices=(*SCENARIOS, *V2_SCENARIOS), default=["positive", "compute_misleading"])
    parser.add_argument("--calibration-profile", type=Path)
    parser.add_argument("--warmup", type=int, default=32)
    parser.add_argument("--between", type=int, default=4)
    parser.add_argument("--compute-batch", type=int, default=8)
    parser.add_argument("--quota", type=int, default=32)
    parser.add_argument("--sessions", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--compute-workers", type=int, default=8)
    parser.add_argument("--assay-workers", type=int, default=8)
    args = parser.parse_args()
    if min(args.warmup, args.between, args.compute_batch, args.quota, args.sessions, args.compute_workers, args.assay_workers) < 1:
        parser.error("budgets and worker counts must be positive")
    if args.compute_batch > 64 or args.warmup < args.between or any(
        n * args.quota > sum(budgets(args.warmup, args.between)[:n]) * args.compute_batch for n in range(1, 7)
    ):
        parser.error("compute budget must cover every round's distinct assay quota")
    if any(len(set(values)) != len(values) for values in (args.methods, args.scenarios, args.seeds)):
        parser.error("methods, scenarios and seeds must be distinct")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
