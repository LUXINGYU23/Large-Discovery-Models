"""Compare six-round selection on the same candidate pools and mock feedback."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit

from ldm_tts.engine.run_store import atomic_json_write
from ldm_tts.hub.client import HubClient
from ldm_tts.hub.server import running
from ldm_tts.hub.service import preset
from tasks.minibinder.core.schedule import Schedule
from tasks.minibinder.feedback.contracts import AFFINITY, FAST, MOLAR

from tasks.minibinder.simulation.world import MockOracle, SCENARIOS, random_families

CALIBRATION_SEEDS = tuple(range(10001, 10013))
GP_ARMS = {
    "gp-compute": ("shared", True),
    "gp-no-compute": ("shared", False),
    "gp-independent": ("independent", False),
}
STATIC_ARMS = ("compute-only", "random")


def calibrate_supernatant(scenario, pool_size, quota, target_rate):
    screened_logits = []
    for seed in CALIBRATION_SEEDS:
        oracle = MockOracle(seed, scenario)
        panel = random_families(seed, pool_size, rounds=3)
        for number in range(1, 4):
            scored = [(oracle.compute(row.sequence), row.sequence) for row in panel if row.round == number]
            scored.sort(key=lambda item: float("-inf") if item[0] is None else item[0], reverse=True)
            screened_logits.extend(oracle.fast_logit(sequence) for _, sequence in scored[:quota])
    logits = np.array(screened_logits)
    center = logit(target_rate)

    def expected_rate(offset):
        return float(expit(logits + offset).mean())

    offset = brentq(lambda value: expected_rate(value) - target_rate,
                    center - logits.max() - 1, center - logits.min() + 1)
    return {"development_seeds": CALIBRATION_SEEDS, "screening_rule": "top_public_compute_score",
            "development_count": len(logits), "target_rate": target_rate,
            "expected_rate": expected_rate(offset), "fast_logit_offset": offset}


def threshold_hit(kd, threshold):
    factor = MOLAR[kd["unit"]]
    relation = kd["relation"]
    if relation == "interval":
        return True if kd["upper"] * factor <= threshold else False if kd["lower"] * factor > threshold else None
    value = kd["value"] * factor
    if relation == "eq":
        return value <= threshold
    if relation in {"lt", "le"}:
        return True if value <= threshold else None
    return False if value > threshold or (value == threshold and relation == "gt") else None


def summarize(rows, schedule, threshold):
    rounds = []
    for number, (assay, quota) in enumerate(schedule.rounds, 1):
        rows_in_round = [row for row in rows if row["spec"]["round"] == number]
        assays = [row for row in rows_in_round if row["kind"] == "minibinder.assay"]
        receipts = [row["result"]["receipt"] for row in assays if row["state"] == "SUCCEEDED"]
        valid = [row["measurement"] for row in receipts if row["outcome"] == "valid"]
        compute = [row for row in rows_in_round if row["kind"] == "minibinder.compute"]
        values = {"round": number, "assay": assay, "sent": len(assays), "valid": len(valid),
                  "compute_requests": len(compute),
                  "compute_cache_hits": sum(row["provenance"]["cache_hit"] for row in compute),
                  "compute_executions": len({row["provenance"]["execution_id"] for row in compute
                                             if row["provenance"]["execution_id"] and not row["provenance"]["cache_hit"]}),
                  "compute_score_available": sum((row.get("result") or {}).get("compute_score") is not None
                                                 for row in compute)}
        if len(assays) != quota:
            raise ValueError(f"round {number} scored {len(assays)} of {quota} assay requests")
        if assay == AFFINITY:
            exact = [item["kd"]["value"] * MOLAR[item["kd"]["unit"]] for item in valid if item["kd"]["relation"] == "eq"]
            classified = [threshold_hit(item["kd"], threshold) for item in valid]
            hits = classified.count(True)
            values.update(exact=len(exact), censored=len(valid) - len(exact),
                          hits=hits, hit_rate=hits / quota, threshold_undetermined=classified.count(None),
                          best_exact_kd_molar=min(exact, default=None))
        else:
            positive = sum(item["binding_detected"] for item in valid)
            values.update(positive=positive, positive_rate=positive / quota)
        rounds.append(values)
    return rounds


def public_scores(requests):
    return {row["spec"]["candidate_id"]: (row.get("result") or {}).get("compute_score") for row in requests
            if row["kind"] == "minibinder.compute"}


def static_panel(panel, schedule, scores=None):
    chosen = []
    for number, (_, quota) in enumerate(schedule.rounds, 1):
        current = [row for row in panel if row.round == number]
        if scores is not None:
            def score(row):
                value = scores[row.candidate_id]
                return float("-inf") if value is None else value
            current.sort(key=score, reverse=True)
        chosen.extend(row.panel_row() for row in current[:quota])
    return chosen


def run(args):
    calibration = calibrate_supernatant(args.scenario, args.pool_size, args.quota, args.target_supernatant_rate)
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    schedule = Schedule.load(None, args.quota)
    atomic_json_write(root / "schedule.json", schedule.to_json())
    panel = random_families(args.seed, args.pool_size)
    atomic_json_write(root / "panel.json", [row.panel_row() for row in panel])
    atomic_json_write(root / "families.json", {"source": "synthetic", "sequences": {
        row.sequence: {"scaffold_id": row.family, "alignment": row.sequence} for row in panel}})
    report = {"source": "synthetic", "seed": args.seed, "scenario": args.scenario,
              "pool_size": args.pool_size, "compute_screen_budget": args.pool_size,
              "proposal_mode": "fixed_synthetic_family_panels", "supernatant_calibration": calibration,
              "kd_threshold_molar": args.kd_threshold_molar, "methods": {}}
    with running(root / "hub", compute_workers=4) as (_, server):
        client = HubClient(server.url, "")
        routes = preset("mock")
        for route in routes["routes"]:
            route["config"].update(seed=args.seed, scenario=args.scenario)
            if route["evaluation"] == FAST:
                route["config"]["fast_logit_offset"] = calibration["fast_logit_offset"]
        client.request("POST", "/api/v1/routes/apply", {**routes, "mock_enabled": True})
        scores = None
        for method in (*GP_ARMS, *STATIC_ARMS):
            paths = root / method
            paths.mkdir()
            command = [sys.executable, "-m", "tasks.minibinder.ldm_task.procedure", "--backend", "wet",
                       "--hub-url", server.url, "--target-construct", "screening-synthetic",
                       "--campaign-id", method, "--method", method, "--out-dir", str(paths),
                       "--schedule", str(root / "schedule.json"), "--seed", str(args.seed)]
            if method in GP_ARMS:
                model, use_score = GP_ARMS[method]
                atomic_json_write(paths / "model.json", {"model": model, "kernel": "kmer", "use_compute_score": use_score})
                command += ["--candidates", str(root / "panel.json"), "--features", str(root / "families.json"),
                            "--model-config", str(paths / "model.json"), "--compute-screen-budget", str(args.pool_size)]
                policy = {"model": model, "use_compute_score": use_score}
            else:
                atomic_json_write(paths / "panel.json", static_panel(panel, schedule, scores if method == "compute-only" else None))
                command += ["--candidates", str(paths / "panel.json")]
                policy = {"model": None, "use_compute_score": method == "compute-only"}
                if method == "compute-only":
                    policy["compute_source"] = "gp-compute"
            start = time.monotonic()
            env = {k: v for k, v in os.environ.items() if k not in {"LDM_HUB_TOKEN_FILE", "LDM_HUB_TOKEN"}}
            with (paths / "runner.log").open("wb") as log:
                subprocess.run(command, env={**env, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
                               stdout=log, stderr=subprocess.STDOUT, check=True, timeout=args.timeout)
            elapsed = time.monotonic() - start
            requests = client.request("GET", f"/api/v1/requests?session_id={method}")["items"]
            if method == "gp-compute":
                scores = public_scores(requests)
                if len(scores) != len(panel):
                    raise ValueError("compute-only baseline requires a scoring outcome for each panel candidate")
            report["methods"][method] = {"elapsed_s": elapsed, "selection": policy,
                                         "rounds": summarize(requests, schedule, args.kd_threshold_molar)}
    atomic_json_write(root / "report.json", report)
    print(json.dumps(report, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scenario", choices=SCENARIOS, default="positive")
    parser.add_argument("--pool-size", type=int, default=64)
    parser.add_argument("--quota", type=int, default=32)
    parser.add_argument("--target-supernatant-rate", type=float, default=0.15,
                        help="expected positive fraction after compute screening on independent development panels")
    parser.add_argument("--kd-threshold-molar", type=float, default=1e-7)
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()
    if not 1 <= args.quota <= args.pool_size or not 0 < args.kd_threshold_molar < float("inf"):
        parser.error("require a positive threshold and pool size at least as large as the quota")
    if args.seed in CALIBRATION_SEEDS or not 0 < args.target_supernatant_rate < 1:
        parser.error("require an evaluation seed outside calibration and a target supernatant rate between zero and one")
    run(args)


if __name__ == "__main__":
    main()
