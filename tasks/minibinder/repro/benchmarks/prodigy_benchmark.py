"""Calibrate and compare six-round Minibinder searches with private PRODIGY references."""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from scipy.optimize import brentq

from experiment_service.service import digest
from ldm_tts.engine.run_store import atomic_json_write
from ldm_tts.hub.profiles import read_profile
from ldm_tts.hub.server import running
from ldm_tts.hub.local_compute import ResidentFoldPool
from tasks.minibinder.core.schedule import AFFINITY, FAST, Schedule
from tasks.minibinder.feedback.contracts import canonical_sequence
from tasks.minibinder.prodigy_oracle import LOG_KD_WINDOW, PROVIDER, detection, detection_parameters, detection_probability, read_reference, reference_pkd
from tasks.minibinder.structure_provider import load_profile

from tasks.minibinder.repro.synthetic_mf.screening import summarize
from tasks.minibinder.repro.synthetic_mf.search import ARMS, COMPUTE, HubSession, budgets, run_session
from tasks.minibinder.bo.contracts import Row

SCENARIO = "private_prodigy"
WIDTH = 0.5
KD_HIT_MOLAR = 1e-7


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def panel(path):
    rows = [Row(item["candidate_id"], canonical_sequence(item["sequence"]), 1,
                item.get("family") or item["candidate_id"]) for item in read_json(path)]
    if (not rows or len({row.sequence for row in rows}) != len(rows)
            or len({row.candidate_id for row in rows}) != len(rows)):
        raise ValueError(f"{path} must have unique sequences and candidate IDs")
    return rows


def routes(profile, target, seed, tau=None, *, rule=None, allow_assay_folding=False):
    config = {"profile": str(profile)}
    assay_config = {**config, "seed": seed, "require_cached_structure": not allow_assay_folding}
    return {"mock_enabled": True, "routes": [
        {"target": target, "evaluation": "compute.score", "provider": "local.ipsae", "result_unit": "ipSAE",
         "config": config},
        {"target": target, "evaluation": FAST, "provider": PROVIDER, "result_unit": "boolean",
         "config": {**assay_config, **(rule if rule is not None else {"tau": tau, "s": WIDTH})}},
        {"target": target, "evaluation": AFFINITY, "provider": PROVIDER, "result_unit": "M",
         "config": assay_config},
    ]}


def private_reference(hub, assay, compute):
    if assay["provenance"]["provider"] != PROVIDER or assay["result"]["source"] != "mock":
        raise ValueError("benchmark assay did not come from private PRODIGY")
    if compute and compute["provenance"]["provider"] != "local.ipsae":
        raise ValueError("benchmark screening did not come from ipSAE")
    return read_reference(hub.local_compute.artifacts, hub.local_oracle.artifacts, assay["spec"],
                          assay["provenance"], compute["result"]["structure_id"] if compute else None)


def calibration_batch(hub, root, target, wait_seconds, rows, budget, quota):
    if len(rows) < budget or budget < quota or budget % 8:
        raise ValueError("calibration requires enough candidates and a screening budget divisible by 8")
    root.mkdir()
    sid = "prodigy-calibration-" + root.name
    session = HubSession(hub, sid, target, root, [{"batches": budget // 8, "size": 8}],
                         wait_seconds=wait_seconds)
    scores = {}
    for start in range(0, budget, 8):
        batch = rows[start:start + 8]
        results = session.evaluate(batch, 1, COMPUTE, start // 8)
        scores.update((row.sequence, result) for row, result in zip(batch, results)
                      if (result.get("result") or {}).get("compute_score") is not None)
    screened = sorted((row for row in rows[:budget] if row.sequence in scores),
                      key=lambda row: scores[row.sequence]["result"]["compute_score"], reverse=True)[:quota]
    if len(screened) != quota:
        raise RuntimeError(f"{sid} obtained {len(screened)} of {quota} required scores")
    receipts = session.evaluate(screened, 1, FAST, 1)
    if any(row["state"] != "SUCCEEDED" for row in receipts):
        raise RuntimeError(f"{sid} has failed PRODIGY requests")
    return [private_reference(hub, hub.request_detail(row["experiment_id"]),
                              hub.request_detail(scores[item.sequence]["experiment_id"]))
            for item, row in zip(screened, receipts)]


def mean_probability(references, tau):
    return sum(detection(kd, tau, WIDTH)["probability"] for kd in references) / len(references)


def pilot(args, target, fingerprint):
    candidates = panel(args.initial_pool)
    if len(candidates) < 2:
        raise ValueError("the pilot requires at least two distinct sequences")
    args.out.mkdir(parents=True, exist_ok=False)
    observed = []
    with running(args.out / "hub", compute_workers=args.compute_workers, external_workers=1) as (hub, _):
        hub.apply_routes(routes(args.structure_profile, target, 42, 6))
        session = HubSession(hub, "prodigy-pilot", target, args.out, [{"batches": 1, "size": 2}],
                             wait_seconds=args.batch_wait_seconds)
        for i, (item, assay) in enumerate(zip(candidates, (FAST, AFFINITY)), 1):
            start = time.monotonic()
            score, = session.evaluate([item], 1, COMPUTE, i)
            public = hub.request_detail(score["experiment_id"])
            if (public.get("result") or {}).get("compute_score") is None:
                raise RuntimeError(f"pilot candidate {i} failed ipSAE: {public.get('failure')}")
            fold_seconds = time.monotonic() - start
            start = time.monotonic()
            feedback, = session.evaluate([item], 1, assay, i)
            feedback = hub.request_detail(feedback["experiment_id"])
            if feedback["state"] != "SUCCEEDED":
                raise RuntimeError(f"pilot candidate {i} failed PRODIGY: {feedback['failure']}")
            private_reference(hub, feedback, public)
            observed.append({"assay": assay, "ipSAE": public["result"]["compute_score"],
                             "receipt": feedback["result"]["receipt"]["measurement"],
                             "public_wall_s": fold_seconds, "assay_wall_s": time.monotonic() - start})
            atomic_json_write(args.out / "pilot.json", {"target": target, "fingerprint": fingerprint, "samples": observed})
    return 0


def calibrate(args, target, fingerprint):
    development, validation = panel(args.development), panel(args.validation)
    if {row.sequence for row in development} & {row.sequence for row in validation}:
        raise ValueError("development and validation candidates overlap")
    args.out.mkdir(parents=True, exist_ok=False)
    with running(args.out / "hub", compute_workers=args.compute_workers, external_workers=1) as (hub, _):
        hub.apply_routes(routes(args.structure_profile, target, 12001, 6))
        dev = calibration_batch(hub, args.out / "development", target, args.batch_wait_seconds,
                                development, args.screen_budget, args.quota)
        pkd = [reference_pkd(kd) for kd in dev]
        tau = brentq(lambda value: mean_probability(dev, value) - .15, min(pkd) - 30, max(pkd) + 30)
        hub.apply_routes(routes(args.structure_profile, target, 12011, tau))
        heldout = calibration_batch(hub, args.out / "validation", target, args.batch_wait_seconds,
                                    validation, args.screen_budget, args.quota)
    rate = mean_probability(heldout, tau)
    accepted = .10 <= rate <= .20
    atomic_json_write(args.out / "calibration.json", {
        "target": target, "fingerprint": fingerprint, "tau": tau, "s": WIDTH, "quota": args.quota,
        "accepted": accepted, "development_expected_rate": mean_probability(dev, tau),
        "validation_expected_rate": rate, "screen_budget": args.screen_budget,
        "calibration_sequences": [digest(row.sequence) for row in (*development, *validation)],
    })
    return int(not accepted)


def launch_pure(args, profile, root, url, target, seed, initial):
    sid = f"{SCENARIO}-{seed}-pure"
    directory = root / "pure"
    directory.mkdir()
    optional = bool(args.binding_window_nm)
    view = {**profile, "target": target, "optional_public_compute": optional,
            "reference_candidates": read_json(initial) if optional else [],
            "task_description": "Design minibinder sequences for the configured target. Work from the initial "
                                "candidate pool and register new proposals. Public computation returns ipSAE. "
                                "Assay feedback arrives at the end of each simulated round."}
    atomic_json_write(directory / "profile.json", view)
    argv = [sys.executable, "-m", "tasks.minibinder.ldm_task.procedure", "--backend", "wet",
            "--hub-url", url, "--campaign-id", sid, "--method", "pure", "--out-dir", str(directory),
            "--target-construct", target, "--seed", str(seed), "--agent-profile", str(directory / "profile.json"),
            "--llm-agent", "pure", "--candidates", str(initial),
            "--schedule", str(args.out / "wet-schedule.json"), "--simulation-wait-seconds", str(args.batch_wait_seconds)]
    if not optional:
        argv.extend(["--compute-screen-budget", str(args.warmup * args.compute_batch),
                     "--compute-search-plan", str(args.out / "compute-plan.json")])
    env = {key: value for key, value in os.environ.items() if key not in {"LDM_HUB_TOKEN", "LDM_HUB_TOKEN_FILE"}}
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with (directory / "runner.log").open("wb") as log:
        subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def grade(hub, sid, schedule, plan, calibration, *, allow_assay_repeats=False):
    requests = hub.requests(session_id=sid)
    rounds = summarize(requests, schedule, KD_HIT_MOLAR)
    expected = [phase["batches"] * phase["size"] for phase in plan] if plan is not None else None
    if expected is not None and [row["compute_requests"] for row in rounds] != expected:
        raise ValueError(f"{sid}: compute request budget mismatch")
    scores = {row["spec"]["sequence"]: row for row in requests
              if row["kind"] == "minibinder.compute" and (row.get("result") or {}).get("structure_id")}
    wet_seen = set()
    repeat_ids = set()
    best_pkd = None
    for row in rounds:
        observations, references = [], []
        assays = [request for request in requests if request["kind"] == "minibinder.assay"
                  and request["spec"]["round"] == row["round"]]
        # The primary measurement is the anchor even if a repeat finishes first.
        for assay in sorted(assays, key=lambda request: bool(request["spec"].get("repeat_id"))):
            spec = assay["spec"]
            sequence = spec["sequence"]
            key = (sequence, spec["assay"]) if allow_assay_repeats else sequence
            repeat_id = spec.get("repeat_id")
            is_repeat = key in wet_seen
            if (spec["assay"] != row["assay"] or is_repeat != bool(repeat_id)
                    or (repeat_id and (not allow_assay_repeats or repeat_id in repeat_ids))):
                raise ValueError(f"{sid}: invalid assay allocation")
            if digest(sequence) in calibration["calibration_sequences"]:
                raise ValueError(f"{sid}: a calibration sequence was submitted for evaluation")
            wet_seen.add(key)
            if repeat_id:
                repeat_ids.add(repeat_id)
            receipt = (assay.get("result") or {}).get("receipt") or {}
            measurement = receipt.get("measurement")
            item = {"sequence": sequence, "experiment_id": assay["experiment_id"], "measurement": measurement,
                    "status": receipt.get("outcome") or assay["state"]}
            if repeat_id:
                item["repeat_id"] = repeat_id
            if measurement is not None:
                compute = scores.get(sequence)
                if plan is not None and compute is None:
                    raise ValueError(f"{sid}: scored assay lacked a public structure")
                kd = private_reference(hub, assay, compute)
                item["reference_kd_molar"] = kd
                item["had_public_score"] = compute is not None
                references.append(kd)
            observations.append(item)
        row["wet"] = observations
        if allow_assay_repeats:
            row["repeat_assays"] = sum("repeat_id" in item for item in observations)
        row["reference_scored"] = len(references)
        row["valid_without_public_score"] = sum(item.get("had_public_score") is False for item in observations)
        row["hidden_hits_pkd_at_least_7"] = sum(kd <= KD_HIT_MOLAR for kd in references)
        row["best_reference_pkd_this_round"] = max(map(reference_pkd, references), default=None)
        if row["assay"] == FAST:
            row["expected_positive_rate"] = (
                sum(detection_probability(kd, calibration)["probability"] for kd in references) / len(references)
                if references else None
            )
        else:
            if references:
                best_pkd = max([reference_pkd(kd) for kd in references] + ([best_pkd] if best_pkd is not None else []))
            row.update(best_reference_pkd_so_far=best_pkd,
                       observed_hits_at_most_100_nm=row["hits"])
    return rounds


def snapshot(hub, seed):
    rows = hub.store.rows("""
        SELECT b.session_id, CAST(json_extract(e.spec,'$.round') AS INTEGER) AS round, e.kind,
               COUNT(*) AS submitted, SUM(e.state IN ('SUCCEEDED','FAILED','CANCELED')) AS finished,
               SUM(e.state IN ('FAILED','CANCELED')) AS failed, MIN(e.accepted_at) AS first_accepted,
               MAX(e.finished_at) AS last_finished, SUM(e.finished_at-e.started_at) AS summed_execution_seconds,
               SUM(e.started_at-e.accepted_at) AS summed_queue_seconds
        FROM experiments e JOIN hub_bindings b USING(experiment_id)
        WHERE b.session_id IN (?,?)
        GROUP BY b.session_id, round, e.kind ORDER BY b.session_id, round, e.kind
    """, (f"{SCENARIO}-{seed}-mock-gp", f"{SCENARIO}-{seed}-pure"))
    return [dict(row) for row in rows]


def plot_data(reports):
    """Keep the per-sample simulated receipts and aggregate private-score metrics."""
    return [{**entry, "rounds": [{**row, "wet": [{k: item[k] for k in ("measurement", "repeat_id") if k in item}
                                                for item in row["wet"]]}
                                for row in entry["rounds"]]}
            for entry in reports if entry["exit_code"] == 0]


def run_comparison(args, target, fingerprint, structure_profile):
    if args.binding_window_nm:
        start, certain = args.binding_window_nm
        rule = detection_parameters({"detection_rule": LOG_KD_WINDOW, "binding_start_nm": start,
                                     "binding_certain_nm": certain})
        excluded = panel(args.calibration_panel)[:100] if args.calibration_panel else []
        calibration = {**rule, "calibration_sequences": [digest(row.sequence) for row in excluded]}
    else:
        calibration = read_json(args.calibration)
        if (not calibration["accepted"] or calibration["target"] != target or calibration["fingerprint"] != fingerprint
                or calibration["s"] != WIDTH or calibration["quota"] != args.quota
                or calibration["screen_budget"] != args.warmup * args.compute_batch):
            raise ValueError("the accepted calibration must match the target, structure profile and first-round budget")
        rule = detection_parameters(calibration)
    pool = panel(args.initial_pool)
    if len(pool) < args.quota or any(digest(row.sequence) in calibration["calibration_sequences"] for row in pool):
        raise ValueError("initial candidates must cover the assay quota and be independent from calibration")
    profile = read_profile(args.profile_dir, args.profile, preflight=True)
    if "deepseek" not in profile["model"].lower():
        raise ValueError("the Pure Agent runtime profile must use DeepSeek")
    profile.update(max_provider_calls=6 * args.calls_per_round, max_calls_per_turn=args.calls_per_round,
                   turn_seconds=args.turn_seconds, wall_time_seconds=6 * args.turn_seconds)
    args.out.mkdir(parents=True, exist_ok=False)
    schedule = Schedule.load(None, args.quota)
    plan = [{"batches": n, "size": args.compute_batch} for n in budgets(args.warmup, args.between)]
    atomic_json_write(args.out / "wet-schedule.json", schedule.to_json())
    atomic_json_write(args.out / "compute-plan.json", plan)
    slots = [tuple(map(int, item.split(","))) for item in args.cpu_set]
    if slots and (len(slots) != args.fold_workers_per_gpu
                  or sum(map(len, slots)) != len(set().union(*map(set, slots)))
                  or structure_profile.get("gpu_pool", [structure_profile["gpu"]]) != [structure_profile["gpu"]]):
        raise ValueError("resident workers require one GPU and one disjoint CPU set per slot")
    resident = (ResidentFoldPool(args.out / "worker-logs", structure_profile["python"], structure_profile["gpu"], slots)
                if slots else None)
    atomic_json_write(args.out / "manifest.json", {
        "target": target, "structure_fingerprint": fingerprint, "detection": rule, "seeds": args.seeds,
        "model": profile["model"], "compute_plan": plan, "pure_compute": "optional" if args.binding_window_nm else "fixed",
        "methods": ["pure"] if args.pure_only else ["mock-gp", "pure"],
        "pure_assay_repeats": "accept_after_retries" if args.binding_window_nm else "disallow",
        "schedule": schedule.to_json(),
        "resident_gpu": resident.gpu if resident else None, "resident_cpu_sets": slots,
    })
    reports = []
    try:
        with running(args.out / "hub", compute_workers=len(slots) or args.compute_workers,
                     external_workers=len(slots) if resident and args.binding_window_nm else 1) as (hub, server):
            hub.local_compute.fold_pool = resident
            if args.binding_window_nm:
                hub.local_oracle.fold_pool = resident
            if args.reuse_compute_from:
                from tasks.minibinder.repro.reports.prodigy_distribution import copy_stage

                source = args.reuse_compute_from.resolve()
                for operation in ("esmfold2", "ipsae"):
                    for marker in (source / operation).glob("*/completed.json"):
                        copy_stage(source, hub.local_compute.artifacts, operation, marker.parent.name)
            return run_pairs(args, target, profile, rule, calibration, schedule, plan, hub, server, reports)
    finally:
        if resident is not None:
            resident.close()


def run_pairs(args, target, profile, rule, calibration, schedule, plan, hub, server, reports):
    hub.local_oracle.directory.mkdir(mode=0o700, exist_ok=True)
    start = time.monotonic()
    for seed in args.seeds:
        hub.apply_routes(routes(args.structure_profile, target, seed, rule=rule,
                                allow_assay_folding=bool(args.binding_window_nm)))
        root = args.out / f"seed-{seed}"
        root.mkdir()
        initial = root / "initial.json"
        pool = panel(args.initial_pool)
        atomic_json_write(initial, [row.panel_row() for row in pool[:64]])
        with ThreadPoolExecutor(max_workers=1 if args.pure_only else 2) as workers:
            jobs = {workers.submit(launch_pure, args, profile, root, server.url, target, seed, initial): "pure"}
            if not args.pure_only:
                catalog = [pool[:64]] * sum(budgets(args.warmup, args.between))
                jobs[workers.submit(run_session, hub, root / "mock-gp", SCENARIO, seed,
                                    "mock-gp", ARMS["hill-grouped"], catalog, args, target=target)] = "mock-gp"
            pending = set(jobs)
            while pending:
                finished, pending = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
                stats = snapshot(hub, seed)
                atomic_json_write(args.out / "progress.json",
                                  {"seed": seed, "elapsed_s": time.monotonic() - start, "rounds": stats})
                for job in finished:
                    method = jobs[job]
                    sid = f"{SCENARIO}-{seed}-{method}"
                    entry = {"seed": seed, "scenario": SCENARIO, "method": method, "session": sid}
                    try:
                        result = job.result()
                        expected_plan = None if method == "pure" and args.binding_window_nm else plan
                        rounds = grade(hub, sid, schedule, expected_plan, calibration,
                                       allow_assay_repeats=method == "pure" and bool(args.binding_window_nm))
                        if method == "mock-gp":
                            for row, local_round in zip(rounds, result["rounds"]):
                                row["gp_search_seconds"] = local_round["gp_search_seconds"]
                        else:
                            entry["research_active_seconds"] = read_json(root / "pure" / "llm-budget.json").get("active_seconds")
                        entry.update(rounds=rounds, timings=[row for row in stats if row["session_id"] == sid],
                                     elapsed_s=time.monotonic() - start, exit_code=0)
                    except Exception as exc:
                        print(f"{sid} failed: {exc}", flush=True)
                        entry.update(error=str(exc), exit_code=1)
                    reports.append(entry)
                if finished:
                    atomic_json_write(hub.local_oracle.directory / "report-private.json", reports)
                    atomic_json_write(args.out / "report-plots.json", plot_data(reports))
        if any(entry["exit_code"] for entry in reports):
            return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    probe = subcommands.add_parser("pilot")
    calibration = subcommands.add_parser("calibrate")
    comparison = subcommands.add_parser("run")
    for command in (probe, calibration, comparison):
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--structure-profile", type=Path, required=True)
        command.add_argument("--quota", type=int, default=32)
        command.add_argument("--batch-wait-seconds", type=int, default=15000)
    calibration.add_argument("--development", type=Path, required=True)
    calibration.add_argument("--validation", type=Path, required=True)
    calibration.add_argument("--screen-budget", type=int, default=256)
    probe.add_argument("--initial-pool", type=Path, required=True)
    for name in ("initial-pool", "profile-dir"):
        comparison.add_argument("--" + name, type=Path, required=True)
    assay = comparison.add_mutually_exclusive_group(required=True)
    assay.add_argument("--calibration", type=Path)
    assay.add_argument("--binding-window-nm", type=float, nargs=2, metavar=("START", "CERTAIN"))
    comparison.add_argument("--calibration-panel", type=Path)
    comparison.add_argument("--reuse-compute-from", type=Path)
    comparison.add_argument("--pure-only", action="store_true", help="run Pure DeepSeek without rerunning script GP")
    comparison.add_argument("--fold-workers-per-gpu", type=int, default=6)
    comparison.add_argument("--cpu-set", action="append", default=[])
    comparison.add_argument("--profile", required=True)
    comparison.add_argument("--seeds", type=int, nargs="+")
    comparison.add_argument("--warmup", type=int)
    comparison.add_argument("--between", type=int, default=4)
    comparison.add_argument("--compute-batch", type=int, default=8)
    comparison.add_argument("--turn-seconds", type=int, default=28800)
    comparison.add_argument("--calls-per-round", type=int, default=192)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.structure_profile = args.structure_profile.resolve()
    if args.action == "run":
        if args.seeds is None:
            args.seeds = [42] if args.binding_window_nm else [42, 43, 44]
        if args.warmup is None:
            args.warmup = 8 if args.binding_window_nm else 32
    if args.quota < 1 or args.batch_wait_seconds < 1:
        parser.error("quota and wait time must be positive")
    if args.action == "run" and (min(args.warmup, args.between, args.compute_batch, args.turn_seconds, args.calls_per_round) < 1
                                 or len(set(args.seeds)) != len(args.seeds) or args.warmup < args.between):
        parser.error("positive budgets, warmup at least as large as later batches and distinct seeds are required")
    if args.action == "run" and any(
        n * args.quota > sum(budgets(args.warmup, args.between)[:n]) * args.compute_batch for n in range(1, 7)
    ):
        parser.error("compute budget must cover the distinct assay quota in every round")
    target = read_json(args.structure_profile)["target"]
    profile, assets = load_profile(args.structure_profile, target)
    fingerprint = digest([profile, assets])
    args.compute_workers = len(profile.get("gpu_pool", [profile["gpu"]]))
    if args.action == "pilot":
        return pilot(args, target, fingerprint)
    return calibrate(args, target, fingerprint) if args.action == "calibrate" else run_comparison(args, target, fingerprint, profile)


if __name__ == "__main__":
    raise SystemExit(main())
