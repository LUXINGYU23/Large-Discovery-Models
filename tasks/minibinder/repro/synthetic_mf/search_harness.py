"""Run paired real Pi sessions against a single isolated synthetic Hub."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ldm_tts.engine.run_store import atomic_json_write
from ldm_tts.hub.profiles import read_profile
from ldm_tts.hub.server import running
from tasks.minibinder.core.schedule import Schedule

from tasks.minibinder.repro.synthetic_mf.screening import calibrate_supernatant, summarize
from tasks.minibinder.repro.synthetic_mf.search import ARMS, budgets, grade, load_calibration, mock_routes, run_session, shared_catalog, target_id
from tasks.minibinder.simulation.world import V2_SCENARIOS, oracle_from_config


def run(args, profile):
    scenario = args.scenario
    if scenario in V2_SCENARIOS and not args.calibration_profile:
        raise ValueError("mock v2 requires --calibration-profile")
    args.calibration = (load_calibration(args.calibration_profile, args) if args.calibration_profile else
                        {scenario: calibrate_supernatant(scenario, 64, 32, .15)})
    calibration = args.calibration[scenario]
    routes = mock_routes([(scenario, seed) for seed in args.seeds], args.calibration)
    args.out.mkdir(parents=True, exist_ok=False)
    schedule = Schedule.load(None, args.quota)
    compute_plan = [{"batches": n, "size": args.compute_batch} for n in budgets(args.warmup, args.between)]
    warmup_budget = args.warmup * args.compute_batch
    atomic_json_write(args.out / "wet-schedule.json", schedule.to_json())
    atomic_json_write(args.out / "compute-plan.json", compute_plan)
    paths = {}
    catalogs = {seed: shared_catalog(seed, sum(budgets(args.warmup, args.between))) for seed in args.seeds}
    for seed in args.seeds:
        target = target_id(scenario, seed)
        view = {**profile, "target": target, "reference_candidates": [],
                "task_description": "Optimize an artificial sequence landscape in a six-round mock benchmark. "
                                    "The candidates and all assay outcomes are synthetic. Use the common initial pool "
                                    "to seed the search and optionally register new synthetic neighbors."}
        paths[seed] = args.out / f"seed-{seed}"
        paths[seed].mkdir()
        atomic_json_write(paths[seed] / "profile.json", view)
        atomic_json_write(paths[seed] / "initial.json", [row.panel_row() for row in catalogs[seed][0]])

    def launch(url, seed):
        root = paths[seed]
        output = root / "pure"
        output.mkdir()
        sid = f"synthetic-pi-{seed}-pure"
        cmd = [sys.executable, "-m", "tasks.minibinder.ldm_task.procedure", "--backend", "wet",
               "--hub-url", url, "--campaign-id", sid, "--method", "pure", "--out-dir", str(output),
               "--target-construct", target_id(scenario, seed), "--seed", str(seed),
               "--agent-profile", str(root / "profile.json"), "--llm-agent", "pure",
               "--compute-screen-budget", str(warmup_budget), "--compute-search-plan", str(args.out / "compute-plan.json"),
               "--candidates", str(root / "initial.json"), "--schedule", str(args.out / "wet-schedule.json")]
        env = {k: v for k, v in os.environ.items() if k not in {"LDM_HUB_TOKEN", "LDM_HUB_TOKEN_FILE"}}
        env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with (output / "runner.log").open("wb") as log:
            result = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        return sid, result.returncode, output

    reports = []
    with running(args.out / "hub", compute_workers=args.compute_workers, external_workers=args.assay_workers) as (hub, server):
        hub.apply_routes({"routes": routes, "mock_enabled": True})
        with ThreadPoolExecutor(max_workers=args.sessions) as workers:
            mock, jobs = {}, []
            for seed in args.seeds:
                jobs.append((seed, workers.submit(launch, server.url, seed)))
                mock[seed] = workers.submit(run_session, hub, paths[seed] / "mock-gp", scenario, seed,
                                            "mock-gp", ARMS[args.gp_arm], catalogs[seed], args)
            for seed, job in jobs:
                sid, status, output = job.result()
                entry = {"seed": seed, "scenario": scenario, "method": "pure", "session": sid, "exit_code": status,
                         "model": profile["model"], "directory": str(output)}
                oracle = oracle_from_config(seed, scenario, calibration.get("mock_world"))
                if status == 0:
                    requests = hub.requests(session_id=sid)
                    rows = summarize(requests, schedule, 1e-7)
                    expected = [phase['batches'] * phase['size'] for phase in compute_plan]
                    if [row['compute_requests'] for row in rows] != expected:
                        raise RuntimeError(f"{sid} did not consume the configured compute schedule")
                    private = [{**row, "wet": [{"sequence": r["spec"]["sequence"],
                                               "measurement": ((r.get("result") or {}).get("receipt") or {}).get("measurement")}
                                              for r in requests if r["kind"] == "minibinder.assay"
                                              and r["spec"]["round"] == row["round"]]} for row in rows]
                    graded = grade({"rounds": private, "calibration": calibration}, oracle)
                    entry["rounds"] = graded["rounds"]
                reports.append(entry)
                try:
                    reports.append({**grade(mock[seed].result(), oracle), "exit_code": 0,
                                    "session": f"{scenario}-{seed}-mock-gp", "gp_arm": args.gp_arm})
                except Exception as error:
                    reports.append({"seed": seed, "method": "mock-gp", "exit_code": 1, "error": repr(error)})
                atomic_json_write(args.out / "report-private.json", reports)
    return int(any(entry["exit_code"] for entry in reports))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile-dir", type=Path, required=True, help="Hub directory containing installed profiles/")
    parser.add_argument("--profile", required=True)
    parser.add_argument("--gp-arm", choices=ARMS, default="hill-grouped")
    parser.add_argument("--scenario", choices=("positive", *V2_SCENARIOS), default="positive")
    parser.add_argument("--calibration-profile", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--sessions", type=int, default=2)
    parser.add_argument("--compute-workers", type=int, default=8)
    parser.add_argument("--assay-workers", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=32)
    parser.add_argument("--between", type=int, default=4)
    parser.add_argument("--compute-batch", type=int, default=8)
    parser.add_argument("--quota", type=int, default=32)
    parser.add_argument("--calls-per-round", type=int, default=96)
    parser.add_argument("--turn-seconds", type=int, default=1800)
    args = parser.parse_args()
    if min(args.sessions, args.compute_workers, args.assay_workers, args.warmup, args.between,
           args.compute_batch, args.quota, args.calls_per_round, args.turn_seconds) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("require positive capacities and distinct seeds")
    if args.warmup < args.between or any(n * args.quota > sum(budgets(args.warmup, args.between)[:n]) * args.compute_batch
                                       for n in range(1, 7)):
        parser.error("compute budget must cover the distinct assay quota in every round")
    profile = read_profile(args.profile_dir, args.profile, preflight=True)
    profile.update(max_provider_calls=6 * args.calls_per_round, max_calls_per_turn=args.calls_per_round,
                   turn_seconds=args.turn_seconds, wall_time_seconds=6 * args.turn_seconds)
    args.out = args.out.resolve()
    return run(args, profile)


if __name__ == "__main__":
    raise SystemExit(main())
