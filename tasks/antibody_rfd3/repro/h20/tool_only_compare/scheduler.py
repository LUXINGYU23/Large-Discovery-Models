"""Schedule an existing H20 tool-only experiment and size its CPU score pool."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from queue import SimpleQueue
import signal
from statistics import median
import subprocess
import time

from .run import (ANTIGEN, CONFIG, PAUSED, ROOT, AbsolutOracle, atomic, load_json,
                  receipt_scores, run, score_group, sha256)


ORDER = ("rfd3_mpnn", "rfd3", "mpnn", "soluble_mpnn", "boltzgen", "mutate_h3")
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS")


def timestamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


@contextmanager
def exclusive(path):
    import fcntl

    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def inventory(output, *, seeds=(42, 43), methods=ORDER):
    jobs = []
    for method in methods:
        smoke = output / "smoke" / method / "seed-42" / "summary.json"
        for seed in seeds:
            path = output / "formal" / method / f"seed-{seed}"
            summary = path / "summary.json"
            record = load_json(summary) if summary.exists() else {}
            status = record.get("status")
            if status not in ("complete", "incomplete"):
                status = ("queued" if smoke.exists() and
                          load_json(smoke)["status"] == "complete" else "smoke_required")
            job = dict(method=method, seed=seed, status=status, path=str(path),
                       scores=len(record.get("evaluations", [])))
            if status == "queued":
                batch = len(record.get("batches", [])) + 1
                scores = path / f"batch-{batch:02}" / "scores"
                job["unmerged_receipts"] = sum(1 for _ in scores.glob("*.json"))
            jobs.append(job)
    return jobs


def idle_gpus(allowed):
    def query(flag, fields):
        return list(csv.reader(subprocess.run(
            ["nvidia-smi", f"--query-{flag}={fields}", "--format=csv,noheader,nounits"],
            text=True, capture_output=True, check=True, timeout=10).stdout.splitlines(),
            skipinitialspace=True))

    busy = {row[0].strip() for row in query("compute-apps", "gpu_uuid") if row}
    cards = query("gpu", "index,uuid,memory.total,memory.free,utilization.gpu")
    return [int(i) for i, uid, total, free, util in cards
            if int(i) in allowed and uid not in busy and int(util) == 0
            and int(free) >= int(total) * 0.95]


def cpu_ticks():
    return {int(key[3:]): tuple(map(int, values[:8]))
            for key, *values in (row.split() for row in Path("/proc/stat").read_text().splitlines())
            if key.startswith("cpu") and key[3:].isdigit()}


def idle_cores(count=None):
    allowed = os.sched_getaffinity(0)
    groups = {}
    for cpu in sorted(allowed):
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        key = path.read_text().strip()
        groups.setdefault(key, cpu)
    before = cpu_ticks()
    time.sleep(2)
    after = cpu_ticks()
    ranked = []
    for siblings, cpu in groups.items():
        loads = []
        for part in siblings.split(","):
            first, _, last = part.partition("-")
            for sibling in range(int(first), int(last or first) + 1):
                if sibling not in before or sibling not in after:
                    continue
                delta = [b - a for a, b in zip(before[sibling], after[sibling])]
                loads.append(1 - (delta[3] + delta[4]) / max(1, sum(delta)))
        if loads:
            ranked.append((max(loads), cpu))
    chosen = [cpu for utilization, cpu in sorted(ranked) if utilization <= 0.1][:count]
    if count is not None and len(chosen) < count:
        raise RuntimeError(f"Need {count} idle physical cores, found {len(chosen)}")
    return chosen


def cpu_pool(cores):
    available = SimpleQueue()
    for cpu in cores:
        available.put(cpu)

    def pin():
        os.sched_setaffinity(0, {available.get()})

    return ThreadPoolExecutor(max_workers=len(cores), initializer=pin)


def session(job, gpu, cores, root, config, scores, paused):
    os.sched_setaffinity(0, cores)
    path = Path(job["path"])
    path.mkdir(parents=True, exist_ok=True)

    def wait_gpu():
        while not paused():
            if gpu in idle_gpus([gpu]):
                return not paused()
            time.sleep(5)
        return False

    with exclusive(path / ".lock"):
        receipt = path / "scheduler-runs" / f"{timestamp()}.json"
        details = dict(gpu=gpu, generation_cpus=list(cores), status="running")
        atomic(receipt, details)
        try:
            code = run(root, path, job["method"], job["seed"], "formal", gpu, config,
                       score_pool=scores, paused=paused, wait_gpu=wait_gpu)
        except Exception as exc:
            atomic(receipt, dict(details, status="failed", error=str(exc)))
            raise
        atomic(receipt, dict(details, status="finished", exit_code=code))
        return {0: "complete", 2: "incomplete", PAUSED: "paused"}[code]


def dispatch(output, root, config, cards, n_scores, paused, *, seeds=(42, 43), methods=ORDER):
    jobs = inventory(output, seeds=seeds, methods=methods)
    pending = [j for j in jobs if j["status"] == "queued"]
    if not pending:
        return
    cpu_generation = any(j["method"] == "mutate_h3" for j in pending)
    cores = idle_cores(len(cards) * 2 + n_scores + cpu_generation)
    gpu_cores = {gpu: tuple(cores[2 * i:2 * i + 2]) for i, gpu in enumerate(cards)}
    if cpu_generation:
        gpu_cores[None] = (cores[-1],)
    scoring_cores = cores[len(cards) * 2:len(cards) * 2 + n_scores]
    state = dict(status="running", jobs=jobs, scoring_cpus=scoring_cores,
                 generation_cpus={str(k): v for k, v in gpu_cores.items()})
    status_path = output / "scheduler.json"
    atomic(status_path, state)
    active = {}
    with cpu_pool(scoring_cores) as scores, ThreadPoolExecutor(len(gpu_cores)) as producers:
        while pending or active:
            for gpu, (job, future) in list(active.items()):
                if future.done():
                    try:
                        job["status"] = future.result()
                    except Exception as exc:
                        job.update(status="failed", error=str(exc))
                    del active[gpu]
                    atomic(status_path, state)
            if paused():
                if state["status"] != "draining":
                    state["status"] = "draining"
                    atomic(status_path, state)
                if not active:
                    break
            elif pending:
                for gpu in [*idle_gpus(cards), *([None] if cpu_generation else [])]:
                    if gpu in active or paused():
                        continue
                    job = next((j for j in pending if (j["method"] == "mutate_h3") == (gpu is None)),
                               None)
                    if job is None:
                        continue
                    pending.remove(job)
                    job.update(status="running", gpu=gpu)
                    active[gpu] = (job, producers.submit(
                        session, job, gpu, gpu_cores[gpu], root, config, scores, paused))
                    atomic(status_path, state)
            if pending or active:
                time.sleep(2)
    state["status"] = ("paused" if paused() else "failed" if any(
        j["status"] == "failed" for j in jobs) else "finished")
    atomic(status_path, state)
    return 1 if state["status"] == "failed" else 0


def benchmark(output, root, config, source_run):
    source = source_run / "formal" / "mutate_h3" / "seed-42" / "summary.json"
    binary = root / config["oracle_bundle"]
    oracle = AbsolutOracle(binary, [binary], output)
    oracle.preflight(ANTIGEN, require_cache=True)
    digest = sha256(oracle.binary)
    candidates = load_json(source)["evaluations"][:64]
    if len({row["sequence"] for row in candidates}) != 64:
        raise ValueError("The benchmark needs one completed 64-sequence batch")
    checked = {}
    for row in candidates:
        path = row["oracle_receipt"]
        if path not in checked:
            checked[path] = receipt_scores(load_json(path), digest)
        if checked[path][row["sequence"]] != row["energy"]:
            raise ValueError("Benchmark candidate energy does not match its receipt")
    directory = output / "scheduler-benchmarks" / timestamp()
    cores = idle_cores(8)
    trials = {}
    for workers in (2, 4, 8):
        groups = []
        for i in range(0, 64, 4):
            groups.append((directory / str(workers) / f"group-{i // 4:02}", candidates[i:i + 4]))

        def measure(group):
            path, chunk = group
            start = time.monotonic()
            scored = score_group(path, binary, oracle.timeout, chunk, digest)
            if any(row["status"] != "succeeded" or row["energy"] != expected["energy"]
                   for row, expected in zip(scored, chunk, strict=True)):
                raise ValueError(f"Benchmark scoring failed or changed an energy in {path}")
            return time.monotonic() - start

        start = time.monotonic()
        with cpu_pool(cores[:workers]) as pool:
            times = list(pool.map(measure, groups))
        elapsed = time.monotonic() - start
        trials[workers] = dict(seconds=elapsed, scores_per_minute=64 * 60 / elapsed,
                               median_group_seconds=median(times))
        atomic(directory / "trials.json", trials)
        print(json.dumps({workers: trials[workers]}), flush=True)
    chosen = select_score_workers(trials)
    result = dict(trials=trials, score_workers=chosen, benchmark=str(directory), cpus=cores)
    atomic(output / "scheduler-sizing.json", result)
    return result


def select_score_workers(trials):
    four, eight = trials[4], trials[8]
    return 8 if (eight["scores_per_minute"] >= 1.2 * four["scores_per_minute"] and
                 eight["median_group_seconds"] <= 1.3 * four["median_group_seconds"]) else 4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "start", "pause", "status", "benchmark"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--gpus", type=int, nargs="+", default=[6, 7])
    parser.add_argument("--score-workers", type=int, choices=(2, 4, 8))
    parser.add_argument("--seed", type=int, choices=(42, 43))
    parser.add_argument("--methods", nargs="+", choices=ORDER, default=ORDER)
    parser.add_argument("--source-run", type=Path, help="Read benchmark candidates from this campaign")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_dir():
        parser.error("Use the existing tool-only campaign directory")
    pause_file = output / "scheduler.pause"
    sizing = output / "scheduler-sizing.json"
    workers = args.score_workers or (load_json(sizing)["score_workers"] if sizing.exists() else 4)
    seeds = (42, 43) if args.seed is None else (args.seed,)
    methods = tuple(dict.fromkeys(args.methods))
    if args.command in ("plan", "status"):
        observed = dict(jobs=inventory(output, seeds=seeds, methods=methods),
                        paused=pause_file.exists(), score_workers=workers)
        if args.command == "plan":
            gpus = idle_gpus(args.gpus)
            count = len(idle_cores())
            cpu_generation = any(j["method"] == "mutate_h3" and j["status"] == "queued"
                                 for j in observed["jobs"])
            required = 2 * len(set(args.gpus)) + workers + cpu_generation
            observed.update(idle_gpus=gpus, idle_physical_cores=count,
                            required_physical_cores=required, cpu_capacity_ready=count >= required)
        elif (output / "scheduler.json").exists():
            observed["scheduler"] = load_json(output / "scheduler.json")
        print(json.dumps(observed, indent=2))
        return 0
    if args.command == "pause":
        pause_file.touch()
        return 0
    for name in THREAD_ENV:
        os.environ[name] = "1"
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    config = load_json(args.config)
    with exclusive(output / "campaign.lock"):
        if args.command == "benchmark":
            print(json.dumps(benchmark(output, args.root.resolve(), config,
                                       (args.source_run or output).resolve()), indent=2))
            return 0
        pause_file.unlink(missing_ok=True)
        signal.signal(signal.SIGTERM, lambda *_: pause_file.touch())
        signal.signal(signal.SIGINT, lambda *_: pause_file.touch())
        return dispatch(output, args.root.resolve(), config, sorted(set(args.gpus)), workers,
                        pause_file.exists, seeds=seeds, methods=methods)


if __name__ == "__main__":
    raise SystemExit(main())
