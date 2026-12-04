#!/usr/bin/env python3
"""Measure CaseAdapter scoring on H20; print the raw observations as JSON."""

import concurrent.futures
import json
import os
import statistics
import subprocess
import threading
import time
import uuid
from pathlib import Path
from unittest.mock import patch

from ldm_rl.cases.adapter import CaseAdapter
from ldm_rl.cases.config import load_case

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "src/ldm_rl/cases"
PREFIX = "ldmrl-dev-a13-" + uuid.uuid4().hex[:10] + "-"
D085 = {
    "model_weights": [1, 1, 1], "model_share": 1, "memory": 1,
    "penetration": 1, "surface_share": 0, "mix": 1, "wind_power": 1,
    "strat": 1, "mix_depth": 1, "weather": 0,
}


def host_sample():
    memory = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(("MemTotal:", "MemAvailable:")):
            key, value = line.split(":", 1)
            memory[key] = int(value.split()[0]) * 1024
    cpu = [int(value) for value in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
    return {"time": time.time(), "load": os.getloadavg(), "memory": memory, "cpu": cpu}


def idle_fraction(first, second):
    a, b = first["cpu"], second["cpu"]
    return ((b[3] + b[4]) - (a[3] + a[4])) / (sum(b[:8]) - sum(a[:8]))


def sample_stats(stop, samples, hosts):
    while not stop.is_set():
        hosts.append(host_sample())
        names = subprocess.run(
            ["docker", "ps", "--filter", "name=" + PREFIX, "--format", "{{.Names}}"],
            capture_output=True, text=True, check=True,
        ).stdout.splitlines()
        if names:
            result = subprocess.run(
                ["docker", "stats", "--no-stream", "--format", "{{json .}}", *names],
                capture_output=True, text=True, check=False,
            )
            samples.extend({"time": time.time(), **json.loads(line)} for line in result.stdout.splitlines())
        else:
            stop.wait(0.2)


def main():
    real_popen = subprocess.Popen
    local = threading.local()
    names = []
    lock = threading.Lock()

    def named_popen(args, *pos, **kwargs):
        if isinstance(args, list) and args[:2] == ["docker", "run"]:
            args = list(args)
            name = PREFIX + local.job
            args[args.index("--name") + 1] = name
            with lock:
                names.append(name)
        return real_popen(args, *pos, **kwargs)

    def evaluate(adapter, candidate, job):
        local.job = job
        start = time.monotonic()
        public, private = adapter.evaluate(candidate)
        return {"name": PREFIX + job, "seconds": time.monotonic() - start,
                "public": public, "private": private}

    adapters = {case: CaseAdapter(load_case(CASES / case / "case.yaml"))
                for case in ("dev_d085", "dev_d313")}
    candidates = {"dev_d085": D085,
                  "dev_d313": json.loads((CASES / "dev_d313/public/baseline.json").read_text())}
    result = {"prefix": PREFIX, "started": time.strftime("%FT%T%z"),
              "cpu_count": os.cpu_count(), "thread_env": {key: os.environ.get(key) for key in (
                  "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "TORCH_NUM_THREADS")}, "stages": []}
    with patch("subprocess.Popen", named_popen):
        for concurrency in (1, 2, 4, 8):
            for case, adapter in adapters.items():
                before = host_sample()
                time.sleep(2)
                after = host_sample()
                idle = idle_fraction(before, after)
                available = after["memory"]["MemAvailable"] / after["memory"]["MemTotal"]
                stage = {"case": case, "concurrency": concurrency, "preflight": {
                    "samples": [before, after], "cpu_idle_fraction": idle,
                    "memory_available_fraction": available}}
                result["stages"].append(stage)
                if concurrency == 8 and (idle < 0.30 or available < 0.30):
                    stage["skipped"] = "host headroom below 30%"
                    continue
                samples, hosts = [], []
                stop = threading.Event()
                sampler = threading.Thread(target=sample_stats, args=(stop, samples, hosts))
                sampler.start()
                try:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                        futures = [pool.submit(evaluate, adapter, candidates[case],
                                               f"{case}-{concurrency}-{i}") for i in range(8)]
                        evaluations = [future.result() for future in futures]
                finally:
                    stop.set()
                    sampler.join()
                stage.update(evaluations=evaluations, docker_samples=samples, host_samples=hosts)
                stage["wall_median_sec"] = statistics.median(item["seconds"] for item in evaluations)
                stage["wall_max_sec"] = max(item["seconds"] for item in evaluations)
                stage["failures"] = sum(item["public"]["status"] != "succeeded" for item in evaluations)
    result["finished"] = time.strftime("%FT%T%z")
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if any(stage.get("failures", 0) for stage in result["stages"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
