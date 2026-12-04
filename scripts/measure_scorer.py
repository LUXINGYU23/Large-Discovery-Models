"""Measure CaseAdapter scoring on H20; print raw observations as JSON."""

import concurrent.futures
import itertools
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


def sample_cgroups(stop, cidfiles, lock, samples, hosts):
    next_host = 0
    while not stop.is_set():
        now = time.monotonic()
        if now >= next_host:
            hosts.append(host_sample())
            next_host = now + 0.5
        with lock:
            active = list(cidfiles.items())
        for name, cidfile in active:
            try:
                cid = cidfile.read_text().strip()
                group = Path("/sys/fs/cgroup/system.slice") / f"docker-{cid}.scope"
                cpu = dict(line.split() for line in (group / "cpu.stat").read_text().splitlines())
                memory = int((group / "memory.peak").read_text())
            except (FileNotFoundError, ProcessLookupError):
                continue  # Container not started yet or already exited.
            samples.append({"name": name, "monotonic": time.monotonic(),
                            "cpu_usec": int(cpu["usage_usec"]), "memory_peak_bytes": memory})
        stop.wait(0.05)


def main():
    real_popen = subprocess.Popen
    local = threading.local()
    cidfiles = {}
    lock = threading.Lock()

    def named_popen(args, *pos, **kwargs):
        if isinstance(args, list) and args[:2] == ["docker", "run"]:
            args = list(args)
            name = PREFIX + local.job
            cidfile = Path(os.environ["TMPDIR"]) / (name + ".cid")
            index = args.index("--name")
            args[index + 1] = name
            args[index:index] = ["--cidfile", str(cidfile)]
            with lock:
                cidfiles[name] = cidfile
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
                sampler = threading.Thread(target=sample_cgroups, args=(stop, cidfiles, lock, samples, hosts))
                sampler.start()
                try:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                        futures = [pool.submit(evaluate, adapter, candidates[case],
                                               f"{case}-{concurrency}-{i}") for i in range(8)]
                        evaluations = [future.result() for future in futures]
                finally:
                    stop.set()
                    sampler.join()
                stage.update(evaluations=evaluations, cgroup_samples=samples, host_samples=hosts)
                stage["wall_median_sec"] = statistics.median(item["seconds"] for item in evaluations)
                stage["wall_max_sec"] = max(item["seconds"] for item in evaluations)
                stage["failures"] = sum(item["public"]["status"] != "succeeded" for item in evaluations)
                for evaluation in evaluations:
                    own = [sample for sample in samples if sample["name"] == evaluation["name"]]
                    evaluation["memory_peak_bytes"] = max(
                        (sample["memory_peak_bytes"] for sample in own), default=None)
                    evaluation["cpu_peak_cores"] = max((
                        (b["cpu_usec"] - a["cpu_usec"]) / 1e6 / (b["monotonic"] - a["monotonic"])
                        for a, b in itertools.pairwise(own)
                    ), default=None)
    result["finished"] = time.strftime("%FT%T%z")
    print("RAW=" + json.dumps(result, ensure_ascii=False), flush=True)
    summary = []
    for stage in result["stages"]:
        row = {key: stage[key] for key in ("case", "concurrency")}
        if "skipped" in stage:
            row.update(skipped=stage["skipped"], **{
                key: stage["preflight"][key]
                for key in ("cpu_idle_fraction", "memory_available_fraction")
            })
        else:
            evaluations = stage["evaluations"]
            hosts = stage["host_samples"]
            row.update(
                wall_median_sec=stage["wall_median_sec"], wall_max_sec=stage["wall_max_sec"],
                failures=stage["failures"],
                cpu_peak_cores=max((e["cpu_peak_cores"] for e in evaluations
                                    if e["cpu_peak_cores"] is not None), default=None),
                memory_peak_bytes=max((e["memory_peak_bytes"] for e in evaluations
                                       if e["memory_peak_bytes"] is not None), default=None),
                sampled=sum(e["cpu_peak_cores"] is not None and e["memory_peak_bytes"] is not None
                            for e in evaluations),
                max_load_1m=max(host["load"][0] for host in hosts),
                min_host_idle=min((idle_fraction(a, b) for a, b in itertools.pairwise(hosts)),
                                  default=None),
                min_memory_available=min(host["memory"]["MemAvailable"] /
                                         host["memory"]["MemTotal"] for host in hosts),
            )
        summary.append(row)
    print("SUMMARY=" + json.dumps(summary), flush=True)
    if any(stage.get("failures", 0) or any(
        item["cpu_peak_cores"] is None or item["memory_peak_bytes"] is None
        for item in stage.get("evaluations", [])
    ) for stage in result["stages"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
