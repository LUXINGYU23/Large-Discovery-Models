"""One fixed panel of public ipSAE and private PRODIGY scores for manual calibration."""

import argparse
import csv
import json
import math
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ldm_tts.engine.run_store import atomic_json_write
from ldm_tts.hub.local_compute import ResidentFoldPool
from ldm_tts.hub.server import running
from tasks.minibinder.prodigy_oracle import detection, reference_pkd, score_reference
from tasks.minibinder.structure_provider import fold_identity, load_profile, score_identity

from tasks.minibinder.repro.benchmarks.prodigy_benchmark import WIDTH, panel, routes


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def spec(row, target):
    return {**row.panel_row(), "target_construct_id": target}


def copy_stage(source, destination, operation, identity):
    old, new = (base / operation / identity for base in (source, destination))
    marker = old / "completed.json"
    if not marker.is_file() or (new / "completed.json").is_file():
        return
    cached = read(marker)
    value = cached["value"]
    path = Path(value if operation == "esmfold2" else value["report"])
    relative = path.relative_to(old)
    if operation == "esmfold2":
        shutil.copytree(path, new / relative)
        cached["value"] = str(new / relative)
    else:
        (new / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, new / relative)
        value["report"] = str(new / relative)
    atomic_json_write(new / "completed.json", cached)


def submit(hub, rows, name, root, target):
    session = name
    hub.register_session({"id": session, "run_dir": str(root), "method": name, "config": {"target": target}})
    body = {"session_id": session, "tool": "simulate_binding",
            "arguments": {"candidates": [row.panel_row() for row in rows]}}
    from ldm_tts.hub.tools import submit as submit_tool

    receipt = submit_tool(hub, name, body)
    return {row["candidate_id"]: row["job_id"] for row in receipt["jobs"]}


def gpu_sample(gpu, pool):
    row = subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used,memory.total",
                                   "--format=csv,noheader,nounits"], text=True, timeout=10).strip()
    used, total = map(int, row.split(","))
    processes = subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid",
                                         "--format=csv,noheader,nounits"], text=True, timeout=10)
    pids = {int(line) for line in processes.splitlines() if line.strip().isdigit()}
    ours = {process.pid for process in pool.workers.values()}
    others = pids - pool.started_pids
    if others or used >= .85 * total:
        raise RuntimeError(f"GPU {gpu} resource guard stopped admission (memory {used}/{total} MiB, other GPU processes {others})")
    return used, len(pids & ours)


def collect(hub, ids, pool, log, wait_seconds, on_result=None):
    pending, results = dict(ids), {}
    start = time.monotonic()
    max_mib, max_active = 0, 0
    with log.open("a", encoding="utf-8") as samples:
        while pending:
            for candidate, experiment in list(pending.items()):
                record = hub.get(experiment)
                if record["state"] in {"SUCCEEDED", "FAILED", "CANCELED"}:
                    results[candidate] = record
                    del pending[candidate]
                    if on_result is not None:
                        on_result(candidate, record)
            used, active = gpu_sample(pool.gpu, pool)
            max_mib, max_active = max(max_mib, used), max(max_active, active)
            samples.write(json.dumps({"elapsed_s": time.monotonic() - start, "memory_mib": used,
                                      "gpu_processes": active, "finished": len(results)}) + "\n")
            samples.flush()
            if pending:
                if time.monotonic() - start >= wait_seconds:
                    raise TimeoutError(f"{len(pending)} public scores still pending")
                time.sleep(1)
    return results, {"peak_memory_mib": max_mib, "peak_gpu_processes": max_active,
                     "wall_s": time.monotonic() - start}


def validate_probe(old, new, record, identities, comparison_predictions=None):
    result = record.get("result") or {}
    fold_id, score_id = identities
    prior = read(old / "ipsae" / score_id / "completed.json")["value"]["scores"]["max"]["ipSAE"]
    delta = abs(prior - result["compute_score"])
    if result["structure_id"] != fold_id:
        raise ValueError("resident probe structure identity changed")
    directories = [Path(read(base / "esmfold2" / fold_id / "completed.json")["value"]) for base in (old, new)]
    resident = directories[1]
    if comparison_predictions is not None:
        metadata = read(resident / "run.json")
        markers = ("input_sha256", "model_index_sha256", "seed", "loops", "sampling_steps")
        comparison = []
        for legacy in comparison_predictions:
            prediction = legacy / "prediction"
            reference = read(prediction / "run.json")
            if any(metadata[key] != reference[key] for key in markers):
                raise ValueError("cold reference has a different input or prediction protocol")
            prior_result = read(legacy / "scores.json")["poses"][0]["scores"]["max"]["ipSAE"]
            comparison.append(compare_predictions(prediction, resident, abs(prior_result - result["compute_score"])))
        if not comparison:
            raise ValueError("no matched cold references were supplied")
        cold_repeat = None
        if len(comparison_predictions) == 2:
            scores = [read(path / "scores.json")["poses"][0]["scores"]["max"]["ipSAE"] for path in comparison_predictions]
            cold_repeat = compare_predictions(*(path / "prediction" for path in comparison_predictions),
                                              abs(scores[0] - scores[1]))
        return {"matched_cold_runs": comparison, "old_cached_ipsae_delta": delta,
                "cold_repeat": cold_repeat, "passed": any(item["passed"] for item in comparison)}
    return compare_predictions(*directories, delta)


def compare_predictions(legacy, resident, delta):
    from Bio.PDB import MMCIFParser

    directories = (legacy, resident)
    first, second = [np.load(directory / "native-confidence.npz")["pae"] for directory in directories]
    pae_delta = float(np.mean(np.abs(first - second))) if first.shape == second.shape else math.inf
    parser = MMCIFParser(QUIET=True)
    coordinates = [np.array([atom.coord for atom in parser.get_structure("fold", directory / "model.cif").get_atoms()
                             if atom.get_name() == "CA"]) for directory in directories]
    a, b = coordinates
    rmsd = math.inf
    if len(a) and a.shape == b.shape:
        a, b = a - a.mean(axis=0), b - b.mean(axis=0)
        u, _, vt = np.linalg.svd(a.T @ b)
        u[:, -1] *= np.linalg.det(u @ vt)
        rmsd = float(np.sqrt(np.mean(np.sum((a @ u @ vt - b) ** 2, axis=1))))
    verdict = {"ipsae_delta": delta, "pae_mean_absolute_delta_angstrom": pae_delta,
               "ca_rmsd_angstrom": rmsd, "passed": delta <= .01 and pae_delta <= .5 and rmsd <= .5}
    return verdict


def run(args):
    candidates = panel(args.panel)[:100]
    if len(candidates) != 100:
        raise ValueError("the distribution requires 100 distinct candidates")
    if len(args.cpu_set) != args.fold_workers_per_gpu or not 1 <= args.fold_workers_per_gpu < 100:
        raise ValueError("provide one CPU set per resident worker")
    cpus = [tuple(map(int, entry.split(","))) for entry in args.cpu_set]
    if len(set().union(*map(set, cpus))) != sum(map(len, cpus)):
        raise ValueError("CPU sets must be disjoint")
    profile_path = args.structure_profile.resolve()
    target = read(profile_path)["target"]
    profile, assets = load_profile(profile_path, target)
    gpu = profile["gpu"]
    if profile.get("gpu_pool", [gpu]) != [gpu]:
        raise ValueError("distribution jobs use a single GPU")
    identities = {}
    source = args.cache_from.resolve()
    existing = []
    for row in candidates:
        fold_id = fold_identity(spec(row, target), profile, assets)
        score_id = score_identity(fold_id, profile, assets)
        identities[row.candidate_id] = fold_id, score_id
        if all((source / stage_name / identity / "completed.json").is_file()
               for stage_name, identity in (("esmfold2", fold_id), ("ipsae", score_id))):
            existing.append(row)
    if not existing:
        raise ValueError("no existing completed score is available for the parity probe")
    available = [row for row in candidates if row not in existing]
    probe = [existing[0], *available[:args.fold_workers_per_gpu - 1]]
    if len(probe) != args.fold_workers_per_gpu:
        raise ValueError("the cold probe needs one distinct candidate per worker")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    pool = ResidentFoldPool(args.out / "worker-logs", profile["python"], gpu, cpus)
    try:
        gpu_sample(gpu, pool)
        with running(args.out / "hub", compute_workers=args.fold_workers_per_gpu, external_workers=1) as (hub, _):
            hub.local_compute.fold_pool = pool
            hub.apply_routes({"routes": routes(profile_path, target, 42, 6)["routes"][:1]})
            score_route, = hub.routes()["routes"]
            reference_route = {**score_route, "config": {**score_route["config"], "require_cached_structure": True}}
            shared, private = hub.local_compute.artifacts, hub.local_oracle.artifacts
            if args.probe_from:
                previous = args.probe_from / "hub" / "compute"
                probe_cache = previous / "artifacts"
                metrics = read(args.probe_from / "probe.json")
                results = [read(path).get("result") for path in (previous / "jobs").glob("*/terminal.json")]
                by_structure = {item["structure_id"]: {"result": item} for item in results if item}
                report = {row.candidate_id: by_structure[identities[row.candidate_id][0]] for row in probe}
            else:
                probe_cache = shared
                report, metrics = collect(hub, submit(hub, probe, "calibration-probe", args.out, target), pool,
                                          args.out / "gpu-probe.jsonl", args.wait_seconds)
            parity = validate_probe(source, probe_cache, report[probe[0].candidate_id],
                                    identities[probe[0].candidate_id], args.parity_reference)
            accepted = (parity["passed"] and metrics["peak_gpu_processes"] == args.fold_workers_per_gpu
                        and all(row.get("result", {}).get("compute_score") is not None for row in report.values()))
            atomic_json_write(args.out / "probe.json", {**metrics, "parity": parity, "accepted": accepted})
            if not accepted:
                raise RuntimeError("resident worker probe failed")
            for row in existing:
                fold_id, score_id = identities[row.candidate_id]
                copy_stage(source, shared, "esmfold2", fold_id)
                copy_stage(source, shared, "ipsae", score_id)
            if args.probe_from:
                for row in probe[1:]:
                    fold_id, score_id = identities[row.candidate_id]
                    copy_stage(probe_cache, shared, "esmfold2", fold_id)
                    copy_stage(probe_cache, shared, "ipsae", score_id)
            jobs = submit(hub, candidates, "calibration-panel", args.out, target)
            by_id = {row.candidate_id: row for row in candidates}

            def score(candidate, record):
                result = record.get("result") or {}
                output = {"candidate_id": candidate, "experiment_id": record["experiment_id"],
                          "structure_id": result.get("structure_id"), "ipsae": result.get("compute_score"),
                          "status": record["state"],
                          "reused_previous_score": by_id[candidate] in existing and (
                              bool(args.probe_from) or candidate != probe[0].candidate_id)}
                if output["ipsae"] is None:
                    output["error"] = str(record.get("failure") or record["state"])
                if output["ipsae"] is not None:
                    try:
                        _, kd = score_reference(shared, private, spec(by_id[candidate], target),
                                                reference_route, output["structure_id"])
                        output.update(prodigy_kd_nm=kd * 1e9, prodigy_pkd=reference_pkd(kd))
                    except (ValueError, OSError, subprocess.SubprocessError) as exc:
                        output.update(status="PRODIGY_FAILED", error=str(exc))
                return output

            partial = args.out / "observations"
            with ThreadPoolExecutor(max_workers=1) as executor:
                def enqueue(candidate, record):
                    def save():
                        atomic_json_write(partial / (record["experiment_id"] + ".json"), score(candidate, record))
                    futures[candidate] = executor.submit(save)

                futures = {}
                _, metrics = collect(hub, jobs, pool, args.out / "gpu-panel.jsonl", args.wait_seconds, enqueue)
                for future in futures.values():
                    future.result()
            values = {row["candidate_id"]: row for path in partial.glob("*.json") if (row := read(path))}
    finally:
        pool.close()
    observations = [values[row.candidate_id] for row in candidates]
    atomic_json_write(args.out / "distribution.json",
                      {"target": target, "requested": len(candidates), "previous_cache_matches": len(existing),
                       "width": WIDTH, "probe": parity, "panel_gpu": metrics, "points": observations})


def render(args):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    report = read(args.report)
    points = report["points"]
    valid = [row for row in points if row.get("prodigy_kd_nm") is not None]
    if not valid:
        raise ValueError("no completed PRODIGY values to plot")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "candidate-scores.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ("candidate_id", "status", "ipsae", "prodigy_kd_nm", "prodigy_pkd", "reused_previous_score",
                  "experiment_id", "structure_id", "error")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(points)
    kd = np.array([row["prodigy_kd_nm"] for row in valid])
    pkd = np.array([row["prodigy_pkd"] for row in valid])
    shortlist = sorted((row for row in points if row["ipsae"] is not None),
                       key=lambda row: row["ipsae"], reverse=True)[:32]
    shortlisted_kd = [row["prodigy_kd_nm"] for row in shortlist if row.get("prodigy_kd_nm") is not None]
    taus = np.linspace(math.floor(pkd.min()) - 1, math.ceil(pkd.max()) + 2, 151)

    def expected_rates(values):
        return [np.mean([detection(float(value) / 1e9, tau, report["width"])["probability"] for value in values])
                if len(values) else None for tau in taus]

    rates, shortlisted_rates = expected_rates(kd), expected_rates(shortlisted_kd)
    with (args.out / "threshold-preview.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["tau_pkd", "kd_at_50_percent_detection_nm", "expected_positive_rate_all",
                         "expected_positive_rate_top32_ipsae"])
        writer.writerows(zip(taus, 10 ** (9 - taus), rates, shortlisted_rates))
    figure, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), layout="constrained")
    figure.suptitle(f"IL-7Rα calibration panel   |   {len(valid)}/{report['requested']} paired computational scores")
    low, high = math.floor(np.log10(kd.min())), math.ceil(np.log10(kd.max()))
    axes[0].hist(kd, bins=np.logspace(low, max(low + 1, high), 17), color="#326791", edgecolor="white")
    axes[0].set(xscale="log", xlabel="PRODIGY predicted KD (nM)", ylabel="Candidates", title="Predicted affinity distribution")
    axes[1].scatter([row["ipsae"] for row in valid], kd, s=19, alpha=.7, color="#267E7A")
    axes[1].set(yscale="log", xlabel="Public ipSAE", ylabel="PRODIGY predicted KD (nM)", title="Public vs. hidden score")
    axes[2].plot(taus, rates, color="#743D8E", linewidth=2, label=f"All scored ({len(valid)})")
    if shortlisted_kd:
        axes[2].plot(taus, shortlisted_rates, linestyle="--", color="#267E7A", linewidth=2,
                     label=f"Top 32 by ipSAE ({len(shortlisted_kd)} scored)")
    axes[2].set(xlabel="Detection midpoint τ (pKD)", ylabel="Expected positive rate", title="Threshold preview (s = 0.5)")
    axes[2].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[2].legend(frameon=False)
    for axis in axes:
        axis.grid(axis="y", alpha=.2)
    figure.savefig(args.out / "prodigy-distribution.png", dpi=165)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    execute, plot = actions.add_parser("run"), actions.add_parser("render")
    for name in ("structure-profile", "panel", "cache-from", "out"):
        execute.add_argument("--" + name, required=True, type=Path)
    execute.add_argument("--fold-workers-per-gpu", type=int, default=6)
    execute.add_argument("--cpu-set", action="append", required=True)
    execute.add_argument("--wait-seconds", type=int, default=7200)
    execute.add_argument("--parity-reference", action="append", type=Path,
                         help="matched legacy prediction and score directory; repeat for independent reruns")
    execute.add_argument("--probe-from", type=Path, help="completed cold worker probe to revalidate")
    plot.add_argument("--report", type=Path, required=True)
    plot.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out = args.out.resolve()
    if args.action == "run":
        run(args)
    else:
        render(args)


if __name__ == "__main__":
    main()
