"""Measure real private-oracle work through an isolated HTTP Hub, without an Agent."""
import argparse
import json
from pathlib import Path
import subprocess
import threading
import time

from ldm_tts.hub.client import HubClient
from ldm_tts.hub.server import running
from ldm_tts.engine.run_store import atomic_json_write
from tasks.minibinder.boltz_prodigy_oracle import PROVIDER
from tasks.minibinder.feedback.contracts import FAST, AFFINITY


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    profile = json.loads(a.profile.read_text())
    candidates = json.loads(a.initial.read_text())[:3]
    routes = {"mock_enabled": True, "routes": [dict(target=profile["target"],
        evaluation=assay, provider=PROVIDER, delivery="automatic", feedback_source="simulated",
        result_unit=unit, destination="resource-probe", config={"profile": str(a.profile.resolve())})
        for assay, unit in ((FAST, "boolean"), (AFFINITY, "M"))]}
    atomic_json_write(a.out / "routes.json", routes)
    done = threading.Event()
    start = time.time()
    def monitor():
        with (a.out / "resources.jsonl").open("a") as stream:
            while not done.is_set():
                row = {"time": time.time(), "elapsed_s": time.time() - start}
                for field, command in {
                    "gpus": ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu,power.draw", "--format=csv,noheader,nounits"],
                    "gpu_processes": ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_gpu_memory", "--format=csv,noheader,nounits"],
                    "cpu_memory": ["ps", "-eo", "pid,ppid,pcpu,rss,args"],
                }.items():
                    try:
                        value = subprocess.check_output(command, text=True, timeout=10)
                        if field == "cpu_memory":
                            value = "\n".join(l for l in value.splitlines() if "boltz" in l or "structure_provider" in l)
                        row[field] = value
                    except Exception as exc:
                        row[field] = str(exc)
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                done.wait(1)
    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    results = []
    try:
        for restart in (False, True):
            with running(a.out / "hub", oracle_workers=2, external_workers=4) as (hub, server):
                client = HubClient(server.url, "")
                client.request("POST", "/api/v1/routes/apply", routes)
                sid = "boltz-resource-probe"
                run = a.out / sid
                run.mkdir(exist_ok=True)
                client.request("POST", "/api/v1/sessions/register", {"id": sid, "run_dir": str(run)})
                phases = [("restart-cache", candidates[:1], FAST)] if restart else [
                    ("single-cold", candidates[:1], FAST), ("parallel-cold", candidates[1:], FAST),
                    ("quantitative-cache", candidates, AFFINITY)]
                for phase, batch, assay in phases:
                    began = time.time()
                    ids = []
                    for row in batch:
                        eid = phase + "-" + row["candidate_id"]
                        body = dict(campaign_id=sid, kind="minibinder.assay", kind_version="1",
                                    spec=dict(candidate_id=row["candidate_id"], sequence=row["sequence"],
                                              target_construct_id=profile["target"], assay=assay,
                                              round=4 if assay == AFFINITY else 1))
                        client.request("PUT", f"/v1/experiments/{eid}", body)
                        ids.append(eid)
                    while True:
                        rows = [client.request("GET", f"/v1/experiments/{eid}") for eid in ids]
                        atomic_json_write(a.out / "progress.json", {"phase": phase, "elapsed_s": time.time()-began,
                                          "states": {r["experiment_id"]: r["state"] for r in rows}})
                        if all(r["state"] in {"SUCCEEDED", "FAILED", "CANCELED"} for r in rows):
                            break
                        if time.time() - began > 2400:
                            raise TimeoutError("Resource probe exceeded phase deadline")
                        time.sleep(2)
                    results.append({"phase": phase, "start": began, "end": time.time(),
                                    "seconds": time.time()-began, "requests": rows})
                    visible = json.dumps(rows)
                    if any(field in visible for field in ('"kd_molar"', '"delta_g_kcal_mol"', '"conformers"')):
                        raise AssertionError("Private oracle scores leaked into HTTP receipts")
                    atomic_json_write(a.out / "results.json", results)
                    print(phase, round(time.time()-began, 2), [r["state"] for r in rows], flush=True)
        atomic_json_write(a.out / "completed.json", {"seconds": time.time()-start,
                          "all_succeeded": all(r["state"] == "SUCCEEDED" for p in results for r in p["requests"])})
    finally:
        done.set()
        thread.join(timeout=15)


if __name__ == "__main__":
    main()
