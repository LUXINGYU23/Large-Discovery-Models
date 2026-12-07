"""Run the standard Campaign runner and act as the private mock lab over HTTP."""

import argparse
import json
import os
import secrets
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from urllib.request import Request, urlopen

from ...core.lab_service import TOKEN_VAR, serve
from ...core.schedule import DEFAULT_ASSAYS
from ...feedback import OracleConfig, OracleWorker
from .world import MockOracle, random_families

REPO = Path(__file__).resolve().parents[4]


def http(url, receipt=None):
    headers = {"Content-Type": "application/json"}
    if token := os.environ.get(TOKEN_VAR):
        headers["Authorization"] = f"Bearer {token}"
    body = None if receipt is None else json.dumps(receipt).encode()
    with urlopen(Request(url, data=body, headers=headers), timeout=5) as response:
        return json.load(response)


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def verify(directory, method, quota):
    summary = json.loads((directory / "summary.json").read_text())
    assert (summary["observations"], summary["pending"]) == (6 * quota, 0)
    trace = [json.loads(line) for line in (directory / "mock-agent.jsonl").read_text().splitlines()]
    assert any(row.get("event") == "prefetch_during_assay" and row["wet_pending"] > 0 for row in trace)
    contexts = [row for row in trace if row.get("event") == "round_context"]
    assert [len(row["feedback"]) for row in contexts] == [k * quota for k in range(6)]
    assert any(row.get("tool") == "simulation_status" and any(
        "compute_score" in item for item in row["result"]["jobs"]) for row in trace)
    with closing(sqlite3.connect(directory / "controller.sqlite3")) as db:
        results = [json.loads(row[0]) for row in db.execute("SELECT observation_json FROM observations ORDER BY ingest_seq")]
        records = [json.loads(row[0])["record"] for row in db.execute("SELECT snapshot_json FROM decisions ORDER BY decision_id")]
    sequences = [row["candidate"]["payload"]["sequence"] for row in results]
    assert len(set(sequences)) == 6 * quota
    assert [row["candidate"]["payload"]["assay"] for row in results] == [a for a in DEFAULT_ASSAYS for _ in range(quota)]
    assert all(row["evaluation"]["metadata"]["source"] == "mock" for row in results)
    if method == "ldm":
        assert [row["acquisition"] for row in records] == [p for p in ("kg", "kg", "kg", "ucb", "ucb", "mean") for _ in range(quota)]
        assert all(row["training_counts"]["compute_score"] > 0 for row in records)
        assert [summary["rounds"][i]["prior_valid_affinity"] for i in (3, 4, 5)] == [0, quota, quota * 2]
    else:
        submissions = [row for row in trace if row.get("tool") == "submit_designs"]
        assert len(submissions) == 6 and all(row["result"]["status"] == "accepted" for row in submissions)
        submitted = [key for row in submissions for key in row["result"]["candidate_ids"]]
        assert set(submitted) == {row["candidate"]["candidate_id"] for row in results}
    with closing(sqlite3.connect(directory / "simulation.sqlite3")) as db:
        compute = dict(db.execute("SELECT state, COUNT(*) FROM jobs GROUP BY state"))
        assert sum(compute.values()) == db.execute("SELECT COUNT(DISTINCT candidate_id) FROM jobs").fetchone()[0]
    return {"method": method, "receipts": 6 * quota, "simulation_jobs": compute, "trace_events": len(trace)}


def run(directory, method, seed, quota, size, *, private_world_seed=None):
    directory.mkdir(parents=True, exist_ok=False)
    private_dir = directory.parent / f".private-oracle-{directory.name}"
    private_dir.mkdir(parents=True, exist_ok=False, mode=0o700)
    os.chmod(private_dir, 0o700)
    world_seed = secrets.randbits(31) if private_world_seed is None else private_world_seed
    oracle_seed = secrets.randbits(31) if private_world_seed is None else private_world_seed + 17
    oracle = MockOracle(world_seed, "positive")
    oracle_config = OracleConfig(
        oracle_seed=oracle_seed, public_version="synthetic-mf-oracle-v1",
        provider_config={"world_seed": world_seed},
    )
    rows = random_families(seed, size)
    write(directory / "panel.json", [row.panel_row() for row in rows])
    write(directory / "schedule.json", [{"assay": assay, "quota": quota} for assay in DEFAULT_ASSAYS])
    write(directory / "features.json", {"source": "mock-families-v1", "sequences": {
        row.sequence: {"scaffold_id": row.family, "alignment": row.sequence} for row in rows
    }})
    fast_cfg_path = private_dir / "fast-config.json"
    write(fast_cfg_path, {"seed": world_seed, "scenario": "positive", "public_config_id": "synthetic-fast-v1"})
    os.chmod(fast_cfg_path, 0o600)
    name = f"synthetic-mf-{method}"
    command = [sys.executable, "scripts/run_ldm_tts.py", "config/minibinder/mock.yaml"]
    values = {"backend": "mock", "embedded": "false", "campaign-id": name, "out-dir": directory, "seed": seed,
              "mock-agent": method, "wait-seconds": 150, "schedule": directory / "schedule.json",
              "candidates": directory / "panel.json",
              "fast-provider": "tasks.minibinder.repro.synthetic_mf.world:fast_provider",
              "fast-config": fast_cfg_path}
    if method == "ldm":
        values.update({"model-config": "config/minibinder/model_shared.json", "features": directory / "features.json"})
    for key, value in values.items():
        command.extend(["--set", f"args.{key}={value}"])

    with serve(directory, "mock") as urls, (directory / "runner.log").open("a", encoding="utf-8") as log:
        worker = OracleWorker(
            urls["lab_url"], name,
            reference_score=lambda spec: oracle.reference(spec["sequence"]),
            config=oracle_config, token=os.environ.get(TOKEN_VAR), poll_interval=0.05,
            state_dir=private_dir / "oracle-state", provider_id="synthetic_mf:smoke",
        )
        worker.verify_mock_backend()
        deadline = time.monotonic() + 180
        with subprocess.Popen(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT) as process:
            try:
                while process.poll() is None:
                    if time.monotonic() > deadline:
                        raise TimeoutError("standard runner did not complete the six mock rounds")
                    worker.step()
                    time.sleep(0.08)
                if process.returncode:
                    raise RuntimeError((directory / "runner.log").read_text(encoding="utf-8"))
            finally:
                if process.poll() is None:
                    process.terminate()
        # Restart against the same ledgers. Existing receipts and job identities must remain booked once.
        subprocess.run(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=20)
    return verify(directory, method, quota)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quota", type=int, default=32)
    parser.add_argument("--pool-size", type=int, default=96)
    parser.add_argument("--methods", nargs="+", choices=("ldm", "pure"), default=["ldm", "pure"])
    args = parser.parse_args()
    if not 1 <= args.quota <= min(args.pool_size, 32):
        parser.error("require 1 <= quota <= min(pool-size,32)")
    destination = args.out_dir.resolve()
    result = [run(destination / method, method, args.seed, args.quota, args.pool_size) for method in args.methods]
    write(destination / "acceptance.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
