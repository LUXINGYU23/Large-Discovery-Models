"""Validate the installed three-tool route against an existing two-chain fixture."""

import argparse
import json
import time
from pathlib import Path

from ldm_tts.engine.run_store import atomic_json_write
from ldm_tts.hub.client import HubClient, SimulationTools
from ldm_tts.hub.server import running
from tasks.minibinder.core.schedule import Schedule
from tasks.minibinder.structure_provider import UNITS


def wait(client, request_id, timeout):
    start = time.monotonic()
    path = f"/api/v1/tool-requests/{request_id}"
    while True:
        row, = client.request("GET", path)["jobs"]
        if row["status"] != "pending":
            if row["status"] != "completed":
                raise RuntimeError(f"{request_id} failed: {row.get('error', row['status'])}")
            return row
        if time.monotonic() - start >= timeout:
            raise TimeoutError(f"Timed out waiting for {request_id}")
        time.sleep(2)


def validate(args):
    args.out.mkdir(parents=True, exist_ok=False)
    fixture, = json.loads(args.fixture.read_text(encoding="utf-8"))
    chains = {tuple(row["proteinChain"]["id"]): row["proteinChain"]["sequence"] for row in fixture["sequences"]}
    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    target = profile["target"]
    if set(chains) != {("A",), ("B",)} or chains[("A",)] != profile["target_sequence"]:
        raise ValueError("fixture must contain target chain A and minibinder chain B matching the profile")
    sequence = chains[("B",)]
    hub_dir = args.out / "hub"
    with running(hub_dir, compute_workers=1) as (_, server):
        client = HubClient(server.url, "")
        routes = [{"target": target, "evaluation": name, "provider": "local.structure", "result_unit": unit,
                   "config": {"profile": str(args.profile.resolve())}} for name, unit in UNITS.items()]
        client.request("POST", "/api/v1/routes/apply", {"routes": routes, "mock_enabled": False})
        sid = "structure-smoke"
        client.request("POST", "/api/v1/sessions/register", {
            "id": sid, "run_dir": str(args.out.resolve()),
            "requirements": {"task": "minibinder", "target": target, "required": list(UNITS)},
        })
        tools = SimulationTools(args.out / "simulation.json", client=client,
                                session_id=sid, target=target, schedule=Schedule((("supernatant_binding", 1),)))
        tools.register([{"candidate_id": "fixture", "sequence": sequence, "round": 1}])
        def run(name, params):
            request = tools.dispatch(name, params)
            print(f"Submitted {name} ({request['request_id']})", flush=True)
            row = wait(client, request["request_id"], args.timeout)
            print(f"Completed {name}", flush=True)
            return request["request_id"], row

        requests = {}
        if args.score_first:
            requests["simulate_binding"], score = run("simulate_binding", {"candidate_ids": ["fixture"]})
        requests["predict_complex"], folded = run("predict_complex", {"candidate_ids": ["fixture"]})
        requests["predict_affinity"], affinity = run("predict_affinity", {"structure_ids": [folded["structure_id"]]})
        if not args.score_first:
            requests["simulate_binding"], score = run("simulate_binding", {"candidate_ids": ["fixture"]})
        if not (folded["structure_id"] == affinity["structure_id"] == score["structure_id"]):
            raise ValueError("the routes did not reuse the same structure")
        executions = {item["id"]: item for row in (folded, affinity, score) for item in row["physical_executions"]}
        if sorted(item["stage"] for item in executions.values()) != ["esmfold2", "ipsae", "prodigy"]:
            raise ValueError("unexpected physical execution count")
        artifact_root = hub_dir / "compute" / "artifacts"
        raw_score = json.loads((artifact_root / score["report_ref"]).read_text(encoding="utf-8"))
        if raw_score["poses"][0]["scores"]["max"]["ipSAE"] != score["compute_score"]:
            raise ValueError("formal ipSAE does not match the scorer report")
        if tools.freeze(1)["scores"] != {sequence: score["compute_score"]}:
            raise ValueError("the GP snapshot must contain only the formal score")
        stats = client.request("GET", f"/api/v1/sessions/{sid}")["tool_accounting"]
        if stats != {"requests": 3, "executions": 3, "cache_hits": 2, "failures": 0}:
            raise ValueError(f"unexpected Hub accounting: {stats}")
        atomic_json_write(args.out / "acceptance.json", {
            "target": target, "requests": requests, "structure_id": folded["structure_id"],
            "artifact_ref": folded["artifact_ref"], "ipsae_report": score["report_ref"],
            "prodigy_report": affinity["report_ref"], "affinity_prediction": affinity["affinity_prediction"],
            "compute_score": score["compute_score"], "tool_accounting": stats,
            "physical_executions": list(executions.values()), "snapshot_score_count": 1,
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--score-first", action="store_true", help="test the standalone score with a cold structure cache")
    validate(parser.parse_args())


if __name__ == "__main__":
    main()
