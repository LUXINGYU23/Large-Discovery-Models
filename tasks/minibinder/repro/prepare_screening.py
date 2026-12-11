"""Precompute public screening scores without submitting assay requests."""

import argparse
import json
import time
from pathlib import Path

from ldm_tts.engine.run_store import atomic_json_write
from ldm_tts.hub.client import HubClient, SimulationTools
from tasks.minibinder.core.schedule import Schedule
from tasks.minibinder.feedback.contracts import canonical_sequence


def run(args):
    schedule = Schedule.load(args.schedule, 32)
    schedule.assay(args.round)
    panel = json.loads(args.panel.read_text(encoding="utf-8"))
    unique = {}
    for row in panel:
        if row["round"] == args.round:
            sequence = canonical_sequence(row["sequence"])
            unique.setdefault(sequence, {"candidate_id": row["candidate_id"], "sequence": sequence, "round": args.round})
    candidates = list(unique.values())
    if not candidates or len(candidates) > args.budget:
        raise ValueError(f"the prepared round must contain 1–{args.budget} distinct sequences")
    directory = args.out.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    timing = directory / f"round-{args.round}-started.json"
    report_path = directory / f"round-{args.round}-throughput.json"
    client = HubClient(args.hub_url, reconnect_seconds=30)
    client.request("POST", "/api/v1/sessions/register", {
        "id": args.session_id, "method": "compute-preparation", "run_dir": str(directory),
        "config": {"compute_screen_budget": args.budget},
        "requirements": {"task": "minibinder", "target": args.target, "required": ["compute.score"]},
    })
    tools = SimulationTools(directory / "hub-tools.json", client=client, session_id=args.session_id,
                            target=args.target, schedule=schedule)
    snapshot = tools.frozen(args.round)
    candidate_ids = [row["candidate_id"] for row in candidates]
    if snapshot is None:
        if not timing.is_file():
            atomic_json_write(timing, {"started_at": time.time()})
        tools.register(candidates)
        jobs = [row["job_id"] for row in tools.submit(candidate_ids)["jobs"]]
        deadline = time.monotonic() + args.wait_seconds
        while any(row["status"] == "pending" for row in tools.status(jobs)["jobs"]):
            if time.monotonic() >= deadline:
                raise TimeoutError("screening remains pending; reuse the preparation session to collect it")
            time.sleep(1)
        snapshot = tools.freeze(args.round)
    if snapshot["candidates"] != candidates:
        raise ValueError("the panel differs from the previously frozen preparation round")
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
    else:
        start = json.loads(timing.read_text(encoding="utf-8"))["started_at"]
        report = {"round": args.round, "target": args.target, "distinct_candidates": len(candidates),
                  "scored": len(snapshot["scores"]), "unavailable": len(snapshot.get("unavailable", [])),
                  "elapsed_s": time.time() - start, "session_compute_accounting": tools.accounting()}
        atomic_json_write(report_path, report)
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("hub-url", "target", "session-id"):
        parser.add_argument(f"--{option}", required=True)
    for option in ("out", "panel", "schedule"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--budget", type=int, default=64)
    parser.add_argument("--wait-seconds", type=float, default=14400)
    args = parser.parse_args()
    if args.budget <= 0 or not 0 < args.wait_seconds < float("inf"):
        parser.error("budget and wait time must be positive")
    run(args)


if __name__ == "__main__":
    main()
