"""Network-level demonstrations; no direct insertion of observations into storage."""
import json
from pathlib import Path
import time

from .client import HubClient
from .server import running
from .service import preset


def wait_for(client, predicate, timeout=120):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(.15)
    raise TimeoutError("Hub demonstration did not settle")


def run(data_dir, path="both"):
    root = Path(data_dir).resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("demo data directory must be outside the source repository")
    if (root/"hub.sqlite3").exists():
        raise ValueError("demo requires a new directory so prior experiments are never overwritten")
    root.mkdir(parents=True, exist_ok=True)
    summary = {"is_mock": True, "paths": {}}
    with running(root) as (service, server):
        client = HubClient(server.url)
        client.request("POST", "/api/v1/routes/apply", {**preset("mock"), "mock_enabled": True})
        if path in {"automatic", "both"}:
            client.request("POST", "/api/v1/routes/apply", preset("mock"))
            for method in ("ldm", "pure"):
                client.request("POST", "/api/v1/sessions/create", {"id": f"demo-{method}",
                    "preset": f"mock-{method}", "rounds": 2, "quota": 3, "pool_size": 8})
            def complete():
                values = []
                for method in ("ldm", "pure"):
                    directory = root/"sessions"/f"demo-{method}"
                    state_path = directory/"hub-status.json"
                    if state_path.exists():
                        state = json.loads(state_path.read_text())
                        if state["state"] == "failed":
                            raise RuntimeError(f"{method}: {state['error']}; see {directory/'runner.log'}")
                    summary_path = directory/"summary.json"
                    if not summary_path.exists():
                        return None
                    values.append(json.loads(summary_path.read_text()))
                return values
            completed = wait_for(client, complete)
            for method in ("ldm", "pure"):
                traces = [json.loads(line) for line in (root/"sessions"/f"demo-{method}"/"mock-agent.jsonl").read_text().splitlines()]
                second = next(r for r in traces if r.get("event") == "round_context" and r["round"] == 2)
                if len(second["feedback"]) != 3:
                    raise AssertionError("second-round context did not consume first-round feedback")
            summary["paths"]["automatic"] = completed
        if path in {"handoff", "both"}:
            client.request("POST", "/api/v1/routes/apply", preset("hybrid"))
            panel = root/"handoff-panel.json"
            schedule = root/"handoff-schedule.json"
            panel.write_text(json.dumps([
                {"candidate_id": f"candidate-{number}", "sequence": sequence, "round": number,
                 "conditions": {"protocol": "demo-v1", "construct": "mature"}}
                for number, sequence in ((1, "A"*40), (2, "C"*40))]), encoding="utf-8")
            schedule.write_text(json.dumps([{"assay": assay, "quota": 1} for assay in
                                            ("supernatant_binding", "purified_affinity")]), encoding="utf-8")
            for sid in ("handoff-a", "handoff-b"):
                client.request("POST", "/api/v1/sessions/create", {"id": sid, "preset": "candidate-panel",
                    "candidates": str(panel), "schedule": str(schedule), "target": "demo-target", "quota": 1})
            rounds = []
            for number in (1, 2):
                def requests_ready():
                    rows = [r for r in client.request("GET", "/api/v1/requests")["items"]
                            if r["session_id"] in {"handoff-a", "handoff-b"} and r["spec"]["round"] == number]
                    return rows if len(rows) == 2 else None
                requests = wait_for(client, requests_ready)
                ids = [r["experiment_id"] for r in requests]
                bid = f"demo-plate-{number}"
                exported = client.request("POST", "/api/v1/export", {"batch_id": bid, "experiment_ids": ids, "dedup": True, "plate96": True})
                if exported["sample_count"] != 1:
                    raise AssertionError("shared sample did not deduplicate")
                client.request("POST", f"/api/v1/batches/{bid}/mark-sent", {})
                from .handoff import mock_csv
                text = mock_csv(service, bid)
                body = {"batch_id": bid, "text": text}
                if not client.request("POST", "/api/v1/imports/preview", body)["valid"]:
                    raise AssertionError("fixture preflight failed")
                client.request("POST", "/api/v1/imports/commit", body)
                wait_for(client, lambda: all(client.request("GET", f"/v1/experiments/{eid}")["state"] == "SUCCEEDED" for eid in ids))
                rounds.append({"round": number, "logical_requests": 2, "physical_samples": 1})
            for sid in ("handoff-a", "handoff-b"):
                summary_file = root/"sessions"/sid/"summary.json"
                wait_for(client, lambda: summary_file.exists())
                result = json.loads(summary_file.read_text(encoding="utf-8"))
                if result["observations"] != 2 or result["pending"] != 0:
                    raise AssertionError("handoff results did not enter the real session controller")
            summary["paths"]["handoff"] = rounds
        summary["comparisons"] = client.request("GET", "/api/v1/comparisons")
    (root/"demo-result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
