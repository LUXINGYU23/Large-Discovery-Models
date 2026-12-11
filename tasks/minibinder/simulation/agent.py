"""A scripted agent for exercising the tool contract inside the standard runner."""

import json
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

from tasks.minibinder.core.protocol import make_candidate
from tasks.minibinder.core.schedule import AFFINITY
from tasks.minibinder.simulation.world import random_families


class MockAgentPanel:
    name = "minibinder_mock_agent_panel"
    version = "1"

    def __init__(self, panel, tools, directory, seed, method, selector, client, simulation_wait_seconds=300):
        self.tools, self.directory, self.seed = tools, directory, seed
        self.method, self.selector = method, selector
        self.client = client
        self.simulation_wait_seconds = simulation_wait_seconds
        self.history = None
        self.current = None
        self.catalog = ()
        self.prefetched = set()
        self.tools.register([{"candidate_id": c.candidate_id, "sequence": c.payload["sequence"],
                              "round": c.payload["round"]} for c in panel])

    def call(self, name, **arguments):
        result = self.client(name, arguments)
        self.trace({"tool": name, "arguments": arguments, "result": result})
        return result

    def trace(self, record):
        with (self.directory / "mock-agent.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")

    def candidates(self, rows):
        return tuple(make_candidate(row["candidate_id"], row["sequence"], self.tools.target, row["round"],
                                    assay=self.tools.schedule.assay(row["round"])) for row in rows)

    def prepare(self, number):
        frozen = self.tools.frozen(number)
        if frozen is not None:
            return frozen
        observed = self.round_history(number) if getattr(self, "round_history", None) else self.history()
        settled = [{"id": obs.candidate_id, "receipt": obs.evaluation.metadata.get("receipt")}
                   for obs in observed if obs.candidate.payload["round"] < number]
        self.trace({"event": "round_context", "round": number, "feedback": settled})
        # The scripted proposal is generated without reading the private reference or future measurements.
        proposal = random_families(self.seed + 3000 + number, 1, rounds=1)[0]
        self.call("register_candidates", candidates=[{"candidate_id": f"agent-{number}",
                                                      "sequence": proposal.sequence, "round": number}])
        current = self.tools.catalog(number)
        scored = self.call("simulate_binding", candidate_ids=[c["candidate_id"] for c in current])
        if number == 1 and self.selector and self.selector.fast_policy == "kg":
            anchor_round = next(i for i, (kind, _) in enumerate(self.tools.schedule.rounds, 1) if kind == AFFINITY)
            anchors = self.tools.catalog(anchor_round)
            scored["jobs"].extend(self.call("simulate_binding", candidate_ids=[c["candidate_id"] for c in anchors])["jobs"])
        jobs = [row["job_id"] for row in scored["jobs"] if row.get("admitted", True)]
        # Shared Hub queues may contain several sessions' entire candidate panels.
        deadline = time.monotonic() + self.simulation_wait_seconds
        while any(row["status"] == "pending" for row in scored["jobs"]):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"simulation jobs remain pending after {self.simulation_wait_seconds}s; resume to reuse them")
            time.sleep(0.05)
            scored = self.call("simulation_status", job_ids=jobs)
        repeated = self.call("simulate_binding", candidate_ids=[current[0]["candidate_id"]])
        original = next(row for row in scored["jobs"] if row["candidate_id"] == current[0]["candidate_id"])
        if repeated["jobs"][0]["job_id"] != original["job_id"]:
            raise RuntimeError("mock agent replay did not return the cached job")

        selected = None
        if self.method == "pure":
            observed_scores = {item["candidate_id"]: item["compute_score"] for item in scored["jobs"]
                               if item["status"] == "completed"}
            quota = self.tools.schedule.rounds[number - 1][1]
            backups = min(8, len(current) - quota) if getattr(self.tools, "allow_backups", False) else 0
            choices = sorted(current, key=lambda row: -observed_scores.get(row["candidate_id"], float("-inf")))[:quota + backups]
            selected = [row["candidate_id"] for row in choices]
            self.call("submit_designs", round=number, candidate_ids=selected)
        frozen = self.tools.freeze(number)
        self.trace({"event": "round_frozen", "round": number, "candidate_ids": [c["candidate_id"] for c in frozen["candidates"]],
                    "scores_visible": len(frozen["scores"]), "agent_selected": selected})
        return frozen

    def propose(self, view):
        number = self.tools.schedule.next_round(view.budget.upper)
        if number != self.current:
            self.catalog = self.candidates(self.prepare(number)["candidates"])
            self.current = number
        return self.catalog

    def while_waiting(self, view):
        if not view.outstanding or self.current is None:
            return
        next_round = self.current + 1
        if next_round > len(self.tools.schedule.rounds) or next_round in self.prefetched:
            return
        next_pool = self.tools.catalog(next_round)
        if next_pool:
            self.trace({"event": "prefetch_during_assay", "wet_pending": view.outstanding, "round": next_round})
            self.call("simulate_binding", candidate_ids=[next_pool[0]["candidate_id"]])
        self.prefetched.add(next_round)


@contextmanager
def scripted_tool_client(socket_path, method):
    safe_env = {key: os.environ[key] for key in ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL") if key in os.environ}
    safe_env.update({"MINIBINDER_SIM_SOCKET": str(socket_path), "MINIBINDER_AGENT_METHOD": method})
    with subprocess.Popen(["node", str(Path(__file__).with_name("scripted_tools.mjs"))],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
                          env=safe_env) as process:
        def call(name, arguments):
            process.stdin.write(json.dumps({"name": name, "args": arguments}) + "\n")
            process.stdin.flush()
            response = process.stdout.readline()
            if not response:
                raise RuntimeError("scripted Pi tool extension exited")
            record = json.loads(response)
            if "error" in record:
                raise ValueError(record["error"])
            return record["result"]

        try:
            yield call
        finally:
            process.stdin.close()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=5)
