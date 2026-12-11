"""Freeze decision inputs and reconcile ranked backups before CRO requests exist."""

import json
import time
from pathlib import Path

from ldm_tts.engine.run_store import atomic_json_write
from ..feedback.contracts import validate_method_name
from ..feedback.cro import publish_reconciled_panels
from ..structure_provider import stage_lock
from .protocol import make_candidate


def frozen_round_history(directory, observations, number):
    path = directory / f"round-{number}-feedback.json"
    prior = {obs.experiment_id or obs.candidate_id: obs for obs in observations()
             if obs.candidate.payload["round"] < number}
    if path.is_file():
        ids = json.loads(path.read_text(encoding="utf-8"))["observation_ids"]
    else:
        ids = sorted(prior)
        atomic_json_write(path, {"round": number, "captured_at": time.time(), "observation_ids": ids})
    return [prior[key] for key in ids]


class ScreenedHandoff:
    name = "minibinder_screened_handoff"
    version = "1"

    def __init__(self, root, method, methods, target, schedule, budget, propose, rank, read_approved):
        self.root = Path(root).resolve()
        self.method = validate_method_name(method)
        self.methods = tuple(sorted(validate_method_name(name) for name in methods))
        if len(self.methods) != 3 or len(set(self.methods)) != 3 or self.method not in self.methods:
            raise ValueError("handoff requires three distinct methods, including the current method")
        self.schedule = schedule
        self.proposals = propose
        self.rank = rank
        self.approved = read_approved
        self.root.mkdir(parents=True, exist_ok=True)
        contract = {"methods": list(self.methods), "target": target, "schedule": schedule.to_json(),
                    "compute_screen_budget": budget}
        with stage_lock(self.root / "contract.lock"):
            path = self.root / "contract.json"
            if path.exists():
                if json.loads(path.read_text(encoding="utf-8")) != contract:
                    raise ValueError("handoff methods, target, schedule and compute budget must match")
            else:
                atomic_json_write(path, contract)

    def ready(self, view, number):
        if self.approved.panel_path(number).is_file():
            return True
        staging = self.root / "shortlists" / f"round-{number}"
        path = staging / f"{self.method}.json"
        if not path.exists():
            candidates = self.proposals(view)
            rows, diagnostics = self.rank(candidates, number)
            if len(rows) < self.schedule.rounds[number - 1][1]:
                raise ValueError(f"{self.method} does not have enough eligible sequences for round {number}")
            atomic_json_write(staging / f"{self.method}-decision.json", diagnostics)
            atomic_json_write(path, rows)
        paths = {name: staging / f"{name}.json" for name in self.methods}
        if not all(item.is_file() for item in paths.values()):
            return False
        publish_reconciled_panels(round_number=number, out_dir=self.approved.directory,
                                 method_panels={name: json.loads(item.read_text(encoding="utf-8"))
                                                for name, item in paths.items()},
                                 quota=self.schedule.rounds[number - 1][1])
        return True

    def propose(self, view):
        chosen = self.approved.propose(view)
        if not chosen:
            return ()
        number = chosen[0].payload["round"]
        path = self.root / "shortlists" / f"round-{number}" / f"{self.method}-decision.json"
        options = json.loads(path.read_text(encoding="utf-8")).get("assay_options", {})
        return tuple(make_candidate(c.candidate_id, c.payload["sequence"], c.payload["target_construct_id"],
                                    number, assay=c.payload["assay"], **options.get(c.candidate_id, {}))
                     for c in chosen)
