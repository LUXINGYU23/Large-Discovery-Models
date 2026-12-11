"""Durable batch authorization for a Pi session with simulated assays."""

import json

from ldm_tts.engine.run_store import atomic_json_write


def read_search_plan(path, schedule):
    rounds = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rounds, list) or len(rounds) != len(schedule.rounds):
        raise ValueError("compute search plan must contain one entry per assay round")
    for row in rounds:
        if not isinstance(row, dict) or row.keys() != {"batches", "size"} or any(
            type(n) is not int or n < 1 for n in row.values()
        ):
            raise ValueError("each compute search round requires positive batches and size")
    return rounds


class ComputeSearch:
    def __init__(self, path, plan, tools, *, require_score=False):
        self.path, self.plan, self.tools = path, plan, tools
        self.require_score = require_score
        self.batches = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def requests(self, candidates):
        ids = set(candidates)
        return [eid for eid, cid in self.tools.state["jobs"].items() if cid in ids]

    def settled(self, candidates):
        jobs = self.requests(candidates)
        return len(jobs) == len(candidates) and all(job["status"] != "pending" for job in self.tools.status(jobs)["jobs"])

    def authorize(self, number, candidates, *, through=None):
        batches = self.batches.setdefault(str(number), [])
        if any(len(candidates) == len(batch) and set(candidates) == set(batch) for batch in batches):
            return  # The Hub request IDs are stable if dispatch was interrupted.
        spec = self.plan[number - 1]
        if len(candidates) != spec["size"] or len(set(candidates)) != spec["size"]:
            raise ValueError(f"submit exactly {spec['size']} distinct candidate IDs per compute batch")
        ceiling = spec["batches"] if through is None else min(through, spec["batches"])
        if len(batches) >= ceiling:
            raise ValueError("current compute checkpoint's budget already consumed")
        if batches and not self.settled(batches[-1]):
            raise ValueError("wait for the previous compute batch to settle")
        catalog = self.tools.state["candidates"]
        seen = {catalog[cid]["sequence"]: cid for group in self.batches.values() for batch in group for cid in batch}
        problems = []
        for cid in candidates:
            if cid not in catalog or catalog[cid]["round"] != number:
                problems.append(f"{cid} is not registered in this round")
                continue
            sequence = catalog[cid]["sequence"]
            if sequence in seen:
                problems.append(f"{cid} repeats the sequence for {seen[sequence]}")
            else:
                seen[sequence] = cid
        if problems:
            raise ValueError("No jobs submitted. Replace only the listed positions. " + ". ".join(problems))
        batches.append(list(candidates))
        atomic_json_write(self.path, self.batches)

    def ready(self, number):
        return self.checkpoint_ready(number, self.plan[number - 1]["batches"])

    def checkpoint_ready(self, number, target):
        batches = self.batches.get(str(number), [])
        return len(batches) >= target and self.settled(batches[target - 1])

    def progress(self, number):
        total = self.plan[number - 1]["batches"]
        admitted = len(self.batches.get(str(number), []))
        return {"batches_admitted": admitted, "batches_required": total, "batches_remaining": total - admitted}

    def public_catalog(self, number, observed):
        seen = set(observed)
        catalog = {cid: {**self.tools.state["candidates"][cid], "round": number}
                for phase, batches in self.batches.items() if int(phase) <= number
                for batch in batches for cid in batch
                if self.tools.state["candidates"][cid]["sequence"] not in seen}
        if self.require_score and catalog:
            scored = {job["candidate_id"] for job in self.tools.status(self.requests(catalog))["jobs"]
                      if job.get("compute_score") is not None and job.get("structure_id")}
            return {cid: row for cid, row in catalog.items() if cid in scored}
        return catalog
