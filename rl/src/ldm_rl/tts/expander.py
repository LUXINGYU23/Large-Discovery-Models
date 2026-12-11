"""Expand one teacher research round and persist the leaf provenance."""

import json
import shutil

from ldm_tts.contracts import RawProposal
from ldm_tts.engine.expansion import ExpansionResult
from ldm_tts.engine.run_store import atomic_json_write
from ldm_tts.harness import (
    HarnessArtifactRule,
    HarnessError,
    HarnessInfraError,
    HarnessSubmissionContract,
    HarnessSubmissionValidation,
    HarnessTurn,
    canonical_sha256,
)
from ldm_tts.harness.research_store import ResearchMeasurement

from ldm_rl.profile import render_first_message
from ldm_rl.tts.coordinator import TeacherCoordinator
from ldm_rl.tts.instructions import BRANCH_REQUIREMENTS, BRANCH_ROLES
from ldm_rl.tts.leaf import classify_leaf, render_leaf_message


class TeacherTreeExpander:
    def __init__(self, runtime, adapter):
        self.runtime, self.adapter = runtime, adapter
        self.coordinator = TeacherCoordinator(runtime)

    def _history(self, observations):
        case = self.adapter.case
        sign = -1 if case.direction == "minimize" else 1
        rows = []
        for observation in observations:
            public = observation.evaluation.metadata.get("public_receipt", {})
            metrics = {key: value for key, value in observation.metrics.items() if key in case.public["metric_keys"]}
            rows.append({
                "candidate_id": observation.canonical_key, "round": observation.round_idx,
                "status": observation.evaluation.status, "reason": public.get("reason"),
                "metrics": metrics,
                "utility": sign * metrics[case.metric] if observation.evaluation.succeeded else None,
                "candidate": observation.candidate.payload,
            })
        return rows

    def _snapshot(self, t, history):
        case, root = self.adapter.case, self.runtime.run_dir
        visible = root / "inputs" / f"r{t}"
        (visible / "public").mkdir(parents=True, exist_ok=True)
        (visible / "history").mkdir(exist_ok=True)
        view = self.adapter.public_view()
        (visible / "task.md").write_text(view["instruction"])
        for path in view["files"]:
            dest = visible / "public" / path.relative_to(case.root / "public")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
        remaining = (case.campaign["rounds"] - t) * case.bo["selector"]["k"]
        atomic_json_write(visible / "state.json", {
            "case_id": case.case_id, "metric": case.metric, "direction": case.direction,
            "round": t, "rounds_total": case.campaign["rounds"], "remaining_evaluations": remaining,
            "submit_max_candidates": case.candidate["submit_max"],
        })
        self.adapter.fit_gp(history)
        public_history = []
        inline_limit = case.candidate.get("history_inline_max_bytes", 65536)
        for row in history:
            files = self.adapter.native_files(row["candidate"])
            if len(files) > 1 or sum(len(data) for data in files.values()) > inline_limit:
                paths = []
                for name, data in files.items():
                    target = visible / "history" / row["candidate_id"] / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
                    paths.append(target.relative_to(visible).as_posix())
                row = {**row, "candidate": paths[0] if len(paths) == 1 else paths}
            public_history.append(row)
        atomic_json_write(visible / "history.json", {"observations": public_history})
        atomic_json_write(root / "gp" / f"r{t}.json", self.adapter.gp_snapshot())
        receipts = root / "receipts"
        receipts.mkdir(parents=True, exist_ok=True)
        (receipts / f"r{t + 1}.jsonl").touch(exist_ok=True)
        return {"inputs": visible, "remaining_evaluations": remaining, "instruction": view["instruction"]}

    def expand(self, request):
        t, case = request.round_idx, self.adapter.case
        history = self._history(request.observations)
        state = self._snapshot(t, history)
        measurements = tuple(
            ResearchMeasurement(row["candidate_id"], float(row["utility"]), row["round"] + 1)
            for row in history if row["utility"] is not None
        )
        prepared = self.coordinator.prepare(t, history, measurements, state)
        root = prepared["root"]
        first = render_first_message(
            state["instruction"], t=t, R=case.campaign["rounds"], B=state["remaining_evaluations"],
            direction=case.direction, metric=case.metric, n=case.candidate["submit_max"],
        )
        n = case.candidate["submit_max"]
        contract = HarnessSubmissionContract(
            contract_id="candidate_files", tool_name="submit_candidates",
            payload_schema={"type": "object", "additionalProperties": False,
                            "properties": {"candidates": {"type": "array", "minItems": 1,
                                "maxItems": n, "items": {"type": "string"}}}, "required": ["candidates"]},
            artifact_rules=tuple(HarnessArtifactRule(f"/candidates/{i}", tuple(case.candidate["suffixes"]),
                                                     case.candidate["max_bytes"]) for i in range(n)),
        )
        assignments = prepared["plan"]["assignments"]
        rules = ("latest_main", "measured_gain", "least_expanded", "temporal_coverage")
        turns = []
        for i, assignment in enumerate(assignments):
            profile = assignment["profile_id"]
            cursor = prepared["sources"][profile].history_cursor
            role, instruction = BRANCH_ROLES[i]
            turns.append(HarnessTurn(
                profile_id=profile, turn_id=f"round_{t + 1:04d}_{profile}", round_index=t + 1,
                history_from_seq=cursor, history_to_seq=len(history),
                history_digest=canonical_sha256(history[cursor:]),
                message=render_leaf_message(
                    first, role=role, current_instruction=instruction, parent_id=assignment["parent_id"],
                    node_selection_rule=rules[i], history_from_seq=cursor, history_to_seq=len(history),
                    new_observations=history[cursor:], requirements=BRANCH_REQUIREMENTS,
                ),
            ))
        leaves_path = root / "leaves.json"
        saved = json.loads(leaves_path.read_text())["leaves"] if leaves_path.exists() else None
        error: HarnessError | None = None
        if saved is None:
            started = False
            try:
                with self.runtime.client(root, state["inputs"], self.coordinator.profiles, contract,
                                         fork_sources=prepared["sources"]) as client:
                    started = True
                    client.run_turn(tuple(turns), submission_validator=lambda _: HarnessSubmissionValidation("accept"),
                                    recovery_timeout_seconds=2 * client.config.limits.wall_time_seconds)
            except HarnessInfraError as exc:
                error = exc
            except HarnessError as exc:
                error = exc if started else HarnessInfraError(f"branch sidecar failed to start: {exc}")
        classified = None
        if saved is None:
            classified = [classify_leaf(root, turn.profile_id, turn.turn_id, error) for turn in turns]
            infra_leaves = [
                item for item in classified
                if item.status == "infra_failure" and item.failure == "env_error"
            ]
            if isinstance(error, HarnessInfraError) or infra_leaves:
                exc = (
                    error
                    if isinstance(error, HarnessInfraError)
                    else HarnessInfraError(
                        str(error)
                        if error is not None
                        else "uncommitted leaf tool backend failure: "
                        + ", ".join(item.turn_id for item in infra_leaves)
                    )
                )
                exc.leaf_results = classified
                raise exc
        leaves, panel_leaves, proposals, proposal_keys = [], [], [], {}
        for i, (turn, assignment) in enumerate(zip(turns, assignments, strict=True)):
            profile = turn.profile_id
            turn_root = root / "sessions" / profile / "turns" / turn.turn_id
            if saved is None:
                assert classified is not None
                result = classified[i]
                files = [turn_root / item["file"] for item in result.submission]
                admission = [
                    {"ordinal": item["ordinal"], **decision}
                    for item, decision in zip(result.submission, self.adapter.admit(files, history), strict=True)
                ]
                leaf = {
                    "leaf_id": f"leaf_{t + 1:04d}_{profile}", "profile_id": profile, "turn_id": turn.turn_id,
                    "leaf_index": i, "role": BRANCH_ROLES[i][0], "parent_node_id": assignment["parent_id"],
                    "node_selection_rule": rules[i], "status": result.status, "failure": result.failure,
                    "resumed": result.resumed, "submission": result.submission, "admission": admission,
                }
            else:
                leaf = saved[i]
                admission = leaf["admission"]
                files = [turn_root / item["file"] for item in leaf["submission"]]
            leaves.append(leaf)
            leaf_id = leaf["leaf_id"]
            proposal_keys[profile] = tuple(item["canonical_id"] for item in admission if item["reason"] is None)
            candidates = []
            for item, decision, path in zip(leaf["submission"], admission, files, strict=True):
                payload = path.read_text(encoding="utf-8") if decision["reason"] is None else None
                candidates.append({"ordinal": item["ordinal"], "relative_path": item["relative_path"],
                                   "canonical_id": decision["canonical_id"], "reason": decision["reason"],
                                   "payload": payload})
                if decision["reason"] is None:
                    proposals.append(RawProposal(payload, "tts_leaf", {
                        "leaf_id": leaf_id, "ordinal": item["ordinal"], "profile_id": profile,
                    }))
            panel_leaves.append({"profile_id": profile, "role": BRANCH_ROLES[i][0],
                                 "parent_node": assignment["parent_id"], "status": leaf["status"],
                                 "failure": leaf["failure"], "candidates": candidates})
        if saved is None:
            atomic_json_write(leaves_path, {
                "round": t, "main_node_id": f"main_{t + 1:04d}", "history_cursor": len(history), "leaves": leaves,
            })
        receipts = self.runtime.run_dir / "receipts"
        receipts.mkdir(parents=True, exist_ok=True)
        (receipts / f"r{t + 1}.jsonl").touch(exist_ok=True)
        self.coordinator.commit(prepared, panel_leaves, proposal_keys)
        return ExpansionResult(proposals=tuple(proposals), schema_update={} if not proposals else None)
