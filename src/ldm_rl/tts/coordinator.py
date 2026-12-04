"""One persistent main research session and four main-history forks."""

import json
import shutil
from pathlib import Path

from ldm_tts.engine.run_store import atomic_json_write
from ldm_tts.harness import HarnessError, HarnessSubmissionValidation, HarnessTurn, canonical_sha256
from ldm_tts.harness.research_runtime import research_contract
from ldm_tts.harness.research_store import ResearchTree, snapshot_fork
from ldm_tts.harness.research_tree import DiverseArchive, MainHistoryForks

from ldm_rl.tts.instructions import BRANCH_ROLES, MAIN_INSTRUCTIONS


class MainNoBrief(RuntimeError):
    def __init__(self, round_index):
        self.round_index = round_index
        super().__init__(f"main did not submit a brief in round {round_index}")


class TeacherCoordinator:
    def __init__(self, runtime):
        self.runtime = runtime
        self.root = runtime.run_dir / "harness"
        self.profiles = runtime.profiles()
        self.tree = ResearchTree(self.root, MainHistoryForks(), DiverseArchive())
        self.main_agents = self.root / "main-research.md"
        self.main_agents.parent.mkdir(parents=True, exist_ok=True)
        self.main_agents.write_text(MAIN_INSTRUCTIONS)

    def prepare(self, t, history_public, measurements, state):
        round_number = t + 1
        main_root = self.root / "main"
        workspace = main_root / "sessions/main_research/workspace"
        (workspace / "inputs").mkdir(parents=True, exist_ok=True)
        round_root = self.root / "branches" / f"round_{round_number:04d}"
        cursor = 0
        previous_path = self.root / "branches" / f"round_{round_number - 1:04d}" / "panel.json"
        previous_panel = None
        if t:
            previous_panel = json.loads(previous_path.read_text())
            cursor = previous_panel["history_count"]
            inbox = workspace / "branch_feedback" / previous_path.parent.name
            inbox.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(previous_path, inbox.with_suffix(".json"))
        payload = {
            "task_instruction": state["instruction"],
            "objective": {"metric": self.runtime.case.metric, "direction": self.runtime.case.direction},
            "round_index": t,
            "rounds_total": self.runtime.case.campaign["rounds"],
            "remaining_evaluations": state["remaining_evaluations"],
            "inputs": "/workspace/inputs/",
            "new_measurements": history_public[-16:],
            "branch_roles": [role for role, _ in BRANCH_ROLES],
            "previous_branch_panel": (
                f"/workspace/branch_feedback/round_{round_number - 1:04d}.json" if t else None
            ),
            "instructions": "Reconcile feedback and finish with submit_research({brief: ...}).",
        }
        turn = HarnessTurn(
            profile_id="main_research", turn_id=f"main_round_{round_number:04d}", round_index=round_number,
            history_from_seq=cursor, history_to_seq=len(history_public),
            history_digest=canonical_sha256(history_public[cursor:]),
            message=json.dumps(payload, ensure_ascii=False, sort_keys=True),
        )
        profiles = self.runtime.profiles(self.main_agents, ids=("main_research",))
        try:
            with self.runtime.client(main_root, state["inputs"], profiles, research_contract(),
                                     agents_file=self.main_agents) as client:
                result, = client.run_turn(
                    (turn,), submission_validator=lambda _: HarnessSubmissionValidation("accept"),
                    recovery_timeout_seconds=2 * client.config.limits.wall_time_seconds,
                )
        except HarnessError as exc:
            if "Submission recovery exhausted" in str(exc):
                raise MainNoBrief(t) from exc
            raise
        if result.submission_status != "accepted" or not result.submission.get("brief"):
            raise MainNoBrief(t)
        source = snapshot_fork(main_root / result.artifacts["session"], workspace,
                               round_root / "fork-source", len(history_public))
        plan = self.tree.prepare(round_number, self.profiles, history_public, measurements)
        sources = self.tree.materialize(plan)
        return {
            "root": round_root, "plan": plan, "sources": sources, "source": source,
            "main_turn_id": turn.turn_id, "brief": result.submission["brief"],
            "history_count": len(history_public), "previous_panel": previous_panel,
        }

    def commit(self, prepared, leaves, proposal_keys):
        sessions = {profile.profile_id: {} for profile in self.profiles}
        self.tree.commit(prepared["plan"], sessions, proposal_keys)
        atomic_json_write(prepared["root"] / "panel.json", {
            "round_index": prepared["plan"]["identity"]["round_index"] - 1,
            "main_turn_id": prepared["main_turn_id"], "brief": prepared["brief"],
            "history_count": prepared["history_count"],
            "fork_plan": prepared["plan"]["assignments"], "leaves": leaves,
        })
