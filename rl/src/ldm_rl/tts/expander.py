"""Expand one teacher research round and persist the leaf provenance."""
import re
import shutil
import time
from pathlib import Path

from ldm_tts.contracts import RawProposal
from ldm_tts.engine.expansion import ExpansionResult
from ldm_tts.engine.run_store import atomic_json_write
from ldm_tts.harness import (
    HarnessArtifactRule,
    HarnessError,
    HarnessSubmissionContract,
    HarnessSubmissionValidation,
    HarnessTurn,
    canonical_sha256,
)
from ldm_tts.harness.research_store import ResearchMeasurement

from ldm_rl._util import is_quota_or_auth_error, read_json, read_jsonl, write_visible_dir
from ldm_rl.profile import render_first_message
from ldm_rl.tts.coordinator import TeacherCoordinator
from ldm_rl.tts.instructions import BRANCH_REQUIREMENTS, BRANCH_ROLES
from ldm_rl.tts.leaf import classify_leaf, render_leaf_message

_RULES = ("latest_main", "measured_gain", "least_expanded", "temporal_coverage")


class TransientExpansionError(RuntimeError):
    """Raised when all leaves fail with infra_failure after an in-round retry."""


def _next_attempt_index(root: Path) -> int:
    failed_root = root / "failed_attempts"
    if not failed_root.is_dir():
        return 0
    indices = [
        int(m.group(1))
        for child in failed_root.iterdir()
        if child.is_dir() and (m := re.fullmatch(r"attempt_(\d+)", child.name))
    ]
    return max(indices, default=-1) + 1


def _archive_failed_attempt(root: Path, round_idx: int, leaves: list[dict]) -> Path:
    archive_dir = root / "failed_attempts" / f"attempt_{_next_attempt_index(root):02d}"
    archive_dir.mkdir(parents=True, exist_ok=True)
    atomic_json_write(archive_dir / "leaves.json", {"round": round_idx, "leaves": leaves})
    for name in ("sessions", "turns", "manifest.json"):
        src = root / name
        if src.exists():
            shutil.move(str(src), str(archive_dir / name))
    return archive_dir


class TeacherTreeExpander:
    _EMPTY_POOL_RETRY_DELAY_SEC = 5.0

    def __init__(self, runtime, adapter):
        self.runtime, self.adapter, self.coordinator = runtime, adapter, TeacherCoordinator(runtime)
    def _history(self, observations):
        case, keys, sign = self.adapter.case, self.adapter.case.public["metric_keys"], (-1 if self.adapter.case.direction == "minimize" else 1)
        return [{"candidate_id": o.canonical_key, "round": o.round_idx, "status": o.evaluation.status,
                 "reason": o.evaluation.metadata.get("public_receipt", {}).get("reason"),
                 **({"feedback": fb} if (fb := o.evaluation.metadata.get("public_receipt", {}).get("feedback")) else {}),
                 "metrics": (m := {k: v for k, v in o.metrics.items() if k in keys}),
                 "utility": sign * m[case.metric] if o.evaluation.succeeded else None, "candidate": o.candidate.payload} for o in observations]
    def _snapshot(self, t, history):
        case, root = self.adapter.case, self.runtime.run_dir
        self.adapter.fit_gp(history)
        state = write_visible_dir(root / "inputs" / f"r{t}", self.adapter, round_idx=t, rounds_total=case.campaign["rounds"], history=history, externalize=True)
        atomic_json_write(root / "gp" / f"r{t}.json", self.adapter.gp_snapshot())
        (root / "receipts").mkdir(parents=True, exist_ok=True)
        (root / "receipts" / f"r{t}.jsonl").touch(exist_ok=True)
        return state
    def expand(self, request):
        t, case = request.round_idx, self.adapter.case
        history = self._history(request.observations)
        state = self._snapshot(t, history)
        prepared = self.coordinator.prepare(t, history, tuple(ResearchMeasurement(r["candidate_id"], float(r["utility"]), r["round"] + 1) for r in history if r["utility"] is not None), state)
        root, n, assignments = prepared["root"], case.candidate["submit_max"], prepared["plan"]["assignments"]
        first = render_first_message(state["instruction"], t=t, R=case.campaign["rounds"], B=state["remaining_evaluations"], direction=case.direction, metric=case.metric, n=n)
        contract = HarnessSubmissionContract(
            "candidate_files", "submit_candidates",
            {"type": "object", "additionalProperties": False, "required": ["candidates"], "properties": {"candidates": {"type": "array", "minItems": 1, "maxItems": n, "items": {"type": "string"}}}},
            tuple(HarnessArtifactRule(f"/candidates/{i}", tuple(case.candidate["suffixes"]), case.candidate["max_bytes"]) for i in range(n)))
        leaves_path = root / "leaves.json"
        saved = read_json(leaves_path)["leaves"] if leaves_path.exists() else None
        max_attempts = 1 if saved is not None else 2
        base_attempt = _next_attempt_index(root) if saved is None else 0
        leaves, panel_leaves, proposals, proposal_keys = [], [], [], {}
        for attempt in range(max_attempts):
            attempt_idx = base_attempt + attempt
            turns = [
                HarnessTurn(
                    profile_id=(p := a["profile_id"]),
                    turn_id=(
                        saved[i]["turn_id"]
                        if saved is not None
                        else (f"round_{t + 1:04d}_{p}" if attempt_idx == 0 else f"round_{t + 1:04d}_{p}_a{attempt_idx}")
                    ),
                    round_index=t + 1,
                    history_from_seq=(cur := prepared["sources"][p].history_cursor),
                    history_to_seq=len(history),
                    history_digest=canonical_sha256(history[cur:]),
                    message=render_leaf_message(
                        first,
                        role=BRANCH_ROLES[i][0],
                        current_instruction=BRANCH_ROLES[i][1],
                        parent_id=a["parent_id"],
                        node_selection_rule=_RULES[i],
                        history_from_seq=cur,
                        history_to_seq=len(history),
                        new_observations=history[cur:],
                        requirements=BRANCH_REQUIREMENTS,
                    ),
                )
                for i, a in enumerate(assignments)
            ]
            error = None
            if saved is None:
                try:
                    with self.runtime.client(root, state["inputs"], self.coordinator.profiles, contract, fork_sources=prepared["sources"]) as client:
                        client.run_turn(tuple(turns), submission_validator=lambda _: HarnessSubmissionValidation("accept"), recovery_timeout_seconds=2 * client.config.limits.wall_time_seconds)
                except HarnessError as exc:
                    if is_quota_or_auth_error(exc):
                        raise
                    error = str(exc)
            leaves, panel_leaves, proposals, proposal_keys = [], [], [], {}
            for i, (turn, asgn) in enumerate(zip(turns, assignments, strict=True)):
                prof, turn_root = turn.profile_id, root / "sessions" / turn.profile_id / "turns" / turn.turn_id
                if saved is None:
                    res = classify_leaf(root, prof, turn.turn_id, error)
                    files = [turn_root / x["file"] for x in res.submission]
                    adm = [{"ordinal": x["ordinal"], **d} for x, d in zip(res.submission, self.adapter.admit(files, history), strict=True)]
                    leaf = {"leaf_id": f"leaf_{t + 1:04d}_{prof}", "profile_id": prof, "turn_id": turn.turn_id, "leaf_index": i, "role": BRANCH_ROLES[i][0],
                            "parent_node_id": asgn["parent_id"], "node_selection_rule": _RULES[i], "status": res.status, "failure": res.failure, "resumed": res.resumed, "submission": res.submission, "admission": adm}
                else:
                    leaf, adm, files = saved[i], saved[i]["admission"], [turn_root / x["file"] for x in saved[i]["submission"]]
                leaves.append(leaf)
                proposal_keys[prof] = tuple(x["canonical_id"] for x in adm if x["reason"] is None)
                cands = []
                for item, dec, path in zip(leaf["submission"], adm, files, strict=True):
                    payload = path.read_text(encoding="utf-8") if dec["reason"] is None else None
                    cands.append({"ordinal": item["ordinal"], "relative_path": item["relative_path"], "canonical_id": dec["canonical_id"], "reason": dec["reason"], "payload": payload})
                    if dec["reason"] is None:
                        proposals.append(RawProposal(payload, "tts_leaf", {"leaf_id": leaf["leaf_id"], "ordinal": item["ordinal"], "profile_id": prof}))
                panel_leaves.append({"profile_id": prof, "role": BRANCH_ROLES[i][0], "parent_node": asgn["parent_id"], "status": leaf["status"], "failure": leaf["failure"], "candidates": cands})
            if saved is not None:
                break
            if not proposals:
                for turn, leaf in zip(turns, leaves, strict=True):
                    if leaf["status"] == "ok":
                        continue
                    turn_root = root / "sessions" / turn.profile_id / "turns" / turn.turn_id
                    pidx = turn_root / "provider_index.jsonl"
                    if not pidx.is_file():
                        continue
                    for ev in read_jsonl(pidx):
                        if ev.get("type") != "provider_exchange":
                            continue
                        resp = ev.get("response") or {}
                        st = resp.get("status")
                        if st in (401, 402):
                            raise RuntimeError(f"provider quota/auth error prevented leaf expansion in round {t + 1}: status={st} unauthorized/payment_required")
                        if st == 403:
                            art = resp.get("artifact")
                            snippet = ""
                            if isinstance(art, str) and (ap := turn_root / art).is_file():
                                with ap.open("rb") as fh:
                                    snippet = fh.read(4096).decode("utf-8", errors="ignore")
                            if is_quota_or_auth_error(f"403 {snippet}"):
                                raise RuntimeError(f"provider quota/auth error prevented leaf expansion in round {t + 1}: status=403 {snippet[:200]}")
            if proposals:
                break
            if attempt == 0 and any(leaf["status"] != "ok" for leaf in leaves):
                atomic_json_write(root / "retry_0_leaves.json", {"round": t, "leaves": leaves})
                _archive_failed_attempt(root, t, leaves)
                if self._EMPTY_POOL_RETRY_DELAY_SEC > 0:
                    time.sleep(self._EMPTY_POOL_RETRY_DELAY_SEC)
                continue
            if leaves and all(leaf["status"] == "infra_failure" for leaf in leaves):
                _archive_failed_attempt(root, t, leaves)
                raise TransientExpansionError(
                    f"all {len(leaves)} leaves failed with infra_failure across 2 attempts in round {t + 1}: "
                    f"{[leaf['failure'] for leaf in leaves]}"
                )
            break
        if saved is None:
            atomic_json_write(leaves_path, {"round": t, "main_node_id": f"main_{t + 1:04d}", "history_cursor": len(history), "leaves": leaves})
        self.coordinator.commit(prepared, panel_leaves, proposal_keys)
        return ExpansionResult(proposals=tuple(proposals), schema_update={} if not proposals else None)
