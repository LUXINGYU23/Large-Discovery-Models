"""Export campaign round starts into a data root's snapshots directory."""

import json
import shutil
from pathlib import Path

from ldm_rl.cases.adapter import CaseAdapter
from ldm_rl.cases.config import load_case
from ldm_rl.index import SqliteIndex
from ldm_rl.storage import LocalStorage

_CASES = Path(__file__).resolve().parents[1] / "cases"
_EVAL_BUDGET_KEYS = (
    "external_evaluations",
    "selected_candidates",
    "expensive_evaluation_attempts",
    "benchmark_jobs",
)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _resolve_payload(payload, run_dir, adapter):
    if not isinstance(payload, str) or not payload.startswith("ldm-artifact-v1:"):
        return payload
    from discovery_suite.artifact_store import REFERENCE, payload_from_files
    from discovery_suite.artifact_store import _read as read_artifact

    digest = payload[len(REFERENCE):]
    case_meta = adapter.domain.case
    for root in (run_dir / "science-store", run_dir / "science-store/measured", run_dir):
        manifest_path = root / "manifests" / digest
        if not manifest_path.is_file():
            continue
        record = json.loads(read_artifact(root / "manifests", digest))
        expected_profile = case_meta.get("profile_sha256")
        if record.get("case_id") != adapter.ds_id or (
            expected_profile is not None and record.get("profile_sha256") != expected_profile
        ):
            raise ValueError("stored artifact belongs to a different task profile")
        files = {
            name: read_artifact(root / "objects", obj["sha256"])
            for name, obj in record["files"].items()
        }
        return payload_from_files(files, case_meta)
    raise ValueError(f"missing stored artifact {digest} under {run_dir}")


def _observations(checkpoint, case, *, run_dir=None, adapter=None):
    sign = -1 if case.direction == "minimize" else 1
    rows = []
    for item in checkpoint["state"]["observations"]:
        candidate, evaluation = item["candidate"], item["evaluation"]
        status = evaluation["status"]
        public_receipt = evaluation.get("metadata", {}).get("public_receipt", {})
        reason = public_receipt.get("reason")
        if reason not in case.public["failure_reasons"]:
            reason = {"invalid": "invalid_candidate", "timed_out": "timeout", "failed": "scorer_failed"}.get(status)
        metrics = {key: value for key, value in evaluation["metrics"].items()
                   if key in case.public["metric_keys"]}
        payload = candidate["payload"]
        if run_dir is not None and adapter is not None:
            payload = _resolve_payload(payload, run_dir, adapter)
        rows.append({
            "candidate_id": candidate["canonical_key"], "round": item["round_idx"],
            "status": status, "reason": reason, "metrics": metrics,
            "utility": sign * float(metrics[case.metric]) if status == "succeeded" else None,
            "candidate": payload,
        })
    return rows


def _checkpoint_budget(run_dir, checkpoint, observations, case):
    budget_path = run_dir / "budget.json"
    if not budget_path.is_file():
        rounds = case.campaign["rounds"]
        k = case.bo["selector"]["k"]
        return rounds, k, lambda t: max(0, (rounds - t) * k)

    budget = _read(budget_path)
    limits = budget.get("limits") or {}
    counters = budget.get("counters") or {}
    rem_map = budget.get("remaining") or {}
    next_round = int(checkpoint["state"]["next_round"])

    outer_limit = int(limits["outer_iterations"]) if limits.get("outer_iterations") is not None else None
    rounds = outer_limit if outer_limit is not None else case.campaign["rounds"]

    eval_limits = [int(limits[key]) for key in _EVAL_BUDGET_KEYS if limits.get(key) is not None]
    total_evals = min(eval_limits) if eval_limits else None
    success_limit = (
        int(limits["successful_evaluations"])
        if limits.get("successful_evaluations") is not None
        else None
    )

    def _key_remaining(key):
        if rem_map.get(key) is not None:
            return max(0, int(rem_map[key]))
        if limits.get(key) is not None:
            return max(0, int(limits[key]) - int(counters.get(key, 0)))
        return None

    rem_values = [val for key in (*_EVAL_BUDGET_KEYS, "successful_evaluations")
                  if (val := _key_remaining(key)) is not None]
    budget_remaining = min(rem_values) if rem_values else None
    outer_remaining = _key_remaining("outer_iterations")

    if total_evals is not None and rounds > 0 and total_evals >= rounds and total_evals % rounds == 0:
        k = total_evals // rounds
    else:
        counts_by_round: dict[int, int] = {}
        for row in observations:
            counts_by_round[row["round"]] = counts_by_round.get(row["round"], 0) + 1
        k = max(counts_by_round.values()) if counts_by_round else case.bo["selector"]["k"]

    def remaining_for(t):
        rem = max(0, (rounds - t) * k)
        if total_evals is not None:
            spent_before = sum(1 for row in observations if row["round"] < t)
            rem = min(rem, max(0, total_evals - spent_before))
        if success_limit is not None:
            succeeded_before = sum(
                1 for row in observations if row["round"] < t and row["status"] == "succeeded"
            )
            rem = min(rem, max(0, success_limit - succeeded_before))
        if t >= next_round:
            if budget_remaining is not None:
                rem = min(rem, budget_remaining)
            if outer_remaining is not None and outer_remaining <= 0:
                rem = 0
        return rem

    return rounds, k, remaining_for


def _incumbent(history):
    successful = [row for row in history if row["status"] == "succeeded"]
    best = max(successful, key=lambda row: row["utility"]) if successful else None
    return {"I_t": best["utility"] if best else None, "candidate_id": best["candidate_id"] if best else None}


def _write_rebuilt(snapshot, adapter, history, t, rounds, remaining, gp, receipts):
    case = adapter.case
    visible, private = snapshot / "visible", snapshot / "private"
    (visible / "public").mkdir(parents=True)
    (visible / "history").mkdir()
    private.mkdir()
    view = adapter.public_view()
    (visible / "task.md").write_text(view["instruction"], encoding="utf-8")
    for source in view["files"]:
        target = visible / "public" / source.relative_to(case.root / "public")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    _write(visible / "state.json", {
        "case_id": case.case_id, "metric": case.metric, "direction": case.direction,
        "round": t, "rounds_total": rounds,
        "remaining_evaluations": remaining,
        "submit_max_candidates": case.candidate["submit_max"],
    })
    _write(visible / "history.json", {"observations": history})
    _write(private / "gp.json", gp)
    (private / "receipts.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in receipts), encoding="utf-8"
    )


def export_snapshots(run_dir, out_dir, *, ctx=None):
    """Export eligible rounds; out_dir is the data root, containing snapshots/.

    A checkpoint-only run uses its discovery task to select the bundled case and
    that case's campaign rounds and batch size. Its completed checkpoint may
    also provide the next round's start, subject to the remaining budget.
    Returns the snapshot IDs written by this call.
    """
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    tts = (run_dir / "run.json").is_file() and (run_dir / "inputs").is_dir()
    if tts:
        run = _read(run_dir / "run.json")
        case_id, version = run["case_id"], run["case_version"]
        rounds, k = run["rounds"], run["k"]
        remaining_for = lambda t: max(0, (rounds - t) * k)
    else:
        checkpoint = _read(run_dir / "checkpoint.json")
        raw_task = checkpoint["task"].removeprefix("discovery_").lower()
        case_id = raw_task if (_CASES / raw_task / "case.yaml").is_file() else "dev_" + raw_task
    case = load_case(_CASES / case_id / "case.yaml")
    if not tts:
        version = case.version
        adapter = CaseAdapter(case)
        observations = _observations(checkpoint, case, run_dir=run_dir, adapter=adapter)
        rounds, k, remaining_for = _checkpoint_budget(run_dir, checkpoint, observations, case)
    snapshot_root = out_dir / "snapshots"
    snapshot_root.mkdir(parents=True, exist_ok=True)
    index = ctx.index if ctx else SqliteIndex(out_dir / "index/ldmrl.sqlite")
    storage = ctx.storage if ctx else LocalStorage(out_dir)
    source_run = run_dir.resolve().name
    written = []
    if tts:
        round_numbers = sorted(int(path.name[1:]) for path in (run_dir / "inputs").glob("r[0-9]*")
                               if path.is_dir())
    else:
        round_numbers = range(min(checkpoint["state"]["next_round"] + 1, rounds))
    for t in round_numbers:
        remaining = remaining_for(t)
        if remaining <= 0 or remaining < k:
            continue
        snapshot_id = f"{case_id}/{source_run}/r{t}"
        snapshot = snapshot_root / snapshot_id
        if (snapshot / "meta.json").exists():
            meta = _read(snapshot / "meta.json")
            storage.put_tree(f"snapshots/{snapshot_id}", snapshot,
                             plain=tuple(p.relative_to(snapshot).as_posix()
                                         for p in snapshot.rglob("*") if p.is_file()))
            index.upsert("snapshots", [{"snapshot_id": snapshot_id, **{key: meta[key] for key in
                         ("case_id", "source_run", "round", "gp_available", "remaining_evaluations", "parent_snapshot_id")
                         if key in meta}}])
            continue
        if tts:
            gp_path = run_dir / "gp" / f"r{t}.json"
            if not gp_path.exists():
                continue
            gp = _read(gp_path)
            history = _read(run_dir / "inputs" / f"r{t}" / "history.json")["observations"]
            if t >= 1 and history:
                observed_rounds = {row.get("round") for row in history}
                receipts_ready = True
                for i in range(1, t + 1):
                    receipt_path = run_dir / "receipts" / f"r{i}.jsonl"
                    if not receipt_path.is_file() or (
                        (i - 1) in observed_rounds and receipt_path.stat().st_size == 0
                    ):
                        receipts_ready = False
                        break
                if not receipts_ready:
                    continue
        else:
            history = [row for row in observations if row["round"] < t]
            adapter.fit_gp(history)
            gp = adapter.gp_snapshot()
        if not gp["available"]:
            continue
        snapshot = snapshot_root / snapshot_id
        if tts:
            shutil.copytree(run_dir / "inputs" / f"r{t}", snapshot / "visible")
            private = snapshot / "private"
            private.mkdir()
            shutil.copyfile(gp_path, private / "gp.json")
            with (private / "receipts.jsonl").open("wb") as output:
                for i in range(1, t + 1):
                    receipt_path = run_dir / "receipts" / f"r{i}.jsonl"
                    if receipt_path.exists():
                        output.write(receipt_path.read_bytes())
        else:
            receipts = [row for row in checkpoint["state"]["observations"] if row["round_idx"] < t]
            _write_rebuilt(snapshot, adapter, history, t, rounds, remaining, gp, receipts)
        _write(snapshot / "private/incumbent.json", _incumbent(history))
        _write(snapshot / "private/scorer.json", {"image": case.images["scorer"], **case.scorer})
        meta = {"case_id": case_id, "case_version": version, "source_run": source_run,
                "round": t, "gp_available": True, "remaining_evaluations": remaining}
        _write(snapshot / "meta.json", meta)
        storage.put_tree(f"snapshots/{snapshot_id}", snapshot,
                         plain=tuple(p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*") if p.is_file()))
        index.upsert("snapshots", [{"snapshot_id": snapshot_id, **{key: meta[key] for key in
                     ("case_id", "source_run", "round", "gp_available", "remaining_evaluations")}}])
        written.append(snapshot_id)
    return written
