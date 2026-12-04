"""Export per-call and per-leaf records from a TTS campaign directory.

Paths in the exported tables are relative to the data root.
Only rounds with a durable leaves.json and fork-plan.json are exported.
"""

from __future__ import annotations

import json
from pathlib import Path

from ldm_rl.tools.calls import build_call_row, next_dialogue_request, successful_response


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _exchanges(turn_dir):
    entries = [entry for entry in _jsonl(turn_dir / "provider_index.jsonl")
               if entry["type"] == "provider_exchange"]
    return sorted(entries, key=lambda entry: int(entry["requestId"].rsplit("-provider-", 1)[1]))


def _calls(turn_dir, node_id, compaction_as_action, next_turn=None, *, run, data_root, gateway):
    rows = []
    entries = _exchanges(turn_dir)
    continuation = _exchanges(next_turn) if next_turn else []
    for i, entry in enumerate(entries):
        request = turn_dir / entry["request"]["artifact"]
        response = turn_dir / entry["response"]["artifact"]
        status = entry["response"].get("status")
        if run.get("api"):
            if status is None or not 200 <= status < 300 or entry.get("error") or not response.is_file():
                continue
        elif not successful_response(status, entry.get("error"), response):
            continue
        next_request = next_dialogue_request(
            [turn_dir / later["request"]["artifact"] for later in entries[i + 1:]]
            + [next_turn / later["request"]["artifact"] for later in continuation], api=run.get("api")
        )
        request_id = entry["requestId"]
        seq = int(request_id.rsplit("-provider-", 1)[1])
        index_row = gateway.get(request_id, {})
        row = build_call_row(
            call_id=f"{node_id}/{request_id}", node_id=node_id, seq=seq,
            request_path=request, response_path=response, compaction_as_action=compaction_as_action,
            next_request_path=next_request, data_root=data_root, index_row=index_row,
            api=run.get("api"), provider=run.get("provider"), model=run.get("model"),
            reasoning_visibility=run.get("reasoning_visibility"), context_window=run.get("context_window", 0),
        )
        if run.get("api") and row["stop_reason"] not in ("stop", "tool_use", "length"):
            continue
        rows.append(row)
    return sorted(rows, key=lambda row: row["seq"])


def _sum_usage(calls):
    def add(total, value):
        for key, item in value.items():
            if isinstance(item, dict):
                add(total.setdefault(key, {}), item)
            elif isinstance(item, (int, float)) and not isinstance(item, bool):
                total[key] = total.get(key, 0) + item

    total = {}
    for call in calls:
        add(total, call["usage"])
    return total


def _pool(leaves):
    pool = {}
    for leaf in leaves:
        for admission in leaf["admission"]:
            if admission["reason"] is None:
                pool.setdefault(admission["canonical_id"], []).append(
                    {"leaf_id": leaf["leaf_id"], "ordinal": admission["ordinal"]}
                )
    return [{"canonical_id": key, "sources": sources} for key, sources in pool.items()]


def _selected(events, round_index):
    round_events = [event for event in events if event.get("iteration") == round_index]
    selections = [event for event in round_events if event["event_type"] == "candidates_selected"]
    if selections:
        return selections[-1]["payload"]["selected_candidate_ids"]
    reservoirs = [event for event in round_events if event["event_type"] == "reservoir_built"]
    if reservoirs and not reservoirs[-1]["payload"]["candidate_ids"]:
        return []
    return None


def export_tts_tree(run_dir, out_dir, *, compaction_as_action=True, data_root=None, ctx=None):
    """Write nodes, calls, leaves and rounds JSONL from durable completed leaf batches."""
    run_dir, out_dir = Path(run_dir).resolve(), Path(out_dir).resolve()
    if data_root is None and ctx is None:
        data_root = run_dir.parent.parent.parent if run_dir.parent.parent.name == "campaigns" else run_dir.parent
    data_root = Path(ctx.data_root if ctx else data_root).resolve()
    def key(path):
        return Path(path).relative_to(data_root).as_posix()
    run = _read_json(run_dir / "run.json")
    gateway = {row["client_request_id"]: row for row in _jsonl(run_dir / "gateway/index.jsonl")
               if row.get("client_request_id")}
    events = _jsonl(run_dir / "events.jsonl")
    nodes, calls, leaves, rounds = [], [], [], []
    branch_root = run_dir / "harness" / "branches"
    main_session = run_dir / "harness" / "main" / "sessions" / "main_research"
    for root in sorted(branch_root.glob("round_*/")):
        if not (root / "leaves.json").exists() or not (root / "fork-plan.json").exists():
            continue
        batch = _read_json(root / "leaves.json")
        plan = _read_json(root / "fork-plan.json")
        round_index = batch["round"]
        main_id = batch["main_node_id"]
        main = next(node for node in plan["main_nodes"] if node["node_id"] == main_id)
        main_turn_id = f"main_round_{round_index + 1:04d}"
        main_turn = main_session / "turns" / main_turn_id
        main_commit = _read_json(run_dir / "harness" / "main" / "turns" / main_turn_id / "turn_committed.json")
        nodes.append({
            "node_id": main_id, "kind": "main", "round": round_index,
            "parent_node_id": main["parent_id"], "snapshot_dir": key(root / "fork-source"),
            "history_cursor": batch["history_cursor"], "role": "main", "selection_rule": None,
            "session_dir": key(main_session), "turn_id": main_turn_id,
            "status": "ok", "failure": None, "resumed": main_commit.get("replayed", False),
        })
        next_main = main_session / "turns" / f"main_round_{round_index + 2:04d}"
        calls.extend(_calls(main_turn, main_id, compaction_as_action, next_main, run=run, data_root=data_root, gateway=gateway))
        assignments = {item["profile_id"]: item for item in plan["assignments"]}
        for leaf in batch["leaves"]:
            leaf_id, profile, turn_id = leaf["leaf_id"], leaf["profile_id"], leaf["turn_id"]
            parent_id = assignments[profile]["parent_id"]
            session = root / "sessions" / profile
            turn = session / "turns" / turn_id
            node_calls = _calls(turn, leaf_id, compaction_as_action, run=run, data_root=data_root, gateway=gateway)
            calls.extend(node_calls)
            nodes.append({
                "node_id": leaf_id, "kind": "leaf", "round": round_index,
                "parent_node_id": parent_id, "snapshot_dir": key(root / "fork-sources" / profile),
                "history_cursor": batch["history_cursor"], "role": leaf["role"],
                "selection_rule": leaf["node_selection_rule"], "session_dir": key(session),
                "turn_id": turn_id, "status": leaf["status"], "failure": leaf["failure"],
                "resumed": leaf["resumed"],
            })
            leaves.append({
                "leaf_id": leaf_id, "round": round_index, "parent_node_id": parent_id,
                "role": leaf["role"], "status": leaf["status"], "failure": leaf["failure"],
                "resumed": leaf["resumed"],
                "submission": [{**item, "file": key(turn / item["file"])} for item in leaf["submission"]],
                "admission": leaf["admission"], "n_calls": len(node_calls), "usage": _sum_usage(node_calls),
            })
        gp = run_dir / "gp" / f"r{round_index}.json"
        rounds.append({
            "round": round_index, "case_id": run["case_id"], "case_version": run["case_version"],
            "profile_version": run["profile_version"], "inputs_dir": key(run_dir / "inputs" / f"r{round_index}"),
            "gp_path": key(gp), "gp_available": _read_json(gp)["available"],
            "pool": _pool(batch["leaves"]), "selected": _selected(events, round_index),
            "selector": run["selector"], "receipts_path": key(run_dir / "receipts" / f"r{round_index + 1}.jsonl"),
            "incumbent_before": plan["incumbent"],
        })
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("nodes", nodes), ("calls", calls), ("leaves", leaves), ("rounds", rounds)):
        with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    if ctx:
        ctx.storage.put_tree(key(out_dir), out_dir, plain=tuple(f"{name}.jsonl" for name in
                             ("nodes", "calls", "leaves", "rounds")))
