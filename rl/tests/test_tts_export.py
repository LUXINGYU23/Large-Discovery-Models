import json
import shutil
from pathlib import Path

from ldm_rl.tts.export_tts_tree import export_tts_tree
from ldm_rl.tts.tree_weights import leaf_path, share_counts

CALL_FIXTURES = Path(__file__).parent / "fixtures" / "calls"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def add_call(turn, turn_id, seq, fixture="tool", status=200):
    request_id = f"{turn_id}-provider-{seq}"
    provider = turn / "provider"
    provider.mkdir(parents=True, exist_ok=True)
    for kind in ("request", "response"):
        shutil.copyfile(CALL_FIXTURES / f"{fixture}.{kind}.bin", provider / f"{request_id}.{kind}.bin")
    return {
        "type": "provider_exchange", "requestId": request_id,
        "request": {"artifact": f"provider/{request_id}.request.bin"},
        "response": {"artifact": f"provider/{request_id}.response.bin", "status": status},
    }


def make_run(run):
    write_json(run / "run.json", {"case_id": "dev_d085", "case_version": "1", "profile_version": "v1",
                                  "selector": {"name": "ucb_topk", "beta": 1, "k": 2}})
    events = [
        {"iteration": 0, "event_type": "reservoir_built", "payload": {"candidate_ids": ["x", "y"]}},
        {"iteration": 0, "event_type": "candidates_selected", "payload": {"selected_candidate_ids": ["y"]}},
        {"iteration": 1, "event_type": "reservoir_built", "payload": {"candidate_ids": []}},
    ]
    write_jsonl(run / "events.jsonl", events)
    mains = []
    for round_index in range(3):
        number = round_index + 1
        main_id = f"main_{number:04d}"
        main_turn_id = f"main_round_{number:04d}"
        main_turn = run / "harness" / "main" / "sessions" / "main_research" / "turns" / main_turn_id
        write_jsonl(main_turn / "provider_index.jsonl", [add_call(main_turn, main_turn_id, 1, "history")])
        write_json(run / "harness" / "main" / "turns" / main_turn_id / "turn_committed.json",
                   {"submissionStatus": "accepted", "replayed": False})
        root = run / "harness" / "branches" / f"round_{number:04d}"
        mains.append({"node_id": main_id, "parent_id": mains[-1]["node_id"] if mains else None})
        assignments, batch_leaves = [], []
        for i in range(4):
            profile = f"p{i}"
            parent = mains[max(0, round_index - (i % 3))]["node_id"]
            assignments.append({"profile_id": profile, "parent_id": parent})
            leaf_id = f"leaf_{number:04d}_{profile}"
            turn_id = f"leaf_round_{number:04d}_{profile}"
            turn = root / "sessions" / profile / "turns" / turn_id
            failed = round_index == 1 or (round_index == 0 and i == 3)
            admission = [] if failed else [
                {"ordinal": 0, "canonical_id": "x" if i < 2 else "y", "reason": None},
                {"ordinal": 1, "canonical_id": "x", "reason": None},
                {"ordinal": 2, "canonical_id": "old", "reason": "already_measured"},
            ]
            submission = [
                {"ordinal": item["ordinal"], "relative_path": "same.json", "file": f"attempts/1/{j}.json",
                 "size_bytes": 4}
                for j, item in enumerate(admission)
            ]
            rows = [add_call(turn, turn_id, 2, "tool-result"), add_call(turn, turn_id, 1, "tool")]
            if failed:
                rows.append(add_call(turn, turn_id, 3, "tool", status=500))
            write_jsonl(turn / "provider_index.jsonl", rows)
            batch_leaves.append({
                "leaf_id": leaf_id, "profile_id": profile, "turn_id": turn_id, "leaf_index": i,
                "role": ["main", "competitive_alternative", "reconsider", "challenge"][i],
                "parent_node_id": parent, "node_selection_rule": "rule", "status": "policy_failure" if failed else "ok",
                "failure": "no_submission" if failed else None, "resumed": i == 2,
                "submission": submission, "admission": admission,
            })
        write_json(root / "fork-plan.json", {"main_nodes": mains, "assignments": assignments,
                                             "incumbent": None if round_index == 0 else 2.5})
        write_json(root / "leaves.json", {"round": round_index, "main_node_id": main_id,
                                         "history_cursor": round_index * 2, "leaves": batch_leaves})
        write_json(run / "gp" / f"r{round_index}.json", {"available": round_index > 0})
    # A campaign stopped before leaf classification has no leaves.json.
    write_json(run / "harness" / "branches" / "round_0004" / "fork-plan.json", {})


def test_export_per_leaf_and_partial_campaign(tmp_path):
    run, out = tmp_path / "run", tmp_path / "export"
    make_run(run)
    export_tts_tree(run, out, compaction_as_action=False)
    nodes, calls, leaves, rounds = (read_jsonl(out / f"{name}.jsonl")
                                    for name in ("nodes", "calls", "leaves", "rounds"))
    assert len(nodes) == 15 and len(leaves) == 12 and len(rounds) == 3
    assert len(calls) == 27
    assert all(not call["is_action"] for call in calls if call["kind"].startswith("compaction_"))
    assert all(call["is_action"] for call in calls if call["kind"] == "normal")
    result_call = next(call for call in calls if call["node_id"] == "leaf_0001_p0" and call["seq"] == 1)
    assert result_call["tool_results"] and result_call["output"]["tool_calls"]
    last_call = next(call for call in calls if call["node_id"] == "leaf_0001_p0" and call["seq"] == 2)
    assert not last_call["tool_results"] and last_call["tool_results_missing"]
    assert rounds[0]["selected"] == ["y"] and rounds[1]["selected"] == [] and rounds[2]["selected"] is None
    assert rounds[0]["pool"] == [
        {"canonical_id": "x", "sources": [
            {"leaf_id": "leaf_0001_p0", "ordinal": 0}, {"leaf_id": "leaf_0001_p0", "ordinal": 1},
            {"leaf_id": "leaf_0001_p1", "ordinal": 0}, {"leaf_id": "leaf_0001_p1", "ordinal": 1},
            {"leaf_id": "leaf_0001_p2", "ordinal": 1},
        ]},
        {"canonical_id": "y", "sources": [{"leaf_id": "leaf_0001_p2", "ordinal": 0}]},
    ]
    assert rounds[1]["pool"] == [] and rounds[1]["incumbent_before"] == 2.5
    assert rounds[1]["gp_available"] is True and rounds[0]["gp_available"] is False
    assert rounds[0]["receipts_path"].endswith("receipts/r1.jsonl")
    assert leaves[0]["n_calls"] == 2 and leaves[0]["usage"]["input_tokens"] == 100
    assert [Path(item["file"]).name for item in leaves[0]["submission"]] == ["0.json", "1.json", "2.json"]
    assert all(item["status"] == "policy_failure" for item in leaves[4:8])
    assert leaves[10]["parent_node_id"] == "main_0001"
    assert leaf_path(nodes, calls, "leaf_0003_p2")[0].startswith("main_0001/")
    for leaf in leaves:
        by_id = {node["node_id"]: node for node in nodes}
        node = by_id[leaf["leaf_id"]]
        while node["parent_node_id"] is not None:
            node = by_id[node["parent_node_id"]]
        assert node["node_id"] == "main_0001"
    counts = share_counts(nodes, calls, ["leaf_0003_p1", "leaf_0003_p2"])
    assert not any(key.startswith("main_0003/") for key in counts)
    assert sum(key.startswith("main_0001/") for key in counts) == 1


def test_default_compaction_action_and_actual_fork_parent(tmp_path):
    run, out = tmp_path / "run", tmp_path / "out"
    make_run(run)
    path = run / "harness" / "branches" / "round_0003" / "leaves.json"
    batch = json.loads(path.read_text())
    batch["leaves"][2]["parent_node_id"] = "main_0003"
    write_json(path, batch)
    export_tts_tree(run, out)
    nodes, calls = read_jsonl(out / "nodes.jsonl"), read_jsonl(out / "calls.jsonl")
    assert next(node for node in nodes if node["node_id"] == "leaf_0003_p2")["parent_node_id"] == "main_0001"
    assert all(call["is_action"] for call in calls if call["kind"].startswith("compaction_"))


def test_main_continuation_matches_next_turn(tmp_path):
    from ldm_rl.tts.export_tts_tree import _calls

    first, second = tmp_path / "first", tmp_path / "second"
    write_jsonl(first / "provider_index.jsonl", [add_call(first, "first", 1, "tool")])
    write_jsonl(second / "provider_index.jsonl", [add_call(second, "second", 1, "tool-result")])
    row = _calls(first, "main", True, second, run={}, data_root=tmp_path, gateway={})[0]
    assert len(row["tool_results"]) == 1 and not row["tool_results_missing"]


def test_compaction_does_not_hide_next_tool_result(tmp_path):
    from ldm_rl.tts.export_tts_tree import _calls

    turn = tmp_path / "turn"
    write_jsonl(turn / "provider_index.jsonl", [
        add_call(turn, "turn", 1, "tool"),
        add_call(turn, "turn", 2, "history"),
        add_call(turn, "turn", 3, "tool-result"),
    ])
    row = _calls(turn, "node", True, run={}, data_root=tmp_path, gateway={})[0]
    assert len(row["tool_results"]) == 1 and not row["tool_results_missing"]


def test_missing_http_200_response_marks_leaf_infra_failure_and_drops_pool(tmp_path):
    for api in (None, "openai-responses"):
        run, out = tmp_path / f"run_{api or 'legacy'}", tmp_path / f"out_{api or 'legacy'}"
        make_run(run)
        if api is not None:
            meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
            meta.update({"api": api, "provider": "openai", "model": "gpt-5.4",
                         "reasoning_visibility": "summary", "context_window": 200000})
            write_json(run / "run.json", meta)
        missing = (run / "harness/branches/round_0001/sessions/p0/turns/leaf_round_0001_p0"
                   / "provider/leaf_round_0001_p0-provider-1.response.bin")
        missing.unlink()
        export_tts_tree(run, out, compaction_as_action=False)
        nodes, calls, leaves, rounds = (read_jsonl(out / f"{name}.jsonl")
                                        for name in ("nodes", "calls", "leaves", "rounds"))
        node = next(n for n in nodes if n["node_id"] == "leaf_0001_p0")
        leaf = next(lf for lf in leaves if lf["leaf_id"] == "leaf_0001_p0")
        assert node["status"] == "infra_failure" and node["failure"] == "normalize_error"
        assert leaf["status"] == "infra_failure" and leaf["failure"] == "normalize_error"
        assert leaf["n_calls"] == 0 and leaf["admission"] == []
        assert not any(c["node_id"] == "leaf_0001_p0" for c in calls)
        pool_sources = {src["leaf_id"] for item in rounds[0]["pool"] for src in item["sources"]}
        assert "leaf_0001_p0" not in pool_sources


def test_failed_main_node_propagates_along_parent_links(tmp_path):
    # Failing main_0001 invalidates all descendants in both legacy and API modes.
    for api in (None, "openai-responses"):
        run, out = tmp_path / f"m1_{api or 'legacy'}", tmp_path / f"out_m1_{api or 'legacy'}"
        make_run(run)
        if api is not None:
            meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
            meta.update({"api": api, "provider": "openai", "model": "gpt-5.4",
                         "reasoning_visibility": "summary", "context_window": 200000})
            write_json(run / "run.json", meta)
        m1_turn = run / "harness/main/sessions/main_research/turns/main_round_0001"
        write_jsonl(m1_turn / "provider_index.jsonl", [
            add_call(m1_turn, "main_round_0001", 1, "tool"),
            add_call(m1_turn, "main_round_0001", 2, "tool-result"),
        ])
        (m1_turn / "provider/main_round_0001-provider-2.response.bin").unlink()
        export_tts_tree(run, out, compaction_as_action=False)
        nodes, calls, leaves, rounds = (read_jsonl(out / f"{name}.jsonl")
                                        for name in ("nodes", "calls", "leaves", "rounds"))
        assert all(n["status"] == "infra_failure" and n["failure"] == "normalize_error" for n in nodes)
        assert all(lf["status"] == "infra_failure" and lf["failure"] == "normalize_error"
                   and lf["n_calls"] == 0 and lf["admission"] == [] for lf in leaves)
        assert calls == []
        assert all(r["pool"] == [] for r in rounds)

    # Failing main_0002 invalidates main_0003 and its descendants, but preserves leaf_0003_p2 forked from intact main_0001.
    run2, out2 = tmp_path / "m2_selective", tmp_path / "out_m2_selective"
    make_run(run2)
    (run2 / "harness/main/sessions/main_research/turns/main_round_0002"
     / "provider/main_round_0002-provider-1.response.bin").unlink()
    export_tts_tree(run2, out2, compaction_as_action=False)
    nodes2, calls2, leaves2, rounds2 = (read_jsonl(out2 / f"{name}.jsonl")
                                        for name in ("nodes", "calls", "leaves", "rounds"))
    by_leaf = {lf["leaf_id"]: lf for lf in leaves2}
    by_node = {n["node_id"]: n for n in nodes2}
    assert by_node["main_0001"]["status"] == "ok"
    assert by_node["main_0002"]["status"] == "infra_failure"
    assert by_node["main_0003"]["status"] == "infra_failure"
    assert by_leaf["leaf_0001_p0"]["status"] == "ok" and by_leaf["leaf_0001_p0"]["n_calls"] == 2
    assert by_leaf["leaf_0003_p0"]["status"] == "infra_failure" and by_leaf["leaf_0003_p0"]["admission"] == []
    assert by_leaf["leaf_0003_p1"]["status"] == "infra_failure" and by_leaf["leaf_0003_p1"]["admission"] == []
    assert by_leaf["leaf_0003_p2"]["status"] == "ok" and by_leaf["leaf_0003_p2"]["n_calls"] == 2
    assert {src["leaf_id"] for item in rounds2[2]["pool"] for src in item["sources"]} == {"leaf_0003_p2"}
    assert not any(c["node_id"] in {"main_0002", "main_0003", "leaf_0003_p0", "leaf_0003_p1"} for c in calls2)
