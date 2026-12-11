"""Export per-call and per-leaf records from a TTS campaign directory."""

from __future__ import annotations

import json
from pathlib import Path

from ldm_rl._util import read_json, read_jsonl
from ldm_rl.tools.calls import ReplayError, build_call_row, next_dialogue_request, successful_response


def _calls(turn_dir, node_id, compaction_as_action, next_turn=None, *, run, data_root, gateway):
    ex = lambda d: sorted((e for e in read_jsonl(d / "provider_index.jsonl") if e["type"] == "provider_exchange"), key=lambda e: int(e["requestId"].rsplit("-provider-", 1)[1]))
    rows, entries, cont, api = [], ex(turn_dir), ex(next_turn) if next_turn else [], run.get("api")
    for i, e in enumerate(entries):
        req, resp, st = turn_dir / e["request"]["artifact"], turn_dir / e["response"]["artifact"], e["response"].get("status")
        if st is not None and 200 <= st < 300 and not e.get("error") and not (req.is_file() and resp.is_file()):
            raise ReplayError(f"missing exchange artifact for {e['requestId']}")
        if not ((st is not None and 200 <= st < 300 and not e.get("error")) if api else successful_response(st, e.get("error"), resp)):
            continue
        next_req = next_dialogue_request([turn_dir / x["request"]["artifact"] for x in entries[i + 1:]] + [next_turn / x["request"]["artifact"] for x in cont], api=api)
        rid = e["requestId"]
        row = build_call_row(call_id=f"{node_id}/{rid}", node_id=node_id, seq=int(rid.rsplit("-provider-", 1)[1]), request_path=req, response_path=resp,
                             compaction_as_action=compaction_as_action, next_request_path=next_req, data_root=data_root, index_row=gateway.get(rid, {}), api=api,
                             provider=run.get("provider"), model=run.get("model"), reasoning_visibility=run.get("reasoning_visibility"), context_window=run.get("context_window", 0))
        if not (api and row["stop_reason"] not in ("stop", "tool_use", "length")):
            rows.append(row)
    return sorted(rows, key=lambda r: r["seq"])

def _add_usage(tot: dict, val: dict) -> dict:
    for k, v in val.items():
        if isinstance(v, dict):
            _add_usage(tot.setdefault(k, {}), v)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            tot[k] = tot.get(k, 0) + v
    return tot

def export_tts_tree(run_dir, out_dir, *, compaction_as_action=True, data_root=None, ctx=None):
    """Write nodes, calls, leaves and rounds JSONL from durable completed leaf batches."""
    run_dir, out_dir = Path(run_dir).resolve(), Path(out_dir).resolve()
    if data_root is None and ctx is None:
        data_root = run_dir.parent.parent.parent if run_dir.parent.parent.name == "campaigns" else run_dir.parent
    data_root = Path(ctx.data_root if ctx else data_root).resolve()
    key = lambda p: Path(p).relative_to(data_root).as_posix()
    run, events = read_json(run_dir / "run.json"), read_jsonl(run_dir / "events.jsonl")
    gw = {r["client_request_id"]: r for r in read_jsonl(run_dir / "gateway/index.jsonl") if r.get("client_request_id")}
    nodes, calls, leaves, rounds, main_sess = [], [], [], [], run_dir / "harness/main/sessions/main_research"
    failed_nodes: set[str] = set()
    node_row = lambda nid, kind, r, pid, snap, cur, role, rule, sess, tid, st, fail, res: {
        "node_id": nid, "kind": kind, "round": r, "parent_node_id": pid, "snapshot_dir": key(snap), "history_cursor": cur,
        "role": role, "selection_rule": rule, "session_dir": key(sess), "turn_id": tid, "status": st, "failure": fail, "resumed": res}
    for root in sorted((run_dir / "harness/branches").glob("round_*/")):
        if not ((root / "leaves.json").exists() and (root / "fork-plan.json").exists()):
            continue
        batch, plan = read_json(root / "leaves.json"), read_json(root / "fork-plan.json")
        r_idx, main_id, mtid = batch["round"], batch["main_node_id"], f"main_round_{batch['round'] + 1:04d}"
        main = next(n for n in plan["main_nodes"] if n["node_id"] == main_id)
        mcommit = read_json(run_dir / "harness/main/turns" / mtid / "turn_committed.json")
        m_status, m_failure = "ok", None
        if main["parent_id"] in failed_nodes:
            m_status, m_failure = "infra_failure", "normalize_error"
        else:
            try:
                mc = _calls(main_sess / "turns" / mtid, main_id, compaction_as_action, main_sess / "turns" / f"main_round_{r_idx + 2:04d}", run=run, data_root=data_root, gateway=gw)
                calls.extend(mc)
            except ReplayError:
                m_status, m_failure = "infra_failure", "normalize_error"
        if m_status != "ok":
            failed_nodes.add(main_id)
        nodes.append(node_row(main_id, "main", r_idx, main["parent_id"], root / "fork-source", batch["history_cursor"], "main", None, main_sess, mtid, m_status, m_failure, mcommit.get("replayed", False)))
        asgn, pool = {x["profile_id"]: x for x in plan["assignments"]}, {}
        for lf in batch["leaves"]:
            lid, prof, tid, pid = lf["leaf_id"], lf["profile_id"], lf["turn_id"], asgn[lf["profile_id"]]["parent_id"]
            sess, turn = root / "sessions" / prof, root / "sessions" / prof / "turns" / tid
            lf_status, lf_failure, lf_admission = lf["status"], lf["failure"], lf["admission"]
            if pid in failed_nodes:
                nc, lf_status, lf_failure, lf_admission = [], "infra_failure", "normalize_error", []
            else:
                try:
                    nc = _calls(turn, lid, compaction_as_action, run=run, data_root=data_root, gateway=gw)
                    calls.extend(nc)
                except ReplayError:
                    nc, lf_status, lf_failure, lf_admission = [], "infra_failure", "normalize_error", []
            usage: dict = {}
            for c in nc:
                _add_usage(usage, c["usage"])
            nodes.append(node_row(lid, "leaf", r_idx, pid, root / "fork-sources" / prof, batch["history_cursor"], lf["role"], lf["node_selection_rule"], sess, tid, lf_status, lf_failure, lf["resumed"]))
            leaves.append({"leaf_id": lid, "round": r_idx, "parent_node_id": pid, "role": lf["role"], "status": lf_status, "failure": lf_failure, "resumed": lf["resumed"],
                           "admission": lf_admission, "n_calls": len(nc), "submission": [{**x, "file": key(turn / x["file"])} for x in lf["submission"]], "usage": usage})
            for adm in lf_admission:
                if adm["reason"] is None:
                    pool.setdefault(adm["canonical_id"], []).append({"leaf_id": lid, "ordinal": adm["ordinal"]})
        gp, revs = run_dir / "gp" / f"r{r_idx}.json", [e for e in events if e.get("iteration") == r_idx]
        sels, res_ev = [e for e in revs if e["event_type"] == "candidates_selected"], [e for e in revs if e["event_type"] == "reservoir_built"]
        selected = sels[-1]["payload"]["selected_candidate_ids"] if sels else ([] if res_ev and not res_ev[-1]["payload"]["candidate_ids"] else None)
        rounds.append({"round": r_idx, "case_id": run["case_id"], "case_version": run["case_version"], "profile_version": run["profile_version"],
                       "inputs_dir": key(run_dir / "inputs" / f"r{r_idx}"), "gp_path": key(gp), "gp_available": read_json(gp)["available"],
                       "pool": [{"canonical_id": k, "sources": v} for k, v in pool.items()], "selected": selected,
                       "selector": run["selector"], "receipts_path": key(run_dir / "receipts" / f"r{r_idx + 1}.jsonl"), "incumbent_before": plan["incumbent"]})
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = (("nodes", nodes), ("calls", calls), ("leaves", leaves), ("rounds", rounds))
    for name, rows in tables:
        (out_dir / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    if ctx:
        ctx.storage.put_tree(key(out_dir), out_dir, plain=tuple(f"{n}.jsonl" for n, _ in tables))
