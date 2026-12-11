"""Summarize the recorded flow-validation artifacts without modifying them."""
import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from ldm_rl._util import read_json, read_jsonl
from ldm_rl.tts.tree_weights import leaf_path, share_counts

_sz = lambda p: 0 if not p.exists() else p.stat().st_size if p.is_file() else sum(
    f.stat().st_size for f in p.rglob("*") if f.is_file())
_j = lambda o: json.dumps(o, ensure_ascii=False, sort_keys=True)
_ts, _cnt = lambda s: datetime.fromisoformat(s).timestamp(), lambda it: dict(Counter(it))
_diff = lambda a, b: a - b if a is not None and b is not None else None
_frac = lambda xs, fn: sum(fn(x) for x in xs) / len(xs) if xs else None
_adms = lambda xs, acc=False: {"reasons": _cnt(a["reason"] or "accepted" for a in xs), "total": len(xs),
    "unrepresentable_fraction": _frac(xs, lambda a: a["reason"] == "unrepresentable"),
    **({"accepted_fraction": _frac(xs, lambda a: a["reason"] is None)} if acc else {})}
def _grp(rows, kf):
    out = defaultdict(list)
    [out[kf(r)].append(r) for r in rows]
    return out
def usage(calls):
    us = [r["usage"] for r in calls]
    g = lambda k, dk: sum(u.get(k, (u.get(dk) or {}).get(k, 0)) for u in us)
    o = {f: sum(u.get(f, 0) for u in us) for f in ("input_tokens", "output_tokens", "total_tokens")}
    o["cached_tokens"], o["reasoning_tokens"] = (
        g("cached_tokens", "input_tokens_details"), g("reasoning_tokens", "output_tokens_details"))
    return {"calls": len(calls), **o,
            "cache_fraction": o["cached_tokens"] / o["input_tokens"] if o["input_tokens"] else None}
def main_growth(calls, previous_end):
    g, rst = 0, False
    for c in calls:
        u, comp = c["usage"], c["kind"].startswith("compaction_")
        out, p = u.get("output_tokens", 0), u.get("input_tokens", 0)
        g += out + (0 if comp else max(p - previous_end, 0))
        rst, previous_end = (rst, previous_end) if comp else (rst or p < previous_end, p + out)
    return g, previous_end, rst
def _ujson(c):
    try:
        return json.loads("".join(x.get("text", "") for x in c) if isinstance(c, list) else c)
    except Exception:
        return None
def session_timing(nodes, calls, data_root=Path(".")):
    by_n, res = Counter(c["node_id"] for c in calls), {}
    rds = [n["round"] for n in sorted((n for n in nodes if n["kind"] == "main"), key=lambda n: n["round"])]
    for nd in nodes:
        if len(fs := list((data_root / nd["session_dir"] / "pi-session").glob("*.jsonl"))) != 1:
            continue
        ents = read_jsonl(fs[0])
        sts = {p["round_index"]: e["timestamp"] for e in ents if e.get("type") == "message"
               and e["message"]["role"] == "user"
               and isinstance(p := _ujson(e["message"].get("content")), dict) and "round_index" in p}
        if nd["kind"] == "main" and set(sts) != set(rds):
            continue
        i = rds.index(nd["round"]) if nd["kind"] == "main" else -1
        start, end = ((sts[rds[i]], sts[rds[i + 1]] if i + 1 < len(rds) else None) if i >= 0
                      else (ents[0]["timestamp"], None))
        seg = [e for e in ents if e.get("timestamp") and e["timestamp"] >= start
               and (end is None or e["timestamp"] < end)]
        msgs = [e for e in seg if e.get("type") == "message"]
        assts, gen, tsec = [e for e in msgs if e["message"]["role"] == "assistant"], None, None
        if len(assts) == by_n[nd["node_id"]]:
            gen = sum(_ts(e["timestamp"]) - e["message"]["timestamp"] / 1000 for e in assts)
            aidx = [k for k, e in enumerate(msgs) if e["message"]["role"] == "assistant"] + [len(msgs)]
            tsec = sum(_ts(tr[-1]["timestamp"]) - _ts(msgs[a]["timestamp"]) for a, b in zip(aidx, aidx[1:])
                       if any(p.get("type") == "toolCall" for p in msgs[a]["message"].get("content", []))
                       and (tr := [e for e in msgs[a + 1 : b] if e["message"]["role"] == "toolResult"]))
        res[nd["node_id"]] = {"compactions": sum(e["type"] == "compaction" for e in seg), "calls": len(assts),
                              "generation_including_wait_sec": gen, "tool_elapsed_sec": tsec}
    return res
def distribution(rows):
    vs = [r["value"] for r in rows if r["value"] is not None]
    dn = [[r["value"] for r in g] for g in _grp(rows, lambda r: (r["snapshot_id"], r["group_id"])).values()
          if g and all(r["value"] is not None for r in g)]
    return {"rows": len(rows), "statuses": _cnt(r["status"] for r in rows), "groups_complete": len(dn),
            "variance_population": statistics.pvariance(vs) if vs else None,
            "nonzero_fraction": _frac(vs, lambda v: v != 0), "exact_zero_fraction": _frac(vs, lambda v: v == 0),
            "all_zero_group_fraction": _frac(dn, lambda g: all(x == 0 for x in g))}
def summarize(root, index=None, *, case_id="dev_d085", run_id="flow", group_id="group", throttle_ratio=None):
    root, camp = Path(root), Path(root) / "campaigns" / case_id / run_id
    tbl = root / "tts_export" / case_id / run_id
    nodes, calls, leaves, rounds = [read_jsonl(tbl / f"{n}.jsonl") for n in ("nodes", "calls", "leaves", "rounds")]
    run, status, ckpt = [read_json(camp / f) if (camp / f).exists() else {}
                         for f in ("run.json", "status.json", "checkpoint.json")]
    by_n, ret = _grp(calls, lambda c: c["node_id"]), [lf["leaf_id"] for lf in leaves if lf["status"] == "ok"]
    exchs = [r for i in (camp / "harness").rglob("provider_index.jsonl")
             for r in read_jsonl(i) if r.get("type") == "provider_exchange"]
    att_f, camp_att = camp / "gateway/attempts.jsonl", read_jsonl(camp / "gateway/attempts.jsonl")
    lpaths, shares, wgt = {lf["leaf_id"]: leaf_path(nodes, calls, lf["leaf_id"]) for lf in leaves}, (
        share_counts(nodes, calls, ret)), Counter()
    [wgt.update({cid: 1 / shares[cid]}) for lid in ret for cid in lpaths[lid]]
    m_ids = {c["call_id"] for n in nodes if n["kind"] == "main" for c in by_n[n["node_id"]]}
    tms, evs, prev, r_rows = session_timing(nodes, calls, root), read_jsonl(camp / "events.jsonl"), 0, []
    for row in rounds:
        t = row["round"]
        cn = [n for n in nodes if n["round"] == t]
        rc, mn = [c for n in cn for c in by_n[n["node_id"]]], next((n for n in cn if n["kind"] == "main"), None)
        mc = sorted(by_n[mn["node_id"]], key=lambda c: c["seq"]) if mn else []
        ps, (g, end, rst) = [c["usage"].get("input_tokens", 0) for c in mc], (
            main_growth(mc, prev) if mc else (None, None, False))
        insp = [tms[n["node_id"]] for n in cn if n["node_id"] in tms]
        tmd = [x for x in insp if x["generation_including_wait_sec"] is not None]
        rl, rev = [lf for lf in leaves if lf["round"] == t], [e for e in evs if e.get("iteration") == t]
        et = lambda nm: next((e["timestamp_unix"] for e in rev if e["event_type"] == nm), None)
        exp, sel = et("reservoir_expanded"), et("candidates_selected")
        st = max((e["timestamp_unix"] for e in evs if e["event_type"] == "campaign_started" or (
            e["event_type"] == "candidate_evaluated" and e.get("iteration", -1) < t)), default=None)
        ev_m = max((e["timestamp_unix"] for e in rev if e["event_type"] == "candidate_evaluated"), default=None)
        sz = sum(_sz(p) for p in (camp / "harness/branches" / f"round_{t + 1:04d}", camp / "inputs" / f"r{t}",
                 camp / "gp" / f"r{t}.json", camp / "receipts" / f"r{t + 1}.jsonl",
                 camp / "harness/main/sessions/main_research/turns" / f"main_round_{t + 1:04d}"))
        r_rows.append({"round": t, "usage": usage(rc), "main_usage": usage(mc), "timed_nodes": len(tmd),
            "nodes": len(cn), "generation_including_wait_sec": sum(v["generation_including_wait_sec"] for v in tmd),
            "tool_elapsed_sec": sum(v["tool_elapsed_sec"] for v in tmd), "expansion_wall_sec": _diff(exp, st),
            "round_wall_sec": _diff(ev_m, st), "selection_wall_sec": _diff(sel, exp), "selected": row["selected"],
            "evaluation_wall_sec": _diff(ev_m, sel), "main_new_tokens_estimate": g, "main_prefix_shrink": rst,
            "main_prefix_max_tokens": max(ps, default=None), "gp_available": row["gp_available"],
            "main_prefix_median_tokens": statistics.median(ps) if ps else None, "attributed_disk_bytes": sz,
            "compaction_calls": sum(c["kind"].startswith("compaction_") for c in rc), "pool_size": len(row["pool"]),
            "compaction_events": sum(x["compactions"] for x in insp), "compaction_nodes_inspected": len(insp),
            "leaf_status": _cnt(lf["status"] for lf in rl),
            "admissions": _cnt(a["reason"] or "accepted" for lf in rl for a in lf["admission"])})
        prev = end if end is not None else prev
    from ldm_rl.index import SqliteIndex
    idx_db = root / "index/ldmrl.sqlite"
    snaps = (index.query("snapshots") if index is not None else SqliteIndex(idx_db).query("snapshots")
             if idx_db.exists() else read_jsonl(root / "snapshots/index.jsonl"))
    recs = [{**r, "disk_bytes": _sz(root / r["episode_id"]), "call_usage": usage(read_jsonl(root / r["calls"]))}
            for p in sorted((root / "episodes" / run_id).rglob("record.json")) for r in (read_json(p),)]
    ep_calls = [c for r in recs for c in read_jsonl(root / r["calls"])]
    ep_px = [(px := root / r["episode_id"] / "raw/proxy", read_jsonl(px / "index.jsonl")) for r in recs]
    ep_ex = [x for px, lg in ep_px for x in (read_jsonl(px / "attempts.jsonl")
             if (px / "attempts.jsonl").exists() else lg)]
    rews = read_jsonl(root / "rewards" / f"{run_id}.jsonl")
    gr = _grp(rews, lambda r: (r["snapshot_id"], r["group_id"], r["type"]))
    closes = []
    for cl in (read_json(p) for p in sorted((root / "groups" / run_id).rglob("close.json"))):
        ms = [r for r in rews if r["type"] == "measured_attribution" and r["snapshot_id"] == cl["snapshot_id"]
              and r["group_id"] == cl["group_id"] and r["status"] in ("ok", "no_measurement")]
        inc, ok = (ms[0]["incumbent"] if ms else None), cl["status"] == "complete"
        imp = sum(max(v - inc, 0) for v in cl["Y_t"].values()) if inc is not None else 0
        closes.append({**cl, "total_improvement": imp if ok and inc is not None else None,
            "conservation_difference": math.fsum(r["value"] for r in ms) - imp if ok else None,
            "pool_to_k": len(cl["C_t"]) / cl["selector_config"]["k"]})
    ha, lbl = att_f.exists(), "post-diff" if root.name.startswith("flow2-") else "pre-diff"
    return {"label": f"flow-validation ({lbl}, dev black-box)", "data_root": str(root), "case_id": case_id,
        "run_id": run_id, "group_id": group_id, "campaign": run, "rounds": r_rows, "episodes": recs,
        "paths": {"campaign": str(camp), "tts_export": str(tbl), "rewards": str(root / "rewards" / f"{run_id}.jsonl"),
                  **{k: str(root / k) for k in ("snapshots", "episodes", "groups")}},
        "table_rows": dict(zip(("nodes", "calls", "leaves", "rounds"), map(len, (nodes, calls, leaves, rounds)))),
        "tts_usage": usage(calls), "call_kinds": _cnt(c["kind"] for c in calls),
        "leaf_status": _cnt(lf["status"] for lf in leaves),
        "main_status": _cnt(n["status"] for n in nodes if n["kind"] == "main"),
        "campaign_status": {"status": status.get("status"), "phase": status.get("phase"),
            "next_round": ckpt.get("state", {}).get("next_round"),
            "budget_counters": status.get("budget", {}).get("counters")},
        "tts_provider_attempts": {"count": len(camp_att) if ha else len(exchs), "logical_calls": len(exchs),
            "http_statuses": _cnt(str(r.get("status")) for r in camp_att) if ha
            else _cnt(str(r["response"]["status"]) for r in exchs)},
        "tts_admissions": _adms([a for lf in leaves for a in lf["admission"]], True),
        "tree_check": {"leaves_reaching_root": len(lpaths), "leaves": len(leaves), "retained_leaves": len(ret),
            "main_calls_with_descendants": len(m_ids & shares.keys()),
            "main_calls_without_descendants": len(m_ids - shares.keys()),
            "max_weight_error": max((abs(wgt[i] - 1) for i in m_ids & shares.keys()), default=None)},
        "thinking": {"calls_with_reasoning": sum(bool(c["output"]["reasoning"]) for c in calls),
            "calls_with_reasoning_in_request": sum(any(it.get("type") == "reasoning" and any(
                p.get("type") == "reasoning_text" and p.get("text") for p in it.get("content", []))
                for it in read_json(root / c["request_path"]).get("input", [])) for c in calls)},
        "snapshots": [r for r in snaps if r["snapshot_id"].startswith(f"{case_id}/{run_id}/")
                      and r.get("gp_available", True)],
        "episode_status": _cnt(r["status"] for r in recs), "throttle_ratio": throttle_ratio,
        "queue_wait_sec": sum(r.get("usage", {}).get("queue_wait_sec", 0) for r in recs),
        "episode_admissions": _adms([a for r in recs for a in r["admission"]]),
        "episode_provider_attempts": {"count": len(ep_ex), "logical_calls": sum(len(lg) for _, lg in ep_px),
            "http_statuses": _cnt(str(e.get("status")) for e in ep_ex),
            "errors": sum(bool(e.get("error")) for e in ep_ex),
            "error_types": _cnt(e["error"] for e in ep_ex if e.get("error")),
            "truncated": sum(r["usage"]["truncated"] for r in recs)},
        "episode_call_kinds": _cnt(c["kind"] for c in ep_calls), "episode_usage": usage(ep_calls),
        "reward_distribution": {k: distribution([r for r in rews if r["type"] == k])
                                for k in ("qei_single", "qei_marginal", "measured_attribution")},
        "reward_groups": [{"snapshot_id": s, "group_id": g, "type": k, **distribution(grp)}
                          for (s, g, k), grp in sorted(gr.items())],
        "group_closes": closes, "campaign_disk_bytes": _sz(camp),
        "truncated_tts_calls": sum(c.get("stop_reason") == "length" for c in calls)}
def batch2_checks(data):
    sids = {r["snapshot_id"] for r in data["snapshots"]}
    rid, gid = data.get("run_id", "flow"), data.get("group_id", "group")
    paths = {s: {r["episode_id"][len(p):].split("-", 1)[0] for r in data["episodes"]
                 if r["episode_id"].startswith(p := f"episodes/{rid}/{s}/{gid}/")} for s in sids}
    rtypes = {s: {g["type"] for g in data["reward_groups"] if g["snapshot_id"] == s} for s in sids}
    closed = {c["snapshot_id"] for c in data["group_closes"] if c["status"] == "complete"}
    return {"campaign_completed_20_rounds": data["campaign"].get("rounds") == 20 and len(data["rounds"]) == 20
            and data["campaign_status"]["status"] == "completed" and data["campaign_status"]["next_round"] == 20,
            "four_tables_and_eligible_snapshots": bool(sids) and all(data["table_rows"].values()),
            "four_paths_per_snapshot": bool(sids) and all(len(paths[s]) == 4 for s in sids),
            "all_groups_closed": bool(sids) and closed == sids,
            "three_reward_types_per_group": bool(sids) and all(
                rtypes[s] == {"qei_single", "qei_marginal", "measured_attribution"} for s in sids)}
def markdown(data, comparison=None):
    pre, nv = "pre-diff" in data["label"], lambda s: {k: v for k, v in s.items() if k != "variance_population"}
    lines = [f"# {'Flow' if pre else 'Flow2'} validation ({'pre-diff' if pre else 'post-diff'}, dev black-box)",
        "Known pre-diff limitation (D038): dev data only." if pre else "Development black-box validation.",
        f"Data root: `{data['data_root']}`", *[f"- {k}: `{v}`" for k, v in data["paths"].items()],
        f"- Status: {_j(data['campaign_status'])}; usage: {_j(data['tts_usage'])}",
        f"- Episode queue wait seconds: {data['queue_wait_sec']}; "
        f"throttle ratio (current deployment): {data['throttle_ratio']}",
        *[f"- r{r['round']}: calls={r['usage'].get('calls', 0)} G={r['main_new_tokens_estimate']}"
          for r in data["rounds"]],
        *[f"- `{e['episode_id']}`: {e['status']}/{e['failure']} disk={e['disk_bytes']}" for e in data["episodes"]],
        *[f"- {k}: {_j(nv(s))}" for k, s in data["reward_distribution"].items()],
        *[f"- `{c['snapshot_id']}`: status={c['status']} imp={c['total_improvement']}" for c in data["group_closes"]]]
    if comparison is not None:
        def comp(r):
            nr, ne, u = len(r["rounds"]), len(r["episodes"]), r["tts_usage"]
            return {"rounds_exported": nr, "snapshots": len(r["snapshots"]), "episode_records": ne,
                    **{f"campaign_{k}_per_round": u.get(k, 0) / nr if nr else None
                       for k in ("calls", "input_tokens", "output_tokens")},
                    "episode_calls_per_record": r["episode_usage"].get("calls", 0) / ne if ne else None,
                    "tts_admissions": r["tts_admissions"], "episode_admissions": r["episode_admissions"],
                    "reward_distribution": {k: nv(v) for k, v in r["reward_distribution"].items()}}
        lines.extend([f"- Checks: {_j(batch2_checks(data))}",
            f"- Completed exported rounds: {len(data['rounds'])} / {data['campaign'].get('rounds')}.",
            f"- FLOW baseline (`{comparison['data_root']}`): {_j(comp(comparison))}", f"- FLOW2: {_j(comp(data))}"])
    return "\n".join(lines) + "\n"
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for a in ("data_root", "--output", "--deploy", "--comparison-root"):
        p.add_argument(a, type=Path)
    for a, d in (("--case-id", "dev_d085"), ("--run-id", "flow"), ("--group-id", "group")):
        p.add_argument(a, default=d)
    p.add_argument("--markdown", action="store_true")
    a, idx, thr = p.parse_args(), None, None
    if a.deploy:
        from ldm_rl.scheduler.runtime import open_deployment
        ctx, _ = open_deployment(a.deploy)
        if ctx.data_root != a.data_root.resolve():
            p.error("data_root differs from deployment")
        idx, thr = ctx.index, ctx.deploy.get("scheduler", {}).get("throttle_ratio", 0.2)
    kw = {"case_id": a.case_id, "run_id": a.run_id, "group_id": a.group_id}
    data = summarize(a.data_root, index=idx, throttle_ratio=thr, **kw)
    comp = summarize(a.comparison_root, **kw) if a.comparison_root else None
    rep = markdown(data, comp) if a.markdown else json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    a.output.write_text(rep) if a.output else print(rep, end="")
if __name__ == "__main__":
    main()
