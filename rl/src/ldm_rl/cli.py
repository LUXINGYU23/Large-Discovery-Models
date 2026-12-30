"""Episode sampling, group closure, rewards and snapshot continuation."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from ldm_rl._util import atomic_write, read_json, read_jsonl
from ldm_rl.cases.adapter import CaseAdapter
from ldm_rl.cases.config import load_case, resolve_case_config_path
from ldm_rl.cases.scorer import ScorerInfraError, build_scorer_runner
from ldm_rl.episode.run_episode import _call_rows
from ldm_rl.profile import PROFILE_DIR
from ldm_rl.reward.measured import GroupClose, check_conservation, close_group, reward_measured
from ldm_rl.reward.rewards import reward_marginal, reward_single
from ldm_rl.reward.types import Reward
from ldm_rl.sandbox.config import Execution
from ldm_rl.snapshot.export_snapshots import export_snapshots
from ldm_rl.snapshot.make_snapshot import make_snapshot
from ldm_rl.tts.export_tts_tree import export_tts_tree

_read, _lines = read_json, read_jsonl
_STAGES, _REWARDS = ("campaign", "export", "sample", "reward", "train"), ("qei_single", "qei_marginal", "measured", "all")
_stored = lambda k: "measured_attribution" if k == "measured" else k
_rkinds = lambda r: ("qei_single", "qei_marginal", "measured") if r == "all" else (r,)
_jsonl = lambda rows: "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
_gdir = lambda args, snap=None, gid=None: args.data_root / "groups" / args.run_id / (snap or args.snapshot) / (gid or args.group_id)
_eligible = lambda ctx, case, src: [r["snapshot_id"] for r in ctx.index.query("snapshots", {"case_id": case.case_id}) if r["snapshot_id"].startswith(f"{case.case_id}/{src}/") and r["gp_available"] and r["remaining_evaluations"] >= case.bo["selector"]["k"]]
_snapshot_info = lambda root, snap, gid, case: {"snapshot_id": snap, "group_id": gid, "gp": _read(root / "snapshots" / snap / "private/gp.json"), "incumbent": _read(root / "snapshots" / snap / "private/incumbent.json"), "utility": case.reward["utility"]}
def _run_queue(ctx, queue, run_id, *, close_groups=True, sequential_plan=None, only_group_ids=None, allow_advance=None, allow_episode=True):
    from ldm_rl.scheduler.planning import reconcile_groups
    from ldm_rl.scheduler.runtime import scheduler
    allow_close = close_groups or bool(sequential_plan and sequential_plan.get("student_rounds", 1) > 1)
    eff_advance = bool(sequential_plan is not None) if allow_advance is None else bool(allow_advance)
    scheduler(ctx, queue).run(
        run_id,
        lambda: reconcile_groups(
            ctx,
            queue,
            run_id,
            close_groups=close_groups,
            sequential_plan=sequential_plan,
            only_group_ids=only_group_ids,
        ),
        allow_close=allow_close,
        allow_advance=eff_advance,
        allow_episode=allow_episode,
    )
    def _allowed(kind):
        return (allow_close or kind != "close") and (eff_advance or kind != "advance") and (allow_episode or kind != "episode")
    if bad := [t for t in queue.list(run_id) if t.state == "failed" and _allowed(t.kind)]:
        raise RuntimeError(f"task failed: {bad[0].task_id}: {bad[0].result}")
def _plan_group(args, case_path, case, snapshot, model_ref, group_id=None):
    from ldm_rl.scheduler.planning import save_group
    gid, adapter, folder = group_id or args.group_id, CaseAdapter(case), args.data_root / "snapshots" / snapshot
    not (folder / "meta.json").exists() and args.ctx.storage.exists(f"snapshots/{snapshot}/meta.json") and args.ctx.storage.get_tree(f"snapshots/{snapshot}", folder)
    for k in args.ctx.storage.list(prefix := f"episodes/{args.run_id}/{snapshot}/{gid}/"):
        k.startswith(prefix) and k.endswith("/record.json") and not (args.data_root / k).exists() and args.ctx.storage.get_tree(k.removesuffix("/record.json"), (args.data_root / k).parent)
    if not (folder / "meta.json").exists():
        if folder.name != "r0":
            raise ValueError(f"snapshot does not exist: {snapshot}")
        make_snapshot(adapter, [], 0, case.campaign["rounds"], folder, ctx=args.ctx)
    return save_group(args.ctx, args.queue, case_path=case_path, case=case, run_id=args.run_id, snapshot=snapshot, group_id=gid, model_ref=model_ref, m=args.m, seed=args.seed, profile=args.profile, failure_reward=args.failure_reward, reward_types=[] if gid == "warmup" else list(_rkinds(args.reward)), n_mc=args.n_mc, scorer_parallel=args.scorer_parallel, capture_store_path=getattr(args, "capture_store_path", None))
def _plan_campaign(args, path, case):
    from ldm_rl.index import Task
    from ldm_rl.providers import resolve
    from ldm_rl.scheduler.paths import canonical_case_path, plan_path
    provider, _ = resolve(args.ctx.providers, args.teacher)
    (run_dir := args.data_root / "campaigns" / case.case_id / args.run_id).mkdir(parents=True, exist_ok=True)
    task = Task(f"campaign:{case.case_id}/{args.run_id}", "campaign", args.run_id, provider.id, {"case": canonical_case_path(plan_path(path)), "run_dir": str(run_dir), "teacher": args.teacher, "seed": args.seed, "leaves": case.campaign.get("leaves", 1), "rounds": case.campaign["rounds"]})
    key, plan_file = f"campaigns/{case.case_id}/{args.run_id}/task.json", run_dir / "task.json"
    with (run_dir / ".plan.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        not plan_file.exists() and args.ctx.storage.exists(key) and plan_file.write_bytes(args.ctx.storage.read_bytes(key))
        if plan_file.exists():
            prev_payload = _read(plan_file)["payload"]
            if {**prev_payload, "case": canonical_case_path(prev_payload["case"])} != task.payload:
                raise ValueError(f"campaign configuration differs from existing plan: {task.task_id}")
        else:
            atomic_write(plan_file, plan := json.dumps(asdict(task), ensure_ascii=False).encode() + b"\n")
            args.ctx.storage.write_bytes(key, plan)
    args.queue.put([task])
def _close_adapter(case, ctx):
    from ldm_rl.scheduler.backend import CompositeBackend, build_backend
    b = build_backend(ctx.deploy)
    while isinstance(b, CompositeBackend):
        b = b.by_kind.get("close")
    warm_pool = getattr(ctx, "warm_scorer_pool", None)
    resident_pool = getattr(ctx, "resident_scorer_pool", None)
    execution = getattr(b, "execution", Execution())
    scorer_kwargs = {}
    if warm_pool is not None:
        scorer_kwargs["warm_pool"] = warm_pool
    if resident_pool is not None:
        scorer_kwargs["resident_pool"] = resident_pool
    scorer = build_scorer_runner(execution, ctx.deploy, **scorer_kwargs)
    return CaseAdapter(case, scorer=scorer)
def _resolve_case_arg(path: Path) -> Path:
    try:
        return path if path.is_file() else resolve_case_config_path(path)
    except FileNotFoundError:
        return path
def _collect_student_snapshots(args, cases, initial_results):
    from ldm_rl.scheduler.planning import snapshot_round
    all_snaps = {}
    for _, case in cases:
        ordered = list(initial_results[case.case_id])
        if args.sampling == "sequential" and args.group_id != "warmup":
            child_prefix = f"{case.case_id}/{args.run_id}--{args.group_id}/"
            found = set()
            local_base = args.data_root / "groups" / args.run_id / case.case_id
            if local_base.exists():
                for marker in ("group.json", "close.json", "rewards.jsonl"):
                    for p in local_base.rglob(marker):
                        if p.parent.name != args.group_id:
                            continue
                        snap = p.parent.parent.relative_to(args.data_root / "groups" / args.run_id).as_posix()
                        if snap.startswith(child_prefix):
                            found.add(snap)
            storage = getattr(getattr(args, "ctx", None), "storage", None)
            if storage is not None and hasattr(storage, "list"):
                store_prefix = f"groups/{args.run_id}/{child_prefix}"
                for key in storage.list(store_prefix):
                    if not key.startswith(store_prefix) or not key.endswith(("/group.json", "/close.json", "/rewards.jsonl")):
                        continue
                    rel = key.removeprefix(f"groups/{args.run_id}/").rsplit("/", 1)[0]
                    snap, _, gid = rel.rpartition("/")
                    if gid == args.group_id and snap.startswith(child_prefix):
                        found.add(snap)
            for snap in sorted(found, key=lambda s: (snapshot_round(args.data_root, s), s)):
                if snap not in ordered:
                    ordered.append(snap)
        all_snaps[case.case_id] = ordered
    return all_snaps
def _load_cases_file(manifest_path: Path) -> list[Path]:
    entries: list[Path] = []
    for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        cand = Path(line)
        if not cand.is_absolute():
            rel_to_manifest = manifest_path.parent / cand
            if rel_to_manifest.exists():
                cand = rel_to_manifest
        entries.append(cand)
    return entries


def pipeline(args):
    from ldm_rl.scheduler.paths import canonical_case_path, plan_path
    from ldm_rl.scheduler.planning import snapshot_round
    start, end = _STAGES.index(args.from_stage), _STAGES.index(args.through_stage)
    if start > end:
        raise ValueError("--from-stage must not follow --through-stage")
    raw_cases = list(getattr(args, "cases", None) or ())
    for cf in getattr(args, "cases_file", None) or ():
        raw_cases.extend(_load_cases_file(cf))
    if not raw_cases:
        raise ValueError("pipeline requires at least one case via --cases or --cases-file")
    enabled, ns = (lambda s: start <= _STAGES.index(s) <= end), (lambda **kw: SimpleNamespace(**{**vars(args), **kw}))
    args.data_root, os.environ["CUDA_VISIBLE_DEVICES"] = args.ctx.data_root, args.gpus
    cases = [(p, load_case(p, m=args.m)) for raw in raw_cases for p in (_resolve_case_arg(raw),)]
    if args.sampling == "tts" and enabled("campaign"):
        [_plan_campaign(args, path, case) for path, case in cases]
        _run_queue(args.ctx, args.queue, args.run_id, close_groups=False)
    if args.sampling == "tts" and enabled("export"):
        [(export_tts_tree(rd := args.data_root / "campaigns" / c.case_id / args.run_id, args.data_root / "tts_export" / c.case_id / args.run_id, data_root=args.data_root, ctx=args.ctx), export_snapshots(rd, args.data_root, ctx=args.ctx)) for _, c in cases]
    results, need_warmup = {}, []
    for path, case in cases:
        snaps = _eligible(args.ctx, case, args.run_id if args.sampling == "tts" else f"{args.run_id}--warmup")
        if args.sampling == "sequential" and not snaps and enabled("sample"):
            init = f"{case.case_id}/{args.run_id}/r0"
            _plan_group(args, path, case, init, args.teacher, "warmup")
            need_warmup.append((path, case, init))
        results[case.case_id] = list(snaps)
    if need_warmup:
        _run_queue(args.ctx, args.queue, args.run_id, close_groups=True, only_group_ids={"warmup"}, allow_advance=False)
        for _, case, init in need_warmup:
            if (grows := args.ctx.index.query("groups", {"run_id": args.run_id, "snapshot_id": init, "group_id": "warmup"})) and grows[0]["state"] == "all_infra":
                raise RuntimeError(f"all paths are infrastructure failures: {init}")
            cp = _gdir(args, init, "warmup") / "close.json"
            if not cp.exists() or _read(cp).get("status") != "complete":
                if close(ns(snapshot=init, group_id="warmup"), case, _close_adapter(case, args.ctx))["status"] != "complete":
                    raise RuntimeError(f"warm-up group unresolved: {init}")
            adv = next_snapshot(ns(snapshot=init, group_id="warmup", from_snapshot=init), case, CaseAdapter(case))
            if adv["meta"].get("gp_available") and adv["meta"].get("remaining_evaluations", case.bo["selector"]["k"]) >= case.bo["selector"]["k"]:
                results[case.case_id] = [adv["snapshot_id"]]
    for _, case in cases:
        if end >= _STAGES.index("sample") and start <= _STAGES.index("train") and not results[case.case_id]:
            raise ValueError(f"no eligible snapshots for {case.case_id}")
    all_snaps = _collect_student_snapshots(args, cases, results)
    if enabled("sample") or enabled("reward"):
        seq_plan = None
        if args.sampling == "sequential" and args.student_rounds > 1 and enabled("sample"):
            seq_cases = {}
            for path, case in cases:
                if not results[case.case_id]:
                    continue
                seq_cases[case.case_id] = {
                    "case": canonical_case_path(plan_path(path)),
                    "start_round": snapshot_round(args.data_root, results[case.case_id][0]),
                    "model_ref": args.student,
                    "m": args.m,
                    "seed": args.seed,
                    "profile": plan_path(args.profile),
                    "failure_reward": args.failure_reward,
                    "reward_types": list(_rkinds(args.reward)),
                    "n_mc": args.n_mc,
                    "scorer_parallel": args.scorer_parallel,
                    "capture_store_path": getattr(args, "capture_store_path", None),
                }
            seq_plan = {
                "student_group_id": args.group_id,
                "student_rounds": args.student_rounds,
                "through_stage": args.through_stage,
                "allow_sample": enabled("sample"),
                "allow_reward": enabled("reward"),
                "cases": seq_cases,
            }
        for path, case in cases:
            for snap in all_snaps[case.case_id]:
                _plan_group(args, path, case, snap, args.student)
                if not enabled("sample") and not _episodes(args.data_root, args.run_id, snap, args.group_id, CaseAdapter(case), args.m)[2]:
                    raise ValueError(f"sampling is incomplete: {snap}")
        queue_kwargs = {
            "close_groups": enabled("reward"),
            "allow_advance": bool(seq_plan is not None),
            "allow_episode": enabled("sample"),
        }
        if seq_plan is not None:
            queue_kwargs["sequential_plan"] = seq_plan
        _run_queue(args.ctx, args.queue, args.run_id, **queue_kwargs)
        all_snaps = _collect_student_snapshots(args, cases, results)
        for _, case in cases:
            for snap in all_snaps[case.case_id]:
                if (grows := args.ctx.index.query("groups", {"run_id": args.run_id, "snapshot_id": snap, "group_id": args.group_id})) and grows[0]["state"] == "all_infra":
                    raise RuntimeError(f"all paths are infrastructure failures: {snap}")
                if enabled("reward"):
                    exp = {e["episode_id"] for e in _episodes(args.data_root, args.run_id, snap, args.group_id, CaseAdapter(case), args.m)[0] if e["status"] != "infra_failure"}
                    ext = {(r["episode_id"], r["type"]): r for r in _lines(_gdir(args, snap) / "rewards.jsonl") if r["status"] != "pending"}
                    for kind in _rkinds(args.reward):
                        if not all((e, sk := _stored(kind)) in ext and (kind == "measured" or (ext[(e, sk)]["n_mc"] == args.n_mc and ext[(e, sk)]["seed"] == args.seed)) for e in exp) and any(r["status"] == "pending" for r in reward(ns(snapshot=snap, type=kind), case, CaseAdapter(case))):
                            raise RuntimeError(f"group is pending: {snap}")
    results = all_snaps
    if enabled("train"):
        if not args.train_cmd:
            raise ValueError("train stage requires --train-cmd")
        collect_rewards(args.data_root, args.run_id, storage=args.ctx.storage)
        rows, kinds = _lines(args.data_root / "rewards" / f"{args.run_id}.jsonl"), tuple(_stored(k) for k in _rkinds(args.reward))
        for _, case in cases:
            if not results[case.case_id]:
                raise ValueError("no eligible training snapshots")
            for snap in results[case.case_id]:
                eps, _, ready = _episodes(args.data_root, args.run_id, snap, args.group_id, CaseAdapter(case), args.m)
                exp, term = {e["episode_id"] for e in eps if e["status"] != "infra_failure"}, {(r["episode_id"], r["type"]) for r in rows if r["snapshot_id"] == snap and r["group_id"] == args.group_id and r["status"] != "pending"}
                if not ready or not exp or any((e, k) not in term for e in exp for k in kinds):
                    raise ValueError(f"training group incomplete: {snap}")
        env = {**os.environ, "LDM_RL_DATA_ROOT": str(args.data_root), "LDM_RL_RUN_ID": args.run_id, "LDM_RL_REWARDS": str(args.data_root / "rewards" / f"{args.run_id}.jsonl"), "LDM_RL_EPISODES": str(args.data_root / "episodes" / args.run_id), "LDM_RL_SNAPSHOTS": json.dumps(results, ensure_ascii=False)}
        if rc := subprocess.run(args.train_cmd, shell=True, env=env, check=False).returncode:
            return rc
    return print(json.dumps(results, ensure_ascii=False)) or 0
def _episodes(data_root, run_id, snapshot_id, group_id, adapter, m):
    group, by_path = data_root / "episodes" / run_id / snapshot_id / group_id, {}
    for path in group.glob("p*-a*/record.json"):
        if (idx := (spec := _read(path.parent / "spec.json"))["path_idx"]) not in by_path or spec["attempt"] > by_path[idx][0]:
            by_path[idx] = (spec["attempt"], path, spec)
    episodes, files, ready = [], {}, set(by_path) == set(range(m))
    for _, path, spec in (by_path[i] for i in sorted(by_path)):
        rec = _read(path)
        ready = False if rec["status"] == "infra_failure" and spec["attempt"] == 0 and rec["failure"] in ("env_error", "provider_error", "throttled") else ready
        rec["rollout_id"], sub_dir, sf = spec.get("rollout_id"), path.parent / "raw/agent/submission", path.parent / "raw/agent/submission/submission.json"
        rec["features_by_canonical_id"] = {cid: adapter.encode([files.setdefault(cid, sub_dir / item["file"])])[0].tolist() for adm, item in (zip(rec["admission"], _read(sf), strict=True) if rec["status"] == "ok" and sf.is_file() else ()) if (cid := adm["canonical_id"]) is not None and not adm.get("reason")}
        episodes.append(rec)
    if not episodes:
        raise ValueError(f"no completed episode records in {group}")
    return episodes, files, ready
def _group_config(args):
    if (path := _gdir(args) / "group.json").exists():
        cfg = _read(path)
        if getattr(args, "m", None) is not None and args.m != cfg["m"]:
            raise ValueError(f"group size differs from recorded m={cfg['m']}")
        if (fr := getattr(args, "failure_reward", None)) is not None and fr != cfg["failure_reward"]:
            raise ValueError("failure reward differs from the recorded group configuration")
        return cfg
    if getattr(args, "m", None) is None:
        raise ValueError("group size unknown; provide --m for an existing group")
    return atomic_write(path, json.dumps(cfg := {"m": args.m, "failure_reward": getattr(args, "failure_reward", None) or 0.0}) + "\n") or cfg
def sample(args, case, adapter):
    _plan_group(args, args.case, case, args.snapshot, args.model_ref)
    _run_queue(args.ctx, args.queue, args.run_id, close_groups=False)
    episodes, _, ready = _episodes(args.data_root, args.run_id, args.snapshot, args.group_id, adapter, args.m)
    if not ready or all(r["status"] == "infra_failure" for r in episodes):
        raise RuntimeError("episode group is incomplete" if not ready else "all group paths are infrastructure failures")
    return [{k: v for k, v in r.items() if k != "features_by_canonical_id"} for r in episodes]
def close(args, case, adapter):
    episodes, files, ready = _episodes(args.data_root, args.run_id, args.snapshot, args.group_id, adapter, (cfg := _group_config(args))["m"])
    if not ready or all(ep["status"] == "infra_failure" for ep in episodes):
        return {"status": "pending", "reason": "group records or infrastructure retry incomplete"} if not ready else {"status": "all_infra"}
    folder = args.data_root / "snapshots" / args.snapshot
    history, state, gp = _read(folder / "visible/history.json")["observations"], _read(folder / "visible/state.json"), _read(folder / "private/gp.json")
    snap = {"data_root": args.data_root, "run_id": args.run_id, "snapshot_id": args.snapshot, "group_id": args.group_id, "selector_config": case.bo["selector"], "y_std": gp.get("target_scale"), "failure_reward": cfg["failure_reward"], "scorer": adapter.scorer.descriptor(case.images["scorer"])}
    select = lambda ids: [c.canonical_key for c in adapter.select([files[i] for i in ids], history, round_idx=state["round"])] if ids else []
    def evaluate(cid):
        pub, priv = adapter.evaluate(files[cid])
        return {"candidate_id": cid, "candidate": _read(files[cid]), "round": state["round"], **pub, "private_receipt": priv, **({"utility": (1 if case.direction == "maximize" else -1) * float(pub["metrics"][case.metric])} if pub["status"] == "succeeded" else {})}
    ctx = getattr(args, "ctx", None)
    group_prefix = _gdir(args).relative_to(args.data_root).as_posix()
    def on_update(current):
        if ctx is not None and getattr(ctx, "storage", None) is not None:
            ctx.storage.write_bytes(f"{group_prefix}/close.json", (json.dumps(asdict(current), ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    try:
        res = close_group(
            snap,
            episodes,
            select=select,
            evaluate=evaluate,
            k=case.bo["selector"]["k"],
            remaining=state["remaining_evaluations"],
            max_workers=max(1, int(getattr(args, "scorer_parallel", 1))),
            on_update=on_update if ctx is not None else None,
            defer_dispatch_mark=True,
        )
    except ScorerInfraError:
        if ctx is not None:
            _sync_group(args)
        raise
    if ctx is not None:
        _sync_group(args, res)
    return {"status": res.status, "C_t": res.C_t, "X_t": res.X_t, "receipt_statuses": {k: v["status"] for k, v in res.receipts.items()}}
def reward(args, case, adapter):
    snap, cfg = {**_snapshot_info(args.data_root, args.snapshot, args.group_id, case), "failure_reward": (c := _group_config(args))["failure_reward"]}, c
    episodes, _, ready = _episodes(args.data_root, args.run_id, args.snapshot, args.group_id, adapter, cfg["m"])
    if not ready and args.type != "qei_single":
        rewards = [Reward(ep["episode_id"], ep["rollout_id"], args.snapshot, args.group_id, k := _stored(args.type), None, "pending", args.n_mc if k == "qei_marginal" else 0, args.seed if k == "qei_marginal" else 0, snap["utility"], snap["incumbent"]["I_t"], snap["gp"].get("target_scale")) for ep in episodes if ep["status"] != "infra_failure"]
    elif ready and all(ep["status"] == "infra_failure" for ep in episodes):
        raise ValueError("all group paths are infrastructure failures")
    elif args.type in ("qei_single", "qei_marginal"):
        rewards = [x for ep in episodes if (x := reward_single(snap, ep, n_mc=args.n_mc, seed=args.seed)) is not None] if args.type == "qei_single" else reward_marginal(snap, episodes, n_mc=args.n_mc, seed=args.seed)
    else:
        if (inc := snap["incumbent"]["I_t"]) is None:
            raise ValueError("measured reward requires a prior incumbent; r0 is warm-up only")
        res = GroupClose(**_read(cp)) if (cp := _gdir(args) / "close.json").exists() else GroupClose(args.run_id, args.snapshot, args.group_id, [], [], case.bo["selector"], failure_reward=cfg["failure_reward"], y_std=snap["gp"].get("target_scale"))
        rewards = reward_measured(episodes, res, utility=case.reward["utility"], incumbent=inc)
        res.status == "complete" and check_conservation(rewards, res)
    (path := _gdir(args) / "rewards.jsonl").parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = {**{(r["episode_id"], r["type"]): r for r in _lines(path)}, **{(x.episode_id, x.type): {**asdict(x), "failure_reward": cfg["failure_reward"]} for x in rewards}}
        atomic_write(path, _jsonl(rows.values()))
        getattr(args, "ctx", None) and _sync_group(args)
    return [asdict(item) for item in rewards]
def _sync_group(args, close_result=None):
    from ldm_rl.gateway import assert_no_gateway_credential
    from ldm_rl.index.schema import columns
    cfg = _read((folder := _gdir(args)) / "group.json")
    for task_row in cfg.get("tasks") or ():
        if isinstance(task_row, dict):
            ep = ((task_row.get("payload") or {}).get("spec") or {}).get("endpoint")
            if isinstance(ep, dict):
                for field in ("gateway_url", "url"):
                    assert_no_gateway_credential(ep.get(field), label=f"{folder / 'group.json'}:endpoint.{field}")
    args.ctx.storage.put_tree(folder.relative_to(args.data_root).as_posix(), folder, plain=("group.json", "close.json", "rewards.jsonl"))
    row = {"run_id": args.run_id, "snapshot_id": args.snapshot, "group_id": args.group_id, "case_id": args.snapshot.split("/")[0], "m": cfg["m"], "failure_reward": cfg["failure_reward"]}
    if close_result is not None:
        from ldm_rl.index.rebuild import group_close_fields
        row.update(group_close_fields(asdict(close_result)))
    args.ctx.index.upsert("groups", [row])
    allowed = columns("rewards")
    args.ctx.index.upsert("rewards", [{k: v for k, v in {"run_id": args.run_id, **r}.items() if k in allowed} for r in _lines(folder / "rewards.jsonl")])
def collect_rewards(data_root, run_id, storage=None):
    root, output, pre = Path(data_root), Path(data_root) / "rewards" / f"{run_id}.jsonl", f"groups/{run_id}/"
    rows = [r for p in sorted((root / "groups" / run_id).rglob("rewards.jsonl")) for r in _lines(p)] if storage is None else [json.loads(ln) for k in storage.list(pre) if k.startswith(pre) and k.endswith("/rewards.jsonl") for ln in storage.read_bytes(k).decode().splitlines() if ln.strip()]
    atomic_write(output, _jsonl(rows))
    storage is not None and storage.write_bytes(f"rewards/{run_id}.jsonl", output.read_bytes())
    return {"path": str(output), "rows": len(rows)}
def next_snapshot(args, case, adapter):
    src, closed = args.data_root / "snapshots" / args.from_snapshot, _read(_gdir(args, args.from_snapshot) / "close.json")
    if closed["status"] != "complete":
        raise ValueError("cannot advance while the group has unresolved receipts")
    state, new_rec = _read(src / "visible/state.json"), list(closed["receipts"].values())
    snap_id = str(Path(case.case_id) / f"{args.run_id}--{args.group_id}" / f"r{state['round'] + 1}")
    make_snapshot(adapter, _read(src / "visible/history.json")["observations"] + new_rec, state["round"] + 1, state["rounds_total"], args.data_root / "snapshots" / snap_id, private_receipts=_lines(src / "private/receipts.jsonl") + new_rec, parent_snapshot_id=args.from_snapshot, ctx=args.ctx)
    return {"snapshot_id": snap_id, "meta": _read(args.data_root / "snapshots" / snap_id / "meta.json")}
def rebuild_tasks(ctx, queue, run_id):
    from ldm_rl.gateway import assert_no_gateway_credential
    from ldm_rl.index import Task, rebuild_queue
    tasks, done_closes = [Task(**json.loads(ctx.storage.read_bytes(k))) for k in ctx.storage.list("campaigns/") if len(p := Path(k).parts) == 4 and p[2] == run_id and p[3] == "task.json"], []
    for k in ctx.storage.list(pre := f"groups/{run_id}/"):
        if not k.startswith(pre) or not k.endswith("/group.json") or "tasks" not in (plan := json.loads(ctx.storage.read_bytes(k))):
            continue
        for r in plan["tasks"]:
            ep = ((r.get("payload") or {}).get("spec") or {}).get("endpoint") if isinstance(r, dict) else None
            if isinstance(ep, dict):
                for field in ("gateway_url", "url"):
                    assert_no_gateway_credential(ep.get(field), label=f"{k}:endpoint.{field}")
        tasks.extend(Task(**r) for r in plan["tasks"])
        p, base = plan["close_payload"], k.removesuffix("group.json")
        req = {_stored(x) for x in p.get("reward_types", [])}
        if ctx.storage.exists(base + "close.json") and (not req or ctx.storage.exists(base + "rewards.jsonl")):
            rws = [json.loads(ln) for ln in ctx.storage.read_bytes(base + "rewards.jsonl").decode().splitlines() if ln.strip()] if req else []
            if json.loads(ctx.storage.read_bytes(base + "close.json")).get("status") == "complete" and req <= {r["type"] for r in rws if r.get("status") != "pending"}:
                done_closes.append(Task(f"close:{run_id}/{p['snapshot']}/{p['group_id']}", "close", run_id, None, p, state="done", result={"status": "complete", "failure": None}))
        folder = (ctx.data_root / k).parent
        if not (folder / "group.json").exists():
            ctx.storage.get_tree(k.removesuffix("/group.json"), folder)
        tasks.extend(Task(rid, "episode", run_id, init["provider"], {**init["payload"], "spec": {**init["payload"]["spec"], "attempt": 1}}, attempt=1) for init in plan["tasks"] if ctx.storage.exists(f"episodes/{(rid := init['task_id'].rsplit('-a', 1)[0] + '-a1').removeprefix('episode:')}/record.json"))
    ctx.index.delete("tasks", {"run_id": run_id})
    rebuilt = rebuild_queue(ctx.storage, queue, run_id, tasks)
    return queue.put(done_closes) or (rebuilt + done_closes)
def _build_parser():
    sub = (parser := argparse.ArgumentParser(description=__doc__)).add_subparsers(dest="command", required=True)
    add = lambda p, *specs: (p.add_argument("--deploy", type=Path, required=True), [p.add_argument(f, **kw) for f, kw in specs])
    common = (("--group-id", dict(default="g0")), ("--seed", dict(type=int, default=0)), ("--n-mc", dict(type=int, default=2048)), ("--scorer-parallel", dict(type=int, default=4)))
    add(sub.add_parser("pipeline"), *common, ("--cases", dict(type=Path, nargs="*", default=[])), ("--cases-file", dict(type=Path, action="append", default=[])), ("--sampling", dict(choices=("tts", "sequential"), required=True)), ("--teacher", dict(required=True)), ("--student", dict(required=True)), ("--student-rounds", dict(type=int, default=1)), ("--reward", dict(choices=_REWARDS, required=True)), ("--gpus", dict(default="")), ("--from-stage", dict(choices=_STAGES, default="campaign")), ("--through-stage", dict(choices=_STAGES, default="train")), ("--train-cmd", {}), ("--run-id", dict(default="pipeline")), ("--m", dict(type=int, default=2)), ("--profile", dict(type=Path, default=PROFILE_DIR)), ("--failure-reward", dict(type=float, default=0.0)), ("--capture-store-path", {}))
    add(sub.add_parser("campaign"), ("--case", dict(type=Path, required=True)), ("--teacher", dict(required=True)), ("--run-id", dict(required=True)), ("--seed", dict(type=int, default=0)))
    [add(sub.add_parser(n), ("--run-dir", dict(type=Path, required=True)), ("--output", dict(type=Path, required=True))) for n in ("export-tree", "export-snapshots")]
    add(sub.add_parser("rebuild-calls"), ("episodes_root", dict(type=Path)))
    add(sub.add_parser("sandbox").add_subparsers(dest="action", required=True).add_parser("reap"), ("--all-hosts", dict(action="store_true")))
    for n, acts in (("index", ("rebuild", "export")), ("queue", ("rebuild",)), ("rewards", ("collect",))):
        asub = sub.add_parser(n).add_subparsers(dest="action", required=True)
        [add(asub.add_parser(a), *(("--table", dict(required=True, choices=("snapshots", "episodes", "groups", "rewards", "campaigns"))), ("--output", dict(type=Path))) if a == "export" else (("--run-id", dict(required=True)),)) for a in acts]
    [add(sub.add_parser(n), *common, ("--case", dict(type=Path, required=True)), ("--run-id", dict(required=True)), ("--from-snapshot" if n == "next-snapshot" else "--snapshot", dict(required=True)), ("--m", dict(type=int, default=2 if n == "sample" else None)), ("--failure-reward", dict(type=float, default=0.0 if n == "sample" else None)), *(("--model-ref", dict(required=True)), ("--profile", dict(type=Path, default=PROFILE_DIR)), ("--capture-store-path", {}), ("--reward", dict(choices=_REWARDS, default="all"))) if n == "sample" else (), *(("--type", dict(choices=("qei_single", "qei_marginal", "measured"), required=True)),) if n == "reward" else ()) for n in ("sample", "close", "reward", "next-snapshot")]
    return parser
def main(argv=None):
    from ldm_rl.index import rebuild_index
    from ldm_rl.providers import resolve
    from ldm_rl.scheduler.runtime import open_deployment
    args = (parser := _build_parser()).parse_args(argv)
    if (getattr(args, "m", None) is not None and args.m < 1) or getattr(args, "student_rounds", 1) < 1 or getattr(args, "scorer_parallel", 1) < 1:
        parser.error("m, student-rounds and scorer-parallel must be positive")
    if args.command == "sandbox":
        from ldm_rl.providers import load_deploy
        from ldm_rl.scheduler.backend import reap_sandboxes
        return print(json.dumps({"killed": (killed := reap_sandboxes(load_deploy(args.deploy), all_hosts=args.all_hosts)), "count": len(killed)})) or 0
    args.ctx, args.queue = open_deployment(args.deploy)
    try:
        args.data_root, rc = args.ctx.data_root, 0
        if args.command == "pipeline":
            return pipeline(args)
        if args.command == "index":
            if args.action == "export":
                text = _jsonl(args.ctx.index.query(args.table))
                return ((args.output.parent.mkdir(parents=True, exist_ok=True), args.output.write_text(text, encoding="utf-8")) if args.output else print(text, end="")) and 0 or 0
            [args.ctx.index.delete(t, {"run_id": args.run_id}) for t in ("episodes", "groups", "rewards", "campaigns")]
            [args.ctx.index.delete("snapshots", {"snapshot_id": r["snapshot_id"]}) for r in args.ctx.index.query("snapshots")]
            res = rebuild_index(args.ctx.storage, args.ctx.index, args.run_id)
        elif args.command in ("queue", "rewards"):
            res = {"tasks": len(rebuild_tasks(args.ctx, args.queue, args.run_id))} if args.command == "queue" else collect_rewards(args.data_root, args.run_id, args.ctx.storage)
        elif args.command == "campaign":
            _plan_campaign(args, cp := _resolve_case_arg(args.case), case := load_case(cp))
            _run_queue(args.ctx, args.queue, args.run_id, close_groups=False)
            res = {"run_dir": str(args.data_root / "campaigns" / case.case_id / args.run_id)}
        elif args.command in ("export-tree", "export-snapshots"):
            res = export_tts_tree(args.run_dir, args.output, data_root=args.data_root, ctx=args.ctx) if args.command == "export-tree" else export_snapshots(args.run_dir, args.output, ctx=args.ctx)
        elif args.command == "rebuild-calls":
            from ldm_rl.gateway import assert_no_gateway_credential
            rps = [p for p in args.episodes_root.resolve().rglob("record.json") if not any(".interrupted-" in part for part in p.parts)]
            for rp in rps:
                folder, rec, spec = rp.parent, _read(rp), _read(rp.parent / "spec.json")
                if isinstance(spec.get("endpoint"), dict):
                    ep = spec["endpoint"]
                    for field in ("gateway_url", "url"):
                        assert_no_gateway_credential(ep.get(field), label=f"{rp.parent / 'spec.json'}:endpoint.{field}")
                prov, model = resolve(args.ctx.providers, f"{spec['endpoint']['provider']}/{spec['endpoint']['model']}")
                entries, rows, outcomes = _call_rows(folder / "raw/proxy", rec["episode_id"], spec.get("rollout_id"), prov, model, args.data_root)
                if "replay_error" in outcomes.values():
                    raise RuntimeError(f"cannot rebuild calls for {rec['episode_id']}: replay_error in proxy capture")
                expected = (rec.get("usage") or {}).get("calls")
                if expected is not None and len(entries) < expected:
                    raise RuntimeError(f"cannot rebuild calls for {rec['episode_id']}: expected {expected} proxy entries, found {len(entries)}")
                (folder / "calls.jsonl").write_text(_jsonl(rows))
                args.ctx.storage.put_tree(folder.relative_to(args.data_root).as_posix(), folder, plain=("spec.json", "record.json", "calls.jsonl"))
            res = {"episodes": len(rps)}
        else:
            args.case = _resolve_case_arg(args.case)
            case = load_case(args.case, m=args.m or 4)
            res = {"sample": sample, "close": close, "reward": reward, "next-snapshot": next_snapshot}[args.command](args, case, _close_adapter(case, args.ctx) if args.command == "close" else CaseAdapter(case))
            rc = int((args.command == "close" and res["status"] != "complete") or (args.command == "reward" and any(r["status"] == "pending" for r in res)))
        return print(json.dumps(res, ensure_ascii=False, default=str)) or rc
    finally:
        cleanup_err = None
        for pool_attr in ("warm_scorer_pool", "standby_pool", "resident_scorer_pool"):
            pool = getattr(args.ctx, pool_attr, None)
            if pool is not None and callable(getattr(pool, "close", None)):
                try:
                    pool.close()
                except Exception as exc:
                    print(f"warning: failed to close {pool_attr}: {exc}", file=sys.stderr)
                    if pool_attr == "resident_scorer_pool" and cleanup_err is None:
                        cleanup_err = exc
        if cleanup_err is not None and sys.exc_info()[1] is None:
            raise cleanup_err
if __name__ == "__main__":
    raise SystemExit(main())
