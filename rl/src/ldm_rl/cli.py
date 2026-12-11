"""Episode sampling, group closure, rewards and snapshot continuation."""

import argparse
import fcntl
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from ldm_rl.cases.adapter import CaseAdapter
from ldm_rl.cases.config import load_case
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


def _run_queue(ctx, queue, run_id, *, close_groups=True):
    from ldm_rl.scheduler.planning import reconcile_groups
    from ldm_rl.scheduler.runtime import scheduler

    scheduler(ctx, queue).run(run_id, lambda: reconcile_groups(ctx, queue, run_id, close_groups=close_groups),
                              allow_close=close_groups)
    failures = [task for task in queue.list(run_id) if task.state == "failed"
                and (close_groups or task.kind != "close")]
    if failures:
        raise RuntimeError(f"task failed: {failures[0].task_id}: {failures[0].result}")


def _plan_group(args, case_path, case, snapshot, model_ref, group_id=None):
    from ldm_rl.scheduler.planning import save_group

    group_id = group_id or args.group_id
    adapter = CaseAdapter(case)
    folder = args.data_root / "snapshots" / snapshot
    if not (folder / "meta.json").exists() and args.ctx.storage.exists(f"snapshots/{snapshot}/meta.json"):
        args.ctx.storage.get_tree(f"snapshots/{snapshot}", folder)
    prefix = f"episodes/{args.run_id}/{snapshot}/{group_id}/"
    for key in args.ctx.storage.list(prefix):
        if key.startswith(prefix) and key.endswith("/record.json") and not (args.data_root / key).exists():
            args.ctx.storage.get_tree(key.removesuffix("/record.json"), (args.data_root / key).parent)
    if not (folder / "meta.json").exists():
        if folder.name != "r0":
            raise ValueError(f"snapshot does not exist: {snapshot}")
        make_snapshot(adapter, [], 0, case.campaign["rounds"], folder, ctx=args.ctx)
    meta = _read(folder / "meta.json")
    remaining = meta.get("remaining_evaluations")
    if remaining is None and (folder / "visible/state.json").is_file():
        remaining = _read(folder / "visible/state.json").get("remaining_evaluations")
    if remaining is not None and hasattr(case, "bo") and remaining < case.bo["selector"]["k"]:
        raise ValueError(f"snapshot has insufficient remaining evaluations: {snapshot}")
    types = () if group_id == "warmup" else (("qei_single", "qei_marginal", "measured")
                                               if args.reward == "all" else (args.reward,))
    return save_group(args.ctx, args.queue, case_path=case_path, case=case, run_id=args.run_id,
                      snapshot=snapshot, group_id=group_id, model_ref=model_ref, m=args.m, seed=args.seed,
                      profile=args.profile, failure_reward=args.failure_reward, reward_types=list(types),
                      n_mc=args.n_mc, scorer_parallel=args.scorer_parallel,
                      capture_store_path=getattr(args, "capture_store_path", None))


def _eligible(ctx, case, source):
    return [row["snapshot_id"] for row in ctx.index.query("snapshots", {"case_id": case.case_id})
            if row["snapshot_id"].startswith(f"{case.case_id}/{source}/") and row["gp_available"]
            and row["remaining_evaluations"] >= case.bo["selector"]["k"]]


def _plan_campaign(args, path, case):
    from ldm_rl.index import Task
    from ldm_rl.providers import resolve
    from ldm_rl.scheduler.paths import plan_path

    provider, _ = resolve(args.ctx.providers, args.teacher)
    run_dir = args.data_root / "campaigns" / case.case_id / args.run_id
    task = Task(f"campaign:{case.case_id}/{args.run_id}", "campaign", args.run_id, provider.id,
                {"case": plan_path(path), "run_dir": str(run_dir), "teacher": args.teacher,
                 "seed": args.seed, "leaves": case.campaign.get("leaves", 1), "rounds": case.campaign["rounds"]})
    run_dir.mkdir(parents=True, exist_ok=True)
    key = f"campaigns/{case.case_id}/{args.run_id}/task.json"
    plan_file = run_dir / "task.json"
    with (run_dir / ".plan.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not plan_file.exists() and args.ctx.storage.exists(key):
            plan_file.write_bytes(args.ctx.storage.read_bytes(key))
        if plan_file.exists():
            previous = json.loads(plan_file.read_text())
            if previous["payload"] != task.payload:
                raise ValueError(f"campaign configuration differs from existing plan: {task.task_id}")
            if not args.ctx.storage.exists(key):
                args.ctx.storage.write_bytes(key, plan_file.read_bytes())
        else:
            plan = json.dumps(asdict(task), ensure_ascii=False).encode() + b"\n"
            temporary = plan_file.with_suffix(".tmp")
            temporary.write_bytes(plan)
            temporary.replace(plan_file)
            args.ctx.storage.write_bytes(key, plan)
    args.queue.put([task])


def _ensure_campaign_dir(ctx, run_dir):
    run_dir = Path(run_dir)
    if (run_dir / "run.json").exists() or (run_dir / "checkpoint.json").exists():
        return
    try:
        prefix = run_dir.resolve().relative_to(ctx.data_root.resolve()).as_posix()
    except ValueError:
        return
    if ctx.storage.exists(prefix + "/run.json") or ctx.storage.exists(prefix + "/checkpoint.json"):
        ctx.storage.get_tree(prefix, run_dir)


def _close_adapter(case, ctx):
    from ldm_rl.scheduler.backend import CompositeBackend, build_backend

    backend = build_backend(ctx.deploy)
    while isinstance(backend, CompositeBackend):
        backend = backend.by_kind.get("close")
    execution = getattr(backend, "execution", Execution())
    return CaseAdapter(case, scorer=build_scorer_runner(execution, ctx.deploy))


def pipeline(args):
    stages = ("campaign", "export", "sample", "reward", "train")
    start, end = stages.index(args.from_stage), stages.index(args.through_stage)
    if start > end:
        raise ValueError("--from-stage must not follow --through-stage")
    enabled = lambda stage: start <= stages.index(stage) <= end
    args.data_root = args.ctx.data_root
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    cases = [(path, load_case(path, m=args.m)) for path in args.cases]
    if args.sampling == "tts" and enabled("campaign"):
        for path, case in cases:
            _plan_campaign(args, path, case)
        _run_queue(args.ctx, args.queue, args.run_id, close_groups=False)
    if args.sampling == "tts" and enabled("export"):
        for _, case in cases:
            run_dir = args.data_root / "campaigns" / case.case_id / args.run_id
            _ensure_campaign_dir(args.ctx, run_dir)
            export_tts_tree(run_dir, args.data_root / "tts_export" / case.case_id / args.run_id,
                            data_root=args.data_root, ctx=args.ctx)
            export_snapshots(run_dir, args.data_root, ctx=args.ctx)
    results = {}
    for path, case in cases:
        source = args.run_id if args.sampling == "tts" else f"{args.run_id}--warmup"
        snapshots = _eligible(args.ctx, case, source)
        if args.sampling == "sequential" and not snapshots and enabled("sample"):
            initial = f"{case.case_id}/{args.run_id}/r0"
            _plan_group(args, path, case, initial, args.teacher, "warmup")
            _run_queue(args.ctx, args.queue, args.run_id, close_groups=False)
            opts = SimpleNamespace(**{**vars(args), "snapshot": initial, "group_id": "warmup"})
            if close(opts, case, _close_adapter(case, args.ctx))["status"] != "complete":
                raise RuntimeError(f"warm-up group unresolved: {initial}")
            advanced = next_snapshot(SimpleNamespace(**{**vars(opts), "from_snapshot": initial}), case,
                                     CaseAdapter(case))
            if (advanced["meta"].get("gp_available")
                    and advanced["meta"].get("remaining_evaluations", 0) >= case.bo["selector"]["k"]):
                snapshots = [advanced["snapshot_id"]]
        if end >= stages.index("sample") and start <= stages.index("train") and not snapshots:
            raise ValueError(f"no eligible snapshots for {case.case_id}")
        results[case.case_id] = list(snapshots)
    rounds = args.student_rounds if args.sampling == "sequential" else 1
    all_snapshots = {case_id: [] for case_id in results}
    for round_index in range(rounds):
        for case_id, snapshots in results.items():
            all_snapshots[case_id].extend(snapshot for snapshot in snapshots if snapshot not in all_snapshots[case_id])
        if enabled("sample") or enabled("reward"):
            for path, case in cases:
                for snapshot in results[case.case_id]:
                    _plan_group(args, path, case, snapshot, args.student)
                    if not enabled("sample"):
                        _, _, ready = _episodes(args.data_root, args.run_id, snapshot, args.group_id,
                                                CaseAdapter(case), args.m)
                        if not ready:
                            raise ValueError(f"sampling is incomplete: {snapshot}")
            should_close = enabled("reward") or (args.sampling == "sequential" and round_index + 1 < rounds)
            _run_queue(args.ctx, args.queue, args.run_id, close_groups=should_close)
            for _, case in cases:
                for snapshot in results[case.case_id]:
                    rows = args.ctx.index.query("groups", {"run_id": args.run_id, "snapshot_id": snapshot,
                                                           "group_id": args.group_id})
                    if rows and rows[0]["state"] == "all_infra":
                        raise RuntimeError(f"all paths are infrastructure failures: {snapshot}")
                    if enabled("reward"):
                        types = ("qei_single", "qei_marginal", "measured") if args.reward == "all" else (args.reward,)
                        reward_file = args.data_root / "groups" / args.run_id / snapshot / args.group_id / "rewards.jsonl"
                        episodes, _, _ = _episodes(args.data_root, args.run_id, snapshot, args.group_id,
                                                    CaseAdapter(case), args.m)
                        expected = {episode["episode_id"] for episode in episodes if episode["status"] != "infra_failure"}
                        existing = {(row["episode_id"], row["type"]): row for row in _lines(reward_file)
                                    if row["status"] != "pending"}
                        for kind in types:
                            stored_kind = "measured_attribution" if kind == "measured" else kind
                            if all((episode, stored_kind) in existing and
                                   (kind == "measured" or (existing[(episode, stored_kind)]["n_mc"] == args.n_mc
                                    and existing[(episode, stored_kind)]["seed"] == args.seed)) for episode in expected):
                                continue
                            opts = SimpleNamespace(**{**vars(args), "snapshot": snapshot, "type": kind})
                            if any(row["status"] == "pending" for row in reward(opts, case, CaseAdapter(case))):
                                raise RuntimeError(f"group is pending: {snapshot}")
        if args.sampling == "sequential" and round_index + 1 < rounds:
            for _, case in cases:
                advanced = []
                for snapshot in results[case.case_id]:
                    opts = SimpleNamespace(**{**vars(args), "from_snapshot": snapshot})
                    item = next_snapshot(opts, case, CaseAdapter(case))
                    if item["meta"].get("gp_available") and item["meta"].get("remaining_evaluations", 0) >= case.bo["selector"]["k"]:
                        advanced.append(item["snapshot_id"])
                results[case.case_id] = advanced
    results = all_snapshots
    if enabled("train"):
        if not args.train_cmd:
            raise ValueError("train stage requires --train-cmd")
        collect_rewards(args.data_root, args.run_id, storage=args.ctx.storage)
        rows = _lines(args.data_root / "rewards" / f"{args.run_id}.jsonl")
        kinds = ("qei_single", "qei_marginal", "measured_attribution") if args.reward == "all" else (
            "measured_attribution" if args.reward == "measured" else args.reward,)
        for _, case in cases:
            if not results[case.case_id]:
                raise ValueError("no eligible training snapshots")
            for snapshot in results[case.case_id]:
                episodes, _, ready = _episodes(args.data_root, args.run_id, snapshot, args.group_id,
                                                CaseAdapter(case), args.m)
                expected = {ep["episode_id"] for ep in episodes if ep["status"] != "infra_failure"}
                terminal = {(row["episode_id"], row["type"]) for row in rows if row["snapshot_id"] == snapshot
                            and row["group_id"] == args.group_id and row["status"] != "pending"}
                if not ready or not expected or any((episode, kind) not in terminal for episode in expected for kind in kinds):
                    raise ValueError(f"training group incomplete: {snapshot}")
        env = {**os.environ, "LDM_RL_DATA_ROOT": str(args.data_root), "LDM_RL_RUN_ID": args.run_id,
               "LDM_RL_REWARDS": str(args.data_root / "rewards" / f"{args.run_id}.jsonl"),
               "LDM_RL_EPISODES": str(args.data_root / "episodes" / args.run_id),
               "LDM_RL_SNAPSHOTS": json.dumps(results, ensure_ascii=False)}
        result = subprocess.run(args.train_cmd, shell=True, env=env, check=False)
        if result.returncode:
            return result.returncode
    print(json.dumps(results, ensure_ascii=False))
    return 0


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []



def _episodes(data_root, run_id, snapshot_id, group_id, adapter, m):
    group = data_root / "episodes" / run_id / snapshot_id / group_id
    by_path = {}
    for path in group.glob("p*-a*/record.json"):
        spec = _read(path.parent / "spec.json")
        index, attempt = spec["path_idx"], spec["attempt"]
        if index not in by_path or attempt > by_path[index][0]:
            by_path[index] = (attempt, path, spec)
    episodes, files = [], {}
    ready = set(by_path) == set(range(m))
    for _, path, spec in (by_path[index] for index in sorted(by_path)):
        record = _read(path)
        if record["status"] == "infra_failure" and spec["attempt"] == 0 and record["failure"] in ("env_error", "provider_error", "throttled"):
            ready = False
        record["rollout_id"] = spec.get("rollout_id")
        features = {}
        submission_dir = path.parent / "raw/agent/submission"
        submission_file = submission_dir / "submission.json"
        if record.get("status") == "ok" and submission_file.is_file():
            for admission, item in zip(record["admission"], _read(submission_file), strict=True):
                candidate_id = admission["canonical_id"]
                if candidate_id is not None and not admission.get("reason"):
                    files.setdefault(candidate_id, submission_dir / item["file"])
                    features[candidate_id] = adapter.encode([files[candidate_id]])[0].tolist()
        record["features_by_canonical_id"] = features
        episodes.append(record)
    if not episodes:
        raise ValueError(f"no completed episode records in {group}")
    return episodes, files, ready


def _group_config(args):
    path = args.data_root / "groups" / args.run_id / args.snapshot / args.group_id / "group.json"
    if path.exists():
        config = _read(path)
        if getattr(args, "m", None) is not None and args.m != config["m"]:
            raise ValueError(f"group size differs from recorded m={config['m']}")
        failure_reward = getattr(args, "failure_reward", None)
        if failure_reward is not None and failure_reward != config["failure_reward"]:
            raise ValueError("failure reward differs from the recorded group configuration")
        return config
    if getattr(args, "m", None) is None:
        raise ValueError("group size unknown; provide --m for an existing group")
    config = {"m": args.m, "failure_reward": getattr(args, "failure_reward", None) or 0.0}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(config) + "\n", encoding="utf-8")
    temporary.replace(path)
    return config


def _snapshot_info(root, snapshot_id, group_id, case):
    folder = root / "snapshots" / snapshot_id
    return {
        "snapshot_id": snapshot_id, "group_id": group_id,
        "gp": _read(folder / "private/gp.json"), "incumbent": _read(folder / "private/incumbent.json"),
        "utility": case.reward["utility"],
    }


def sample(args, case, adapter):
    _plan_group(args, args.case, case, args.snapshot, args.model_ref)
    _run_queue(args.ctx, args.queue, args.run_id, close_groups=False)
    episodes, _, ready = _episodes(args.data_root, args.run_id, args.snapshot, args.group_id, adapter, args.m)
    if not ready:
        raise RuntimeError("episode group is incomplete")
    if all(record["status"] == "infra_failure" for record in episodes):
        raise RuntimeError("all group paths are infrastructure failures")
    for record in episodes:
        record.pop("features_by_canonical_id", None)
    return episodes


def close(args, case, adapter):
    config = _group_config(args)
    episodes, files, ready = _episodes(args.data_root, args.run_id, args.snapshot, args.group_id, adapter, config["m"])
    if not ready:
        return {"status": "pending", "reason": "group records or infrastructure retry incomplete"}
    if all(ep["status"] == "infra_failure" for ep in episodes):
        return {"status": "all_infra"}
    folder = args.data_root / "snapshots" / args.snapshot
    history = _read(folder / "visible/history.json")["observations"]
    state = _read(folder / "visible/state.json")
    gp = _read(folder / "private/gp.json")
    snapshot = {"data_root": args.data_root, "run_id": args.run_id, "snapshot_id": args.snapshot,
                "group_id": args.group_id, "selector_config": case.bo["selector"],
                "y_std": gp.get("target_scale"), "failure_reward": config["failure_reward"],
                "scorer": adapter.scorer.descriptor(case.images["scorer"])}

    selected = []
    def select(ids):
        if ids:
            selected.extend(candidate.canonical_key for candidate in adapter.select(
                [files[candidate_id] for candidate_id in ids], history, round_idx=state["round"]
            ))
        return selected

    def evaluate(candidate_id):
        public, private = adapter.evaluate(files[candidate_id])
        receipt = {"candidate_id": candidate_id, "candidate": json.loads(files[candidate_id].read_text()),
                   "round": state["round"], **public, "private_receipt": private}
        if public["status"] == "succeeded":
            sign = 1 if case.direction == "maximize" else -1
            receipt["utility"] = sign * float(public["metrics"][case.metric])
        return receipt

    def run_close(evaluator):
        return close_group(snapshot, episodes, select=select, evaluate=evaluator,
                           k=case.bo["selector"]["k"], remaining=state["remaining_evaluations"])

    try:
        if args.scorer_parallel == 1:
            result = run_close(evaluate)
        else:
            futures = {}
            with ThreadPoolExecutor(max_workers=args.scorer_parallel) as pool:
                def evaluate_concurrently(candidate_id):
                    if not futures and selected:
                        futures.update({candidate: pool.submit(evaluate, candidate) for candidate in selected})
                    if candidate_id not in futures:
                        futures[candidate_id] = pool.submit(evaluate, candidate_id)
                    return futures[candidate_id].result()

                result = run_close(evaluate_concurrently)
    except ScorerInfraError:
        if getattr(args, "ctx", None):
            _sync_group(args)
        raise
    if getattr(args, "ctx", None):
        _sync_group(args, result)
    return {"status": result.status, "C_t": result.C_t, "X_t": result.X_t,
            "receipt_statuses": {key: value["status"] for key, value in result.receipts.items()}}


def reward(args, case, adapter):
    snapshot = _snapshot_info(args.data_root, args.snapshot, args.group_id, case)
    config = _group_config(args)
    snapshot["failure_reward"] = config["failure_reward"]
    episodes, _, ready = _episodes(args.data_root, args.run_id, args.snapshot, args.group_id, adapter, config["m"])
    if not ready and args.type != "qei_single":
        kind = "measured_attribution" if args.type == "measured" else args.type
        rewards = [Reward(ep["episode_id"], ep["rollout_id"], args.snapshot, args.group_id, kind,
                          None, "pending", args.n_mc if kind == "qei_marginal" else 0,
                          args.seed if kind == "qei_marginal" else 0, snapshot["utility"],
                          snapshot["incumbent"]["I_t"], snapshot["gp"].get("target_scale"))
                   for ep in episodes if ep["status"] != "infra_failure"]
    elif ready and all(ep["status"] == "infra_failure" for ep in episodes):
        raise ValueError("all group paths are infrastructure failures")
    elif args.type == "qei_single":
        rewards = [reward_single(snapshot, ep, n_mc=args.n_mc, seed=args.seed) for ep in episodes]
        rewards = [item for item in rewards if item is not None]
    elif args.type == "qei_marginal":
        rewards = reward_marginal(snapshot, episodes, n_mc=args.n_mc, seed=args.seed)
    else:
        incumbent = snapshot["incumbent"]["I_t"]
        if incumbent is None:
            raise ValueError("measured reward requires a prior incumbent; r0 is warm-up only")
        path = args.data_root / "groups" / args.run_id / args.snapshot / args.group_id / "close.json"
        result = GroupClose(**_read(path)) if path.exists() else GroupClose(
            args.run_id, args.snapshot, args.group_id, [], [], case.bo["selector"],
            failure_reward=config["failure_reward"], y_std=snapshot["gp"].get("target_scale"))
        rewards = reward_measured(episodes, result, utility=case.reward["utility"], incumbent=incumbent)
        if result.status == "complete":
            check_conservation(rewards, result)
    path = args.data_root / "groups" / args.run_id / args.snapshot / args.group_id / "rewards.jsonl"
    key = lambda row: (row["episode_id"], row["type"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = {key(row): row for row in _lines(path)}
        for item in rewards:
            row = {**asdict(item), "failure_reward": config["failure_reward"]}
            rows[key(row)] = row
        temporary = path.with_suffix(".tmp")
        temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows.values()), encoding="utf-8")
        temporary.replace(path)
        if getattr(args, "ctx", None):
            _sync_group(args)
    return [asdict(item) for item in rewards]


def _sync_group(args, close_result=None):
    ctx = args.ctx
    folder = args.data_root / "groups" / args.run_id / args.snapshot / args.group_id
    prefix = folder.relative_to(args.data_root).as_posix()
    ctx.storage.put_tree(prefix, folder, plain=("group.json", "close.json", "rewards.jsonl"))
    config = _read(folder / "group.json")
    row = {"run_id": args.run_id, "snapshot_id": args.snapshot, "group_id": args.group_id,
           "case_id": args.snapshot.split("/")[0], "m": config["m"],
           "failure_reward": config["failure_reward"]}
    if close_result is not None:
        from ldm_rl.index.rebuild import group_close_fields

        row.update(group_close_fields(asdict(close_result)))
    ctx.index.upsert("groups", [row])
    from ldm_rl.index.schema import columns
    allowed = columns("rewards")
    ctx.index.upsert("rewards", [{key: value for key, value in {"run_id": args.run_id, **reward}.items()
                                  if key in allowed} for reward in _lines(folder / "rewards.jsonl")])


def collect_rewards(data_root, run_id, storage=None):
    """Rebuild the run-level training input from the per-group reward files."""
    root = Path(data_root)
    output = root / "rewards" / f"{run_id}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    found_group_files = False
    if storage is None:
        group_dir = root / "groups" / run_id
        group_files = sorted(group_dir.rglob("rewards.jsonl")) if group_dir.exists() else []
        found_group_files = bool(group_files)
        for path in group_files:
            rows.extend(_lines(path))
    else:
        prefix = f"groups/{run_id}/"
        group_keys = [key for key in storage.list(prefix)
                      if key.startswith(prefix) and key.endswith("/rewards.jsonl")]
        found_group_files = bool(group_keys)
        for key in group_keys:
            rows.extend(json.loads(line) for line in storage.read_bytes(key).decode().splitlines() if line.strip())
    if not found_group_files:
        legacy_key = f"rewards/{run_id}.jsonl"
        legacy_bytes = None
        if output.is_file() and output.stat().st_size > 0:
            legacy_bytes = output.read_bytes()
        elif storage is not None and hasattr(storage, "exists") and storage.exists(legacy_key):
            raw = storage.read_bytes(legacy_key)
            if raw.strip():
                legacy_bytes = raw
        if legacy_bytes is not None:
            legacy_rows = [json.loads(line) for line in legacy_bytes.decode("utf-8").splitlines() if line.strip()]
            if legacy_rows:
                if not output.is_file() or output.read_bytes() != legacy_bytes:
                    with tempfile.NamedTemporaryFile(mode="wb", dir=output.parent, delete=False) as stream:
                        temporary = Path(stream.name)
                        try:
                            stream.write(legacy_bytes)
                        except BaseException:
                            temporary.unlink(missing_ok=True)
                            raise
                    temporary.replace(output)
                if storage is not None and (not hasattr(storage, "exists") or not storage.exists(legacy_key)):
                    storage.write_bytes(legacy_key, legacy_bytes)
                return {"path": str(output), "rows": len(legacy_rows)}
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(output)
    if storage is not None:
        storage.write_bytes(f"rewards/{run_id}.jsonl", output.read_bytes())
    return {"path": str(output), "rows": len(rows)}


def next_snapshot(args, case, adapter):
    source = args.data_root / "snapshots" / args.from_snapshot
    state = _read(source / "visible/state.json")
    close_file = args.data_root / "groups" / args.run_id / args.from_snapshot / args.group_id / "close.json"
    closed = _read(close_file)
    if closed["status"] != "complete":
        raise ValueError("cannot advance while the group has unresolved receipts")
    new_receipts = list(closed["receipts"].values())
    history = _read(source / "visible/history.json")["observations"] + new_receipts
    private_receipts = _lines(source / "private/receipts.jsonl") + new_receipts
    next_round = state["round"] + 1
    rounds_total = state["rounds_total"]
    k = case.bo["selector"]["k"]
    remaining = max(0, (rounds_total - next_round) * k)
    if state.get("remaining_evaluations") is not None:
        remaining = min(remaining, max(0, int(state["remaining_evaluations"]) - len(closed.get("X_t", ()))))
    snapshot_id = str(Path(case.case_id) / f"{args.run_id}--{args.group_id}" / f"r{next_round}")
    out_dir = args.data_root / "snapshots" / snapshot_id
    make_snapshot(adapter, history, next_round, rounds_total, out_dir,
                  private_receipts=private_receipts, parent_snapshot_id=args.from_snapshot, ctx=args.ctx)
    meta_path = out_dir / "meta.json"
    meta = _read(meta_path)
    state_path = out_dir / "visible/state.json"
    changed = False
    if state_path.is_file():
        next_state = _read(state_path)
        if next_state.get("remaining_evaluations") != remaining:
            next_state["remaining_evaluations"] = remaining
            state_path.write_text(json.dumps(next_state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            changed = True
    if "remaining_evaluations" in meta and meta["remaining_evaluations"] != remaining:
        meta["remaining_evaluations"] = remaining
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        changed = True
    if changed:
        key = f"snapshots/{snapshot_id}"
        fields = ("case_id", "source_run", "round", "gp_available", "remaining_evaluations", "parent_snapshot_id")
        row = {"snapshot_id": snapshot_id, **{name: meta[name] for name in fields if name in meta}}
        plain = tuple(p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*") if p.is_file())
        if getattr(args, "ctx", None):
            args.ctx.storage.put_tree(key, out_dir, plain=plain)
            args.ctx.index.upsert("snapshots", [row])
        else:
            from ldm_rl.index import SqliteIndex
            from ldm_rl.storage import LocalStorage

            LocalStorage(args.data_root).put_tree(key, out_dir, plain=plain)
            SqliteIndex(args.data_root / "index/ldmrl.sqlite").upsert("snapshots", [row])
    return {"snapshot_id": snapshot_id, "meta": meta}


def rebuild_tasks(ctx, queue, run_id):
    from ldm_rl.index import Task, rebuild_queue

    tasks, completed_closes = [], []
    for key in ctx.storage.list("campaigns/"):
        parts = Path(key).parts
        if len(parts) == 4 and parts[2] == run_id and parts[3] == "task.json":
            tasks.append(Task(**json.loads(ctx.storage.read_bytes(key))))
    prefix = f"groups/{run_id}/"
    for key in ctx.storage.list(prefix):
        if not key.startswith(prefix) or not key.endswith("/group.json"):
            continue
        plan = json.loads(ctx.storage.read_bytes(key))
        if "tasks" not in plan:
            continue
        tasks.extend(Task(**row) for row in plan["tasks"])
        payload = plan["close_payload"]
        close_key = key.removesuffix("group.json") + "close.json"
        reward_key = key.removesuffix("group.json") + "rewards.jsonl"
        required = {"measured_attribution" if kind == "measured" else kind for kind in payload["reward_types"]}
        if ctx.storage.exists(close_key) and ctx.storage.exists(reward_key):
            close = json.loads(ctx.storage.read_bytes(close_key))
            rows = [json.loads(line) for line in ctx.storage.read_bytes(reward_key).decode().splitlines() if line.strip()]
            if close.get("status") == "complete" and required <= {row["type"] for row in rows}:
                completed_closes.append(Task(f"close:{run_id}/{payload['snapshot']}/{payload['group_id']}",
                                             "close", run_id, None, payload, state="done",
                                             result={"status": "complete", "failure": None}))
        folder = (ctx.data_root / key).parent
        if not folder.exists():
            ctx.storage.get_tree(key.removesuffix("/group.json"), folder)
        for initial in plan["tasks"]:
            retry_id = initial["task_id"].rsplit("-a", 1)[0] + "-a1"
            record_key = f"episodes/{retry_id.removeprefix('episode:')}/record.json"
            if ctx.storage.exists(record_key):
                payload_retry = json.loads(json.dumps(initial["payload"]))
                payload_retry["spec"]["attempt"] = 1
                tasks.append(Task(retry_id, "episode", run_id, initial["provider"], payload_retry, attempt=1))
    ctx.index.delete("tasks", {"run_id": run_id})
    rebuilt = rebuild_queue(ctx.storage, queue, run_id, tasks)
    queue.put(completed_closes)
    return rebuilt + completed_closes


def main(argv=None):
    from ldm_rl.index import rebuild_index
    from ldm_rl.providers import resolve
    from ldm_rl.scheduler.runtime import open_deployment

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("pipeline")
    command.add_argument("--deploy", type=Path, required=True)
    command.add_argument("--cases", type=Path, nargs="+", required=True)
    command.add_argument("--sampling", choices=("tts", "sequential"), required=True)
    command.add_argument("--teacher", required=True)
    command.add_argument("--student", required=True)
    command.add_argument("--student-rounds", type=int, default=1)
    command.add_argument("--reward", choices=("qei_single", "qei_marginal", "measured", "all"), required=True)
    command.add_argument("--gpus", default="")
    command.add_argument("--from-stage", choices=("campaign", "export", "sample", "reward", "train"), default="campaign")
    command.add_argument("--through-stage", choices=("campaign", "export", "sample", "reward", "train"), default="train")
    command.add_argument("--train-cmd")
    command.add_argument("--run-id", default="pipeline")
    command.add_argument("--group-id", default="g0")
    command.add_argument("--m", type=int, default=2)
    command.add_argument("--profile", type=Path, default=PROFILE_DIR)
    command.add_argument("--scorer-parallel", type=int, default=4)
    command.add_argument("--failure-reward", type=float, default=0.0)
    command.add_argument("--seed", type=int, default=0)
    command.add_argument("--n-mc", type=int, default=2048)
    command.add_argument("--capture-store-path")
    command = sub.add_parser("campaign")
    command.add_argument("--deploy", type=Path, required=True)
    command.add_argument("--case", type=Path, required=True)
    command.add_argument("--teacher", required=True)
    command.add_argument("--run-id", required=True)
    command.add_argument("--seed", type=int, default=0)
    for name in ("export-tree", "export-snapshots"):
        command = sub.add_parser(name)
        command.add_argument("--deploy", type=Path, required=True)
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    command = sub.add_parser("rebuild-calls")
    command.add_argument("--deploy", type=Path, required=True)
    command.add_argument("episodes_root", type=Path)
    command = sub.add_parser("sandbox")
    actions = command.add_subparsers(dest="action", required=True)
    item = actions.add_parser("reap")
    item.add_argument("--deploy", type=Path, required=True)
    item.add_argument("--all-hosts", action="store_true")
    for name in ("index", "queue", "rewards"):
        command = sub.add_parser(name)
        actions = command.add_subparsers(dest="action", required=True)
        choices = ("rebuild", "export") if name == "index" else (("rebuild",) if name == "queue" else ("collect",))
        for action in choices:
            item = actions.add_parser(action)
            item.add_argument("--deploy", type=Path, required=True)
            if action != "export":
                item.add_argument("--run-id", required=True)
            else:
                item.add_argument("--table", required=True, choices=("snapshots", "episodes", "groups", "rewards", "campaigns"))
                item.add_argument("--output", type=Path)
    for name in ("sample", "close", "reward", "next-snapshot"):
        command = sub.add_parser(name)
        command.add_argument("--deploy", type=Path, required=True)
        command.add_argument("--case", type=Path, required=True)
        command.add_argument("--run-id", required=True)
        command.add_argument("--group-id", default="g0")
        command.add_argument("--from-snapshot" if name == "next-snapshot" else "--snapshot", required=True)
        command.add_argument("--m", type=int, default=2 if name == "sample" else None)
        command.add_argument("--failure-reward", type=float, default=0.0 if name == "sample" else None)
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--n-mc", type=int, default=2048)
        command.add_argument("--scorer-parallel", type=int, default=4)
        if name == "sample":
            command.add_argument("--model-ref", required=True)
            command.add_argument("--profile", type=Path, default=PROFILE_DIR)
            command.add_argument("--capture-store-path")
            command.add_argument("--reward", choices=("qei_single", "qei_marginal", "measured", "all"), default="all")
        if name == "reward":
            command.add_argument("--type", choices=("qei_single", "qei_marginal", "measured"), required=True)
    args = parser.parse_args(argv)
    if (getattr(args, "m", None) is not None and args.m < 1) or getattr(args, "student_rounds", 1) < 1 or getattr(args, "scorer_parallel", 1) < 1:
        parser.error("m, student-rounds and scorer-parallel must be positive")
    if args.command == "sandbox":
        from ldm_rl.providers import load_deploy
        from ldm_rl.scheduler.backend import reap_sandboxes

        killed = reap_sandboxes(load_deploy(args.deploy), all_hosts=args.all_hosts)
        print(json.dumps({"killed": killed, "count": len(killed)}))
        return 0
    args.ctx, args.queue = open_deployment(args.deploy)
    args.data_root = args.ctx.data_root
    if args.command == "pipeline":
        return pipeline(args)
    if args.command == "index":
        if args.action == "rebuild":
            for table in ("episodes", "groups", "rewards", "campaigns"):
                args.ctx.index.delete(table, {"run_id": args.run_id})
            for row in args.ctx.index.query("snapshots"):
                args.ctx.index.delete("snapshots", {"snapshot_id": row["snapshot_id"]})
            result = rebuild_index(args.ctx.storage, args.ctx.index, args.run_id)
        else:
            rows = args.ctx.index.query(args.table)
            text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(text, encoding="utf-8")
            else:
                print(text, end="")
            return 0
    elif args.command == "queue":
        result = {"tasks": len(rebuild_tasks(args.ctx, args.queue, args.run_id))}
    elif args.command == "rewards":
        result = collect_rewards(args.data_root, args.run_id, args.ctx.storage)
    elif args.command == "campaign":
        case = load_case(args.case)
        _plan_campaign(args, args.case, case)
        _run_queue(args.ctx, args.queue, args.run_id, close_groups=False)
        result = {"run_dir": str(args.data_root / "campaigns" / case.case_id / args.run_id)}
    elif args.command in ("export-tree", "export-snapshots"):
        _ensure_campaign_dir(args.ctx, args.run_dir)
        if args.command == "export-tree":
            result = export_tts_tree(args.run_dir, args.output, data_root=args.data_root, ctx=args.ctx)
        else:
            result = export_snapshots(args.run_dir, args.output, ctx=args.ctx)
    elif args.command == "rebuild-calls":
        count = 0
        for record_path in args.episodes_root.resolve().rglob("record.json"):
            if any(".interrupted-" in part for part in record_path.parts):
                continue
            folder = record_path.parent
            record, spec = _read(record_path), _read(folder / "spec.json")
            provider, model = resolve(args.ctx.providers, spec["endpoint"]["provider"] + "/" + spec["endpoint"]["model"])
            _, rows, _ = _call_rows(folder / "raw/proxy", record["episode_id"], spec.get("rollout_id"), provider, model, args.data_root)
            (folder / "calls.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
            args.ctx.storage.put_tree(folder.relative_to(args.data_root).as_posix(), folder,
                                      plain=("spec.json", "record.json", "calls.jsonl"))
            count += 1
        result = {"episodes": count}
    else:
        case = load_case(args.case, m=args.m or 4)
        adapter = _close_adapter(case, args.ctx) if args.command == "close" else CaseAdapter(case)
        result = {"sample": sample, "close": close, "reward": reward, "next-snapshot": next_snapshot}[args.command](args, case, adapter)
        if args.command == "close" and result["status"] != "complete":
            print(json.dumps(result, ensure_ascii=False, default=str))
            return 1
        if args.command == "reward" and any(row["status"] == "pending" for row in result):
            print(json.dumps(result, ensure_ascii=False, default=str))
            return 1
    print(json.dumps(result, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
