"""Episode sampling, group closure, rewards and snapshot continuation."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

from ldm_rl.cases.adapter import CaseAdapter
from ldm_rl.cases.config import load_case
from ldm_rl.episode.run_episode import _call_rows
from ldm_rl.episode.run_group import run_group
from ldm_rl.episode.spec import EpisodeSpec, ModelEndpoint
from ldm_rl.profile import PROFILE_DIR, load_profile
from ldm_rl.reward.measured import GroupClose, check_conservation, close_group, reward_measured
from ldm_rl.reward.rewards import reward_marginal, reward_single
from ldm_rl.reward.types import Reward
from ldm_rl.snapshot.export_snapshots import export_snapshots
from ldm_rl.snapshot.make_snapshot import make_snapshot
from ldm_rl.tts.campaign import run_tts_campaign
from ldm_rl.tts.export_tts_tree import export_tts_tree


def campaign(args, case):
    checkpoint = args.run_dir / "checkpoint.json"
    if checkpoint.exists() and _read(checkpoint)["state"]["next_round"] >= case.campaign["rounds"]:
        return {"status": "complete", "run_dir": str(args.run_dir)}
    result = run_tts_campaign(case, load_profile(), ModelEndpoint(args.endpoint, args.model, "openai-responses"),
                              args.run_dir, seed=args.seed, resume=args.resume)
    if result.engine.state.next_round < case.campaign["rounds"]:
        raise RuntimeError("campaign stopped before completing all rounds")
    return {"status": "complete", "run_dir": str(args.run_dir)}


def pipeline(args):
    stages = ("campaign", "export", "sample", "reward", "train")
    start = stages.index(args.from_stage)
    end = stages.index(args.through_stage)
    if start > end:
        raise ValueError("--from-stage must not follow --through-stage")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    results = {}
    for case_path in args.cases:
        case = load_case(case_path, m=args.m)
        adapter = CaseAdapter(case)
        run_dir = args.data_root / "campaigns" / case.case_id / args.run_id
        if args.sampling == "tts" and start <= stages.index("campaign") <= end:
            campaign(SimpleNamespace(run_dir=run_dir, endpoint=args.teacher_endpoint, model=args.teacher_model,
                                     seed=args.seed, resume=(run_dir / "checkpoint.json").exists()), case)
        if args.sampling == "tts" and start <= stages.index("export") <= end:
            tree_dir = args.data_root / "tts_export" / case.case_id / args.run_id
            tables = [tree_dir / f"{name}.jsonl" for name in ("nodes", "calls", "leaves", "rounds")]
            batches = list((run_dir / "harness/branches").glob("round_*/leaves.json"))
            if not all(path.is_file() for path in tables) or len(_lines(tables[-1])) != len(batches):
                export_tts_tree(run_dir, tree_dir)
            export_snapshots(run_dir, args.data_root)
        source = args.run_id if args.sampling == "tts" else f"{args.run_id}--warmup"
        snapshots = [row["snapshot_id"] for row in _lines(args.data_root / "snapshots/index.jsonl")
                     if row["case_id"] == case.case_id and row["snapshot_id"].startswith(
                         f"{case.case_id}/{source}/")]
        if args.sampling == "sequential" and start <= stages.index("sample") <= end and not snapshots:
            initial = f"{case.case_id}/{args.run_id}/r0"
            base = {"data_root": args.data_root, "run_id": args.run_id, "group_id": "warmup", "snapshot": initial,
                        "endpoint": args.teacher_endpoint, "model": args.teacher_model, "api": "openai-responses",
                        "seed": args.seed, "m": args.m, "max_parallel": args.max_parallel, "profile": PROFILE_DIR,
                        "scorer_parallel": args.scorer_parallel, "failure_reward": args.failure_reward}
            records = sample(SimpleNamespace(**base), case, adapter)
            if all(record["status"] == "infra_failure" for record in records):
                raise RuntimeError(f"warm-up sampling failed: {initial}")
            if close(SimpleNamespace(**base), case, adapter)["status"] != "complete":
                raise RuntimeError(f"warm-up group unresolved: {initial}")
            advanced = next_snapshot(SimpleNamespace(**{**base, "from_snapshot": initial}), case, adapter)
            snapshots = [advanced["snapshot_id"]] if advanced["meta"]["gp_available"] and advanced["meta"].get("remaining_evaluations", case.bo["selector"]["k"]) >= case.bo["selector"]["k"] else []
        if start <= stages.index("reward") and end >= stages.index("sample") and not snapshots:
            raise ValueError(f"no eligible snapshots for {case.case_id}; check campaign and GP availability")
        student_snapshots = []
        for round_index in range(args.student_rounds if args.sampling == "sequential" else 1):
            for snapshot in snapshots:
                base = {"data_root": args.data_root, "run_id": args.run_id, "group_id": args.group_id, "snapshot": snapshot,
                            "endpoint": args.student_endpoint, "model": args.student_model, "api": args.student_api,
                            "seed": args.seed, "m": args.m, "max_parallel": args.max_parallel, "profile": PROFILE_DIR,
                            "type": args.reward, "n_mc": args.n_mc, "failure_reward": args.failure_reward,
                            "scorer_parallel": args.scorer_parallel,
                            "capture_base_url": args.student_endpoint if args.student_recording_endpoint or args.student_capture_direct else None,
                            "recording_endpoint": args.student_recording_endpoint,
                            "capture_direct": args.student_capture_direct,
                            "capture_store_path": args.capture_store_path}
                options = SimpleNamespace(**base)
                student_snapshots.append(snapshot)
                if start <= stages.index("sample") <= end:
                    records = sample(options, case, adapter)
                    if all(record["status"] == "infra_failure" for record in records):
                        raise RuntimeError(f"sampling failed: {snapshot}")
                if start <= stages.index("reward") <= end:
                    if (args.reward in ("measured", "all") or round_index + 1 < args.student_rounds) and close(options, case, adapter)["status"] != "complete":
                        for reward_type in (("qei_single", "qei_marginal", "measured")
                                            if args.reward == "all" else (args.reward,)):
                            reward(SimpleNamespace(**{**base, "type": reward_type}), case, adapter)
                        raise RuntimeError(f"group has unresolved receipts or records: {snapshot}")
                    for reward_type in ("qei_single", "qei_marginal", "measured") if args.reward == "all" else (args.reward,):
                        result = reward(SimpleNamespace(**{**base, "type": reward_type}), case, adapter)
                        if result is not None and any(row["status"] == "pending" for row in result):
                            raise RuntimeError(f"group is pending: {snapshot}")
                if args.sampling == "sequential" and round_index + 1 < args.student_rounds:
                    if (start <= stages.index("sample") <= end < stages.index("reward")
                            and close(options, case, adapter)["status"] != "complete"):
                        raise RuntimeError(f"group has unresolved receipts or records: {snapshot}")
                    advanced = next_snapshot(SimpleNamespace(**{**base, "from_snapshot": snapshot}), case, adapter)
                    meta = advanced.get("meta", {})
                    snapshots = ([advanced["snapshot_id"]] if meta.get("gp_available", True)
                                 and meta.get("remaining_evaluations", case.bo["selector"]["k"]) >= case.bo["selector"]["k"]
                                 else [])
        results[case.case_id] = student_snapshots
    if start <= stages.index("train") <= end:
        if not args.train_cmd:
            print("train stage requires --train-cmd (training integration is not yet available)", file=sys.stderr)
            return 1
        if any(not snapshots for snapshots in results.values()):
            print("no eligible training snapshots", file=sys.stderr)
            return 1
        collect_rewards(args.data_root, args.run_id)
        rows = _lines(args.data_root / "rewards" / f"{args.run_id}.jsonl")
        kinds = ("qei_single", "qei_marginal", "measured_attribution") if args.reward == "all" else (
            "measured_attribution" if args.reward == "measured" else args.reward,)
        for case_path in args.cases:
            case = load_case(case_path, m=args.m)
            adapter = CaseAdapter(case)
            for snapshot in results[case.case_id]:
                try:
                    episodes, _, ready = _episodes(args.data_root, args.run_id, snapshot, args.group_id, adapter, args.m)
                except ValueError as exc:
                    print(f"training group incomplete: {snapshot}: {exc}", file=sys.stderr)
                    return 1
                expected = {ep["episode_id"] for ep in episodes if ep["status"] != "infra_failure"}
                terminal = {(row["episode_id"], row["type"]) for row in rows
                            if row["snapshot_id"] == snapshot and row["group_id"] == args.group_id
                            and row["status"] != "pending"}
                if not ready or not expected or any((ep, kind) not in terminal for ep in expected for kind in kinds):
                    print(f"training group incomplete: {snapshot}", file=sys.stderr)
                    return 1
        env = {**os.environ, "LDM_RL_DATA_ROOT": str(args.data_root), "LDM_RL_RUN_ID": args.run_id,
               "LDM_RL_REWARDS": str(args.data_root / "rewards" / f"{args.run_id}.jsonl"),
               "LDM_RL_EPISODES": str(args.data_root / "episodes" / args.run_id),
               "LDM_RL_SNAPSHOTS": json.dumps(results, ensure_ascii=False)}
        completed = subprocess.run(args.train_cmd, shell=True, env=env, check=False)
        if completed.returncode:
            return completed.returncode
    print(json.dumps(results, ensure_ascii=False))
    return 0


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def _index_snapshot(data_root, snapshot_id, k):
    path = data_root / "snapshots/index.jsonl"
    if any(row["snapshot_id"] == snapshot_id for row in _lines(path)):
        return
    meta = _read(data_root / "snapshots" / snapshot_id / "meta.json")
    if not meta["gp_available"] or meta["remaining_evaluations"] < k:
        return
    row = {key: meta[key] for key in ("case_id", "round", "gp_available", "remaining_evaluations")}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps({"snapshot_id": snapshot_id, **row}) + "\n")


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
        if record["status"] == "infra_failure" and spec["attempt"] == 0 and record["failure"] not in (
            "prompt_too_long", "unknown"
        ):
            ready = False
        record["rollout_id"] = spec.get("rollout_id")
        features = {}
        submission_dir = path.parent / "raw/agent/submission"
        submission_file = submission_dir / "submission.json"
        if submission_file.is_file():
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
    path.write_text(json.dumps(config) + "\n", encoding="utf-8")
    return config


def _snapshot_info(root, snapshot_id, group_id, case):
    folder = root / "snapshots" / snapshot_id
    return {
        "snapshot_id": snapshot_id, "group_id": group_id,
        "gp": _read(folder / "private/gp.json"), "incumbent": _read(folder / "private/incumbent.json"),
        "utility": case.reward["utility"],
    }


def sample(args, case, adapter):
    _group_config(args)
    folder = args.data_root / "snapshots" / args.snapshot
    if not (folder / "meta.json").exists():
        if folder.name != "r0":
            raise ValueError(f"snapshot does not exist: {args.snapshot}")
        make_snapshot(adapter, [], 0, case.campaign["rounds"], folder)
        _index_snapshot(args.data_root, args.snapshot, case.bo["selector"]["k"])
    capture = getattr(args, "capture_base_url", None)
    endpoint = ModelEndpoint(getattr(args, "recording_endpoint", None) or args.endpoint, args.model, args.api,
                             capture_base_url=capture, capture_store_path=getattr(args, "capture_store_path", None),
                             record=not getattr(args, "capture_direct", False))
    specs = []
    for index in range(args.m):
        rollout = (f"{args.run_id}-{args.snapshot.replace('/', '-')}-{args.group_id}-p{index}-{uuid.uuid4().hex}"
                   if capture else None)
        specs.append(EpisodeSpec(args.run_id, args.snapshot, replace(endpoint, api_key=rollout or "unused"),
                                 args.seed + index, args.group_id, index, rollout_id=rollout))
    records = run_group(specs, case, args.profile, args.data_root, max_parallel=args.max_parallel)
    return [asdict(record) for record in records]


def close(args, case, adapter):
    config = _group_config(args)
    episodes, files, ready = _episodes(args.data_root, args.run_id, args.snapshot, args.group_id, adapter, config["m"])
    if not ready:
        return {"status": "pending", "reason": "group records or infrastructure retry incomplete"}
    if all(ep["status"] == "infra_failure" for ep in episodes):
        raise ValueError("all group paths are infrastructure failures")
    folder = args.data_root / "snapshots" / args.snapshot
    history = _read(folder / "visible/history.json")["observations"]
    state = _read(folder / "visible/state.json")
    gp = _read(folder / "private/gp.json")
    snapshot = {"data_root": args.data_root, "run_id": args.run_id, "snapshot_id": args.snapshot,
                "group_id": args.group_id, "selector_config": case.bo["selector"],
                "y_std": gp.get("target_scale"), "failure_reward": config["failure_reward"]}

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

    futures = {}
    with ThreadPoolExecutor(max_workers=args.scorer_parallel) as pool:
        def evaluate_concurrently(candidate_id):
            if not futures:
                futures.update({candidate: pool.submit(evaluate, candidate) for candidate in selected})
            return futures[candidate_id].result()

        result = close_group(snapshot, episodes, select=select, evaluate=evaluate_concurrently,
                             k=case.bo["selector"]["k"], remaining=state["remaining_evaluations"])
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
    return [asdict(item) for item in rewards]


def collect_rewards(data_root, run_id):
    """Rebuild the run-level training input from the per-group reward files."""
    root = Path(data_root)
    output = root / "rewards" / f"{run_id}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted((root / "groups" / run_id).rglob("rewards.jsonl")):
        rows.extend(_lines(path))
    temporary = output.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    temporary.replace(output)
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
    snapshot_id = str(Path(case.case_id) / f"{args.run_id}--{args.group_id}" / f"r{next_round}")
    make_snapshot(adapter, history, next_round, state["rounds_total"], args.data_root / "snapshots" / snapshot_id,
                  private_receipts=private_receipts, parent_snapshot_id=args.from_snapshot)
    _index_snapshot(args.data_root, snapshot_id, case.bo["selector"]["k"])
    return {"snapshot_id": snapshot_id, "meta": _read(args.data_root / "snapshots" / snapshot_id / "meta.json")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("rewards")
    rewards_sub = command.add_subparsers(dest="rewards_command", required=True)
    command = rewards_sub.add_parser("collect")
    command.add_argument("--data-root", type=Path, required=True)
    command.add_argument("--run-id", required=True)
    command = sub.add_parser("campaign")
    command.add_argument("--case", type=Path, required=True)
    command.add_argument("--run-dir", type=Path, required=True)
    command.add_argument("--endpoint", required=True)
    command.add_argument("--model", default="deepseek-v4-flash")
    command.add_argument("--seed", type=int, default=0)
    command.add_argument("--resume", action="store_true")
    for name in ("export-tree", "export-snapshots"):
        command = sub.add_parser(name)
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    command = sub.add_parser("rebuild-calls")
    command.add_argument("episodes_root", type=Path)
    command = sub.add_parser("pipeline")
    command.add_argument("--cases", type=Path, nargs="+", required=True)
    command.add_argument("--sampling", choices=("tts", "sequential"), required=True)
    command.add_argument("--teacher-endpoint", required=True)
    command.add_argument("--student-endpoint", required=True)
    command.add_argument("--teacher-model", default="deepseek-v4-flash")
    command.add_argument("--student-model", default="deepseek-v4-flash")
    command.add_argument("--student-api", choices=("openai-responses", "openai-completions"),
                         default="openai-responses")
    command.add_argument("--student-recording-endpoint")
    command.add_argument("--student-capture-direct", action="store_true")
    command.add_argument("--capture-store-path")
    command.add_argument("--student-rounds", type=int, default=1)
    command.add_argument("--data-root", type=Path, required=True)
    command.add_argument("--reward", choices=("qei_single", "qei_marginal", "measured", "all"), required=True)
    command.add_argument("--gpus", default="")
    command.add_argument("--from-stage", choices=("campaign", "export", "sample", "reward", "train"),
                         default="campaign")
    command.add_argument("--through-stage", choices=("campaign", "export", "sample", "reward", "train"),
                         default="train")
    command.add_argument("--train-cmd")
    command.add_argument("--run-id", default="pipeline")
    command.add_argument("--group-id", default="g0")
    command.add_argument("--m", type=int, default=2)
    command.add_argument("--max-parallel", type=int, default=2)
    command.add_argument("--scorer-parallel", type=int, default=4)
    command.add_argument("--failure-reward", type=float, default=0.0)
    command.add_argument("--seed", type=int, default=0)
    command.add_argument("--n-mc", type=int, default=2048)
    for name in ("sample", "close", "reward", "next-snapshot"):
        command = sub.add_parser(name)
        command.add_argument("--case", type=Path, required=True)
        command.add_argument("--data-root", type=Path, required=True)
        command.add_argument("--run-id", required=True)
        command.add_argument("--group-id", default="g0")
        command.add_argument("--from-snapshot" if name == "next-snapshot" else "--snapshot", required=True)
        if name in ("close", "reward"):
            command.add_argument("--m", type=int, help="group size for runs created before group metadata")
        if name in ("sample", "close", "reward"):
            command.add_argument("--failure-reward", type=float)
        if name == "close":
            command.add_argument("--scorer-parallel", type=int, default=4)
        if name == "sample":
            command.add_argument("--endpoint", required=True, help="recording proxy base URL")
            command.add_argument("--model", default="deepseek-v4-flash")
            command.add_argument("--api", choices=("openai-responses", "openai-completions"),
                                 default="openai-responses")
            command.add_argument("--m", type=int, required=True)
            command.add_argument("--max-parallel", type=int, default=2)
            command.add_argument("--profile", type=Path, default=PROFILE_DIR)
            command.add_argument("--seed", type=int, default=0)
        if name == "reward":
            command.add_argument("--type", choices=("qei_single", "qei_marginal", "measured"), required=True)
            command.add_argument("--n-mc", type=int, default=2048)
            command.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.command == "pipeline" and args.student_rounds < 1:
        parser.error("--student-rounds must be positive")
    if args.command == "pipeline" and args.student_capture_direct and os.environ.get("LDM_ALLOW_DIRECT_CAPTURE") != "1":
        parser.error("direct capture is for tests only; use --student-recording-endpoint for capture in series")
    if args.command == "pipeline" and args.student_capture_direct and args.student_recording_endpoint:
        parser.error("choose direct capture or a recording endpoint")
    if getattr(args, "m", None) is not None and args.m < 1:
        parser.error("--m must be positive")
    if getattr(args, "scorer_parallel", 1) < 1:
        parser.error("--scorer-parallel must be positive")
    if args.command == "rebuild-calls":
        before = after = count = 0
        for record_path in args.episodes_root.rglob("record.json"):
            if any(".interrupted-" in part for part in record_path.parts):
                continue
            folder = record_path.parent
            record = _read(record_path)
            spec = _read(folder / "spec.json")
            calls = folder / "calls.jsonl"
            before += len(calls.read_text().splitlines()) if calls.exists() else 0
            _, rows = _call_rows(folder / "raw/proxy", record["episode_id"], spec.get("rollout_id"))
            calls.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
            after += len(rows)
            count += 1
        print(json.dumps({"episodes": count, "before": before, "after": after}))
        return 0
    if args.command == "rewards":
        print(json.dumps(collect_rewards(args.data_root, args.run_id), ensure_ascii=False))
        return 0
    if args.command == "pipeline":
        return pipeline(args)
    if args.command == "campaign":
        print(json.dumps(campaign(args, load_case(args.case)), ensure_ascii=False))
        return 0
    if args.command in ("export-tree", "export-snapshots"):
        result = (export_tts_tree if args.command == "export-tree" else export_snapshots)(args.run_dir, args.output)
        print(json.dumps(result, ensure_ascii=False, default=str))
        return 0
    case = load_case(args.case, m=args.m if args.command == "sample" else 4)
    adapter = CaseAdapter(case)
    action = {"sample": sample, "close": close, "reward": reward, "next-snapshot": next_snapshot}[args.command]
    result = action(args, case, adapter)
    print(json.dumps(result, ensure_ascii=False, default=str))
    if (args.command == "close" and result["status"] != "complete") or (
        args.command == "reward" and any(row["status"] == "pending" for row in result)
    ):
        print("group or receipts pending", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
