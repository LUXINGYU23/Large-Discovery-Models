"""Persist group plans and derive closure tasks from completed episodes."""

import fcntl
import json
import uuid
from dataclasses import asdict

from ldm_rl._util import atomic_write, read_json, read_jsonl
from ldm_rl.gateway.client import assert_no_gateway_credential
from ldm_rl.index import Task

from .paths import canonical_case_path, plan_path

RETRYABLE = {"env_error", "provider_error", "throttled"}
def save_group(ctx, queue, *, case_path, case, run_id, snapshot, group_id, model_ref, m, seed, profile, failure_reward, reward_types, n_mc, scorer_parallel, capture_store_path=None):
    from ldm_rl.episode.spec import EpisodeSpec, ModelEndpoint
    from ldm_rl.providers import resolve
    provider, model = resolve(ctx.providers, model_ref)
    (folder := ctx.data_root / "groups" / run_id / snapshot / group_id).mkdir(parents=True, exist_ok=True)
    path, prefix, cpath, ppath = folder / "group.json", folder.relative_to(ctx.data_root).as_posix(), canonical_case_path(plan_path(case_path)), plan_path(profile)
    with (folder / ".plan.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        not path.exists() and ctx.storage.exists(prefix + "/group.json") and ctx.storage.get_tree(prefix, folder)
        if (plan := read_json(path) if path.exists() else None) and (plan["m"] != m or plan["failure_reward"] != failure_reward):
            raise ValueError("group configuration differs from the existing plan")
        if plan and "tasks" in plan:
            tasks = [Task(**item) for item in plan["tasks"]]
            for item in tasks:
                assert_no_gateway_credential(
                    item.payload["spec"]["endpoint"]["gateway_url"],
                    label="existing group.json endpoint.gateway_url",
                )
            prev, ep = tasks[0].payload, tasks[0].payload["spec"]["endpoint"]
            if (ep["provider"], ep["model"], prev["spec"]["seed"], canonical_case_path(prev["case"]), prev["profile"]) != (provider.id, model.id, seed, cpath, ppath):
                raise ValueError("group model, seed, case or profile differs from the existing plan")
        else:
            public_gw_url = assert_no_gateway_credential(ctx.gateway_url, label="ctx.gateway_url")
            tasks = [Task(f"episode:{run_id}/{snapshot}/{group_id}/p{i}-a0", "episode", run_id, provider.id, {"spec": asdict(EpisodeSpec(run_id, snapshot, ModelEndpoint(provider.id, model.id, public_gw_url, api_key=ro or "unused", capture_store_path=capture_store_path), seed + i, group_id, i, rollout_id=ro)), "case": cpath, "profile": ppath, "m": m})
                     for i in range(m) for ro in (f"{run_id}-{snapshot.replace('/', '-')}-{group_id}-p{i}-{uuid.uuid4().hex}" if provider.auth_scheme == "session" else None,)]
            cp = {"case": cpath, "snapshot": snapshot, "group_id": group_id, "m": m, "failure_reward": failure_reward, "reward_types": reward_types, "n_mc": n_mc, "seed": seed, "scorer_parallel": scorer_parallel}
            atomic_write(path, json.dumps({"m": m, "failure_reward": failure_reward, "tasks": [asdict(t) for t in tasks], "close_payload": cp}, ensure_ascii=False) + "\n")
            ctx.storage.put_tree(prefix, folder, plain=("group.json",))
    return queue.put(tasks) or tasks
def snapshot_round(data_root, snapshot_id: str) -> int:
    meta = data_root / "snapshots" / snapshot_id / "meta.json"
    if meta.is_file():
        doc = read_json(meta)
        if "round" in doc:
            return int(doc["round"])
    tail = snapshot_id.rsplit("/", 1)[-1]
    if tail.startswith("r") and tail[1:].isdigit():
        return int(tail[1:])
    return 0


def _advance_case_plan(data_root, snap: str, gid: str, sequential_plan: dict | None) -> dict | None:
    if not sequential_plan or not sequential_plan.get("allow_sample", True):
        return None
    if gid == "warmup" or gid != sequential_plan.get("student_group_id"):
        return None
    case_plan = (sequential_plan.get("cases") or {}).get(snap.split("/")[0])
    if not case_plan:
        return None
    start_round = int(case_plan.get("start_round", 1))
    if (snapshot_round(data_root, snap) - start_round + 1) >= int(sequential_plan.get("student_rounds", 1)):
        return None
    return case_plan


def reconcile_groups(ctx, queue, run_id, *, close_groups=True, sequential_plan=None, only_group_ids=None):
    groups_root = ctx.data_root / "groups" / run_id
    if not groups_root.exists():
        return
    tasks = {t.task_id: t for t in queue.list(run_id, kind="episode")}
    advance_tasks = {t.task_id: t for t in queue.list(run_id, kind="advance")} if sequential_plan else {}
    for path in sorted(groups_root.rglob("group.json")):
        if "tasks" not in (plan := read_json(path)):
            continue
        p = plan["close_payload"]
        gid, snap = p["group_id"], p["snapshot"]
        if only_group_ids is not None and gid not in only_group_ids:
            continue
        finals = []
        for init in plan["tasks"]:
            if (t := tasks.get(init["task_id"])) is None or t.state not in {"done", "failed"}:
                break
            if t.state == "failed":
                raise RuntimeError(f"episode task failed: {t.task_id}: {t.result}")
            if t.result.get("status") == "infra_failure" and t.result.get("failure") in RETRYABLE:
                if (t := tasks.get(t.task_id.rsplit("-a", 1)[0] + "-a1")) is None or t.state not in {"done", "failed"}:
                    break
                if t.state == "failed":
                    raise RuntimeError(f"episode retry failed: {t.task_id}: {t.result}")
            finals.append(t)
        if len(finals) != plan["m"]:
            continue
        req = {"measured_attribution" if x == "measured" else x for x in p.get("reward_types", [])}
        if not req:
            rewards_done = True
        else:
            term_rows = [r for r in read_jsonl(path.parent / "rewards.jsonl") if r.get("status") != "pending"]
            if any("episode_id" in r for r in term_rows):
                exp_eps = {"episodes/" + t.task_id.removeprefix("episode:") for t in finals if t.result.get("status") != "infra_failure"}
                term_pairs = {(r["episode_id"], r["type"]) for r in term_rows if "episode_id" in r}
                rewards_done = all((ep_id, rt) in term_pairs for ep_id in exp_eps for rt in req)
            else:
                rewards_done = req <= {r["type"] for r in term_rows}
        state = (
            "all_infra"
            if all(t.result.get("status") == "infra_failure" for t in finals)
            else ("closed" if (cp := path.parent / "close.json").exists() and read_json(cp).get("status") == "complete" and rewards_done else "ready")
        )
        adv_case = _advance_case_plan(ctx.data_root, snap, gid, sequential_plan)
        if state == "ready" and (close_groups or adv_case is not None):
            queue.put([Task(f"close:{run_id}/{snap}/{gid}", "close", run_id, None, p)])
            state = "closing"
        elif state == "closed" and adv_case is not None:
            adv_id = f"advance:{run_id}/{snap}/{gid}"
            if adv_id not in advance_tasks:
                adv_payload = {
                    "case": adv_case["case"],
                    "from_snapshot": snap,
                    "group_id": gid,
                    "student_group_id": gid,
                    "student_rounds": int(sequential_plan["student_rounds"]),
                    "start_round": int(adv_case.get("start_round", 1)),
                    "through_stage": sequential_plan.get("through_stage", "train"),
                    "m": adv_case["m"],
                    "model_ref": adv_case["model_ref"],
                    "seed": adv_case["seed"],
                    "profile": adv_case["profile"],
                    "failure_reward": adv_case["failure_reward"],
                    "reward_types": adv_case["reward_types"],
                    "n_mc": adv_case["n_mc"],
                    "scorer_parallel": adv_case["scorer_parallel"],
                    "capture_store_path": adv_case.get("capture_store_path"),
                }
                queue.put([Task(adv_id, "advance", run_id, None, adv_payload)])
                advance_tasks[adv_id] = True
        ctx.index.upsert("groups", [{"run_id": run_id, "snapshot_id": snap, "group_id": gid, "case_id": snap.split("/")[0], "m": plan["m"], "failure_reward": plan["failure_reward"], "state": state}])
