"""Persist group plans and derive closure tasks from completed episodes."""

import fcntl
import json
import uuid
from dataclasses import asdict

from ldm_rl._util import atomic_write, read_json, read_jsonl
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
            prev, ep = tasks[0].payload, tasks[0].payload["spec"]["endpoint"]
            if (ep["provider"], ep["model"], prev["spec"]["seed"], canonical_case_path(prev["case"]), prev["profile"]) != (provider.id, model.id, seed, cpath, ppath):
                raise ValueError("group model, seed, case or profile differs from the existing plan")
        else:
            tasks = [Task(f"episode:{run_id}/{snapshot}/{group_id}/p{i}-a0", "episode", run_id, provider.id, {"spec": asdict(EpisodeSpec(run_id, snapshot, ModelEndpoint(provider.id, model.id, ctx.gateway_url, api_key=ro or "unused", capture_store_path=capture_store_path), seed + i, group_id, i, rollout_id=ro)), "case": cpath, "profile": ppath, "m": m})
                     for i in range(m) for ro in (f"{run_id}-{snapshot.replace('/', '-')}-{group_id}-p{i}-{uuid.uuid4().hex}" if provider.auth_scheme == "session" else None,)]
            cp = {"case": cpath, "snapshot": snapshot, "group_id": group_id, "m": m, "failure_reward": failure_reward, "reward_types": reward_types, "n_mc": n_mc, "seed": seed, "scorer_parallel": scorer_parallel}
            atomic_write(path, json.dumps({"m": m, "failure_reward": failure_reward, "tasks": [asdict(t) for t in tasks], "close_payload": cp}, ensure_ascii=False) + "\n")
            ctx.storage.put_tree(prefix, folder, plain=("group.json",))
    return queue.put(tasks) or tasks
def reconcile_groups(ctx, queue, run_id, *, close_groups=True):
    tasks = {t.task_id: t for t in queue.list(run_id, kind="episode")}
    for path in sorted((ctx.data_root / "groups" / run_id).rglob("group.json")):
        if "tasks" not in (plan := read_json(path)):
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
        p, req = plan["close_payload"], {"measured_attribution" if x == "measured" else x for x in plan["close_payload"].get("reward_types", [])}
        state = "all_infra" if all(t.result.get("status") == "infra_failure" for t in finals) else ("closed" if (cp := path.parent / "close.json").exists() and read_json(cp).get("status") == "complete" and req <= {r["type"] for r in read_jsonl(path.parent / "rewards.jsonl")} else "ready")
        if state == "ready" and close_groups:
            queue.put([Task(f"close:{run_id}/{p['snapshot']}/{p['group_id']}", "close", run_id, None, p)])
            state = "closing"
        ctx.index.upsert("groups", [{"run_id": run_id, "snapshot_id": p["snapshot"], "group_id": p["group_id"], "case_id": p["snapshot"].split("/")[0], "m": plan["m"], "failure_reward": plan["failure_reward"], "state": state}])
