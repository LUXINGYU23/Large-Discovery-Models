"""Persist group plans and derive closure tasks from completed episodes."""

import fcntl
import json
import uuid
from dataclasses import asdict

from ldm_rl.index import Task

from .paths import plan_path

RETRYABLE = {"env_error", "provider_error", "throttled"}


def save_group(ctx, queue, *, case_path, case, run_id, snapshot, group_id, model_ref, m,
               seed, profile, failure_reward, reward_types, n_mc, scorer_parallel, capture_store_path=None):
    from ldm_rl.episode.spec import EpisodeSpec, ModelEndpoint
    from ldm_rl.providers import resolve

    provider, model = resolve(ctx.providers, model_ref)
    folder = ctx.data_root / "groups" / run_id / snapshot / group_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "group.json"
    with (folder / ".plan.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prefix = folder.relative_to(ctx.data_root).as_posix()
        if not path.exists() and ctx.storage.exists(prefix + "/group.json"):
            ctx.storage.get_tree(prefix, folder)
        plan = json.loads(path.read_text()) if path.exists() else None
        if plan and (plan["m"] != m or plan["failure_reward"] != failure_reward):
            raise ValueError("group configuration differs from the existing plan")
        if plan and "tasks" in plan:
            tasks = [Task(**item) for item in plan["tasks"]]
            previous = tasks[0].payload
            endpoint = previous["spec"]["endpoint"]
            if (endpoint["provider"], endpoint["model"], previous["spec"]["seed"], previous["case"], previous["profile"]) != (
                provider.id, model.id, seed, plan_path(case_path), plan_path(profile)
            ):
                raise ValueError("group model, seed, case or profile differs from the existing plan")
            if not ctx.storage.exists(prefix + "/group.json"):
                ctx.storage.put_tree(prefix, folder, plain=("group.json",))
        else:
            tasks = []
            for index in range(m):
                rollout = f"{run_id}-{snapshot.replace('/', '-')}-{group_id}-p{index}-{uuid.uuid4().hex}" if provider.auth_scheme == "session" else None
                endpoint = ModelEndpoint(provider.id, model.id, ctx.gateway_url, api_key=rollout or "unused",
                                         capture_store_path=capture_store_path)
                spec = EpisodeSpec(run_id, snapshot, endpoint, seed + index, group_id, index, rollout_id=rollout)
                task_id = f"episode:{run_id}/{snapshot}/{group_id}/p{index}-a0"
                tasks.append(Task(task_id, "episode", run_id, provider.id,
                                  {"spec": asdict(spec), "case": plan_path(case_path),
                                   "profile": plan_path(profile), "m": m}))
            close_payload = {"case": plan_path(case_path), "snapshot": snapshot, "group_id": group_id,
                             "m": m, "failure_reward": failure_reward, "reward_types": reward_types,
                             "n_mc": n_mc, "seed": seed, "scorer_parallel": scorer_parallel}
            plan = {"m": m, "failure_reward": failure_reward, "tasks": [asdict(t) for t in tasks],
                    "close_payload": close_payload}
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(plan, ensure_ascii=False) + "\n")
            temporary.replace(path)
            prefix = folder.relative_to(ctx.data_root).as_posix()
            ctx.storage.put_tree(prefix, folder, plain=("group.json",))
    queue.put(tasks)
    return tasks


def reconcile_groups(ctx, queue, run_id, *, close_groups=True):
    tasks = {task.task_id: task for task in queue.list(run_id, kind="episode")}
    for path in sorted((ctx.data_root / "groups" / run_id).rglob("group.json")):
        plan = json.loads(path.read_text())
        if "tasks" not in plan:
            continue
        finals = []
        for initial in plan["tasks"]:
            first = tasks.get(initial["task_id"])
            if first is None or first.state not in {"done", "failed"}:
                break
            if first.state == "failed":
                raise RuntimeError(f"episode task failed: {first.task_id}: {first.result}")
            if first.result.get("status") == "infra_failure" and first.result.get("failure") in RETRYABLE:
                retry = tasks.get(first.task_id.rsplit("-a", 1)[0] + "-a1")
                if retry is None or retry.state not in {"done", "failed"}:
                    break
                if retry.state == "failed":
                    raise RuntimeError(f"episode retry failed: {retry.task_id}: {retry.result}")
                first = retry
            finals.append(first)
        if len(finals) != plan["m"]:
            continue
        payload = plan["close_payload"]
        state = "all_infra" if all(t.result.get("status") == "infra_failure" for t in finals) else "ready"
        close_path = path.parent / "close.json"
        rewards_path = path.parent / "rewards.jsonl"
        required = {"measured_attribution" if item == "measured" else item
                    for item in payload.get("reward_types", [])}
        present = {json.loads(line)["type"] for line in rewards_path.read_text().splitlines() if line.strip()} if rewards_path.exists() else set()
        if close_path.exists():
            close_status = json.loads(close_path.read_text()).get("status")
            if close_status == "complete" and required <= present:
                state = "closed"
            elif close_status == "insufficient_budget":
                state = "insufficient_budget"
        if state == "ready" and close_groups:
            queue.put([Task(f"close:{run_id}/{payload['snapshot']}/{payload['group_id']}",
                            "close", run_id, None, payload)])
            state = "closing"
        ctx.index.upsert("groups", [{"run_id": run_id, "snapshot_id": payload["snapshot"],
                                     "group_id": payload["group_id"], "case_id": payload["snapshot"].split("/")[0],
                                     "m": plan["m"], "failure_reward": plan["failure_reward"], "state": state}])
