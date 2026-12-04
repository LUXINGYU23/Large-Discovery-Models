"""Execution interface and local implementation."""

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol

from ldm_rl.index import Index, Task
from ldm_rl.providers.config import ProviderConfig
from ldm_rl.storage import Storage

from .paths import resolve_path


@dataclass
class RunContext:
    data_root: Path
    storage: Storage
    index: Index
    providers: dict[str, ProviderConfig]
    gateway_url: str
    deploy: dict


@dataclass
class TaskResult:
    task_id: str
    state: str
    result: dict


class ExecutionBackend(Protocol):
    def slots(self) -> dict[str, int]: ...
    def run(self, task: Task, ctx: RunContext) -> TaskResult: ...


class LocalDockerBackend:
    def __init__(self, limits: dict[str, int]):
        self.limits = {"episode": limits.get("episode", 0), "campaign": limits.get("campaign", 0),
                       "close": limits.get("scorer", 0)}
        self.active = dict.fromkeys(self.limits, 0)
        self.lock = threading.Lock()

    def slots(self):
        with self.lock:
            return {kind: self.limits[kind] - self.active[kind] for kind in self.limits}

    def run(self, task, ctx):
        with self.lock:
            self.active[task.kind] += 1
        try:
            return self._run(task, ctx)
        finally:
            with self.lock:
                self.active[task.kind] -= 1

    def _run(self, task, ctx):
        from ldm_rl.cases.config import load_case

        payload = task.payload
        case = load_case(resolve_path(payload["case"]), m=payload.get("m", 4))
        if task.kind == "episode":
            from ldm_rl.episode.run_episode import run_episode
            from ldm_rl.episode.spec import EpisodeSpec, ModelEndpoint, episode_dir

            values = dict(payload["spec"])
            values["endpoint"] = ModelEndpoint(**values["endpoint"])
            spec = EpisodeSpec(**values)
            snapshot = ctx.data_root / "snapshots" / spec.snapshot
            if not (snapshot / "meta.json").exists() and ctx.storage.exists(f"snapshots/{spec.snapshot}/meta.json"):
                ctx.storage.get_tree(f"snapshots/{spec.snapshot}", snapshot)
            record_path = episode_dir(ctx.data_root, spec) / "record.json"
            prefix = record_path.parent.relative_to(ctx.data_root).as_posix()
            if not record_path.exists() and ctx.storage.exists(prefix + "/record.json"):
                ctx.storage.get_tree(prefix, record_path.parent)
            record = run_episode(spec, case, resolve_path(payload["profile"]), ctx)
            return TaskResult(task.task_id, "done", {"status": record.status, "failure": record.failure})
        if task.kind == "campaign":
            from ldm_rl.tts.campaign import run_tts_campaign
            from ldm_rl.tts.coordinator import MainNoBrief

            run_dir = Path(payload["run_dir"])
            metadata = run_dir / "run.json"
            checkpoint = run_dir / "checkpoint.json"
            campaign_prefix = run_dir.relative_to(ctx.data_root).as_posix()
            if not metadata.exists() and ctx.storage.exists(campaign_prefix + "/run.json"):
                ctx.storage.get_tree(campaign_prefix, run_dir)

            def publish_existing():
                from ldm_rl.index.schema import columns

                values = json.loads(metadata.read_text())
                values.update(case_id=case.case_id, run_id=run_dir.name)
                ctx.storage.put_tree(campaign_prefix, run_dir, plain=("run.json", "checkpoint.json", "task.json"))
                ctx.index.upsert("campaigns", [{key: values[key] for key in columns("campaigns") if key in values}])

            if metadata.exists() and json.loads(metadata.read_text()).get("state") == "stopped_main_no_brief":
                publish_existing()
                return TaskResult(task.task_id, "done", {"status": "stopped_main_no_brief", "failure": None})
            if checkpoint.exists():
                data = json.loads(checkpoint.read_text())
                if data.get("next_round", data.get("state", {}).get("next_round", 0)) >= case.campaign["rounds"]:
                    if metadata.exists():
                        publish_existing()
                    return TaskResult(task.task_id, "done", {"status": "completed", "failure": None})
            try:
                result = run_tts_campaign(case, payload["teacher"], run_dir, ctx,
                                          seed=payload.get("seed", 0), resume=checkpoint.exists())
            except MainNoBrief:
                return TaskResult(task.task_id, "done", {"status": "stopped_main_no_brief", "failure": None})
            if result.engine.state.next_round < case.campaign["rounds"]:
                return TaskResult(task.task_id, "failed", {"error": "campaign stopped before completing rounds"})
            return TaskResult(task.task_id, "done", {"status": "completed", "failure": None})
        if task.kind == "close":
            from ldm_rl.cases.adapter import CaseAdapter
            from ldm_rl.cli import close, reward

            args = SimpleNamespace(**payload, data_root=ctx.data_root, run_id=task.run_id, ctx=ctx)
            # One leased close task consumes one scorer slot across all local schedulers.
            args.scorer_parallel = 1
            adapter = CaseAdapter(case)
            result = close(args, case, adapter)
            if result["status"] != "complete":
                return TaskResult(task.task_id, "done", {"status": "pending", "failure": None})
            for kind in payload["reward_types"]:
                args.type = kind
                reward(args, case, adapter)
            return TaskResult(task.task_id, "done", {"status": "complete", "failure": None})
        raise ValueError(f"unknown task kind: {task.kind}")
