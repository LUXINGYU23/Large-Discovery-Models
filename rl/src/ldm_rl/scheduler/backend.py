"""Execution interface, local implementation and backend factory."""

import json
import os
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol

from ldm_rl.index import Index, Task
from ldm_rl.providers.config import ProviderConfig
from ldm_rl.sandbox.config import Execution, build_provider, load_sandbox_config
from ldm_rl.sandbox.ledger import reap
from ldm_rl.storage import Storage

from .paths import resolve_path

TASK_KINDS = ("episode", "campaign", "close")


@dataclass
class RunContext:
    data_root: Path
    storage: Storage
    index: Index
    providers: dict[str, ProviderConfig]
    gateway_url: str
    deploy: dict
    execution: Execution = field(default_factory=Execution)


@dataclass
class TaskResult:
    task_id: str
    state: str
    result: dict


class ExecutionBackend(Protocol):
    def slots(self) -> dict[str, int]: ...
    def run(self, task: Task, ctx: RunContext) -> TaskResult: ...


BackendFactory = Callable[[dict, dict], ExecutionBackend]


class LocalDockerBackend:
    def __init__(self, limits: dict[str, int]):
        self.execution = Execution()
        self.close_infra_failures: dict[str, int] = {}
        self.campaign_infra_failures: dict[str, int] = {}
        self.limits = {"episode": limits.get("episode", 0), "campaign": limits.get("campaign", 0),
                       "close": limits.get("scorer", limits.get("close", 0))}
        self.active = dict.fromkeys(self.limits, 0)
        self.lock = threading.Lock()

    def slots(self):
        with self.lock:
            return {kind: self.limits[kind] - self.active[kind] for kind in self.limits}

    def run(self, task, ctx):
        with self.lock:
            self.active[task.kind] += 1
        try:
            return self._run(task, replace(ctx, execution=self.execution))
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
            from ldm_tts.contracts.evaluation import EvaluationPaused
            from ldm_tts.harness import HarnessInfraError

            from ldm_rl.sandbox.base import SandboxError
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
                                          seed=payload.get("seed", 0),
                                          resume=checkpoint.exists() or metadata.exists())
            except MainNoBrief:
                with self.lock:
                    self.campaign_infra_failures.pop(task.task_id, None)
                return TaskResult(task.task_id, "done", {"status": "stopped_main_no_brief", "failure": None})
            except (EvaluationPaused, HarnessInfraError, SandboxError) as exc:
                with self.lock:
                    count = self.campaign_infra_failures.get(task.task_id, 0) + 1
                    self.campaign_infra_failures[task.task_id] = count
                if count <= ctx.deploy["scheduler"].get("campaign_infra_retries", 3):
                    failure = "paused_evaluation" if isinstance(exc, EvaluationPaused) else "infra_error"
                    return TaskResult(task.task_id, "done", {"status": "pending", "failure": failure})
                return TaskResult(task.task_id, "failed", {"error": str(exc)})
            with self.lock:
                self.campaign_infra_failures.pop(task.task_id, None)
            if result.engine.state.next_round < case.campaign["rounds"]:
                return TaskResult(task.task_id, "failed", {"error": "campaign stopped before completing rounds"})
            return TaskResult(task.task_id, "done", {"status": "completed", "failure": None})
        if task.kind == "close":
            from ldm_rl.cases.adapter import CaseAdapter
            from ldm_rl.cases.scorer import ScorerInfraError, build_scorer_runner
            from ldm_rl.cli import close, reward
            from ldm_rl.sandbox.base import SandboxError

            args = SimpleNamespace(**payload, data_root=ctx.data_root, run_id=task.run_id, ctx=ctx)
            # One leased close task consumes one scorer slot across all local schedulers.
            args.scorer_parallel = 1
            adapter = CaseAdapter(case, scorer=build_scorer_runner(ctx.execution, ctx.deploy))
            try:
                result = close(args, case, adapter)
            except (ScorerInfraError, SandboxError) as exc:
                with self.lock:
                    count = self.close_infra_failures.get(task.task_id, 0) + 1
                    self.close_infra_failures[task.task_id] = count
                if count <= ctx.deploy["scheduler"].get("close_infra_retries", 3):
                    return TaskResult(task.task_id, "done", {"status": "pending", "failure": "scorer_infra"})
                return TaskResult(task.task_id, "failed", {"error": str(exc)})
            with self.lock:
                self.close_infra_failures.pop(task.task_id, None)
            if result["status"] in ("insufficient_budget", "all_infra"):
                return TaskResult(task.task_id, "done", {"status": result["status"], "failure": None})
            if result["status"] != "complete":
                return TaskResult(task.task_id, "done", {"status": "pending", "failure": None})
            for kind in payload["reward_types"]:
                args.type = kind
                reward(args, case, adapter)
            return TaskResult(task.task_id, "done", {"status": "complete", "failure": None})
        raise ValueError(f"unknown task kind: {task.kind}")


def _pending_sync_sandboxes(deploy: dict) -> set[str]:
    data_root = deploy.get("data_root")
    if not data_root:
        return set()
    campaigns_root = Path(data_root) / "campaigns"
    if not campaigns_root.is_dir():
        return set()
    preserved: set[str] = set()
    for path in campaigns_root.rglob("tool_backend.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        sid = payload.get("sandboxId") or payload.get("sandbox_id")
        if (
            isinstance(sid, str)
            and sid
            and payload.get("synced") is False
            and payload.get("released") is not True
        ):
            preserved.add(sid)
    return preserved


def reap_sandboxes(deploy: dict, *, all_hosts: bool = False) -> list[str]:
    config = load_sandbox_config(deploy)
    ledger = Path(config.get("ledger") or Path(deploy["data_root"]) / "sandbox/ledger.jsonl")
    providers = {name: build_provider(name, deploy) for name in config.get("providers", {})}
    preserved = _pending_sync_sandboxes(deploy)
    if not preserved:
        return reap(ledger, providers, all_hosts=all_hosts)
    if not ledger.exists():
        return []
    live: dict[tuple[str, str], dict] = {}
    for line in ledger.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        identity = (str(event["provider"]), str(event["sandbox_id"]))
        if event["event"] == "create":
            live[identity] = event
        elif event["event"] == "kill":
            live.pop(identity, None)
    if not any(sid in preserved for _, sid in live):
        return reap(ledger, providers, all_hosts=all_hosts)
    from ldm_rl.sandbox import ledger as ledger_mod

    killed: list[str] = []
    host = ledger_mod._current_host()
    for (name, sid), event in live.items():
        if sid in preserved:
            continue
        entry_host = event.get("host", host)
        same_host = entry_host == host
        if not all_hosts and not same_host:
            continue
        if same_host:
            try:
                os.kill(int(event["pid"]), 0)
            except ProcessLookupError:
                pass
            except PermissionError:
                continue
            else:
                continue
        providers[name].kill(sid)
        ledger_mod.append(
            ledger,
            "kill",
            sid,
            name,
            key=str(event.get("key", "")),
            owner=str(event.get("owner", "")),
            pid=int(event["pid"]),
        )
        killed.append(sid)
    return killed


class SandboxBackend(LocalDockerBackend):
    def __init__(self, limits: dict[str, int], execution: Execution, *, deploy: dict | None = None):
        super().__init__(limits)
        self.execution = execution
        if deploy is not None:
            reap_sandboxes(deploy)


def _build_sandbox(cfg: dict, deploy: dict) -> SandboxBackend:
    sandbox_cfg = load_sandbox_config(deploy)
    profile = cfg.get("profile") or sandbox_cfg.get("default_profile")
    tts = deploy.get("tts", {})
    sidecar = tts.get("sidecar", {})
    sidecar_transport = tts.get("sidecar_transport", sidecar.get("transport", "process"))
    execution = Execution(episode="sandbox", scorer="sandbox", tts_sidecar="process",
                          tts_tools="remote", profile=profile)
    execution = replace(execution, tts_sidecar=sidecar_transport, tts_tools=tts.get("tool_backend", "remote"))
    execution = replace(execution, **cfg.get("execution", {}))
    for key, allowed in {
        "episode": {"harbor", "sandbox"}, "scorer": {"local_docker", "sandbox"},
        "tts_sidecar": {None, "docker", "process"}, "tts_tools": {None, "gondolin", "remote"},
    }.items():
        if getattr(execution, key) not in allowed:
            raise ValueError(f"invalid execution {key}: {getattr(execution, key)!r}")
    return SandboxBackend(cfg.get("slots") or deploy["scheduler"]["slots"], execution, deploy=deploy)


class CompositeBackend:
    """Route each task kind to a configured ExecutionBackend."""

    def __init__(self, by_kind: Mapping[str, ExecutionBackend]):
        unknown = [kind for kind in by_kind if kind not in TASK_KINDS]
        if unknown:
            raise ValueError(f"unknown task kind: {unknown[0]}")
        self.by_kind: dict[str, ExecutionBackend] = dict(by_kind)

    def slots(self) -> dict[str, int]:
        snapshots: dict[int, dict[str, int]] = {}
        result: dict[str, int] = {}
        for kind in TASK_KINDS:
            backend = self.by_kind.get(kind)
            if backend is None:
                result[kind] = 0
                continue
            backend_id = id(backend)
            if backend_id not in snapshots:
                snapshots[backend_id] = backend.slots()
            result[kind] = snapshots[backend_id].get(kind, 0)
        return result

    def run(self, task: Task, ctx: RunContext) -> TaskResult:
        backend = self.by_kind.get(task.kind)
        if backend is None:
            raise ValueError(f"no execution backend configured for task kind: {task.kind}")
        return backend.run(task, ctx)


def _build_local_docker(cfg: dict, deploy: dict) -> LocalDockerBackend:
    slots = cfg.get("slots")
    if slots is None:
        slots = deploy["scheduler"]["slots"]
    return LocalDockerBackend(slots)


_BACKENDS: dict[str, BackendFactory] = {
    "local_docker": _build_local_docker,
}


def register_backend(name: str, factory: BackendFactory) -> None:
    """Register an execution backend factory called as factory(cfg, deploy)."""
    if not isinstance(name, str) or not name:
        raise ValueError(f"invalid execution backend name: {name!r}")
    if name == "composite":
        raise ValueError("cannot override built-in 'composite' execution backend")
    if not callable(factory):
        raise TypeError(f"execution backend factory for {name!r} must be callable")
    _BACKENDS[name] = factory


register_backend("sandbox", _build_sandbox)
register_backend("delta_sandbox", _build_sandbox)


def _build_composite(
    cfg: dict,
    deploy: dict,
    registry: Mapping[str, BackendFactory],
) -> CompositeBackend:
    backends_cfg = cfg.get("backends")
    if not isinstance(backends_cfg, dict) or not backends_cfg:
        raise ValueError("composite backend requires a non-empty 'backends' mapping")
    by_kind_cfg = cfg.get("by_kind")
    if not isinstance(by_kind_cfg, dict) or not by_kind_cfg:
        raise ValueError("composite backend requires a non-empty 'by_kind' mapping")

    routed: dict[str, str] = {}
    for raw_kind, target in by_kind_cfg.items():
        kind = "close" if raw_kind == "scorer" else raw_kind
        if kind not in TASK_KINDS:
            raise ValueError(f"unknown task kind in composite by_kind: {raw_kind}")
        if not isinstance(target, str) or target not in backends_cfg:
            raise ValueError(f"unknown backend {target!r} for task kind {raw_kind!r}")
        if kind in routed and routed[kind] != target:
            raise ValueError(
                f"conflicting backends for task kind 'close': {routed[kind]!r} vs {target!r}"
            )
        routed[kind] = target

    built = {
        name: _build_from_config(sub_cfg, deploy, registry)
        for name, sub_cfg in backends_cfg.items()
    }
    composite = CompositeBackend({kind: built[name] for kind, name in routed.items()})
    if sum(composite.slots().values()) < 1:
        raise ValueError("composite backend must provide at least 1 slot")
    return composite


def _build_from_config(
    cfg: dict,
    deploy: dict,
    registry: Mapping[str, BackendFactory],
) -> ExecutionBackend:
    if not isinstance(cfg, dict):
        raise ValueError("scheduler.backend must be a mapping")
    backend_type = cfg.get("type")
    if not isinstance(backend_type, str) or not backend_type:
        raise ValueError(f"unknown execution backend: {backend_type}")
    if backend_type == "composite":
        return _build_composite(cfg, deploy, registry)
    factory = registry.get(backend_type)
    if factory is None:
        raise ValueError(f"unknown execution backend: {backend_type}")
    resolved_cfg = dict(cfg)
    if resolved_cfg.get("slots") is None and "slots" in deploy.get("scheduler", {}):
        resolved_cfg["slots"] = deploy["scheduler"]["slots"]
    return factory(resolved_cfg, deploy)


def build_backend(
    deploy: dict,
    *,
    registry: Mapping[str, BackendFactory] | None = None,
) -> ExecutionBackend:
    """Build an execution backend from deploy['scheduler'] configuration."""
    scheduler_cfg = deploy["scheduler"]
    backend_cfg = scheduler_cfg.get("backend")
    if backend_cfg is None:
        backend_cfg = {"type": "local_docker"}
    active_registry = _BACKENDS if registry is None else {**_BACKENDS, **registry}
    return _build_from_config(backend_cfg, deploy, active_registry)
