"""Execution interface, local implementation and backend factory."""

import threading
from collections.abc import Callable, Mapping
from dataclasses import field, make_dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol

from ldm_rl._util import read_json
from ldm_rl.index import Index, Task
from ldm_rl.providers.config import ProviderConfig
from ldm_rl.sandbox.config import Execution, build_provider, load_sandbox_config
from ldm_rl.sandbox.ledger import reap
from ldm_rl.storage import Storage

from .paths import resolve_path

TASK_KINDS = ("episode", "campaign", "close")
_EXEC_ALLOWED = {"episode": {"harbor", "sandbox"}, "scorer": {"local_docker", "sandbox"}, "tts_sidecar": {None, "docker", "process"}, "tts_tools": {None, "gondolin", "remote"}}
RunContext = make_dataclass("RunContext", [("data_root", Path), ("storage", Storage), ("index", Index), ("providers", dict[str, ProviderConfig]), ("gateway_url", str), ("deploy", dict), ("execution", Execution, field(default_factory=Execution))], namespace={"__module__": __name__})
TaskResult = make_dataclass("TaskResult", [("task_id", str), ("state", str), ("result", dict)], namespace={"__module__": __name__})
class ExecutionBackend(Protocol):
    def slots(self) -> dict[str, int]: ...
    def run(self, task: Task, ctx: RunContext) -> TaskResult: ...
BackendFactory = Callable[[dict, dict], ExecutionBackend]
def _pull_if_missing(storage, prefix: str, local_dir: Path, marker: str) -> None:
    if not (local_dir / marker).exists() and storage.exists(f"{prefix}/{marker}"):
        storage.get_tree(prefix, local_dir)
class LocalDockerBackend:
    def __init__(self, limits: dict[str, int]):
        self.execution, self.close_infra_failures, self.campaign_infra_failures, self.lock = Execution(), {}, {}, threading.Lock()
        self._cancel_tokens: dict[str, object] = {}
        self.limits = {"episode": limits.get("episode", 0), "campaign": limits.get("campaign", 0), "close": limits.get("scorer", limits.get("close", 0))}
        self.active = dict.fromkeys(self.limits, 0)
    def slots(self):
        with self.lock:
            return {k: self.limits[k] - self.active[k] for k in self.limits}
    def run(self, task, ctx):
        with self.lock:
            self.active[task.kind] += 1
        try:
            return self._run(task, replace(ctx, execution=self.execution))
        finally:
            with self.lock:
                self.active[task.kind] -= 1
    def _infra_retry(self, counts, task_id, limit, failure, exc):
        with self.lock:
            counts[task_id] = (n := counts.get(task_id, 0) + 1)
        return TaskResult(task_id, "done", {"status": "pending", "failure": failure}) if n <= limit else TaskResult(task_id, "failed", {"error": str(exc)})
    def _clear(self, counts, task_id):
        with self.lock:
            counts.pop(task_id, None)
    def cancel(self, task_id: str) -> None:
        with self.lock:
            token = self._cancel_tokens.get(task_id)
        if token is not None:
            token.cancel()
    def _run(self, task, ctx):
        from ldm_rl.cases.config import load_case
        case = load_case(resolve_path((p := task.payload)["case"]), m=p.get("m", 4))
        if task.kind == "episode":
            from ldm_rl.episode.run_episode import (
                _CANCEL_TOKEN,
                EpisodeBusyError,
                EpisodeCancelToken,
                run_episode,
            )
            from ldm_rl.episode.spec import EpisodeSpec, ModelEndpoint, episode_dir
            spec = EpisodeSpec(**{**p["spec"], "endpoint": ModelEndpoint(**p["spec"]["endpoint"])})
            _pull_if_missing(ctx.storage, f"snapshots/{spec.snapshot}", ctx.data_root / "snapshots" / spec.snapshot, "meta.json")
            _pull_if_missing(ctx.storage, (ep := episode_dir(ctx.data_root, spec)).relative_to(ctx.data_root).as_posix(), ep, "record.json")
            token = EpisodeCancelToken()
            with self.lock:
                self._cancel_tokens[task.task_id] = token
            reset = _CANCEL_TOKEN.set(token)
            try:
                rec = run_episode(spec, case, resolve_path(p["profile"]), ctx)
            except EpisodeBusyError:
                return TaskResult(task.task_id, "done", {"status": "pending", "failure": "episode_busy"})
            finally:
                _CANCEL_TOKEN.reset(reset)
                with self.lock:
                    if self._cancel_tokens.get(task.task_id) is token:
                        del self._cancel_tokens[task.task_id]
            return TaskResult(task.task_id, "done", {"status": rec.status, "failure": rec.failure})
        if task.kind == "campaign":
            from ldm_tts.contracts.evaluation import EvaluationPaused

            from ldm_rl.episode.run_episode import _CANCEL_TOKEN, EpisodeBusyError, EpisodeCancelToken
            from ldm_rl.index.schema import columns
            from ldm_rl.tts.campaign import run_tts_campaign
            from ldm_rl.tts.coordinator import MainNoBrief
            run_dir = Path(p["run_dir"])
            meta, ckpt, prefix = run_dir / "run.json", run_dir / "checkpoint.json", run_dir.relative_to(ctx.data_root).as_posix()
            _pull_if_missing(ctx.storage, prefix, run_dir, "run.json")
            def publish():
                vals = {**read_json(meta), "case_id": case.case_id, "run_id": run_dir.name}
                ctx.storage.put_tree(prefix, run_dir, plain=("run.json", "checkpoint.json", "task.json"))
                ctx.index.upsert("campaigns", [{k: vals[k] for k in columns("campaigns") if k in vals}])
            if meta.exists() and read_json(meta).get("state") == "stopped_main_no_brief":
                return publish() or TaskResult(task.task_id, "done", {"status": "stopped_main_no_brief", "failure": None})
            if ckpt.exists() and (d := read_json(ckpt)).get("next_round", d.get("state", {}).get("next_round", 0)) >= case.campaign["rounds"]:
                return (meta.exists() and publish()) or TaskResult(task.task_id, "done", {"status": "completed", "failure": None})
            token = EpisodeCancelToken()
            with self.lock:
                self._cancel_tokens[task.task_id] = token
            reset = _CANCEL_TOKEN.set(token)
            try:
                res = run_tts_campaign(case, p["teacher"], run_dir, ctx, seed=p.get("seed", 0), resume=ckpt.exists())
            except EpisodeBusyError:
                return TaskResult(task.task_id, "done", {"status": "pending", "failure": "campaign_busy"})
            except MainNoBrief:
                return self._clear(self.campaign_infra_failures, task.task_id) or TaskResult(task.task_id, "done", {"status": "stopped_main_no_brief", "failure": None})
            except EvaluationPaused as exc:
                return self._infra_retry(self.campaign_infra_failures, task.task_id, ctx.deploy["scheduler"].get("campaign_infra_retries", 3), "paused_evaluation", exc)
            finally:
                _CANCEL_TOKEN.reset(reset)
                with self.lock:
                    if self._cancel_tokens.get(task.task_id) is token:
                        del self._cancel_tokens[task.task_id]
            self._clear(self.campaign_infra_failures, task.task_id)
            return TaskResult(task.task_id, "failed", {"error": "campaign stopped before completing rounds"}) if res.engine.state.next_round < case.campaign["rounds"] else TaskResult(task.task_id, "done", {"status": "completed", "failure": None})
        if task.kind == "close":
            from ldm_rl.cases.adapter import CaseAdapter
            from ldm_rl.cases.scorer import ScorerInfraError, build_scorer_runner
            from ldm_rl.cli import close, reward
            if ctx.storage is not None and p.get("snapshot"):
                _pull_if_missing(ctx.storage, f"snapshots/{p['snapshot']}", ctx.data_root / "snapshots" / p["snapshot"], "meta.json")
            if ctx.storage is not None and p.get("snapshot") and p.get("group_id"):
                group_prefix = f"groups/{task.run_id}/{p['snapshot']}/{p['group_id']}"
                _pull_if_missing(ctx.storage, group_prefix, ctx.data_root / group_prefix, "close.json")
                if hasattr(ctx.storage, "list") and hasattr(ctx.storage, "get_tree"):
                    ep_root = f"episodes/{task.run_id}/{p['snapshot']}/{p['group_id']}/"
                    for key in ctx.storage.list(ep_root):
                        if key.endswith("/record.json"):
                            ep_prefix = key.rsplit("/record.json", 1)[0]
                            _pull_if_missing(ctx.storage, ep_prefix, ctx.data_root / ep_prefix, "record.json")
            args, adapter = SimpleNamespace(**{**p, "scorer_parallel": 1}, data_root=ctx.data_root, run_id=task.run_id, ctx=ctx), CaseAdapter(case, scorer=build_scorer_runner(ctx.execution, ctx.deploy))
            try:
                res = close(args, case, adapter)
            except ScorerInfraError as exc:
                return self._infra_retry(self.close_infra_failures, task.task_id, ctx.deploy["scheduler"].get("close_infra_retries", 3), "scorer_infra", exc)
            self._clear(self.close_infra_failures, task.task_id)
            if res["status"] != "complete":
                return TaskResult(task.task_id, "done", {"status": "pending", "failure": None})
            [setattr(args, "type", k) or reward(args, case, adapter) for k in p["reward_types"]]
            return TaskResult(task.task_id, "done", {"status": "complete", "failure": None})
        raise ValueError(f"unknown task kind: {task.kind}")
reap_sandboxes = lambda deploy, *, all_hosts=False: reap((cfg := load_sandbox_config(deploy)).get("ledger") or Path(deploy["data_root"]) / "sandbox/ledger.jsonl", {n: build_provider(n, deploy) for n in cfg.get("providers", {})}, all_hosts=all_hosts)
class SandboxBackend(LocalDockerBackend):
    def __init__(self, limits: dict[str, int], execution: Execution, *, deploy: dict | None = None):
        super().__init__(limits)
        self.execution = execution
        deploy is not None and reap_sandboxes(deploy)
def _build_sandbox(cfg: dict, deploy: dict) -> SandboxBackend:
    sb, tts = load_sandbox_config(deploy), deploy.get("tts", {})
    ex = replace(Execution("sandbox", "sandbox", tts.get("sidecar_transport", tts.get("sidecar", {}).get("transport", "process")), tts.get("tool_backend", "remote"), cfg.get("profile") or sb.get("default_profile")), **cfg.get("execution", {}))
    if bad := [k for k, a in _EXEC_ALLOWED.items() if getattr(ex, k) not in a]:
        raise ValueError(f"invalid execution {bad[0]}: {getattr(ex, bad[0])!r}")
    return SandboxBackend(cfg.get("slots") or deploy["scheduler"]["slots"], ex, deploy=deploy)
class CompositeBackend:
    def __init__(self, by_kind: Mapping[str, ExecutionBackend]):
        if bad := [k for k in by_kind if k not in TASK_KINDS]:
            raise ValueError(f"unknown task kind: {bad[0]}")
        self.by_kind: dict[str, ExecutionBackend] = dict(by_kind)
    def slots(self) -> dict[str, int]:
        snaps: dict[int, dict[str, int]] = {}
        return {k: 0 if (b := self.by_kind.get(k)) is None else (snaps[id(b)] if id(b) in snaps else snaps.setdefault(id(b), b.slots())).get(k, 0) for k in TASK_KINDS}
    def run(self, task: Task, ctx: RunContext) -> TaskResult:
        if (b := self.by_kind.get(task.kind)) is None:
            raise ValueError(f"no execution backend configured for task kind: {task.kind}")
        return b.run(task, ctx)
    def cancel(self, task_id: str) -> None:
        for b in {id(x): x for x in self.by_kind.values()}.values():
            if callable(fn := getattr(b, "cancel", None)):
                fn(task_id)
_BACKENDS: dict[str, BackendFactory] = {"local_docker": lambda cfg, deploy: LocalDockerBackend(cfg["slots"] if cfg.get("slots") is not None else deploy["scheduler"]["slots"]), "sandbox": _build_sandbox, "delta_sandbox": _build_sandbox}
def register_backend(name: str, factory: BackendFactory) -> None:
    if not isinstance(name, str) or not name or name == "composite":
        raise ValueError("cannot override built-in 'composite' execution backend" if name == "composite" else f"invalid execution backend name: {name!r}")
    if not callable(factory):
        raise TypeError(f"execution backend factory for {name!r} must be callable")
    _BACKENDS[name] = factory
def _build_from_config(cfg: dict, deploy: dict, reg: Mapping[str, BackendFactory]) -> ExecutionBackend:
    if not isinstance(cfg, dict):
        raise ValueError("scheduler.backend must be a mapping")
    if (btype := cfg.get("type")) == "composite":
        bcfg, kcfg = cfg.get("backends"), cfg.get("by_kind")
        if not isinstance(bcfg, dict) or not bcfg or not isinstance(kcfg, dict) or not kcfg:
            raise ValueError("composite backend requires a non-empty 'backends' mapping" if not isinstance(bcfg, dict) or not bcfg else "composite backend requires a non-empty 'by_kind' mapping")
        routed: dict[str, str] = {}
        for raw, target in kcfg.items():
            if (kind := "close" if raw == "scorer" else raw) not in TASK_KINDS:
                raise ValueError(f"unknown task kind in composite by_kind: {raw}")
            if not isinstance(target, str) or target not in bcfg:
                raise ValueError(f"unknown backend {target!r} for task kind {raw!r}")
            if kind in routed and routed[kind] != target:
                raise ValueError(f"conflicting backends for task kind 'close': {routed[kind]!r} vs {target!r}")
            routed[kind] = target
        built = {n: _build_from_config(sub, deploy, reg) for n, sub in bcfg.items()}
        if sum((comp := CompositeBackend({k: built[n] for k, n in routed.items()})).slots().values()) < 1:
            raise ValueError("composite backend must provide at least 1 slot")
        return comp
    if not isinstance(btype, str) or btype not in reg:
        raise ValueError(f"unknown execution backend: {btype}")
    return reg[btype]({**cfg, **({"slots": deploy["scheduler"]["slots"]} if cfg.get("slots") is None and "slots" in deploy.get("scheduler", {}) else {})}, deploy)
build_backend = lambda deploy, *, registry=None: _build_from_config({"type": "local_docker"} if (b := deploy["scheduler"].get("backend")) is None else b, deploy, _BACKENDS if registry is None else {**_BACKENDS, **registry})
