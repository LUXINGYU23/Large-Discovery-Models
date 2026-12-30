"""Execution interface, local implementation and backend factory."""

import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import field, make_dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol

from ldm_rl._util import has_paid_or_committed_work, is_quota_or_auth_error, read_json, read_jsonl
from ldm_rl.index import Index, Task
from ldm_rl.providers.config import ProviderConfig
from ldm_rl.sandbox.config import Execution, build_provider, load_sandbox_config
from ldm_rl.sandbox.ledger import reap
from ldm_rl.storage import Storage

from .paths import resolve_path

TASK_KINDS = ("episode", "campaign", "close", "advance")
_PENDING_RECEIPTS = ("unknown", "pending", "infra_error", "not_started")
_RETRYABLE_RECEIPTS = ("infra_error", "not_started")
_EXEC_ALLOWED = {"episode": {"harbor", "sandbox"}, "scorer": {"local_docker", "sandbox"}, "tts_sidecar": {None, "docker", "process"}, "tts_tools": {None, "gondolin", "remote"}}
RunContext = make_dataclass(
    "RunContext",
    [
        ("data_root", Path),
        ("storage", Storage),
        ("index", Index),
        ("providers", dict[str, ProviderConfig]),
        ("gateway_url", str),
        ("deploy", dict),
        ("execution", Execution, field(default_factory=Execution)),
        ("warm_scorer_pool", Any, None),
        ("standby_pool", Any, None),
        ("resident_scorer_pool", Any, None),
    ],
    namespace={"__module__": __name__},
)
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
        self.limits = {
            "episode": int(limits.get("episode", 0)),
            "campaign": int(limits.get("campaign", 0)),
            "close": int(limits.get("close", limits.get("scorer", 0))),
            "advance": max(1, int(limits.get("advance", 2))),
        }
        self._scorer_sem = threading.BoundedSemaphore(max(1, int(limits.get("scorer", limits.get("close", 1)))))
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
            from ldm_rl.tts.expander import TransientExpansionError
            run_dir = Path(p["run_dir"])
            meta, ckpt, prefix = run_dir / "run.json", run_dir / "checkpoint.json", run_dir.relative_to(ctx.data_root).as_posix()
            _pull_if_missing(ctx.storage, prefix, run_dir, "run.json")
            def publish():
                from ldm_rl.sandbox.config import configured_provider_env_keys
                from ldm_rl.tts.runtime import sanitize_campaign_artifacts
                sanitize_campaign_artifacts(run_dir, stripped_keys=configured_provider_env_keys(ctx.deploy))
                vals = {**read_json(meta), "case_id": case.case_id, "run_id": run_dir.name}
                ctx.storage.put_tree(prefix, run_dir, plain=("run.json", "checkpoint.json", "task.json"))
                ctx.index.upsert("campaigns", [{k: vals[k] for k in columns("campaigns") if k in vals}])
            if meta.exists() and read_json(meta).get("state") == "stopped_main_no_brief":
                return publish() or TaskResult(task.task_id, "done", {"status": "stopped_main_no_brief", "failure": None})
            if meta.exists() and read_json(meta).get("state") == "completed" and ckpt.exists() and (d := read_json(ckpt)).get("next_round", d.get("state", {}).get("next_round", 0)) >= case.campaign["rounds"]:
                return publish() or TaskResult(task.task_id, "done", {"status": "completed", "failure": None})
            resume_run = ckpt.exists()
            if not resume_run and (run_dir / "campaign.json").exists():
                if has_paid_or_committed_work(run_dir) and meta.exists():
                    resume_run = True
                else:
                    (run_dir / "campaign.json").unlink(missing_ok=True)
            token = EpisodeCancelToken()
            with self.lock:
                self._cancel_tokens[task.task_id] = token
            reset = _CANCEL_TOKEN.set(token)
            try:
                res = run_tts_campaign(case, p["teacher"], run_dir, ctx, seed=p.get("seed", 0), resume=resume_run)
            except EpisodeBusyError:
                return TaskResult(task.task_id, "done", {"status": "pending", "failure": "campaign_busy"})
            except MainNoBrief:
                return self._clear(self.campaign_infra_failures, task.task_id) or TaskResult(task.task_id, "done", {"status": "stopped_main_no_brief", "failure": None})
            except EvaluationPaused as exc:
                if getattr(exc, "ambiguous", False) or "ambiguous" in str(exc).lower():
                    self._clear(self.campaign_infra_failures, task.task_id)
                    return TaskResult(task.task_id, "failed", {"error": str(exc)})
                return self._infra_retry(self.campaign_infra_failures, task.task_id, ctx.deploy["scheduler"].get("campaign_infra_retries", 3), "paused_evaluation", exc)
            except TransientExpansionError as exc:
                return self._infra_retry(self.campaign_infra_failures, task.task_id, ctx.deploy["scheduler"].get("campaign_infra_retries", 3), "transient_expansion", exc)
            except Exception as exc:
                if is_quota_or_auth_error(exc):
                    backoff = float(ctx.deploy["scheduler"].get("quota_retry_backoff_sec", 300.0))
                    return TaskResult(task.task_id, "done", {"status": "pending", "failure": "paused_quota", "not_before": time.time() + backoff})
                raise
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
                _pull_if_missing(ctx.storage, group_prefix, ctx.data_root / group_prefix, "group.json")
                _pull_if_missing(ctx.storage, group_prefix, ctx.data_root / group_prefix, "close.json")
                if hasattr(ctx.storage, "list") and hasattr(ctx.storage, "get_tree"):
                    ep_root = f"episodes/{task.run_id}/{p['snapshot']}/{p['group_id']}/"
                    for key in ctx.storage.list(ep_root):
                        if key.endswith("/record.json"):
                            ep_prefix = key.rsplit("/record.json", 1)[0]
                            _pull_if_missing(ctx.storage, ep_prefix, ctx.data_root / ep_prefix, "record.json")
            warm_pool = getattr(ctx, "warm_scorer_pool", None)
            resident_pool = getattr(ctx, "resident_scorer_pool", None)
            req_parallel = max(1, int(p.get("scorer_parallel", 1)))
            deploy_slots = ((ctx.deploy or {}).get("scheduler") or {}).get("slots") or {}
            caps = [req_parallel]
            if "scorer" in deploy_slots:
                caps.append(max(1, int(deploy_slots["scorer"])))
            if warm_pool is not None and getattr(warm_pool, "max_total_sandboxes", None):
                caps.append(max(1, int(warm_pool.max_total_sandboxes)))
            scorer_parallel = min(caps)
            args = SimpleNamespace(**{**p, "scorer_parallel": scorer_parallel}, data_root=ctx.data_root, run_id=task.run_id, ctx=ctx)
            scorer_kwargs = {}
            if warm_pool is not None:
                scorer_kwargs["warm_pool"] = warm_pool
            if resident_pool is not None:
                scorer_kwargs["resident_pool"] = resident_pool
            scorer = build_scorer_runner(ctx.execution, ctx.deploy, **scorer_kwargs)
            if getattr(scorer, "name", None) != "warm_http" and hasattr(scorer, "_slot_semaphore") and scorer._slot_semaphore is None:
                scorer._slot_semaphore = self._scorer_sem
            adapter = CaseAdapter(case, scorer=scorer)
            try:
                res = close(args, case, adapter)
            except ScorerInfraError as exc:
                if getattr(exc, "ambiguous", False):
                    has_retryable = False
                    if p.get("snapshot") and p.get("group_id"):
                        cp = ctx.data_root / "groups" / task.run_id / p["snapshot"] / p["group_id"] / "close.json"
                        if cp.exists():
                            rec_map = read_json(cp).get("receipts") or {}
                            has_retryable = any(r.get("status") in _RETRYABLE_RECEIPTS for r in rec_map.values())
                    if not has_retryable:
                        self._clear(self.close_infra_failures, task.task_id)
                        return TaskResult(task.task_id, "failed", {"error": f"ambiguous scorer failure with unresolved unknown receipts: {exc}"})
                return self._infra_retry(self.close_infra_failures, task.task_id, ctx.deploy["scheduler"].get("close_infra_retries", 3), "scorer_infra", exc)
            self._clear(self.close_infra_failures, task.task_id)
            if res["status"] != "complete":
                if res["status"] == "all_infra":
                    return TaskResult(task.task_id, "failed", {"error": "all group paths are infrastructure failures"})
                if res["status"] == "insufficient_budget":
                    return TaskResult(task.task_id, "failed", {"error": "insufficient evaluation budget to close group"})
                if isinstance(statuses := res.get("receipt_statuses"), dict):
                    pending_items = {cid: st for cid, st in statuses.items() if st in _PENDING_RECEIPTS}
                    retryable = [cid for cid, st in pending_items.items() if st in _RETRYABLE_RECEIPTS]
                    if pending_items and not retryable:
                        return TaskResult(task.task_id, "failed", {"error": f"unresolved unknown scorer receipts: {sorted(pending_items)}"})
                return TaskResult(task.task_id, "done", {"status": "pending", "failure": None})
            [setattr(args, "type", k) or reward(args, case, adapter) for k in p["reward_types"]]
            return TaskResult(task.task_id, "done", {"status": "complete", "failure": None})
        if task.kind == "advance":
            from ldm_rl.cases.adapter import CaseAdapter
            from ldm_rl.cli import _episodes, next_snapshot
            from ldm_rl.index.queue import SqlQueue
            from ldm_rl.scheduler.planning import save_group
            from_snap = p["from_snapshot"]
            gid = p["group_id"]
            student_gid = p.get("student_group_id", gid)
            student_rounds = int(p.get("student_rounds", 1))
            start_round = int(p.get("start_round", 1))
            through_stage = p.get("through_stage", "train")
            m = int(p["m"])
            if gid == "warmup" or gid != student_gid:
                return TaskResult(task.task_id, "done", {"status": "stopped", "child_snapshot": None, "reason": "non_student_group"})
            if through_stage in ("campaign", "export"):
                return TaskResult(task.task_id, "done", {"status": "stopped", "child_snapshot": None, "reason": "through_stage"})
            if ctx.storage is not None:
                _pull_if_missing(ctx.storage, f"snapshots/{from_snap}", ctx.data_root / "snapshots" / from_snap, "meta.json")
                group_prefix = f"groups/{task.run_id}/{from_snap}/{gid}"
                _pull_if_missing(ctx.storage, group_prefix, ctx.data_root / group_prefix, "group.json")
                _pull_if_missing(ctx.storage, group_prefix, ctx.data_root / group_prefix, "close.json")
                _pull_if_missing(ctx.storage, group_prefix, ctx.data_root / group_prefix, "rewards.jsonl")
                if hasattr(ctx.storage, "list") and hasattr(ctx.storage, "get_tree"):
                    ep_root = f"episodes/{task.run_id}/{from_snap}/{gid}/"
                    for key in ctx.storage.list(ep_root):
                        if key.endswith("/record.json"):
                            ep_prefix = key.rsplit("/record.json", 1)[0]
                            _pull_if_missing(ctx.storage, ep_prefix, ctx.data_root / ep_prefix, "record.json")
            group_dir = ctx.data_root / "groups" / task.run_id / from_snap / gid
            close_path = group_dir / "close.json"
            if not close_path.exists() or read_json(close_path).get("status") != "complete":
                return TaskResult(task.task_id, "failed", {"error": f"parent group close is not complete: {from_snap}/{gid}"})
            adapter = CaseAdapter(case)
            episodes, _, ready = _episodes(ctx.data_root, task.run_id, from_snap, gid, adapter, m)
            if not ready or len(episodes) != m:
                return TaskResult(task.task_id, "failed", {"error": f"parent group episodes incomplete: {from_snap}/{gid}"})
            if all(ep["status"] == "infra_failure" for ep in episodes):
                return TaskResult(task.task_id, "done", {"status": "stopped", "child_snapshot": None, "reason": "all_infra"})
            req_types = {"measured_attribution" if x == "measured" else x for x in p.get("reward_types", [])}
            if req_types:
                exp_eps = {ep["episode_id"] for ep in episodes if ep["status"] != "infra_failure"}
                term_pairs = {(r["episode_id"], r["type"]) for r in read_jsonl(group_dir / "rewards.jsonl") if r.get("status") != "pending"}
                if any((e, rt) not in term_pairs for e in exp_eps for rt in req_types):
                    return TaskResult(task.task_id, "failed", {"error": f"parent group rewards incomplete: {from_snap}/{gid}"})
            parent_state = read_json(ctx.data_root / "snapshots" / from_snap / "visible/state.json")
            parent_round = int(parent_state["round"])
            if (parent_round - start_round + 1) >= student_rounds:
                return TaskResult(task.task_id, "done", {"status": "stopped", "child_snapshot": None, "reason": "student_rounds_reached"})
            child_snap = str(Path(case.case_id) / f"{task.run_id}--{gid}" / f"r{parent_round + 1}")
            child_dir = ctx.data_root / "snapshots" / child_snap
            if ctx.storage is not None:
                _pull_if_missing(ctx.storage, f"snapshots/{child_snap}", child_dir, "meta.json")
            adv = next_snapshot(
                SimpleNamespace(data_root=ctx.data_root, run_id=task.run_id, group_id=gid, from_snapshot=from_snap, ctx=ctx),
                case,
                adapter,
            )
            child_snap, child_meta = adv["snapshot_id"], adv["meta"]
            if not child_meta.get("gp_available") or int(child_meta.get("remaining_evaluations", 0)) < int(case.bo["selector"]["k"]):
                return TaskResult(task.task_id, "done", {"status": "stopped", "child_snapshot": child_snap, "reason": "ineligible_child_snapshot"})
            queue = getattr(ctx, "queue", None) or SqlQueue(ctx.index)
            save_group(
                ctx,
                queue,
                case_path=resolve_path(p["case"]),
                case=case,
                run_id=task.run_id,
                snapshot=child_snap,
                group_id=gid,
                model_ref=p["model_ref"],
                m=m,
                seed=int(p["seed"]),
                profile=resolve_path(p["profile"]),
                failure_reward=float(p.get("failure_reward", 0.0)),
                reward_types=list(p.get("reward_types", [])),
                n_mc=int(p["n_mc"]),
                scorer_parallel=int(p.get("scorer_parallel", 1)),
                capture_store_path=p.get("capture_store_path"),
            )
            return TaskResult(task.task_id, "done", {"status": "advanced", "child_snapshot": child_snap})
        raise ValueError(f"unknown task kind: {task.kind}")
reap_sandboxes = lambda deploy, *, all_hosts=False: reap((cfg := load_sandbox_config(deploy)).get("ledger") or Path(deploy["data_root"]) / "sandbox/ledger.jsonl", {n: build_provider(n, deploy, load_env=False) for n in cfg.get("providers", {})}, all_hosts=all_hosts)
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
        if "advance" not in self.by_kind and self.by_kind:
            self.by_kind["advance"] = self.by_kind.get("close") or next(iter(self.by_kind.values()))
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
        comp = CompositeBackend({k: built[n] for k, n in routed.items()})
        if sum(comp.slots()[k] for k in routed) < 1:
            raise ValueError("composite backend must provide at least 1 slot")
        return comp
    if not isinstance(btype, str) or btype not in reg:
        raise ValueError(f"unknown execution backend: {btype}")
    return reg[btype]({**cfg, **({"slots": deploy["scheduler"]["slots"]} if cfg.get("slots") is None and "slots" in deploy.get("scheduler", {}) else {})}, deploy)
build_backend = lambda deploy, *, registry=None: _build_from_config({"type": "local_docker"} if (b := deploy["scheduler"].get("backend")) is None else b, deploy, _BACKENDS if registry is None else {**_BACKENDS, **registry})
