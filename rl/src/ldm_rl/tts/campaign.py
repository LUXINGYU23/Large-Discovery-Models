"""Run a teacher campaign with the shared LDM engine."""
import json
import logging
import os
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import yaml
from ldm_tts.campaign import CampaignBudget, CampaignRecipe, CampaignRequest, run_campaign
from ldm_tts.contracts import EvaluationResult
from ldm_tts.contracts.evaluation import EvaluationPaused
from ldm_tts.engine.run_store import atomic_json_write

from ldm_rl._util import (
    code_commit,
    gateway_json,
    has_paid_or_committed_work,
    is_quota_or_auth_error,
    read_json,
    read_jsonl,
    replay_exchanges,
)
from ldm_rl.cases.adapter import CaseAdapter
from ldm_rl.cases.scorer import ScorerInfraError, build_scorer_runner, scorer_dispatch_hook
from ldm_rl.episode.run_episode import _CANCEL_TOKEN, EpisodeBusyError, EpisodeCancelledError
from ldm_rl.gateway.client import resolve_local_gateway_url
from ldm_rl.profile import load_profile
from ldm_rl.providers.config import resolve
from ldm_rl.sandbox.config import assert_provider_allows_case, build_provider, load_sandbox_config, resolve_profile
from ldm_rl.tts.coordinator import MainNoBrief
from ldm_rl.tts.expander import TeacherTreeExpander
from ldm_rl.tts.runtime import TeacherPi
from ldm_rl.tts.transport import DockerTransport, ProcessTransport

logger = logging.getLogger(__name__)
_code_commit, _now = code_commit, lambda: datetime.now(UTC).isoformat()
_gateway = lambda url, method, path, body=None: gateway_json(method, url.rstrip("/") + path, body, timeout=60)


def _resolve_idempotent_replay(case, deploy) -> bool:
    scorer_cfg = getattr(case, "scorer", None) or {}
    if scorer_cfg.get("idempotent_replay") is not None:
        return bool(scorer_cfg["idempotent_replay"])
    pool_cfg = ((deploy or {}).get("sandbox") or {}).get("scorer_pool") or {}
    if pool_cfg.get("idempotent_replay") is not None:
        return bool(pool_cfg["idempotent_replay"])
    sched_cfg = (deploy or {}).get("scheduler") or {}
    if sched_cfg.get("idempotent_scorer_replay") is not None:
        return bool(sched_cfg["idempotent_scorer_replay"])
    return getattr(case, "backend", None) == "discovery_bench"


class _Selector:
    def __init__(self, adapter):
        self.adapter = adapter
    describe = lambda self: self.adapter.selector.describe()
    fit = lambda self, history: self.adapter.fit_selector(history)
    select = lambda self, *a, **kw: self.adapter.selector.select(*a, **kw)

class _Evaluator:
    def __init__(self, adapter, run_dir, *, max_workers: int = 1, storage=None, storage_prefix: str | None = None, idempotent_replay: bool = False):
        self.adapter, self.run_dir, self.max_workers, self._lock = adapter, Path(run_dir), max(1, int(max_workers)), threading.Lock()
        self.storage, self.storage_prefix, self.idempotent_replay = storage, storage_prefix, bool(idempotent_replay)
        if self.max_workers > 1:
            self.evaluate_batch = self._evaluate_batch
    _round_index = lambda self: int(read_json(self.run_dir / "budget.json")["metadata"]["engine_active_selection"]["round_idx"])
    evaluation_attempt_usage_key = lambda self, cand: f"r{self._round_index() + 1}:{cand.canonical_key}"
    evaluate = lambda self, cand: self._evaluate_one(cand, self._round_index())
    def _receipt_key(self, path: Path) -> str | None:
        return f"{self.storage_prefix.rstrip('/')}/receipts/{path.name}" if (self.storage is not None and self.storage_prefix) else None
    def _restore_receipts_if_missing(self, path: Path) -> None:
        key = self._receipt_key(path)
        if key is None or path.is_file():
            return
        if self.storage.exists(key):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.storage.read_bytes(key))
    def _put_receipt_with_retry(self, key: str, data: bytes) -> None:
        for attempt in range(3):
            try:
                self.storage.write_bytes(key, data)
                return
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(0.5 * (attempt + 1))
    def _append_receipt(self, path: Path, row: dict) -> None:
        line = json.dumps(row, ensure_ascii=False) + "\n"
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as out:
                out.write(line)
                out.flush()
                os.fsync(out.fileno())
            if (key := self._receipt_key(path)) is not None:
                self._put_receipt_with_retry(key, path.read_bytes())
    def _compact_receipts(self, path: Path, kept_keys: set[str] | None = None) -> None:
        with self._lock:
            if not path.is_file():
                return
            raw_rows = read_jsonl(path)
            latest: dict[str, dict] = {}
            for r in raw_rows:
                cid = r.get("candidate_id")
                if not cid:
                    continue
                latest[cid] = r
            preserved = [
                r for r in latest.values()
                if r.get("status") not in ("unknown", "infra_error")
                or (r.get("status") == "unknown" and not self.idempotent_replay)
            ]
            if not preserved:
                return
            if len(preserved) == len(raw_rows) and not any(r.get("in_flight") for r in raw_rows):
                return
            payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in preserved).encode("utf-8")
            tmp = path.with_suffix(".jsonl.tmp")
            with tmp.open("wb") as out:
                out.write(payload)
                out.flush()
                os.fsync(out.fileno())
            os.replace(tmp, path)
            if (key := self._receipt_key(path)) is not None:
                self._put_receipt_with_retry(key, payload)
    def _evaluate_one(self, candidate, round_index: int) -> EvaluationResult:
        path = self.run_dir / "receipts" / f"r{round_index + 1}.jsonl"
        with self._lock:
            self._restore_receipts_if_missing(path)
            saved = None
            for r in read_jsonl(path):
                if r.get("candidate_id") == candidate.canonical_key:
                    saved = r
        if saved is not None and saved.get("status") == "infra_error":
            saved = None
        if saved is not None and saved.get("status") == "unknown":
            if self.idempotent_replay:
                self._append_receipt(
                    path,
                    {
                        "candidate_id": candidate.canonical_key,
                        "status": "infra_error",
                        "superseded_reason": "idempotent_unknown_reclaimed",
                    },
                )
                saved = None
            else:
                err = EvaluationPaused(f"ambiguous saved scorer receipt for {candidate.canonical_key} (do not replay automatically)")
                err.ambiguous = True
                raise err
        if saved is not None:
            if isinstance(saved.get("public_receipt"), dict):
                public = saved["public_receipt"]
            else:
                st, err, keys = saved.get("status", "failed"), saved.get("error"), set(self.adapter.case.public["metric_keys"])
                reason = None if st == "succeeded" else "invalid_candidate" if st == "invalid" else "timeout" if isinstance(err, str) and err.startswith("TimeoutError:") else "scorer_failed"
                public = {"status": st, "reason": reason, "metrics": {k: v for k, v in (saved.get("metrics") or {}).items() if k in keys}}
                if st == "invalid":
                    fb = (saved.get("details") or {}).get("feedback")
                    if isinstance(fb, str) and fb.strip():
                        public["feedback"] = fb.strip()[:240]
        else:
            dispatched = [False]
            def _on_dispatch(info: dict) -> None:
                dispatched[0] = True
                marker = {
                    "candidate_id": candidate.canonical_key,
                    "status": "unknown",
                    "in_flight": True,
                    "owner_host": os.environ.get("OPENSANDBOX_ID") or os.uname().nodename,
                    "owner_pid": os.getpid(),
                    "started_at": time.time(),
                }
                if isinstance(info, dict):
                    for k in ("sandbox_id", "job_id"):
                        if info.get(k) is not None:
                            marker[k] = info[k]
                self._append_receipt(path, marker)
            try:
                with scorer_dispatch_hook(_on_dispatch):
                    public, private = self.adapter.evaluate(candidate)
            except ScorerInfraError as exc:
                def _safe_append(row: dict) -> None:
                    try:
                        self._append_receipt(path, row)
                    except Exception as rec_exc:  # noqa: BLE001
                        logger.warning("failed persisting scorer infra receipt for %s: %s", candidate.canonical_key, rec_exc)

                if getattr(exc, "ambiguous", False):
                    if self.idempotent_replay:
                        row = {
                            "candidate_id": candidate.canonical_key,
                            "status": "infra_error",
                            "error": str(exc),
                            "superseded_reason": "idempotent_ambiguous_reclaimed",
                        }
                        for k in ("sandbox_id", "job_id"):
                            if getattr(exc, k, None) is not None:
                                row[k] = getattr(exc, k)
                        _safe_append(row)
                        err = EvaluationPaused(f"reclaimable scorer failure for {candidate.canonical_key}: {exc}")
                        err.ambiguous = False
                        raise err from exc
                    row = {"candidate_id": candidate.canonical_key, "status": "unknown", "error": str(exc)}
                    for k in ("sandbox_id", "job_id"):
                        if getattr(exc, k, None) is not None:
                            row[k] = getattr(exc, k)
                    _safe_append(row)
                    err = EvaluationPaused(f"ambiguous scorer failure for {candidate.canonical_key}: {exc}")
                    err.ambiguous = True
                    raise err from exc
                if dispatched[0]:
                    _safe_append({"candidate_id": candidate.canonical_key, "status": "infra_error", "error": str(exc)})
                raise EvaluationPaused(str(exc)) from exc
            self._append_receipt(path, {"candidate_id": candidate.canonical_key, **private})
        return EvaluationResult(candidate.candidate_id, "timed_out" if public["reason"] == "timeout" else public["status"],
                                metrics=public["metrics"], metadata={"public_receipt": public})
    def _evaluate_batch(self, candidates):
        items = list(candidates)
        if not items:
            return []
        r_idx = self._round_index()
        receipt_path = self.run_dir / "receipts" / f"r{r_idx + 1}.jsonl"
        kept_keys = {c.canonical_key for c in items}
        try:
            if len(items) <= 1 or self.max_workers <= 1:
                return [self._evaluate_one(c, r_idx) for c in items]
            results, paused, fatal = [None] * len(items), None, None
            with ThreadPoolExecutor(max_workers=min(self.max_workers, len(items))) as pool:
                for i, cand, fut in [(i, c, pool.submit(self._evaluate_one, c, r_idx)) for i, c in enumerate(items)]:
                    try:
                        results[i] = fut.result()
                    except EvaluationPaused as exc:
                        if paused is None or (getattr(exc, "ambiguous", False) and not getattr(paused, "ambiguous", False)):
                            paused = exc
                    except TimeoutError as exc:
                        results[i] = EvaluationResult(cand.candidate_id, "timed_out", error=str(exc))
                    except Exception as exc:
                        results[i] = EvaluationResult(cand.candidate_id, "failed", error=str(exc))
                    except BaseException as exc:
                        fatal = fatal or exc
            if fatal is not None:
                raise fatal
            if paused is not None:
                raise paused
            return results
        finally:
            try:
                self._compact_receipts(receipt_path, kept_keys)
            except Exception as exc:  # noqa: BLE001
                logger.warning("receipt compaction failed for %s: %s", receipt_path, exc)

_BatchEvaluator = _Evaluator

def run_tts_campaign(case, teacher_ref, run_dir: Path, ctx, *, seed=0, resume=False):
    """Run or resume a teacher campaign through its registered gateway route."""
    execution, tts = getattr(ctx, "execution", None), ctx.deploy.get("tts") or {}
    sc = tts.get("sidecar") if isinstance(tts.get("sidecar"), dict) else {}
    tool_backend = getattr(execution, "tts_tools", None) or tts.get("tool_backend") or "gondolin"
    sidecar_mode = getattr(execution, "tts_sidecar", None) or sc.get("transport") or tts.get("sidecar_transport") or "docker"
    if tool_backend not in {"gondolin", "remote"} or sidecar_mode not in {"docker", "process"}:
        raise ValueError(f"unsupported tts configuration: tool_backend={tool_backend!r}, sidecar={sidecar_mode!r}")
    norm = (lambda p: Path(os.path.abspath(os.fspath(p)))) if sidecar_mode == "process" else (lambda p: Path(p).resolve())
    run_dir, data_root = norm(run_dir), norm(ctx.data_root)
    try:
        prefix = run_dir.relative_to(data_root).as_posix()
    except ValueError:
        prefix = run_dir.resolve().relative_to(data_root.resolve()).as_posix()
    run_dir.mkdir(parents=True, exist_ok=True)
    provider, model, commit = *resolve(ctx.providers, teacher_ref), _code_commit()
    sidecar_resources = {"cpus": case.campaign["leaves"] * 4 + 1, "memory_mb": case.campaign["leaves"] * 8192 + 1024, "cpu_overhead": 1, "memory_overhead_mb": 1024}
    if sidecar_mode == "docker":
        sidecar = sc.get("image") or tts["sidecar_image"]
        image_id = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}", sidecar], text=True).strip()
        transport, profile = DockerTransport(sidecar, run_dir, sidecar_resources=sidecar_resources, tool_backend=tool_backend, guest_cache=tts.get("guest_cache"), image_id=image_id), load_profile()
    else:
        sidecar = image_id = None
        transport = ProcessTransport(run_dir, harness_dir=sc.get("harness_dir") or tts.get("harness_dir"), node=sc.get("node") or tts.get("node") or "node",
                                     local_url=(ctx.deploy.get("gateway") or {}).get("local_url"), code_commit=commit)
        profile = yaml.safe_load(fp.read_text(encoding="utf-8")) if (fp := transport.resources() / "profile.yaml").is_file() else load_profile()
    sidecar_id, sb_provider, sb_profile, sb_provider_name, sb_profile_name = transport.identity(), None, None, None, None
    if tool_backend == "remote":
        sb_cfg = load_sandbox_config(ctx.deploy)
        sb_profile_name = getattr(execution, "profile", None) or tts.get("sandbox_profile") or sb_cfg.get("default_profile")
        if not sb_profile_name and len(pm := sb_cfg.get("profiles") or {}) == 1:
            sb_profile_name = next(iter(pm))
        if not sb_profile_name:
            raise ValueError("sandbox profile is required when tool_backend is 'remote'")
        sb_profile = resolve_profile(sb_profile_name, ctx.deploy)
        sb_provider_name, sb_provider = sb_profile["provider"], build_provider(sb_profile["provider"], ctx.deploy)
        assert_provider_allows_case(sb_provider, case, provider_name=sb_provider_name)
    route, lease_token = f"campaign-{case.case_id}-{run_dir.name}", uuid.uuid4().hex
    lease_sec = (ctx.deploy.get("scheduler") or {}).get("lease_sec")
    spec = {"route": route, "provider": provider.id, "model": model.id, "record_prefix": f"{prefix}/gateway", "record": "index",
            "output_cap": model.max_output_tokens, "start_seq": 1, "lease_token": lease_token,
            "tags": {"run_id": run_dir.name, "kind": "campaign", "task_id": case.case_id, "lease_id": lease_token}}
    if lease_sec is not None:
        spec["lease_sec"] = float(lease_sec)
    ctl_gw = resolve_local_gateway_url(ctx.deploy, fallback=ctx.gateway_url)
    try:
        endpoint = SimpleNamespace(base_url=_gateway(ctl_gw, "POST", "/_routes", spec)["base_url"], model=model.id, api_key=lease_token)
    except HTTPError as exc:
        if exc.code == 409:
            raise EpisodeBusyError(f"campaign route already active on gateway: {route}") from exc
        raise
    token, route_closed = _CANCEL_TOKEN.get(), threading.Event()
    def _close_route(force=False):
        if not route_closed.is_set():
            route_closed.set()
            try:
                if force:
                    gateway_json("DELETE", f"{ctl_gw.rstrip('/')}/_routes/{route}?lease_token={lease_token}&force=1", timeout=5.0)
                else:
                    _gateway(ctl_gw, "DELETE", f"/_routes/{route}?lease_token={lease_token}")
            except HTTPError as exc:
                if exc.code not in (403, 404):
                    raise
    if token is not None:
        token.add_hook(lambda: _close_route(force=True))
    warm_pool = getattr(ctx, "warm_scorer_pool", None)
    resident_pool = getattr(ctx, "resident_scorer_pool", None)
    scorer_kwargs = {}
    if warm_pool is not None:
        scorer_kwargs["warm_pool"] = warm_pool
    if resident_pool is not None:
        scorer_kwargs["resident_pool"] = resident_pool
    scorer = build_scorer_runner(execution, ctx.deploy, **scorer_kwargs)
    adapter, meta_path = CaseAdapter(case, scorer=scorer), run_dir / "run.json"
    if resume:
        metadata = {k: v for k, v in read_json(meta_path).items() if k not in ("stop_reason", "stop_round")}
        prev_commit = metadata.get("code_commit")
        if prev_commit and prev_commit != commit:
            hist = list(metadata.get("commit_history") or [])
            if prev_commit not in hist:
                hist.append(prev_commit)
            metadata["commit_history"] = hist
        metadata.update(tool_backend=tool_backend, sidecar=sidecar_id, sidecar_image=image_id, code_commit=commit)
    else:
        metadata = {
            "case_id": case.case_id, "case_version": case.version, "profile_version": profile["version"], "selector": case.bo["selector"],
            "seed": seed, "sidecar_image": image_id, "sidecar": sidecar_id, "tool_backend": tool_backend, "sandbox": None,
            "guest_image": case.images.get("task_image") if tool_backend == "gondolin" else None, "model": model.id, "provider": provider.id,
            "api": provider.api, "reasoning_visibility": model.reasoning_visibility, "gateway_route": route,
            "guest": tts.get("guest_label", "same-source") if tool_backend == "gondolin" else tts.get("guest_label"),
            "base_url": provider.base_url, "rounds": case.campaign["rounds"], "n": case.candidate["submit_max"], "k": case.bo["selector"]["k"],
            "thinking": model.thinking, "context_window": model.context_window, "started_at": _now(), "code_commit": commit,
            "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TORCH_NUM_THREADS")}}
    usage_cache, replay_errors, last_round, state = {}, set(), -1, "failed"
    def sync(st="running", *, pull_gateway=False):
        if token is not None and token.cancelled:
            return
        gw_dir = run_dir / "gateway"
        if (pull_gateway or not (gw_dir / "index.jsonl").is_file()) and hasattr(ctx.storage, "exists") and hasattr(ctx.storage, "get_tree"):
            gw_prefix = f"{prefix}/gateway"
            if ctx.storage.exists(f"{gw_prefix}/_tree.tar.zst") or ctx.storage.exists(f"{gw_prefix}/index.jsonl"):
                ctx.storage.get_tree(gw_prefix, gw_dir)
        ckpt, gw_rows = run_dir / "checkpoint.json", read_jsonl(gw_dir / "index.jsonl")
        by_id = {r["client_request_id"]: r for r in gw_rows if r.get("client_request_id")}
        pending = [{"seq": rid, "response_file": str(si.parent / e["response"]["artifact"]), "status": by_id[rid]["status"],
                    "content_type": by_id[rid].get("response_content_type", "text/event-stream")}
                   for si in (run_dir / "harness").rglob("provider_index.jsonl") for e in read_jsonl(si)
                   if e.get("type") == "provider_exchange" and (rid := e.get("requestId")) not in usage_cache and rid in by_id
                   and by_id[rid].get("status") is not None and 200 <= by_id[rid]["status"] < 300]
        replay_ok = True
        try:
            for rid, nr in replay_exchanges(run_dir, pending, api=provider.api, model_id=model.id, context_window=model.context_window).items():
                if not nr.get("replay_error") and isinstance(nr.get("message"), dict):
                    usage_cache[rid] = nr["message"].get("usage") or {}
                    replay_errors.discard(rid)
                else:
                    replay_errors.add(rid)
        except Exception as exc:  # noqa: BLE001
            replay_ok = False
            replay_errors.update(item["seq"] for item in pending)
            logger.warning("replay_exchanges failed during sync for %s; preserving existing usage_cache: %s", run_dir, exc)
        in_tok = sum(u.get("input", 0) + u.get("cacheRead", 0) + u.get("cacheWrite", 0) for u in usage_cache.values())
        out_tok = sum(u.get("output", 0) for u in usage_cache.values())
        updates = {
            "state": st,
            "next_round": read_json(ckpt)["state"]["next_round"] if ckpt.exists() else 0,
            "calls": len(gw_rows),
            "replay_errors": sorted(replay_errors),
        }
        if replay_ok or "input_tokens" not in metadata:
            updates["input_tokens"] = in_tok
        if replay_ok or "output_tokens" not in metadata:
            updates["output_tokens"] = out_tok
        metadata.update(**updates)
        from ldm_rl.sandbox.config import configured_provider_env_keys
        from ldm_rl.tts.runtime import _sanitize_base_env, sanitize_campaign_artifacts
        stripped = configured_provider_env_keys(ctx.deploy)
        if isinstance(al := metadata.get("alignment"), dict) and isinstance(al.get("guestEnv"), dict):
            metadata["alignment"] = {**al, "guestEnv": _sanitize_base_env(al["guestEnv"], stripped)}
        sanitize_campaign_artifacts(run_dir, stripped_keys=stripped)
        atomic_json_write(meta_path, metadata)
        ctx.storage.put_tree(prefix, run_dir, plain=("run.json", "checkpoint.json"))
        fields = ("case_id", "provider", "api", "model", "reasoning_visibility", "rounds", "next_round", "state", "calls", "input_tokens", "output_tokens", "profile_version", "code_commit")
        ctx.index.upsert("campaigns", [{"run_id": run_dir.name, **{k: metadata[k] for k in fields if k in metadata}}])
    def hook(rt):
        ckpt = rt.checkpoint
        def save(st):
            nonlocal last_round
            if token is not None and token.cancelled:
                raise EpisodeCancelledError(f"campaign lease lost during run: {run_dir}")
            path = ckpt(st)
            if (cur := st.get("next_round", 0)) > last_round:
                last_round = cur
                sync()
            return path
        rt.checkpoint = save
    caught_exc: BaseException | None = None
    require_final_sync = False
    try:
        with TeacherPi(case, profile, endpoint, run_dir, provider=provider, model=model, seed=seed, sidecar_image=sidecar,
                       guest_dir=tts.get("guest_dir"), guest_cache=tts.get("guest_cache"), task_id=tts.get("guest_task_id", "discovery_suite"),
                       transport=transport, tool_backend=tool_backend, sandbox_provider=sb_provider, sandbox_profile=sb_profile,
                       sandbox_provider_name=sb_provider_name, sandbox_profile_name=sb_profile_name, deploy=ctx.deploy,
                       standby_pool=getattr(ctx, "standby_pool", None)) as runtime:
            guest_obj = getattr(runtime, "guest", None)
            metadata.update(sidecar_resources=runtime.sidecar_resources, alignment=runtime.alignment,
                            guest_image=guest_obj.image_ref if guest_obj is not None else None,
                            tool_backend=tool_backend, sidecar=sidecar_id, sandbox=getattr(runtime, "remote_environment", None))
            atomic_json_write(meta_path, metadata)
            rounds, n, k = case.campaign["rounds"], case.candidate["submit_max"], case.bo["selector"]["k"]
            workers = max(1, int(((ctx.deploy.get("scheduler") or {}).get("slots") or {}).get("scorer", 1)))
            if warm_pool is not None and getattr(warm_pool, "max_total_sandboxes", None):
                workers = min(workers, max(1, int(warm_pool.max_total_sandboxes)))
            recipe = CampaignRecipe(task_spec=adapter.task_spec(bo_pool_size=case.bo["selector"]["pool_size"], seed=seed),
                                    expander=TeacherTreeExpander(runtime, adapter), candidate_domain=adapter.domain,
                                    evaluator=_Evaluator(adapter, run_dir, max_workers=workers, storage=ctx.storage, storage_prefix=prefix,
                                                         idempotent_replay=_resolve_idempotent_replay(case, ctx.deploy)),
                                    selector=_Selector(adapter), surrogate_encoder=adapter.encoder)
            budget = CampaignBudget(rounds=rounds, reservoir_size=4 * n, batch_size=k, target_observations=rounds * k, max_empty_reservoir_rounds=rounds)
            try:
                result = run_campaign(CampaignRequest(run_dir=run_dir, budget=budget, resume=resume, runtime_hook=hook), recipe)
            except MainNoBrief as exc:
                metadata.update(stop_reason="main_no_brief", stop_round=exc.round_index)
                state = "stopped_main_no_brief"
                require_final_sync = True
                caught_exc = exc
                raise
            except EvaluationPaused as exc:
                state = "paused_evaluation"
                caught_exc = exc
                raise
            except BaseException as exc:
                caught_exc = exc
                raise
            state = "completed" if result.engine.state.next_round >= rounds else "stopped"
            if token is not None and token.cancelled:
                raise EpisodeCancelledError(f"campaign lease lost before completion: {run_dir}")
            require_final_sync = True
            return result
    except BaseException as exc:
        if caught_exc is None:
            caught_exc = exc
        raise
    finally:
        try:
            _close_route(force=bool(token is not None and token.cancelled))
        finally:
            if token is None or not token.cancelled:
                metadata["ended_at"] = _now()
                paid_or_committed = has_paid_or_committed_work(run_dir)
                if state == "failed" and last_round <= 0 and not paid_or_committed:
                    logger.warning("skipping OSS upload for uncommitted failed R0 campaign at %s", run_dir)
                    (run_dir / "campaign.json").unlink(missing_ok=True)
                    metadata.update(state=state, next_round=0)
                    try:
                        atomic_json_write(meta_path, metadata)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("failed writing local metadata for failed R0 campaign %s: %s", run_dir, exc)
                elif require_final_sync or (caught_exc is not None and is_quota_or_auth_error(caught_exc) and paid_or_committed):
                    sync(state, pull_gateway=True)
                else:
                    try:
                        sync(state, pull_gateway=True)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("final campaign sync failed for %s: %s", run_dir, exc)
