"""Run a teacher campaign with the shared LDM engine."""

import json
import os
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from urllib.request import ProxyHandler, Request, build_opener

import yaml
from ldm_tts.campaign import CampaignBudget, CampaignRecipe, CampaignRequest, run_campaign
from ldm_tts.contracts import EvaluationResult
from ldm_tts.contracts.evaluation import EvaluationPaused
from ldm_tts.engine.run_store import atomic_json_write

from ldm_rl.cases.adapter import CaseAdapter
from ldm_rl.cases.scorer import ScorerInfraError, build_scorer_runner
from ldm_rl.normalize import normalize_responses
from ldm_rl.profile import load_profile
from ldm_rl.providers.config import resolve
from ldm_rl.sandbox.config import build_provider, load_sandbox_config, resolve_profile
from ldm_rl.tts.coordinator import MainNoBrief
from ldm_rl.tts.expander import TeacherTreeExpander
from ldm_rl.tts.runtime import TeacherPi
from ldm_rl.tts.transport import DockerTransport, ProcessTransport


def _now():
    return datetime.now(UTC).isoformat()


def _code_commit():
    if commit := os.environ.get("LDM_RL_COMMIT") or os.environ.get("LDMRL_CODE_COMMIT"):
        return commit
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
            capture_output=True, text=True, check=False,
        )
    except FileNotFoundError:
        return "unknown"
    return result.stdout.strip() if result.returncode == 0 else "unknown"


class _Selector:
    def __init__(self, adapter):
        self.adapter = adapter

    def describe(self):
        return self.adapter.selector.describe()

    def fit(self, history):
        self.adapter.fit_selector(history)

    def select(self, *args, **kwargs):
        return self.adapter.selector.select(*args, **kwargs)


class _Evaluator:
    def __init__(self, adapter, run_dir):
        self.adapter, self.run_dir = adapter, Path(run_dir)
        self._lock = threading.Lock()

    def _round_index(self) -> int:
        budget = json.loads((self.run_dir / "budget.json").read_text(encoding="utf-8"))
        return int(budget["metadata"]["engine_active_selection"]["round_idx"])

    def evaluation_attempt_usage_key(self, candidate) -> str:
        return f"r{self._round_index() + 1}:{candidate.canonical_key}"

    def _saved_receipt(self, path: Path, candidate_key: str) -> dict | None:
        if not path.is_file():
            return None
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("candidate_id") == candidate_key:
                return row
        return None

    def _public_from_receipt(self, row: dict) -> dict:
        if isinstance(row.get("public_receipt"), dict):
            return row["public_receipt"]
        status = row.get("status", "failed")
        if status == "succeeded":
            reason = None
        elif status == "invalid":
            reason = "invalid_candidate"
        elif isinstance(row.get("error"), str) and row["error"].startswith("TimeoutError:"):
            reason = "timeout"
        else:
            reason = "scorer_failed"
        metric_keys = set(self.adapter.case.public["metric_keys"])
        metrics = {k: v for k, v in (row.get("metrics") or {}).items() if k in metric_keys}
        return {"status": status, "reason": reason, "metrics": metrics}

    def _evaluate_one(self, candidate, round_index: int) -> EvaluationResult:
        path = self.run_dir / "receipts" / f"r{round_index + 1}.jsonl"
        try:
            with self._lock:
                saved = self._saved_receipt(path, candidate.canonical_key)
        except OSError as exc:
            raise EvaluationPaused(f"failed to read receipt {path}: {exc}") from exc
        if saved is not None:
            public = self._public_from_receipt(saved)
        else:
            try:
                public, private = self.adapter.evaluate(candidate)
            except ScorerInfraError as exc:
                raise EvaluationPaused(str(exc)) from exc
            line = json.dumps({"candidate_id": candidate.canonical_key, **private}, ensure_ascii=False) + "\n"
            try:
                with self._lock:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("a", encoding="utf-8") as out:
                        out.write(line)
                        out.flush()
            except OSError as exc:
                raise EvaluationPaused(f"failed to write receipt {path}: {exc}") from exc
        status = public["status"]
        if public["reason"] == "timeout":
            status = "timed_out"
        return EvaluationResult(candidate.candidate_id, status, metrics=public["metrics"],
                                metadata={"public_receipt": public})

    def evaluate(self, candidate):
        return self._evaluate_one(candidate, self._round_index())


class _BatchEvaluator(_Evaluator):
    def __init__(self, adapter, run_dir, *, max_workers: int):
        super().__init__(adapter, run_dir)
        self.max_workers = max(1, int(max_workers))

    def evaluate_batch(self, candidates):
        items = list(candidates)
        if not items:
            return []
        round_index = self._round_index()
        workers = min(self.max_workers, len(items))
        if workers <= 1:
            return [self._evaluate_one(c, round_index) for c in items]
        results = [None] * len(items)
        paused = None
        fatal = None
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [(idx, cand, pool.submit(self._evaluate_one, cand, round_index))
                       for idx, cand in enumerate(items)]
            for idx, cand, fut in futures:
                try:
                    results[idx] = fut.result()
                except EvaluationPaused as exc:
                    if paused is None:
                        paused = exc
                except TimeoutError as exc:
                    results[idx] = EvaluationResult(cand.candidate_id, "timed_out", error=str(exc))
                except Exception as exc:  # noqa: BLE001 - isolate single-candidate errors within batch
                    results[idx] = EvaluationResult(cand.candidate_id, "failed", error=str(exc))
                except BaseException as exc:
                    if fatal is None:
                        fatal = exc
        if fatal is not None:
            raise fatal
        if paused is not None:
            raise paused
        return results


def _gateway(url, method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    request = Request(url.rstrip("/") + path, data=data, method=method,
                      headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(request, timeout=60) as response:
        return json.load(response)


def _resolve_tts_modes(execution, deploy):
    tts = deploy.get("tts") or {}
    sidecar_cfg = tts.get("sidecar") if isinstance(tts.get("sidecar"), dict) else {}
    tool_backend = (
        (execution.tts_tools if execution is not None and execution.tts_tools else None)
        or tts.get("tool_backend")
        or "gondolin"
    )
    sidecar_mode = (
        (execution.tts_sidecar if execution is not None and execution.tts_sidecar else None)
        or sidecar_cfg.get("transport")
        or tts.get("sidecar_transport")
        or "docker"
    )
    if tool_backend not in {"gondolin", "remote"}:
        raise ValueError(f"unsupported tts tool_backend: {tool_backend!r}")
    if sidecar_mode not in {"docker", "process"}:
        raise ValueError(f"unsupported tts sidecar transport: {sidecar_mode!r}")
    return tool_backend, sidecar_mode, tts, sidecar_cfg


def run_tts_campaign(case, teacher_ref, run_dir: Path, ctx, *, seed=0, resume=False):
    """Run or resume a teacher campaign through its registered gateway route."""
    execution = getattr(ctx, "execution", None)
    tool_backend, sidecar_mode, tts, sidecar_cfg = _resolve_tts_modes(execution, ctx.deploy)
    if sidecar_mode == "process":
        run_dir = Path(os.path.abspath(os.fspath(run_dir)))
        data_root = Path(os.path.abspath(os.fspath(ctx.data_root)))
    else:
        run_dir = Path(run_dir).resolve()
        data_root = Path(ctx.data_root).resolve()
    try:
        prefix = run_dir.relative_to(data_root).as_posix()
    except ValueError:
        prefix = run_dir.resolve().relative_to(data_root.resolve()).as_posix()
    run_dir.mkdir(parents=True, exist_ok=True)
    provider, model = resolve(ctx.providers, teacher_ref)
    commit = _code_commit()

    cpus, guest_memory_mb, sidecar_cpu_overhead, sidecar_memory_overhead_mb = 4, 8192, 1, 1024
    sidecar_resources = {
        "cpus": case.campaign["leaves"] * cpus + sidecar_cpu_overhead,
        "memory_mb": case.campaign["leaves"] * guest_memory_mb + sidecar_memory_overhead_mb,
        "cpu_overhead": sidecar_cpu_overhead,
        "memory_overhead_mb": sidecar_memory_overhead_mb,
    }
    if sidecar_mode == "docker":
        sidecar = sidecar_cfg.get("image") or tts["sidecar_image"]
        image_id = subprocess.check_output(
            ["docker", "image", "inspect", "--format", "{{.Id}}", sidecar], text=True
        ).strip()
        transport = DockerTransport(
            sidecar,
            run_dir,
            sidecar_resources=sidecar_resources,
            tool_backend=tool_backend,
            guest_cache=tts.get("guest_cache"),
            image_id=image_id,
        )
        profile = load_profile()
    else:
        sidecar = None
        image_id = None
        local_url = (ctx.deploy.get("gateway") or {}).get("local_url")
        transport = ProcessTransport(
            run_dir,
            harness_dir=sidecar_cfg.get("harness_dir") or tts.get("harness_dir"),
            node=sidecar_cfg.get("node") or tts.get("node") or "node",
            local_url=local_url,
            code_commit=commit,
        )
        frozen_profile = transport.resources() / "profile.yaml"
        profile = (
            yaml.safe_load(frozen_profile.read_text(encoding="utf-8"))
            if frozen_profile.is_file()
            else load_profile()
        )
    sidecar_identity = transport.identity()

    sandbox_provider = sandbox_profile = sandbox_provider_name = sandbox_profile_name = None
    if tool_backend == "remote":
        sandbox_cfg = load_sandbox_config(ctx.deploy)
        sandbox_profile_name = (
            (execution.profile if execution is not None and execution.profile else None)
            or tts.get("sandbox_profile")
            or sandbox_cfg.get("default_profile")
        )
        if not sandbox_profile_name:
            profiles_map = sandbox_cfg.get("profiles") or {}
            if len(profiles_map) == 1:
                sandbox_profile_name = next(iter(profiles_map))
        if not sandbox_profile_name:
            raise ValueError("sandbox profile is required when tool_backend is 'remote'")
        sandbox_profile = resolve_profile(sandbox_profile_name, ctx.deploy)
        sandbox_provider_name = sandbox_profile["provider"]
        sandbox_provider = build_provider(sandbox_provider_name, ctx.deploy)

    route = f"campaign-{case.case_id}-{run_dir.name}"
    spec = {"route": route, "provider": provider.id, "model": model.id,
            "record_prefix": f"{prefix}/gateway", "record": "index",
            "output_cap": model.max_output_tokens, "start_seq": 1,
            "tags": {"run_id": run_dir.name, "kind": "campaign", "task_id": case.case_id}}
    endpoint = SimpleNamespace(base_url=_gateway(ctx.gateway_url, "POST", "/_routes", spec)["base_url"], model=model.id)
    adapter = CaseAdapter(case, scorer=build_scorer_runner(execution, ctx.deploy))
    metadata_path = run_dir / "run.json"
    if resume:
        metadata = json.loads(metadata_path.read_text())
        metadata.pop("stop_reason", None)
        metadata.pop("stop_round", None)
        metadata.update(tool_backend=tool_backend, sidecar=sidecar_identity, sidecar_image=image_id)
    else:
        metadata = {
            "case_id": case.case_id, "case_version": case.version, "profile_version": profile["version"],
            "selector": case.bo["selector"], "seed": seed, "sidecar_image": image_id,
            "sidecar": sidecar_identity, "tool_backend": tool_backend, "sandbox": None,
            "guest_image": case.images.get("task_image") if tool_backend == "gondolin" else None,
            "model": model.id, "provider": provider.id, "api": provider.api,
            "reasoning_visibility": model.reasoning_visibility,
            "gateway_route": route,
            "guest": tts.get("guest_label", "same-source") if tool_backend == "gondolin" else tts.get("guest_label"),
            "base_url": provider.base_url, "rounds": case.campaign["rounds"],
            "n": case.candidate["submit_max"], "k": case.bo["selector"]["k"],
            "thinking": model.thinking, "context_window": model.context_window,
            "started_at": _now(), "code_commit": commit,
            "threads": {name: os.environ.get(name) for name in
                        ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TORCH_NUM_THREADS")},
        }

    usage_cache = {}

    def sync(state="running"):
        checkpoint = run_dir / "checkpoint.json"
        next_round = json.loads(checkpoint.read_text())["state"]["next_round"] if checkpoint.exists() else 0
        index_path = run_dir / "gateway/index.jsonl"
        gateway_rows = [json.loads(line) for line in index_path.read_text().splitlines() if line.strip()] \
            if index_path.exists() else []
        by_id = {row["client_request_id"]: row for row in gateway_rows if row.get("client_request_id")}
        pending = []
        for sidecar_index in (run_dir / "harness").rglob("provider_index.jsonl"):
            for line in sidecar_index.read_text().splitlines():
                entry = json.loads(line)
                request_id = entry.get("requestId")
                if entry.get("type") != "provider_exchange" or request_id in usage_cache or request_id not in by_id:
                    continue
                row = by_id[request_id]
                response = sidecar_index.parent / entry["response"]["artifact"]
                if row.get("status") is None or not 200 <= row["status"] < 300 or not response.is_file():
                    continue
                pending.append({"id": request_id, "api": provider.api, "model": model.id,
                                "context_window": model.context_window, "status": row["status"],
                                "content_type": row.get("response_content_type", "text/event-stream"),
                                "response_path": str(response)})
        for request_id, normalized in normalize_responses(pending).items():
            usage_cache[request_id] = normalized["message"].get("usage") or {}
        input_tokens = sum(u.get("input", 0) + u.get("cacheRead", 0) + u.get("cacheWrite", 0)
                           for u in usage_cache.values())
        output_tokens = sum(u.get("output", 0) for u in usage_cache.values())
        metadata.update(state=state, next_round=next_round, calls=len(gateway_rows),
                        input_tokens=input_tokens, output_tokens=output_tokens)
        atomic_json_write(metadata_path, metadata)
        ctx.storage.put_tree(prefix, run_dir, plain=("run.json", "checkpoint.json"))
        fields = ("case_id", "provider", "api", "model", "reasoning_visibility", "rounds", "next_round",
                  "state", "calls", "input_tokens", "output_tokens", "profile_version", "code_commit")
        ctx.index.upsert("campaigns", [{"run_id": run_dir.name, **{k: metadata[k] for k in fields if k in metadata}}])

    last_round = -1

    def hook(runtime):
        nonlocal last_round
        checkpoint = runtime.checkpoint

        def save(state):
            nonlocal last_round
            path = checkpoint(state)
            current = state.get("next_round", 0)
            if current > last_round:
                last_round = current
                sync()
            return path
        runtime.checkpoint = save

    state = "failed"
    try:
        with TeacherPi(
            case, profile, endpoint, run_dir, provider=provider, model=model, seed=seed,
            sidecar_image=sidecar, guest_dir=tts.get("guest_dir"), guest_cache=tts.get("guest_cache"),
            task_id=tts.get("guest_task_id", "discovery_suite"),
            transport=transport, tool_backend=tool_backend,
            sandbox_provider=sandbox_provider, sandbox_profile=sandbox_profile,
            sandbox_provider_name=sandbox_provider_name, sandbox_profile_name=sandbox_profile_name,
            deploy=ctx.deploy,
        ) as runtime:
            guest_obj = getattr(runtime, "guest", None)
            remote_env = getattr(runtime, "remote_environment", None)
            metadata.update(
                sidecar_resources=runtime.sidecar_resources,
                alignment=runtime.alignment,
                guest_image=guest_obj.image_ref if guest_obj is not None else None,
                tool_backend=tool_backend,
                sidecar=sidecar_identity,
                sandbox=remote_env,
            )
            atomic_json_write(metadata_path, metadata)
            expander = TeacherTreeExpander(runtime, adapter)
            rounds, n, k = case.campaign["rounds"], case.candidate["submit_max"], case.bo["selector"]["k"]
            budget = CampaignBudget(rounds=rounds, reservoir_size=4 * n, batch_size=k,
                                    target_observations=rounds * k, max_empty_reservoir_rounds=rounds)
            task_spec = adapter.task_spec(bo_pool_size=case.bo["selector"]["pool_size"], seed=seed)
            scorer_workers = max(1, int(((ctx.deploy.get("scheduler") or {}).get("slots") or {}).get("scorer", 1)))
            evaluator = (_BatchEvaluator(adapter, run_dir, max_workers=scorer_workers)
                         if scorer_workers > 1 else _Evaluator(adapter, run_dir))
            recipe = CampaignRecipe(task_spec=task_spec, expander=expander, candidate_domain=adapter.domain,
                                    evaluator=evaluator, selector=_Selector(adapter),
                                    surrogate_encoder=adapter.encoder)
            try:
                result = run_campaign(CampaignRequest(run_dir=run_dir, budget=budget, resume=resume,
                                                      runtime_hook=hook), recipe)
            except MainNoBrief as exc:
                metadata.update(stop_reason="main_no_brief", stop_round=exc.round_index)
                state = "stopped_main_no_brief"
                raise
            except EvaluationPaused:
                state = "paused_evaluation"
                raise
            state = "completed" if result.engine.state.next_round >= rounds else "stopped"
            return result
    finally:
        try:
            _gateway(ctx.gateway_url, "DELETE", "/_routes/" + route)
        finally:
            metadata["ended_at"] = _now()
            sync(state)
