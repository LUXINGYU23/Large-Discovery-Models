"""Run a teacher campaign with the shared LDM engine."""

import json
import math
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from urllib.request import ProxyHandler, Request, build_opener

from discovery_suite.campaign import candidate_task_spec
from ldm_tts.campaign import CampaignBudget, CampaignRecipe, CampaignRequest, run_campaign
from ldm_tts.contracts import EvaluationResult
from ldm_tts.engine.run_store import atomic_json_write
from ldm_tts.optimization.gp import RBFGPSurrogate

from ldm_rl.cases.adapter import CaseAdapter
from ldm_rl.normalize import normalize_responses
from ldm_rl.profile import load_profile
from ldm_rl.providers.config import resolve
from ldm_rl.tts.coordinator import MainNoBrief
from ldm_rl.tts.expander import TeacherTreeExpander
from ldm_rl.tts.runtime import TeacherPi


def _now():
    return datetime.now(UTC).isoformat()


def _code_commit():
    if commit := os.environ.get("LDM_RL_COMMIT"):
        return commit
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
        capture_output=True, text=True, check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


class _Selector:
    def __init__(self, adapter):
        self.adapter = adapter

    def describe(self):
        return self.adapter.selector.describe()

    def fit(self, history):
        selector, case = self.adapter.selector, self.adapter.case
        selector.fit(history)
        gp = case.bo["gp"]
        selector.gp = RBFGPSurrogate(
            selector.history, feature_version=self.adapter.encoder.version,
            lengthscale=math.sqrt(self.adapter.encoder.dimension),
            feature_scale_floor=gp["feature_scale_floor"], min_training_observations=gp["min_fit"],
        )

    def select(self, *args, **kwargs):
        return self.adapter.selector.select(*args, **kwargs)


class _Evaluator:
    def __init__(self, adapter, run_dir):
        self.adapter, self.run_dir = adapter, run_dir

    def evaluate(self, candidate):
        budget = json.loads((self.run_dir / "budget.json").read_text())
        round_index = budget["metadata"]["engine_active_selection"]["round_idx"]
        public, private = self.adapter.evaluate(candidate)
        path = self.run_dir / "receipts" / f"r{round_index + 1}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as out:
            out.write(json.dumps({"candidate_id": candidate.canonical_key, **private}, ensure_ascii=False) + "\n")
        status = public["status"]
        if public["reason"] == "timeout":
            status = "timed_out"
        return EvaluationResult(candidate.candidate_id, status, metrics=public["metrics"],
                                metadata={"public_receipt": public})


def _gateway(url, method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    request = Request(url.rstrip("/") + path, data=data, method=method,
                      headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(request, timeout=60) as response:
        return json.load(response)


def run_tts_campaign(case, teacher_ref, run_dir: Path, ctx, *, seed=0, resume=False):
    """Run or resume a teacher campaign through its registered gateway route."""
    run_dir = Path(run_dir).resolve()
    data_root = Path(ctx.data_root).resolve()
    prefix = run_dir.relative_to(data_root).as_posix()
    run_dir.mkdir(parents=True, exist_ok=True)
    provider, model = resolve(ctx.providers, teacher_ref)
    profile = load_profile()
    tts = ctx.deploy["tts"]
    sidecar = tts["sidecar_image"]
    image_id = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}", sidecar], text=True).strip()
    route = f"campaign-{case.case_id}-{run_dir.name}"
    spec = {"route": route, "provider": provider.id, "model": model.id,
            "record_prefix": f"{prefix}/gateway", "record": "index",
            "output_cap": model.max_output_tokens, "start_seq": 1,
            "tags": {"run_id": run_dir.name, "kind": "campaign", "task_id": case.case_id}}
    endpoint = SimpleNamespace(base_url=_gateway(ctx.gateway_url, "POST", "/_routes", spec)["base_url"], model=model.id)
    adapter = CaseAdapter(case)
    metadata_path = run_dir / "run.json"
    if resume:
        metadata = json.loads(metadata_path.read_text())
        metadata.pop("stop_reason", None)
        metadata.pop("stop_round", None)
    else:
        metadata = {
            "case_id": case.case_id, "case_version": case.version, "profile_version": profile["version"],
            "selector": case.bo["selector"], "seed": seed, "sidecar_image": image_id,
            "guest_image": case.images.get("task_image"), "model": model.id,
            "provider": provider.id, "api": provider.api, "reasoning_visibility": model.reasoning_visibility,
            "gateway_route": route, "guest": tts.get("guest_label", "same-source"),
            "base_url": provider.base_url, "rounds": case.campaign["rounds"],
            "n": case.candidate["submit_max"], "k": case.bo["selector"]["k"],
            "thinking": model.thinking, "context_window": model.context_window, "started_at": _now(), "code_commit": _code_commit(),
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
            sidecar_image=sidecar, guest_dir=tts["guest_dir"], guest_cache=tts["guest_cache"],
            task_id=tts.get("guest_task_id", "discovery_suite"),
        ) as runtime:
            metadata.update(sidecar_resources=runtime.sidecar_resources, alignment=runtime.alignment,
                            guest_image=runtime.guest.image_ref)
            atomic_json_write(metadata_path, metadata)
            expander = TeacherTreeExpander(runtime, adapter)
            rounds, n, k = case.campaign["rounds"], case.candidate["submit_max"], case.bo["selector"]["k"]
            budget = CampaignBudget(rounds=rounds, reservoir_size=4 * n, batch_size=k,
                                    target_observations=rounds * k, max_empty_reservoir_rounds=rounds)
            task_spec = candidate_task_spec(adapter.ds_id, bo_pool_size=case.bo["selector"]["pool_size"], seed=seed)
            recipe = CampaignRecipe(task_spec=task_spec, expander=expander, candidate_domain=adapter.domain,
                                    evaluator=_Evaluator(adapter, run_dir), selector=_Selector(adapter),
                                    surrogate_encoder=adapter.encoder)
            try:
                result = run_campaign(CampaignRequest(run_dir=run_dir, budget=budget, resume=resume,
                                                      runtime_hook=hook), recipe)
            except MainNoBrief as exc:
                metadata.update(stop_reason="main_no_brief", stop_round=exc.round_index)
                state = "stopped_main_no_brief"
                raise
            state = "completed" if result.engine.state.next_round >= rounds else "stopped"
            return result
    finally:
        try:
            _gateway(ctx.gateway_url, "DELETE", "/_routes/" + route)
        finally:
            metadata["ended_at"] = _now()
            sync(state)
