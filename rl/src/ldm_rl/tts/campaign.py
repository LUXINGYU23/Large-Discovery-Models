"""Run a teacher campaign with the shared LDM engine."""

import json
import math
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from discovery_suite.campaign import candidate_task_spec
from ldm_tts.campaign import CampaignBudget, CampaignRecipe, CampaignRequest, run_campaign
from ldm_tts.contracts import EvaluationResult
from ldm_tts.engine.run_store import atomic_json_write
from ldm_tts.optimization.gp import RBFGPSurrogate

from ldm_rl.cases.adapter import CaseAdapter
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


def run_tts_campaign(
    case, profile, endpoint, run_dir: Path, *, seed=0, resume=False,
    sidecar_cpu_overhead=1, sidecar_memory_overhead_mb=1024,
):
    """Run or resume one campaign; runtime paths come from LDM_TTS_* environment variables."""
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    sidecar = os.environ["LDM_TTS_SIDECAR_IMAGE"]
    image_id = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}", sidecar], text=True).strip()
    if endpoint.api != "openai-responses":
        raise ValueError("teacher endpoint requires OpenAI Responses")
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
            "guest_image": case.images.get("task_image"), "model": endpoint.model,
            "guest": os.environ.get(
                "LDM_TTS_GUEST_LABEL",
                "lightweight-ds (format only)"
                if os.environ.get("LDM_TTS_GUEST_TASK_ID", "discovery_suite") == "discovery_suite"
                else "same-source",
            ),
            "base_url": endpoint.base_url, "rounds": case.campaign["rounds"],
            "n": case.candidate["submit_max"], "k": case.bo["selector"]["k"],
            "thinking": profile["model"]["thinking"], "started_at": _now(),
            "code_commit": _code_commit(),
            "threads": {name: os.environ.get(name) for name in
                        ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TORCH_NUM_THREADS")},
        }
    with TeacherPi(
        case, profile, endpoint, run_dir, seed=seed, key_file=os.environ["LDM_TTS_KEY_FILE"],
        sidecar_image=sidecar, guest_dir=os.environ["LDM_TTS_GUEST_DIR"],
        guest_cache=os.environ["LDM_TTS_GUEST_CACHE"],
        sidecar_cpu_overhead=sidecar_cpu_overhead, sidecar_memory_overhead_mb=sidecar_memory_overhead_mb,
    ) as runtime:
        metadata["sidecar_resources"] = runtime.sidecar_resources
        metadata["alignment"] = runtime.alignment
        metadata["guest_image"] = runtime.guest.image_ref
        atomic_json_write(metadata_path, metadata)
        expander = TeacherTreeExpander(runtime, adapter)
        rounds, n, k = case.campaign["rounds"], case.candidate["submit_max"], case.bo["selector"]["k"]
        budget = CampaignBudget(rounds=rounds, reservoir_size=4 * n, batch_size=k,
                                target_observations=rounds * k, max_empty_reservoir_rounds=rounds)
        spec = candidate_task_spec(adapter.ds_id, bo_pool_size=case.bo["selector"]["pool_size"], seed=seed)
        recipe = CampaignRecipe(task_spec=spec, expander=expander, candidate_domain=adapter.domain,
                                evaluator=_Evaluator(adapter, run_dir), selector=_Selector(adapter),
                                surrogate_encoder=adapter.encoder)
        try:
            result = run_campaign(CampaignRequest(run_dir=run_dir, budget=budget, resume=resume), recipe)
        except MainNoBrief as exc:
            metadata.update(stop_reason="main_no_brief", stop_round=exc.round_index)
            raise
        finally:
            metadata["ended_at"] = _now()
            atomic_json_write(metadata_path, metadata)
        return result
