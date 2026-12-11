"""Discovery-Bench candidate domain, task specification, and scorer wrapper."""
import json
import math
import tempfile
from pathlib import Path

from ldm_tts.contracts import (
    AcquisitionSpec,
    Candidate,
    CandidateDomainSpec,
    CandidateRejection,
    LDMTaskSpec,
    ObjectiveSpec,
    ReservoirExpansionSpec,
    ReservoirSpec,
    ResponseSpaceSpec,
)

from ldm_rl.cases.scorer import ScorerInfraError

_RULES = {"ucb_topk": "highest utility UCB", "ucb_kb": "highest utility UCB (Kriging Believer)",
          "ei_kb": "highest expected improvement (Kriging Believer)", "ts_batch": "batch Thompson sampling"}
_THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OPENMM_CPU_THREADS", "TORCH_NUM_THREADS")


class DiscoveryBenchDomain:
    def __init__(self, case, encoder):
        self.case, self.encoder = case, encoder
    def admit(self, proposal):
        res = self.encoder.canonicalize(proposal.payload)
        if res is None or (self.case.candidate.get("max_bytes") is not None and len(res[0]) > self.case.candidate["max_bytes"]):
            return CandidateRejection("invalid_candidate", source=proposal.source)
        return Candidate(res[1], res[0].decode("utf-8"), res[1], source=proposal.source)
    def native_files(self, payload):
        if (res := self.encoder.canonicalize(payload)) is None:
            raise ValueError("invalid candidate")
        return {"candidate.json": res[0]}

def db_task_spec(case, *, bo_pool_size, seed, encoder=None):
    if encoder is None:
        from .encoders import make_encoder
        encoder = make_encoder(case)
    has_c = bool(getattr(encoder, "continuous_dims", ()))
    has_d = bool(getattr(encoder, "categorical_dims", ()) or getattr(encoder, "tanimoto_dims", ()))
    kind, sel, fmt = ("mixed" if (has_c and has_d) else ("discrete" if has_d else "continuous")), case.bo["selector"], case.candidate.get("format", "json")
    return LDMTaskSpec(
        task=case.case_id, candidate_domain=CandidateDomainSpec(case.case_id, kind, encoder.dimension, fmt),
        objectives=(ObjectiveSpec(case.metric, case.direction),), response_spaces=(ResponseSpaceSpec("candidate", fmt, fmt),),
        acquisition=AcquisitionSpec(sel["name"], (case.metric,), "maximize", _RULES.get(sel["name"], f"selector {sel['name']}"), {"pool_size": bo_pool_size, "seed": sel["seed"]}),
        reservoir=ReservoirSpec(f"{case.case_id}_candidates", (ReservoirExpansionSpec("emit", "emit_candidate", "candidate", produces_candidates=True),),
                                candidate_validator=case.case_id, deduplication_key="canonical_key", max_size=bo_pool_size),
        surrogate=encoder.describe(),
    )

def db_evaluate(case, scorer, candidate, *, domain=None):
    try:
        if isinstance(candidate, CandidateRejection):
            receipt, reason = {"status": "invalid", "metrics": {}, "error": candidate.reason}, "invalid_candidate"
        else:
            if domain is not None:
                cand_bytes = domain.native_files(candidate.payload if isinstance(candidate, Candidate) else candidate)["candidate.json"]
            elif isinstance(candidate, Candidate):
                cand_bytes = bytes(candidate.payload) if isinstance(candidate.payload, (bytes, bytearray)) else candidate.payload.encode("utf-8")
            elif isinstance(candidate, dict):
                cand_bytes = json.dumps(candidate, ensure_ascii=False, allow_nan=False).encode("utf-8")
            elif isinstance(candidate, str):
                cand_bytes = candidate.encode("utf-8")
            else:
                raise ValueError(f"unsupported candidate type {type(candidate).__name__}")
            with tempfile.TemporaryDirectory() as temp:
                cand_path, out_dir = Path(temp) / "candidate.json", Path(temp) / "out"
                cand_path.write_bytes(cand_bytes)
                out_dir.mkdir()
                argv = [a.replace("{candidate}", "/input/candidate.json").replace("{report}", "/output/report.json") for a in case.scorer["argv"]]
                rc = scorer.run(case.images["scorer"], [(cand_path, "/input/candidate.json", True), (out_dir, "/output", False)],
                                argv, case.scorer["timeout_sec"], dict.fromkeys(_THREAD_ENV, str(case.scorer.get("threads", 1))))
                rp = out_dir / "report.json"
                if rc != 0 and not rp.is_file():
                    raise ValueError(f"scorer exited {rc}")
                receipt = json.loads(rp.read_text(encoding="utf-8"))
                if not isinstance(receipt, dict) or "status" not in receipt:
                    raise ValueError("malformed scorer report")
                if rc != 0:
                    receipt["scorer_exit_code"] = rc
                    if receipt["status"] == "succeeded":
                        receipt["status"], receipt["error"] = "failed", f"scorer exited {rc} after reporting success"
                if receipt["status"] == "succeeded":
                    m = receipt.get("metrics")
                    if not isinstance(m, dict) or case.metric not in m or isinstance(m[case.metric], bool) or not math.isfinite(float(m[case.metric])):
                        raise ValueError(f"invalid metric {case.metric!r} in scorer report")
                    m[case.metric] = float(m[case.metric])
                reason = {"succeeded": None, "invalid": "invalid_candidate"}.get(receipt["status"], "scorer_failed")
    except ScorerInfraError:
        raise
    except Exception as exc:  # noqa: BLE001
        reason, receipt = ("timeout" if isinstance(exc, TimeoutError) else "scorer_failed"), {"status": "failed", "metrics": {}, "error": f"{type(exc).__name__}: {exc}"}
    receipt["scorer"] = scorer.descriptor(case.images["scorer"])
    raw_m = receipt.get("metrics") or {}
    pub_m = {k: float(raw_m[k]) for k in case.public["metric_keys"] if receipt.get("status") == "succeeded" and k in raw_m and not isinstance(raw_m[k], bool) and math.isfinite(float(raw_m[k]))}
    if reason is not None and reason not in case.public["failure_reasons"]:
        raise ValueError(f"failure reason {reason!r} is not configured")
    return {"status": receipt["status"], "reason": reason, "metrics": pub_m}, receipt

__all__ = ["DiscoveryBenchDomain", "db_evaluate", "db_task_spec"]
