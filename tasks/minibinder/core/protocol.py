"""Version 1 of the minibinder candidate and assay wire contract."""

from __future__ import annotations

from collections.abc import Mapping

from ldm_tts.contracts import Candidate, EvaluationResult

from ..feedback.contracts import (
    AMINO_ACIDS,
    ASSAYS,
    BACKENDS,
    DEFAULT_ASSAYS,
    KIND,
    MOLAR,
    OUTCOMES,
    VERSION,
    affinity_measurement,
    canonical_sequence,
    kd_value,
    nonblank,
    validate_receipt,
    validate_round,
)


def assay_for_round(round_number):
    validate_round(round_number)
    if round_number > len(DEFAULT_ASSAYS):
        raise ValueError("round is outside the default schedule")
    return DEFAULT_ASSAYS[round_number - 1]


def make_candidate(candidate_id, sequence, target_construct_id, round_number, *, assay=None, conditions=None, repeat_id=None):
    from ldm_tts.async_runtime.wire import digest

    nonblank(candidate_id, "candidate_id")
    nonblank(target_construct_id, "target_construct_id")
    sequence = canonical_sequence(sequence)
    validate_round(round_number)
    if assay is None:
        assay = assay_for_round(round_number)
    if assay not in ASSAYS:
        raise ValueError("unsupported assay")
    spec = {
        "candidate_id": candidate_id, "sequence": sequence,
        "target_construct_id": target_construct_id, "round": round_number,
        "assay": assay,
    }
    if conditions is not None:
        import math
        if not isinstance(conditions, dict) or any(
            not isinstance(k, str) or not k.strip() or type(v) not in (str, int, float, bool) or
            (isinstance(v, float) and not math.isfinite(v)) for k, v in conditions.items()
        ):
            raise ValueError("conditions must contain named finite scalar values")
        spec["conditions"] = conditions
    if repeat_id is not None:
        nonblank(repeat_id, "repeat_id")
        spec["repeat_id"] = repeat_id
    return Candidate(candidate_id, spec, digest([target_construct_id, sequence]), source="candidate_panel")


def validate_spec(spec):
    fields = {"candidate_id", "sequence", "target_construct_id", "round", "assay"}
    if not isinstance(spec, Mapping) or not fields <= spec.keys() or spec.keys() - fields - {"conditions", "repeat_id"}:
        raise ValueError(f"assay request requires {', '.join(sorted(fields))}")
    if spec["assay"] not in ASSAYS:
        raise ValueError("unsupported assay")
    normalized = make_candidate(spec["candidate_id"], spec["sequence"], spec["target_construct_id"], spec["round"],
                                assay=spec["assay"], conditions=spec.get("conditions"), repeat_id=spec.get("repeat_id"))
    if normalized.payload != spec:
        raise ValueError("assay request must use the canonical sequence")


class AssayCodec:
    name = KIND
    version = VERSION

    def encode(self, candidate):
        from ldm_tts.async_runtime import ExperimentRequest

        validate_spec(candidate.payload)
        return ExperimentRequest(KIND, VERSION, candidate.payload)

    def decode(self, candidate, resource):
        from ldm_tts.async_runtime import expected_status

        status = expected_status(resource)
        if status != "succeeded":
            return EvaluationResult(candidate.candidate_id, status, error=(resource.get("failure") or {}).get("message", ""))
        record = resource["result"]
        receipt = validate_receipt(record["receipt"], {
            **candidate.payload, "experiment_id": resource["experiment_id"], "sample_id": record["sample_id"],
        })
        if record["source"] not in BACKENDS:
            raise ValueError("unknown receipt source")
        metrics = {}
        if receipt["outcome"] == "valid":
            measurement = receipt["measurement"]
            if "binding_detected" in measurement:
                metrics["binding_detected"] = float(measurement["binding_detected"])
            elif (kd := measurement["kd"])["relation"] == "eq":
                metrics["kd_molar"] = kd["value"] * MOLAR[kd["unit"]]
        return EvaluationResult(candidate.candidate_id, status, metrics=metrics, metadata={
            "source": record["source"], "receipt": receipt, "received_at": record["received_at"],
        })
