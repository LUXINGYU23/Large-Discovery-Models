"""Version 1 of the minibinder candidate and assay wire contract."""

from __future__ import annotations

import math
from collections.abc import Mapping

from ldm_tts.contracts import Candidate, EvaluationResult

from .schedule import ASSAYS, DEFAULT_ASSAYS, validate_round

KIND = "minibinder.assay"
VERSION = "1"
BACKENDS = ("mock", "dry", "wet")
AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
OUTCOMES = {"valid", "expression_failed", "qc_failed", "not_quantifiable"}
MOLAR = {"M": 1.0, "mM": 1e-3, "uM": 1e-6, "nM": 1e-9, "pM": 1e-12, "fM": 1e-15}


def nonblank(value, name):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{name} must be a nonempty string without surrounding whitespace")
    return value


def assay_for_round(round_number):
    validate_round(round_number)
    if round_number > len(DEFAULT_ASSAYS):
        raise ValueError("round is outside the default schedule")
    return DEFAULT_ASSAYS[round_number - 1]


def canonical_sequence(sequence):
    if not isinstance(sequence, str):
        raise ValueError("sequence must be a string")
    sequence = sequence.strip().upper()
    if not 40 <= len(sequence) <= 100 or not set(sequence) <= AMINO_ACIDS:
        raise ValueError("sequence must contain 40–100 standard amino acids")
    return sequence


def make_candidate(candidate_id, sequence, target_construct_id, round_number, *, assay=None):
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
    return Candidate(candidate_id, spec, digest([target_construct_id, sequence]), source="candidate_panel")


def validate_spec(spec):
    fields = {"candidate_id", "sequence", "target_construct_id", "round", "assay"}
    if not isinstance(spec, Mapping) or set(spec) != fields:
        raise ValueError(f"assay request requires {', '.join(sorted(fields))}")
    if spec["assay"] not in ASSAYS:
        raise ValueError("unsupported assay")
    normalized = make_candidate(spec["candidate_id"], spec["sequence"], spec["target_construct_id"], spec["round"],
                                assay=spec["assay"])
    if normalized.payload != spec:
        raise ValueError("assay request must use the canonical sequence")


def kd_value(value, unit):
    if type(value) not in (int, float) or not 0 < value <= 1e308 or not 0 < value * MOLAR[unit] < math.inf:
        raise ValueError("kd values must be positive and finite in molar units")
    return float(value)


def affinity_measurement(kd):
    if not isinstance(kd, dict):
        raise ValueError("kd must be an object")
    unit = nonblank(kd.get("unit"), "kd.unit").replace("μ", "u").replace("µ", "u")
    relation = nonblank(kd.get("relation"), "kd.relation")
    if unit not in MOLAR:
        raise ValueError("kd requires a supported molar unit")
    if relation == "interval" and set(kd) == {"lower", "upper", "unit", "relation"}:
        lower, upper = kd_value(kd["lower"], unit), kd_value(kd["upper"], unit)
        if lower >= upper:
            raise ValueError("kd interval must have strictly ordered bounds")
        return {"lower": lower, "upper": upper, "unit": unit, "relation": relation}
    if relation in {"eq", "lt", "le", "gt", "ge"} and set(kd) == {"value", "unit", "relation"}:
        return {"value": kd_value(kd["value"], unit), "unit": unit, "relation": relation}
    raise ValueError("kd must contain value and eq/lt/le/gt/ge, or lower/upper and interval")


def validate_receipt(body, request):
    if not isinstance(body, dict):
        raise ValueError("receipt must be a JSON object")
    required = {"experiment_id", "sample_id", "assay", "outcome"}
    optional = {"measurement", "reason", "report_ref", "details"}
    if not required <= body.keys() or body.keys() - required - optional:
        raise ValueError("receipt must contain experiment_id, sample_id, assay and outcome")
    for key in required - {"outcome"}:
        if nonblank(body[key], key) != request[key]:
            raise ValueError(f"{key} does not match the registered request")
    outcome = nonblank(body["outcome"], "outcome")
    if outcome not in OUTCOMES:
        raise ValueError("unknown outcome")
    receipt = {key: body[key] for key in required}
    for key in ("reason", "report_ref"):
        if key in body:
            receipt[key] = nonblank(body[key], key)
    if "details" in body:
        if not isinstance(body["details"], dict):
            raise ValueError("details must be a JSON object")
        receipt["details"] = body["details"]
    if outcome == "valid":
        measurement = body.get("measurement")
        if request["assay"] == "supernatant_binding":
            if not isinstance(measurement, dict) or set(measurement) != {"binding_detected"} or \
                    type(measurement["binding_detected"]) is not bool:
                raise ValueError("valid supernatant results require a boolean binding_detected")
        else:
            if not isinstance(measurement, dict) or set(measurement) != {"kd"}:
                raise ValueError("valid affinity results require kd")
            measurement = {"kd": affinity_measurement(measurement["kd"])}
        receipt["measurement"] = measurement
    elif "measurement" in body or "reason" not in receipt:
        raise ValueError("non-valid outcomes require reason and cannot supply a measurement")
    return receipt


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
