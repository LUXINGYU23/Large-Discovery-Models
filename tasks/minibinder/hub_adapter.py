"""Task-owned admission and synthetic evaluators for LDM Hub.

The router never interprets sequences or assay measurements itself.
"""
from functools import lru_cache
from hashlib import sha256
import math
import random

from .core.protocol import KIND, validate_spec
from .feedback.contracts import canonical_sequence, validate_receipt, ASSAYS

COMPUTE = "minibinder.compute"
PROVIDERS = {"mock.compute", "mock.lab", "manual.cro", "manual.external", "unconfigured"}


def requirements(target, schedule, *, compute=False):
    return {"task": "minibinder", "version": "1", "target": target,
            "required": list(dict.fromkeys((["compute.score"] if compute else []) +
                                          [assay for assay, _ in schedule.rounds])), "optional": []}


def registration():
    import sys
    from ldm_tts.hub.registry import TaskRegistration
    inputs = {"candidate_id": "string", "sequence": "canonical 40–100 aa",
              "target_construct_id": "string", "round": "positive integer",
              "conditions": "optional named scalars", "repeat_id": "optional string"}
    return TaskRegistration("minibinder", "1", sys.modules[__name__], (
        {"evaluation": "compute.score", "kind": COMPUTE, "input": inputs,
         "output": {"compute_score": "finite number or unavailable", "direction": "maximize", "unit": "provider-defined"}},
        {"evaluation": ASSAYS[0], "kind": KIND, "input": inputs,
         "output": {"binding_detected": "boolean", "direction": "maximize", "failure": "typed assay outcome"}},
        {"evaluation": ASSAYS[1], "kind": KIND, "input": inputs,
         "output": {"kd": "positive molar concentration with eq/lt/le/gt/ge/interval", "direction": "minimize"}},
    ))


def evaluation(kind, spec):
    return "compute.score" if kind == COMPUTE else spec["assay"]


def validate(kind, spec):
    if not isinstance(spec, dict):
        raise ValueError("spec must be an object")
    allowed = {"candidate_id", "sequence", "target_construct_id", "round", "assay",
               "conditions", "repeat_id"}
    if spec.keys() - allowed:
        raise ValueError("unknown candidate fields")
    base = dict(spec)
    if kind == COMPUTE:
        if "assay" in base:
            raise ValueError("compute requests do not contain an assay")
        base["assay"] = ASSAYS[0]
    elif kind != KIND:
        raise ValueError("unsupported task kind")
    validate_spec(base)
    if "conditions" in spec and (not isinstance(spec["conditions"], dict) or
            any(not isinstance(k, str) or not isinstance(v, (str, int, float, bool))
                for k, v in spec["conditions"].items())):
        raise ValueError("conditions must contain named scalar values")
    if "repeat_id" in spec and (not isinstance(spec["repeat_id"], str) or not spec["repeat_id"]):
        raise ValueError("repeat_id must be a nonempty string")


def validate_route(row):
    if row["evaluation"] not in {"compute.score", *ASSAYS}:
        raise ValueError("unknown evaluation")
    provider = row["provider"]
    if provider not in PROVIDERS:
        raise ValueError("provider is not installed")
    if provider == "mock.compute" and row["evaluation"] != "compute.score":
        raise ValueError("compute provider requires compute.score")
    if provider == "mock.compute" and row.get("result_unit", "synthetic_score") != "synthetic_score":
        raise ValueError("mock.compute returns synthetic_score units")
    if provider == "mock.lab" and row["evaluation"] == "compute.score":
        raise ValueError("assay provider cannot execute compute requests")
    expected = "manual" if provider.startswith("manual.") else "automatic"
    if row.get("delivery", expected) != expected:
        raise ValueError("delivery is incompatible with the installed executor")
    if provider.startswith("mock.") and row.get("feedback_source", "simulated") != "simulated":
        raise ValueError("a simulated executor cannot claim external measurements")
    cfg = row.get("config", {})
    allowed = {"seed", "scenario", "delay_min_s", "delay_max_s", "failure_rate", "missing_rate",
               "expression_fail_rate", "qc_fail_rate", "not_quantifiable_rate", "interval_rate", "transient_failures", "timeout_s"}
    if not isinstance(cfg, dict) or cfg.keys() - allowed:
        raise ValueError("unknown provider configuration")
    if type(cfg.get("seed", 42)) is not int:
        raise ValueError("seed must be an integer")
    if cfg.get("scenario", "positive") not in {"positive", "unrelated", "compute_misleading", "fast_misleading"}:
        raise ValueError("unknown synthetic scenario")
    for key, value in cfg.items():
        if key in {"seed", "scenario"}:
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
        if key.endswith("rate") and value > 1:
            raise ValueError(f"{key} must be at most 1")
    if cfg.get("delay_max_s", 0) < cfg.get("delay_min_s", 0):
        raise ValueError("delay_max_s must be >= delay_min_s")


def draw(spec, cfg, label):
    material = f"{cfg.get('seed',42)}:{spec['target_construct_id']}:{spec['sequence']}:{spec.get('repeat_id','')}:{label}"
    return random.Random(int.from_bytes(sha256(material.encode()).digest()[:8], "big"))


@lru_cache(maxsize=16)
def world(seed, scenario):
    from .repro.synthetic_mf.world import MockOracle
    return MockOracle(seed, scenario)


def mock_result(spec, route):
    """Public observations only: never return the latent reference score."""
    cfg = route["config"]
    oracle = world(cfg.get("seed", 42), cfg.get("scenario", "positive"))
    if route["provider"] == "mock.compute":
        value = oracle.compute(spec["sequence"])
        if draw(spec, cfg, "missing").random() < cfg.get("missing_rate", 0):
            value = None
        return {"status": "unavailable" if value is None else "completed", "compute_score": value,
                "direction": "maximize", "unit": "synthetic_score"}
    if draw(spec, cfg, "expression").random() < cfg.get("expression_fail_rate", 0):
        return {"outcome": "expression_failed", "reason": "simulated expression failure"}
    if draw(spec, cfg, "qc").random() < cfg.get("qc_fail_rate", 0):
        return {"outcome": "qc_failed", "reason": "simulated quality-control failure"}
    if spec["assay"] == ASSAYS[1] and draw(spec, cfg, "quantify").random() < cfg.get("not_quantifiable_rate", 0):
        return {"outcome": "not_quantifiable", "reason": "simulated measurement outside quantifiable range"}
    measurement = oracle.measurement(spec["sequence"], spec["assay"])
    # Replicates vary observation noise while retries replay the same sample.
    if spec.get("repeat_id") and "kd" in measurement and measurement["kd"]["relation"] == "eq":
        measurement["kd"]["value"] *= draw(spec, cfg, "replicate").uniform(.9, 1.1)
    if "kd" in measurement and measurement["kd"]["relation"] == "eq" and \
            draw(spec, cfg, "interval").random() < cfg.get("interval_rate", 0):
        value = measurement["kd"]["value"]
        measurement = {"kd": {"lower": value*.8, "upper": value*1.2, "unit": "nM", "relation": "interval"}}
    return {"outcome": "valid", "measurement": measurement}


def receipt(experiment_id, spec, observation, provenance):
    body = {**observation, "experiment_id": experiment_id, "sample_id": experiment_id,
            "assay": spec["assay"]}
    body["details"] = {**body.get("details", {}), "hub": provenance}
    return validate_receipt(body, {**spec, "experiment_id": experiment_id, "sample_id": experiment_id})
