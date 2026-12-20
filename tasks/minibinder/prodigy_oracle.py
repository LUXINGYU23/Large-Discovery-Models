"""Private binding predictions converted to simulated assay receipts."""

import json
import math
from pathlib import Path

from experiment_service.service import digest

from tasks.minibinder.feedback.contracts import AFFINITY, FAST, canonical_sequence, finite_value
from tasks.minibinder.structure_provider import frozen_profile, hash_file, load_fold, load_profile, run_affinity, stage

PROVIDER = "mock.prodigy"
PKD_NOISE = 0.2
PKD_RANGE = (5.5, 8.5)
LOG_KD_WINDOW = "log_kd_window"


def validate_route(row):
    units = {FAST: "boolean", AFFINITY: "M"}
    if (row["evaluation"] not in units or row["target"] == "*" or row["delivery"] != "automatic"
            or row["feedback_source"] != "simulated" or row["result_unit"] != units[row["evaluation"]]):
        raise ValueError("mock.prodigy requires a named target and a compatible automatic simulated assay")
    raw = row["config"]
    defaults = {"seed": 42, "expression_fail_rate": 0.0, "qc_fail_rate": 0.0, "require_cached_structure": False}
    if row["evaluation"] == FAST:
        if isinstance(raw, dict) and raw.get("detection_rule") == LOG_KD_WINDOW:
            defaults.update(detection_rule=LOG_KD_WINDOW, binding_start_nm=100.0, binding_certain_nm=10.0)
        else:
            defaults.update(tau=6.0, s=0.5)
    if not isinstance(raw, dict) or "profile" not in raw or raw.keys() - {*defaults, "profile", "fingerprint"}:
        raise ValueError("mock.prodigy requires an installed structure profile and supported detection parameters")
    path = Path(raw["profile"])
    if not path.is_absolute():
        raise ValueError("profile path must be absolute")
    profile, assets = load_profile(path, row["target"])
    if not profile.get("prodigy"):
        raise ValueError("mock.prodigy requires the installed PRODIGY executable and version")
    cfg = {**defaults, **raw}
    if type(cfg["seed"]) is not int:
        raise ValueError("seed must be an integer")
    if type(cfg["require_cached_structure"]) is not bool:
        raise ValueError("require_cached_structure must be a boolean")
    if row["evaluation"] == FAST:
        detection_parameters(cfg)
    for key in ("expression_fail_rate", "qc_fail_rate"):
        if not 0 <= finite_value(cfg[key], key) <= 1:
            raise ValueError(f"{key} must be between 0 and 1")
    row["config"] = {**cfg, "profile": str(path), "fingerprint": digest([profile, assets])}


def reference_pkd(kd_molar):
    if finite_value(kd_molar, "kd_molar") <= 0:
        raise ValueError("kd_molar must be positive")
    return -math.log10(kd_molar)


def detection(kd_molar, tau, width):
    pkd = reference_pkd(kd_molar)
    logit = max(-700, min(700, (pkd - tau) / width))
    return {"pkd": pkd, "probability": 1 / (1 + math.exp(-logit)), "tau": tau, "s": width}


def detection_parameters(config):
    if config.get("detection_rule") == LOG_KD_WINDOW:
        start = finite_value(config["binding_start_nm"], "binding_start_nm")
        certain = finite_value(config["binding_certain_nm"], "binding_certain_nm")
        if not 0 < certain < start:
            raise ValueError("binding boundaries require 0 < binding_certain_nm < binding_start_nm")
        return {"detection_rule": LOG_KD_WINDOW, "binding_start_nm": start, "binding_certain_nm": certain}
    tau = finite_value(config["tau"], "tau")
    width = finite_value(config.get("s", 0.5), "s")
    if width <= 0:
        raise ValueError("s must be positive")
    return {"tau": tau, "s": width}


def detection_probability(kd_molar, config):
    params = detection_parameters(config)
    if "detection_rule" not in params:
        return detection(kd_molar, params["tau"], params["s"])
    pkd = reference_pkd(kd_molar)
    start = params["binding_start_nm"]
    certain = params["binding_certain_nm"]
    probability = (pkd - (9 - math.log10(start))) / (math.log10(start) - math.log10(certain))
    return {**params, "pkd": pkd, "probability": max(0.0, min(1.0, probability))}


def affinity_input(shared, spec, route, structure_id=None, *, resident=None):
    profile, assets = frozen_profile(spec, route)
    if route["config"].get("require_cached_structure"):
        structure_id, prediction, _, _ = load_fold(shared, spec, profile, assets, structure_id, cached_only=True)
    elif resident is not None:
        structure_id, prediction, _, _ = load_fold(shared, spec, profile, assets, structure_id, resident=resident)
    else:
        structure_id, prediction, _, _ = load_fold(shared, spec, profile, assets, structure_id)
    coordinate_digest = hash_file(prediction / "model.cif")
    affinity_id = digest([structure_id, coordinate_digest, assets["prodigy"],
                          profile["prodigy_version"], profile["temperature_c"]])[7:]
    return affinity_id, prediction, profile


def read_reference(shared, private, spec, route, structure_id):
    """Read a completed private reference using the structure from public scoring."""
    if structure_id is None:
        from tasks.minibinder.structure_provider import fold_identity

        profile, assets = frozen_profile(spec, route)
        structure_id = fold_identity(spec, profile, assets)
    identity, _, _ = affinity_input(shared, spec, route, structure_id)
    path = private / "prodigy" / identity / "completed.json"
    return json.loads(path.read_text(encoding="utf-8"))["value"]["prediction"]["kd_molar"]


def score_reference(shared, private, spec, route, structure_id=None, *, resident=None):
    affinity_id, prediction, profile = affinity_input(shared, spec, route, structure_id, resident=resident)
    scored, _ = stage(private, affinity_id, "prodigy", lambda attempt: run_affinity(attempt, prediction, profile))
    return affinity_id, scored["value"]["prediction"]["kd_molar"]


def quantitative(kd_molar, noise):
    pkd = reference_pkd(kd_molar) + noise
    lower, upper = PKD_RANGE
    value = 10 ** -max(lower, min(upper, pkd))
    relation = "gt" if pkd < lower else "lt" if pkd > upper else "eq"
    return {"kd": {"value": value, "unit": "M", "relation": relation}}


def evaluate_receipt(shared, private, spec, route, *, resident=None, reference_scorer=None,
                     detection_model=None):
    from tasks.minibinder.hub_adapter import draw

    cfg = route["config"]
    spec = {**spec, "sequence": canonical_sequence(spec["sequence"])}
    if draw(spec, cfg, "prodigy-expression").random() < cfg["expression_fail_rate"]:
        return {"outcome": "expression_failed", "reason": "simulated expression failure"}
    if draw(spec, cfg, "prodigy-qc").random() < cfg["qc_fail_rate"]:
        return {"outcome": "qc_failed", "reason": "simulated assay QC failure"}
    scorer = reference_scorer or score_reference
    affinity_id, scored_kd = scorer(shared, private, spec, route, resident=resident)
    if spec["assay"] == AFFINITY:
        noise = draw(spec, cfg, "prodigy-quantitative").gauss(0, PKD_NOISE)
        return {"outcome": "valid", "measurement": quantitative(scored_kd, noise)}
    parameter_fn, probability_fn = detection_model or (detection_parameters, detection_probability)
    params = parameter_fn(cfg)
    key = params if "detection_rule" in params else [params["tau"], params["s"]]
    probability_id = digest([affinity_id, key] if isinstance(key, dict) else [affinity_id, *key])[7:]
    probability, _ = stage(private, probability_id, "detection", lambda _: {
        "affinity_execution_id": f"prodigy:{affinity_id}",
        **probability_fn(scored_kd, cfg),
    })
    value = draw(spec, cfg, "prodigy-supernatant").random() < probability["value"]["probability"]
    return {"outcome": "valid", "measurement": {"binding_detected": value}}
