"""Private rank-weighted pKd from the complete, cached Boltz ensemble."""
import math

from experiment_service.service import digest
from tasks.minibinder import boltz_prodigy_oracle as ensemble
from tasks.minibinder import prodigy_oracle
from tasks.minibinder import no_contact_penalty
from tasks.minibinder.feedback.contracts import FAST, finite_value
from tasks.minibinder.structure_provider import stage

PROVIDER = "mock.boltz_prodigy_weighted"
VERSION = "boltz2-prodigy-weighted-pkd-v1"
DEFAULT_WEIGHTS = (0.6, 0.3, 0.1)


def weights(config):
    raw = config.get("affinity_weights_worst_to_best", DEFAULT_WEIGHTS)
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise ValueError("affinity_weights_worst_to_best requires exactly three weights")
    values = tuple(finite_value(v, "affinity weight") for v in raw)
    if any(v < 0 for v in values) or not math.isclose(sum(values), 1., rel_tol=0, abs_tol=1e-12):
        raise ValueError("affinity weights must be nonnegative and sum to one")
    return values


def detection_parameters(config):
    if config.get("detection_rule", "inverse_kd") != "inverse_kd":
        raise ValueError("weighted oracle requires detection_rule=inverse_kd")
    certain = finite_value(config.get("binding_certain_nm", 10.), "binding_certain_nm")
    if certain <= 0:
        raise ValueError("binding_certain_nm must be positive")
    return dict(detection_rule="inverse_kd", binding_certain_nm=certain)


def detection_probability(kd_molar, config):
    params = detection_parameters(config)
    pkd = prodigy_oracle.reference_pkd(kd_molar)
    return {**params, "pkd": pkd,
            "probability": min(1., params["binding_certain_nm"] * 1e-9 / kd_molar)}


def validate_route(row):
    raw = row["config"]
    if not isinstance(raw, dict):
        raise ValueError("weighted oracle config must be an object")
    if raw.keys() - {"profile", "fingerprint", "seed", "expression_fail_rate", "qc_fail_rate",
                     "affinity_weights_worst_to_best", "detection_rule", "binding_certain_nm", no_contact_penalty.FIELD}:
        raise ValueError("unsupported weighted oracle parameters")
    w = weights(raw)
    physical = {k: v for k, v in raw.items()
                if k not in {"affinity_weights_worst_to_best", "detection_rule", "binding_certain_nm"}}
    # Reuse physical profile validation without changing the legacy detection rule.
    legacy = {**row, "config": physical}
    ensemble.validate_route(legacy)
    p, _ = ensemble.load_profile(raw["profile"], row["target"])
    if len(p["seeds"]) != 3:
        raise ValueError("weighted oracle requires all three conformers")
    cfg = {k: v for k, v in legacy["config"].items()
           if k not in {"detection_rule", "binding_start_nm", "binding_certain_nm"}}
    if row["evaluation"] == FAST:
        cfg.update(detection_parameters(raw))
    elif "detection_rule" in raw or "binding_certain_nm" in raw:
        raise ValueError("detection parameters are only valid for supernatant assays")
    cfg["affinity_weights_worst_to_best"] = list(w)
    cfg["fingerprint"] = digest([VERSION, legacy["config"]["fingerprint"], w])
    row["config"] = cfg


def weighted_affinity(scores, w=DEFAULT_WEIGHTS):
    w = weights({"affinity_weights_worst_to_best": w})
    if len(scores) != 3:
        raise ValueError("all three conformer scores are required")
    q = sorted(prodigy_oracle.reference_pkd(k) for k in scores)
    pkd = sum(weight * value for weight, value in zip(w, q))
    return dict(kd_molar=10 ** -pkd, pkd=pkd, pkd_worst_to_best=q,
                affinity_weights_worst_to_best=list(w), aggregation="rank_weighted_pkd", version=VERSION)


def score_reference(shared, private, spec, route, *, resident=None):
    cfg = route["config"]
    p, assets = ensemble.load_profile(cfg["profile"], spec["target_construct_id"])
    physical_fingerprint = ensemble.scoring_fingerprint(p, assets, cfg)
    w = weights(cfg)
    if digest([VERSION, physical_fingerprint, w]) != cfg["fingerprint"]:
        raise ValueError("weighted oracle protocol changed; apply a new route")
    physical_route = {**route, "config": {**cfg, "fingerprint": physical_fingerprint}}
    physical_id, record = ensemble.score_ensemble(shared, private, spec, physical_route)
    identity = digest([VERSION, physical_id, w])[7:]
    scored, _ = stage(private, identity, "boltz-weighted", lambda _: {
        **weighted_affinity([r["score"]["value"]["prediction"]["kd_molar"]
                             for r in record["conformers"]], w),
        "ensemble_execution_id": physical_id})
    return identity, scored["value"]["kd_molar"]


def evaluate_receipt(shared, private, spec, route):
    return prodigy_oracle.evaluate_receipt(
        shared, private, spec, route, reference_scorer=score_reference,
        detection_model=(detection_parameters, detection_probability))
