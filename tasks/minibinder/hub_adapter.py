"""Task-owned admission and synthetic evaluators for LDM Hub.

The router never interprets sequences or assay measurements itself.
"""
from functools import lru_cache
from hashlib import sha256
import math
import random
from experiment_service.service import digest

from tasks.minibinder.core.protocol import KIND, validate_spec
from tasks.minibinder.feedback.contracts import ASSAYS, FAST, canonical_sequence, validate_receipt
from tasks.minibinder.prodigy_oracle import PROVIDER as HIDDEN_PRODIGY
from tasks.minibinder.boltz_prodigy_oracle import PROVIDER as BOLTZ_PRODIGY
from tasks.minibinder.boltz_weighted_oracle import PROVIDER as BOLTZ_WEIGHTED
from tasks.minibinder.rosetta_oracle import PROVIDER as ROSETTA
from tasks.minibinder.structure_provider import PROVIDERS as STRUCTURE_PROVIDERS
from tasks.minibinder.protein_tools.catalog import EVALUATIONS as DESIGN_EVALUATIONS, PROVIDER as DESIGN_PROVIDER

COMPUTE = "minibinder.compute"
STRUCTURE = "compute.structure"
BOLTZ_STRUCTURE = 'compute.structure.boltz2'
AFFINITY = "compute.affinity_prediction"
IPSAE = 'compute.ipsae'
SCORE = "compute.score"
COMPUTE_TYPES = {SCORE, STRUCTURE, BOLTZ_STRUCTURE, AFFINITY, IPSAE, *DESIGN_EVALUATIONS}
PROVIDERS = {"mock.compute", "mock.structure", "mock.affinity", "mock.lab",
             'mock.ipsae', *STRUCTURE_PROVIDERS, DESIGN_PROVIDER, ROSETTA, HIDDEN_PRODIGY, BOLTZ_PRODIGY, BOLTZ_WEIGHTED, "manual.cro", "manual.external", "unconfigured"}
PRIVATE_ORACLE_PROVIDERS = {ROSETTA, HIDDEN_PRODIGY, BOLTZ_PRODIGY, BOLTZ_WEIGHTED}


def requirements(target, schedule, *, compute=False):
    return {"task": "minibinder", "version": "1", "target": target,
            "required": list(dict.fromkeys((["compute.score"] if compute else []) +
                                          [assay for assay, _ in schedule.rounds])), "optional": []}


def registration():
    import sys
    from tasks.minibinder.protein_tools.catalog import declarations
    from ldm_tts.hub.registry import TaskRegistration
    inputs = {"candidate_id": "string", "sequence": "canonical 40–100 aa",
              "target_construct_id": "string", "round": "positive integer",
              "conditions": "optional named scalars", "repeat_id": "optional string"}
    return TaskRegistration("minibinder", "1", sys.modules[__name__], (
        {"evaluation": SCORE, "kind": COMPUTE, "input": inputs,
         "output": {"compute_score": "finite number or unavailable", "direction": "maximize", "unit": "provider-defined"}},
        {"evaluation": STRUCTURE, "kind": COMPUTE, "input": inputs,
         "output": {"structure_id": "artifact identity", "artifact_ref": "result reference"}},
        {'evaluation': BOLTZ_STRUCTURE, 'kind': COMPUTE, 'input': inputs,
         'output': {'structure_id': 'public Boltz pose identity', 'structure_artifact': 'matching structure and confidence files'}},
        {"evaluation": AFFINITY, "kind": COMPUTE, "input": {**inputs, "structure_id": "artifact identity"},
         "output": {"affinity_prediction": "predicted KD (M), delta G and temperature"}},
        {'evaluation': IPSAE, 'kind': COMPUTE, 'input': {**inputs, 'structure_id': 'artifact identity'},
         'output': {'interface_scores': 'ipSAE confidence metrics; not a C training observation'}},
        {"evaluation": ASSAYS[0], "kind": KIND, "input": inputs,
         "output": {"binding_detected": "boolean", "direction": "maximize", "failure": "typed assay outcome"}},
        {"evaluation": ASSAYS[1], "kind": KIND, "input": inputs,
         "output": {"kd": "positive molar concentration with eq/lt/le/gt/ge/interval", "direction": "minimize"}},
        *({'evaluation': name, 'kind': COMPUTE, 'input': 'target or registered backbone',
           'output': {'artifact_id': 'design artifact', 'sequence': 'optional designed sequence'}}
          for name in sorted(DESIGN_EVALUATIONS)),
    ), tools=(
        {"name": "predict_complex", "evaluation": STRUCTURE, "input": "candidates"},
        {"name": "predict_affinity", "evaluation": AFFINITY, "input": "structure_ids"},
        {'name': 'score_ipsae', 'evaluation': IPSAE, 'input': 'structure_ids'},
        {"name": "simulate_binding", "evaluation": SCORE, "input": "candidates"},
    ) + declarations())


def evaluation(kind, spec):
    return spec.get("evaluation", SCORE) if kind == COMPUTE else spec["assay"]


def tool_evaluations(session, declaration, arguments, structure_lookup):
    """Translate a Minibinder tool call into one routed evaluation per item."""
    if declaration.get('category') == 'protein_design':
        from tasks.minibinder.protein_tools.contracts import evaluations
        yield from evaluations(session, declaration['name'], arguments)
        return
    key = declaration["input"]
    extra = {'model'} if declaration['name'] == 'predict_complex' else set()
    if not isinstance(arguments, dict) or key not in arguments or set(arguments) - {key} - extra:
        raise ValueError(f"tool requires {key}")
    items = arguments[key]
    if not isinstance(items, list) or not 1 <= len(items) <= 1000:
        raise ValueError(f"{key} must contain between 1 and 1000 items")
    config = session["config"]
    target = config.get("requirements", {}).get("target") or config.get("target")
    if not isinstance(target, str) or not target:
        raise ValueError("session must declare a target construct")
    campaign = session["id"] + ".compute"
    operation = declaration["evaluation"]
    if declaration['name'] == 'predict_complex':
        model = arguments.get('model', 'esmfold2')
        if model not in {'esmfold2', 'boltz2'}:
            raise ValueError('/model: expected esmfold2 or boltz2')
        operation = BOLTZ_STRUCTURE if model == 'boltz2' else STRUCTURE
    used = set()
    for item in items:
        required_mock = None
        if key == "structure_ids":
            if not isinstance(item, str):
                raise ValueError("structure IDs must be strings")
            owner = structure_lookup(item)
            if owner["target_construct_id"] != target:
                raise ValueError("structure does not match the session target")
            spec = {k: owner[k] for k in ("candidate_id", "sequence", "round")}
            spec["structure_id"] = item
            required_mock = owner["is_mock"]
        else:
            if not isinstance(item, dict) or set(item) != {"candidate_id", "sequence", "round"}:
                raise ValueError("candidate requires candidate_id, sequence and round")
            spec = {**item, "sequence": canonical_sequence(item["sequence"])}
        if operation != SCORE:
            spec["evaluation"] = operation
        key_id = spec.get("structure_id", spec["candidate_id"])
        if not isinstance(key_id, str) or key_id in used:
            raise ValueError("tool items must have unique IDs")
        used.add(key_id)
        # The direct Campaign client uses the same stable identity for formal scoring.
        eid = campaign + "." + digest([spec["candidate_id"], spec])[7:31]
        spec["target_construct_id"] = target
        validate(COMPUTE, spec)
        yield eid, {"campaign_id": campaign, "kind": COMPUTE, "kind_version": "1", "spec": spec}, required_mock


def validate(kind, spec):
    if not isinstance(spec, dict):
        raise ValueError("spec must be an object")
    if kind == COMPUTE and spec.get('evaluation') in DESIGN_EVALUATIONS:
        from tasks.minibinder.protein_tools.contracts import validate_spec as validate_design_spec
        return validate_design_spec(spec)
    allowed = {"candidate_id", "sequence", "target_construct_id", "round", "assay",
               "conditions", "repeat_id"}
    if kind == COMPUTE:
        allowed |= {"evaluation", "structure_id"}
    if spec.keys() - allowed:
        raise ValueError("unknown candidate fields")
    base = dict(spec)
    if kind == COMPUTE:
        if "assay" in base:
            raise ValueError("compute requests do not contain an assay")
        operation = base.pop("evaluation", SCORE)
        structure = base.pop("structure_id", None)
        if operation not in COMPUTE_TYPES:
            raise ValueError("unknown compute evaluation")
        if operation in {AFFINITY, IPSAE}:
            if not isinstance(structure, str) or len(structure) != 64 or any(c not in "0123456789abcdef" for c in structure):
                raise ValueError("standalone scoring requests require a registered structure ID")
        elif "structure_id" in spec:
            raise ValueError("only standalone scoring requests use a structure ID")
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
    if row["evaluation"] not in {*COMPUTE_TYPES, *ASSAYS}:
        raise ValueError("unknown evaluation")
    provider = row["provider"]
    if provider not in PROVIDERS:
        raise ValueError("provider is not installed")
    if provider == DESIGN_PROVIDER:
        from tasks.minibinder.protein_tools.provider import validate_route
        return validate_route(row)
    if row['evaluation'] in DESIGN_EVALUATIONS:
        raise ValueError('Design evaluations require an installed protein design provider')
    if provider in STRUCTURE_PROVIDERS:
        from tasks.minibinder.structure_provider import validate_route as validate_structure_route
        validate_structure_route(row)
        return
    if provider == ROSETTA:
        from tasks.minibinder.rosetta_oracle import validate_route as validate_rosetta_route
        validate_rosetta_route(row)
        return
    if provider == HIDDEN_PRODIGY:
        from tasks.minibinder.prodigy_oracle import validate_route as validate_prodigy_route
        validate_prodigy_route(row)
        return
    if provider == BOLTZ_WEIGHTED:
        from tasks.minibinder.boltz_weighted_oracle import validate_route as validate_weighted
        validate_weighted(row)
        return
    if provider == BOLTZ_PRODIGY:
        from tasks.minibinder.boltz_prodigy_oracle import validate_route as validate_boltz_route
        validate_boltz_route(row)
        return
    tool_provider = {"mock.structure": STRUCTURE, "mock.affinity": AFFINITY, 'mock.ipsae': IPSAE}
    if provider in tool_provider and row["evaluation"] != tool_provider[provider]:
        raise ValueError("mock provider is incompatible with the computation")
    if row["evaluation"] in {STRUCTURE, BOLTZ_STRUCTURE, AFFINITY, IPSAE} and provider not in {*tool_provider, "unconfigured"}:
        raise ValueError("use an installed structure or affinity provider")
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
    if provider == "mock.lab" and row["evaluation"] == FAST:
        allowed.add("fast_logit_offset")
    if provider in {"mock.compute", "mock.lab"}:
        allowed.add("mock_world")
    if not isinstance(cfg, dict) or cfg.keys() - allowed:
        raise ValueError("unknown provider configuration")
    if type(cfg.get("seed", 42)) is not int:
        raise ValueError("seed must be an integer")
    synthetic_world = cfg.get("mock_world")
    scenarios = {"positive", "unrelated", "compute_misleading", "fast_misleading"}
    if "mock_world" in cfg:
        if (not isinstance(synthetic_world, dict) or synthetic_world.keys() != {"version", "pkd_center", "pkd_scale"}
                or synthetic_world["version"] != 2
                or any(type(synthetic_world[k]) not in (int, float) or not math.isfinite(synthetic_world[k])
                       for k in ("pkd_center", "pkd_scale")) or synthetic_world["pkd_scale"] <= 0):
            raise ValueError("invalid v2 mock_world configuration")
        scenarios = {"moderate", "proxy_bias"}
    if cfg.get("scenario", "positive") not in scenarios:
        raise ValueError("unknown synthetic scenario")
    for key, value in cfg.items():
        if key in {"seed", "scenario", "mock_world"}:
            continue
        if key == "fast_logit_offset":
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("fast_logit_offset must be finite")
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
        if key.endswith("rate") and value > 1:
            raise ValueError(f"{key} must be at most 1")
    if cfg.get("delay_max_s", 0) < cfg.get("delay_min_s", 0):
        raise ValueError("delay_max_s must be >= delay_min_s")


def draw(spec, cfg, label):
    material = f"{cfg.get('seed',42)}:{spec['target_construct_id']}:{spec.get('sequence', digest(spec))}:{spec.get('repeat_id','')}:{label}"
    return random.Random(int.from_bytes(sha256(material.encode()).digest()[:8], "big"))


@lru_cache(maxsize=16)
def world(seed, scenario, pkd_center=None, pkd_scale=None):
    from tasks.minibinder.simulation.world import oracle_from_config
    config = None if pkd_center is None else {"pkd_center": pkd_center, "pkd_scale": pkd_scale}
    return oracle_from_config(seed, scenario, config)


def mock_result(spec, route):
    """Public observations only: never return the latent reference score."""
    cfg = route["config"]
    synthetic = cfg.get("mock_world", {})
    oracle = world(cfg.get("seed", 42), cfg.get("scenario", "positive"),
                   synthetic.get("pkd_center"), synthetic.get("pkd_scale"))
    if route["provider"] == "mock.structure":
        material = f"{cfg.get('seed', 42)}:{spec['target_construct_id']}:{spec['sequence']}"
        return {"status": "completed", "structure_id": sha256(material.encode()).hexdigest()}
    if route["provider"] == "mock.affinity":
        if draw(spec, cfg, "missing").random() < cfg.get("missing_rate", 0):
            return {"status": "unavailable"}
        return {"status": "completed", "structure_id": spec["structure_id"], "affinity_prediction": {
            "method": "mock", "kd_molar": 1e-8, "delta_g_kcal_mol": -10.9, "temperature_c": 25.0,
        }}
    if route['provider'] == 'mock.ipsae':
        score = draw(spec, cfg, 'ipsae-tool').random()
        return dict(status='completed', structure_id=spec['structure_id'], unit='ipSAE',
                    interface_scores={k: {'ipSAE': score} for k in ('max', 'binder_to_target', 'target_to_binder')})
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
    measurement = oracle.measurement(spec["sequence"], spec["assay"],
                                     fast_logit_offset=cfg.get("fast_logit_offset", 0.0))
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
