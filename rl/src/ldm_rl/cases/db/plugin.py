"""Task specification factory for Discovery-Bench cases."""

from ldm_tts.contracts import (
    AcquisitionSpec,
    CandidateDomainSpec,
    LDMTaskSpec,
    ObjectiveSpec,
    ReservoirExpansionSpec,
    ReservoirSpec,
    ResponseSpaceSpec,
)

_SELECTION_RULES = {
    "ucb_topk": "highest utility UCB",
    "ucb_kb": "highest utility UCB (Kriging Believer)",
    "ei_kb": "highest expected improvement (Kriging Believer)",
    "ts_batch": "batch Thompson sampling",
}


def db_task_spec(case, *, bo_pool_size, seed, encoder=None):
    """Build an LDMTaskSpec from a declarative Discovery-Bench CaseConfig."""
    if encoder is None:
        from .encoders import make_encoder

        encoder = make_encoder(case)
    has_cont = bool(getattr(encoder, "continuous_dims", ()))
    has_disc = bool(getattr(encoder, "categorical_dims", ()) or getattr(encoder, "tanimoto_dims", ()))
    if has_cont and has_disc:
        domain_kind = "mixed"
    elif has_disc:
        domain_kind = "discrete"
    else:
        domain_kind = "continuous"
    selector_cfg = case.bo["selector"]
    selector_name = selector_cfg["name"]
    candidate_fmt = case.candidate.get("format", "json")
    response = ResponseSpaceSpec(name="candidate", output_kind=candidate_fmt, parser=candidate_fmt)
    return LDMTaskSpec(
        task=case.case_id,
        candidate_domain=CandidateDomainSpec(
            name=case.case_id,
            kind=domain_kind,
            dimension=encoder.dimension,
            representation=candidate_fmt,
        ),
        objectives=(ObjectiveSpec(name=case.metric, direction=case.direction),),
        response_spaces=(response,),
        acquisition=AcquisitionSpec(
            name=selector_name,
            objective_names=(case.metric,),
            score_direction="maximize",
            selection_rule=_SELECTION_RULES.get(selector_name, f"selector {selector_name}"),
            parameters={"pool_size": bo_pool_size, "seed": selector_cfg["seed"]},
        ),
        reservoir=ReservoirSpec(
            name=f"{case.case_id}_candidates",
            expansions=(
                ReservoirExpansionSpec(
                    name="emit",
                    action_kind="emit_candidate",
                    response_space="candidate",
                    produces_candidates=True,
                ),
            ),
            candidate_validator=case.case_id,
            deduplication_key="canonical_key",
            max_size=bo_pool_size,
        ),
        surrogate=encoder.describe(),
    )
