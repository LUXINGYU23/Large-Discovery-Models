"""Supported online choices and explicit retirement errors.

Method defaults do not promote portfolio automatically. Legacy experiments live
under repro and must not be selected through a production session configuration.
"""
METHODS = {
    'one_step': 'Agent computation control; one-step multi-fidelity recommendation hits',
    'mfkg': 'Cost-adjusted knowledge gradient',
    'mfmes': 'Cost-adjusted max-value entropy search',
    'remaining_rounds_batch': 'C32 paired remaining-round rollout',
    'rollout_portfolio': 'C/B/Q alternative batches with independent confirmation',
    'zero': 'No public computation control',
    'fixed': 'Fixed computation allocation control',
    'pure': 'Agent-selected computations and wet-assay batches',
}
RETIRED = {
    'compute_acquisition': {'local', 'mes', 'pes'},
    'compute_stop_rule': {'next_batch', 'remaining_rounds'},
    'bo_acquisition_optimizer': {'relaxed_lbfgs'},
    'bo_search': {'panel'},
}


def validate_online(args, error=ValueError):
    """Run before backend creation. Diagnostic workflows explicitly opt out."""
    if getattr(args, 'bo_diagnostic', None):
        return
    for name, choices in RETIRED.items():
        value = getattr(args, name, None)
        if value in choices:
            raise error(f'--{name.replace("_", "-")}={value} is retired online; '
                        'see tasks/minibinder/README.md migration table. '
                        'Use an explicit supported configuration; no automatic substitution.')
    if (getattr(args, 'model_config', None) or getattr(args, 'fast_acquisition', None)
            or getattr(args, 'mock_agent', None) == 'ldm'
            or getattr(args, 'llm_agent', None) == 'ldm'):
        raise error('Laplace/Agent+GP online selection is retired; use sequence_bo or --llm-agent pure. '
                    'Historical models remain available only in repro/legacy.')
    if (getattr(args, 'method', None) == 'sequence_bo'
            and getattr(args, 'bo_acquisition_horizon', None) != 'one_step'
            and getattr(args, 'compute_acquisition', None) is None):
        raise error('Choose --compute-acquisition=mfkg|mfmes explicitly; '
                    'the old local-information default is retired.')
