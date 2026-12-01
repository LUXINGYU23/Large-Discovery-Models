"""External search-framework 321-evaluation budget gates over RiskOnlyService.

Each external baseline family retains its exact battle-tested gate module:
- ``budget_gate_oe``: OpenEvolve (process-safe inflight deduplication)
- ``budget_gate_llm4ad``: LLM4AD (EoH, ReEvo, FunSearch, (1+1)-EPS; thread+process-safe)
- ``budget_gate_shinka``: ShinkaEvolve (subprocess detailed-dict gate with configurable byte cap)
"""

from .budget_gate_llm4ad import BudgetGate as LLM4ADBudgetGate
from .budget_gate_oe import BudgetGate as OpenEvolveBudgetGate
from .budget_gate_shinka import (
    DEFAULT_SLOTS,
    EXHAUSTED_FILENAME,
    SUBMISSIONS_FILENAME,
    BudgetGate as ShinkaBudgetGate,
    prepare_submission,
    read_submissions,
    score_from_risk,
    submit,
)

__all__ = [
    "DEFAULT_SLOTS",
    "EXHAUSTED_FILENAME",
    "SUBMISSIONS_FILENAME",
    "LLM4ADBudgetGate",
    "OpenEvolveBudgetGate",
    "ShinkaBudgetGate",
    "prepare_submission",
    "read_submissions",
    "score_from_risk",
    "submit",
]
