"""Public policy/runtime contracts; no evaluator or hidden reference fields."""
from dataclasses import dataclass, field
from typing import Any, Mapping
@dataclass(frozen=True)
class Row:
    candidate_id: str
    sequence: str
    round: int
    family: str

    def panel_row(self):
        return {"candidate_id": self.candidate_id, "sequence": self.sequence, "round": self.round}


@dataclass(frozen=True)
class DecisionContext:
    posterior: Any
    representation: Any
    sequences: tuple[str, ...]
    observations: tuple = ()
    round: int = 1
    channel: int = 0
    seen: Mapping[int, set[str]] = field(default_factory=dict)
    seed: int = 42
    # Training sequence indices remain stable; proposals are never appended to
    # observation history simply to ask a policy to rank them.
    candidates: tuple[str, ...] = ()
    representers: tuple[str, ...] = ()
    settings: Any = None

@dataclass(frozen=True)
class BatchProposal:
    sequences: tuple[str, ...]
    strategy: str
    mini_batch: int = 4
    fantasy: str = "mean"

@dataclass(frozen=True)
class DecisionResult:
    proposal: BatchProposal
    execute: bool
    gain: float | None
    error: float | None
    reason: str
    diagnostics: Mapping[str, Any]
