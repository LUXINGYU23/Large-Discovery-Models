"""Load case configuration and check the selection pool budget."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class CaseConfig:
    case_id: str
    version: str
    metric: str
    direction: str
    candidate: dict[str, Any]
    images: dict[str, Any]
    scorer: dict[str, Any]
    bo: dict[str, Any]
    reward: dict[str, Any]
    public: dict[str, Any]
    campaign: dict[str, Any]
    root: Path = field(repr=False, compare=False)
    backend: str = "discovery_suite"


def load_case(path: str | Path, m: int = 4) -> CaseConfig:
    """Load a case YAML file; its relative public paths start at its directory."""
    path = Path(path)
    with path.open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    case = CaseConfig(**data, root=path.parent.resolve())
    minimum = max(m, case.campaign["leaves"]) * case.candidate["submit_max"]
    if case.bo["selector"]["pool_size"] < minimum:
        raise ValueError(f"selector pool_size must be at least {minimum}")
    return case
