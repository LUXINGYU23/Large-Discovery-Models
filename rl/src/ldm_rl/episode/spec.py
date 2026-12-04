"""Episode inputs, result, and storage location."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


@dataclass
class ModelEndpoint:
    base_url: str
    model: str
    api: Literal["openai-responses", "openai-completions"]
    api_key: str = "unused"
    request_overrides: dict = field(default_factory=dict)
    capture_base_url: str | None = None
    capture_store_path: str | None = None
    record: bool = True


@dataclass
class EpisodeSpec:
    run_id: str
    snapshot: str
    endpoint: ModelEndpoint
    seed: int
    group_id: str | None = None
    path_idx: int | None = None
    attempt: int = 0
    rollout_id: str | None = None

    def __post_init__(self):
        if self.group_id is None or self.path_idx is None:
            raise ValueError("group_id and path_idx are required")


@dataclass
class EpisodeRecord:
    episode_id: str
    status: Literal["ok", "policy_failure", "infra_failure"]
    failure: str | None
    submission: list[str] | None
    admission: list[dict]
    calls: Path
    usage: dict
    versions: dict
    capture: dict | None = None
    interrupted: list[str] = field(default_factory=list)


def episode_dir(data_root: Path, spec: EpisodeSpec) -> Path:
    return (Path(data_root) / "episodes" / spec.run_id / spec.snapshot / str(spec.group_id)
            / f"p{spec.path_idx}-a{spec.attempt}")
