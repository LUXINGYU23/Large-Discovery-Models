"""Episode inputs, result, and storage location."""

from dataclasses import field, make_dataclass
from pathlib import Path
from typing import Literal


def _check_spec(self):
    if self.group_id is None or self.path_idx is None:
        raise ValueError("group_id and path_idx are required")

ModelEndpoint = make_dataclass("ModelEndpoint", [
    ("provider", str), ("model", str), ("gateway_url", str), ("api_key", str, "unused"), ("capture_store_path", str | None, None),
], namespace={"__module__": __name__})
EpisodeSpec = make_dataclass("EpisodeSpec", [
    ("run_id", str), ("snapshot", str), ("endpoint", ModelEndpoint), ("seed", int),
    ("group_id", str | None, None), ("path_idx", int | None, None), ("attempt", int, 0), ("rollout_id", str | None, None),
], namespace={"__module__": __name__, "__post_init__": _check_spec})
EpisodeRecord = make_dataclass("EpisodeRecord", [
    ("episode_id", str), ("status", Literal["ok", "policy_failure", "infra_failure"]), ("failure", str | None),
    ("submission", list[str] | None), ("admission", list[dict]), ("calls", Path), ("usage", dict), ("versions", dict),
    ("capture", dict | None, None), ("interrupted", list[str], field(default_factory=list)), ("execution", dict | None, None),
], namespace={"__module__": __name__})
episode_dir = lambda data_root, spec: Path(data_root) / "episodes" / spec.run_id / spec.snapshot / str(spec.group_id) / f"p{spec.path_idx}-a{spec.attempt}"
