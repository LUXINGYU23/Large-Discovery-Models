"""Load case configuration and check the selection pool budget."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

CASES_DIR = Path(__file__).resolve().parent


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
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path, m: int = 4) -> "CaseConfig":
        """Load a case configuration from a YAML file path or bundled case ID."""
        return load_case(path, m=m)


def _legacy_case_path(path: Path) -> Path | None:
    """Map legacy cases/db50 or cases/db87 <id>/case.yaml paths onto db36/ or db37_train/."""
    parts = path.parts
    for idx in range(len(parts) - 1):
        if parts[idx] == "cases" and parts[idx + 1] in ("db50", "db87"):
            tail = parts[idx + 2 :]
            for suite in ("db36", "db37_train"):
                candidates = [Path(*parts[: idx + 1], suite, *tail)]
                if tail:
                    candidates.append(Path(*parts[: idx + 1], suite, tail[0].upper(), *tail[1:]))
                for migrated in candidates:
                    if migrated.is_file():
                        return migrated
    return None


def resolve_case_config_path(case_id: str | Path, *, cases_dir: Path | None = None) -> Path:
    """Resolve a bundled case ID (or existing case.yaml / case directory path) to its YAML file."""
    name = str(case_id).strip()
    raw = Path(case_id)
    if name and raw.is_file():
        return raw
    if name and name not in (".", "..") and raw.is_dir() and (raw / "case.yaml").is_file():
        return raw / "case.yaml"
    if (migrated := _legacy_case_path(raw)) is not None:
        return migrated
    root = CASES_DIR if cases_dir is None else Path(cases_dir)
    if not name or "/" in name or "\\" in name or name in (".", ".."):
        raise FileNotFoundError(f"case configuration not found: {case_id!r}")
    candidates_list = [
        root / name / "case.yaml",
        root / "db36" / name / "case.yaml",
        root / "db36" / name.upper() / "case.yaml",
        root / "db36" / name.lower() / "case.yaml",
        root / "db37_train" / name / "case.yaml",
        root / "db37_train" / name.upper() / "case.yaml",
        root / "db37_train" / name.lower() / "case.yaml",
        root / "generated" / name / "case.yaml",
        root / "generated" / name.upper() / "case.yaml",
        root / "generated" / name.lower() / "case.yaml",
    ]
    env_dirs = os.environ.get("LDM_CASES_DIRS")
    if env_dirs:
        for raw_dir in env_dirs.split(os.pathsep):
            if not raw_dir.strip():
                continue
            ext_root = Path(raw_dir.strip()).expanduser()
            candidates_list.extend([
                ext_root / name / "case.yaml",
                ext_root / name.upper() / "case.yaml",
                ext_root / name.lower() / "case.yaml",
            ])
    seen: set[Path] = set()
    for candidate in candidates_list:
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"case configuration not found for {case_id!r} under {root}")


def load_case(path: str | Path, m: int = 4) -> CaseConfig:
    """Load a case YAML file or bundled case ID; relative public paths start at its directory."""
    resolved = resolve_case_config_path(path)
    with resolved.open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    case = CaseConfig(**data, root=resolved.parent.resolve())
    minimum = max(m, case.campaign["leaves"]) * case.candidate["submit_max"]
    if case.bo["selector"]["pool_size"] < minimum:
        raise ValueError(f"selector pool_size must be at least {minimum}")
    return case
