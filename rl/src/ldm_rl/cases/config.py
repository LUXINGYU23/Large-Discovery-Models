"""Load case configuration and check the selection pool budget."""
from dataclasses import field, make_dataclass
from pathlib import Path
from typing import Any

import yaml

CASES_DIR = Path(__file__).resolve().parent
CaseConfig = make_dataclass("CaseConfig", [
    ("case_id", str), ("version", str), ("metric", str), ("direction", str), ("candidate", dict[str, Any]),
    ("images", dict[str, Any]), ("scorer", dict[str, Any]), ("bo", dict[str, Any]), ("reward", dict[str, Any]),
    ("public", dict[str, Any]), ("campaign", dict[str, Any]), ("root", Path, field(repr=False, compare=False)),
    ("backend", str, "discovery_suite"),
], frozen=True, namespace={"__module__": __name__, "load": classmethod(lambda cls, path, m=4: load_case(path, m=m))})


def resolve_case_config_path(case_id: str | Path, *, cases_dir: Path | None = None) -> Path:
    if (raw := Path(case_id)).is_file():
        return raw
    root, name = Path(cases_dir) if cases_dir is not None else CASES_DIR, str(case_id).strip()
    if not name or "/" in name or "\\" in name or name in (".", ".."):
        raise FileNotFoundError(f"case configuration not found: {case_id!r}")
    for cand in dict.fromkeys((root / name / "case.yaml", root / "db50" / name / "case.yaml",
                               root / "db50" / name.upper() / "case.yaml", root / "db50" / name.lower() / "case.yaml")):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"case configuration not found for {case_id!r} under {root}")

def load_case(path: str | Path, m: int = 4) -> CaseConfig:
    resolved = resolve_case_config_path(path)
    case = CaseConfig(**yaml.safe_load(resolved.read_text(encoding="utf-8")), root=resolved.parent.resolve())
    if case.bo["selector"]["pool_size"] < (minimum := max(m, case.campaign["leaves"]) * case.candidate["submit_max"]):
        raise ValueError(f"selector pool_size must be at least {minimum}")
    return case
