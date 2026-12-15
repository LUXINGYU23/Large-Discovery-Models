"""Keep paths to bundled inputs valid across archived worker checkouts."""

from pathlib import Path

ROOT, PREFIX = Path(__file__).resolve().parents[3], "@rl/"
plan_path = lambda path: PREFIX + p.relative_to(ROOT).as_posix() if (p := Path(path).resolve()).is_relative_to(ROOT) else str(p)
resolve_path = lambda path: ROOT / path[len(PREFIX):] if path.startswith(PREFIX) else Path(path)


def canonical_case_path(path: str) -> str:
    """Normalize persisted case plan paths across legacy directory renames (db50/db87 -> db36/db37_train)."""
    resolved = resolve_path(path)
    if not resolved.is_file():
        from ldm_rl.cases.config import resolve_case_config_path
        try:
            return plan_path(resolve_case_config_path(resolved))
        except FileNotFoundError:
            pass
    return path
