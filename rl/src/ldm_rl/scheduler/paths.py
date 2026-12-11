"""Keep paths to bundled inputs valid across archived worker checkouts."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PREFIX = "@rl/"


def plan_path(path):
    path = Path(path).resolve()
    try:
        return PREFIX + path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def resolve_path(path):
    return ROOT / path[len(PREFIX):] if path.startswith(PREFIX) else Path(path)
