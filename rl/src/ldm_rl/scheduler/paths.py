"""Keep paths to bundled inputs valid across archived worker checkouts."""

from pathlib import Path

ROOT, PREFIX = Path(__file__).resolve().parents[3], "@rl/"
plan_path = lambda path: PREFIX + p.relative_to(ROOT).as_posix() if (p := Path(path).resolve()).is_relative_to(ROOT) else str(p)
resolve_path = lambda path: ROOT / path[len(PREFIX):] if path.startswith(PREFIX) else Path(path)
