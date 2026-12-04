"""Load the shared agent profile and render its initial user message."""

from pathlib import Path
from typing import Any

import yaml

PROFILE_DIR = Path(__file__).parent / "v1"


def load_profile() -> dict[str, Any]:
    """Load the versioned, case-independent profile."""
    return yaml.safe_load((PROFILE_DIR / "profile.yaml").read_text(encoding="utf-8"))


def render_first_message(
    instruction: str, *, t: int, R: int, B: int, direction: str, metric: str, n: int
) -> str:
    """Render the identical initial message used by both execution paths."""
    template = (PROFILE_DIR / "first_message.md").read_text(encoding="utf-8")
    return template.format(instruction=instruction, t=t, R=R, B=B, direction=direction, metric=metric, n=n)
