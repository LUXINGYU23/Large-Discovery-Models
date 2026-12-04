"""Run a batch of response recordings through the pinned Pi provider parsers."""

import json
import subprocess
from pathlib import Path


_SCRIPT = Path(__file__).resolve().parents[3] / "tools/pi_normalize/normalize.mjs"


def normalize_responses(items: list[dict]) -> dict:
    if not items:
        return {}
    result = subprocess.run(
        ["node", str(_SCRIPT)], input="".join(json.dumps(item) + "\n" for item in items),
        text=True, capture_output=True, check=True,
    )
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    return {row["id"]: row for row in rows}


def classify_call(index_row, pi_message, overflow) -> str:
    if overflow:
        return "context_overflow"
    if index_row.get("outcome") == "throttled":
        return "throttled"
    if index_row.get("outcome") == "ok":
        stop = (pi_message or {}).get("stopReason")
        if stop in ("stop", "toolUse"):
            return "completed"
        if stop == "length":
            return "truncated"
    return "provider_error"
