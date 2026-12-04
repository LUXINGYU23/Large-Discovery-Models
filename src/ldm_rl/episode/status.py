"""Classify an episode from Harbor and recording-proxy artifacts."""

import gzip
import json
from pathlib import Path

from ldm_rl.tools.calls import successful_response


def _context_overflow(proxy_dir, entry):
    response = proxy_dir / f"{entry['seq']}.response.bin"
    if not response.is_file():
        return False
    try:
        raw = response.read_bytes()
        body = json.loads(gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw)
    except (ValueError, UnicodeDecodeError):
        return False
    return (body.get("error") or {}).get("code") == "context_length_exceeded"


def _successful(proxy, entry):
    return successful_response(entry.get("status"), entry.get("error"), proxy / f"{entry['seq']}.response.bin")


def classify(episode_dir: Path) -> tuple[str, str | None]:
    episode_dir = Path(episode_dir)
    submission_dir = episode_dir / "raw/agent/submission"
    submission = submission_dir / "submission.json"
    if submission.is_file():
        files = json.loads(submission.read_text())
        if all((submission_dir / item["file"]).is_file() for item in files):
            return "ok", None

    results = list((episode_dir / "harbor").glob("*/*/result.json"))
    if len(results) != 1:
        return "infra_failure", "env_error"
    result = json.loads(results[0].read_text())
    exception = result.get("exception_info") or {}
    exception_type = exception.get("exception_type", "")
    if exception_type and exception_type != "AgentTimeoutError" and not exception_type.startswith("Verifier"):
        return "infra_failure", "env_error"

    proxy = episode_dir / "raw/proxy"
    index = proxy / "index.jsonl"
    entries = sorted((json.loads(line) for line in index.read_text().splitlines()), key=lambda e: e["seq"]) \
        if index.is_file() else []
    if entries and _context_overflow(proxy, entries[0]):
        return "infra_failure", "prompt_too_long"
    if not any(_successful(proxy, entry) for entry in entries):
        return "infra_failure", "provider_error"
    last = entries[-1]
    last_status = last.get("status")
    if last.get("error") or last_status is None or last_status >= 500 or (400 <= last_status < 500 and last_status != 400):
        return "infra_failure", "provider_error"
    if 200 <= last_status < 300 and not _successful(proxy, last):
        return "infra_failure", "provider_error"
    if exception_type == "AgentTimeoutError":
        return "policy_failure", "timeout"
    if _context_overflow(proxy, last):
        return "policy_failure", "context_overflow"
    attempts = submission_dir / "attempts"
    if attempts.is_dir() and any(attempts.iterdir()):
        return "policy_failure", "rejected"
    if not exception_type and (result.get("agent_execution") or {}).get("finished_at"):
        return "policy_failure", "no_submission"
    return "infra_failure", "unknown"
