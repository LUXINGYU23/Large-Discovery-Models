"""Classify an episode from Harbor and recording-proxy artifacts."""

import gzip
import json
from pathlib import Path

from ldm_rl.normalize import classify_call, normalize_responses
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


def _has_accepted_attempt(attempts_dir: Path) -> bool:
    if not attempts_dir.is_dir():
        return False
    for validation in attempts_dir.glob("*/validation.json"):
        try:
            data = json.loads(validation.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and data.get("decision") == "accept":
            return True
    return False


def classify(episode_dir: Path, *, call_results: dict | None = None,
             wall_sec: float | None = None, throttle_ratio: float = 0.2,
             context_window: int = 0) -> tuple[str, str | None]:
    episode_dir = Path(episode_dir)
    submission_dir = episode_dir / "raw/agent/submission"
    submission = submission_dir / "submission.json"
    if submission.is_file():
        try:
            files = json.loads(submission.read_text())
            if isinstance(files, list) and files and all(
                isinstance(item, dict) and isinstance(item.get("file"), str)
                and (submission_dir / item["file"]).is_file()
                for item in files
            ):
                return "ok", None
        except (OSError, ValueError):
            pass
        return "infra_failure", "env_error"
    if _has_accepted_attempt(submission_dir / "attempts"):
        return "infra_failure", "env_error"

    exec_path = episode_dir / "raw/exec.json"
    exit_code = None
    if exec_path.is_file():
        data = json.loads(exec_path.read_text())
        exception_type = data.get("exception_type") or ""
        finished = bool(data.get("finished"))
        exit_code = data.get("exit_code")
    else:
        results = list((episode_dir / "harbor").glob("*/*/result.json"))
        if len(results) != 1:
            return "infra_failure", "env_error"
        result = json.loads(results[0].read_text())
        exception = result.get("exception_info") or {}
        exception_type = exception.get("exception_type") or ""
        finished = bool((result.get("agent_execution") or {}).get("finished_at"))
    if exception_type and exception_type != "AgentTimeoutError" and not exception_type.startswith("Verifier"):
        return "infra_failure", "env_error"

    proxy = episode_dir / "raw/proxy"
    index = proxy / "index.jsonl"
    entries = sorted((json.loads(line) for line in index.read_text().splitlines()), key=lambda e: e["seq"]) \
        if index.is_file() else []
    if call_results is None and any(entry.get("api") for entry in entries):
        items = [{"id": entry["seq"], "api": entry["api"], "model": entry["model"],
                  "context_window": context_window, "status": entry["status"],
                  "content_type": entry.get("response_content_type"),
                  "response_path": str((proxy / f"{entry['seq']}.response.bin").resolve())}
                 for entry in entries if entry.get("api") and entry.get("status") is not None
                 and (proxy / f"{entry['seq']}.response.bin").is_file()]
        replayed = normalize_responses(items)
        call_results = {entry["seq"]: classify_call(entry, replayed.get(entry["seq"], {}).get("message"),
                                                   replayed.get(entry["seq"], {}).get("overflow", False))
                        for entry in entries}

    def outcome(entry):
        if call_results is not None:
            return call_results.get(entry["seq"], "provider_error")
        if _context_overflow(proxy, entry):
            return "context_overflow"
        if entry.get("outcome") == "throttled":
            return "throttled"
        return "completed" if _successful(proxy, entry) else "provider_error"

    outcomes = [outcome(entry) for entry in entries]
    if outcomes and outcomes[0] == "context_overflow":
        return "infra_failure", "prompt_too_long"
    if outcomes and outcomes[-1] == "throttled":
        return "infra_failure", "throttled"
    if not any(value in ("completed", "truncated") for value in outcomes):
        return "infra_failure", "provider_error"
    if outcomes[-1] == "provider_error":
        return "infra_failure", "provider_error"
    if exception_type == "AgentTimeoutError":
        queue_wait = sum(entry.get("queue_wait_sec", 0) for entry in entries)
        if wall_sec and queue_wait / wall_sec >= throttle_ratio:
            return "infra_failure", "throttled"
        return "policy_failure", "timeout"
    if outcomes[-1] == "context_overflow":
        return "policy_failure", "context_overflow"
    if exit_code not in (None, 0):
        return "infra_failure", "env_error"
    attempts = submission_dir / "attempts"
    if attempts.is_dir() and any(attempts.iterdir()):
        return "policy_failure", "rejected"
    if not exception_type and finished:
        return "policy_failure", "no_submission"
    return "infra_failure", "unknown"
