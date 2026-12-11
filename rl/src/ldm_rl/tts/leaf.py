"""Read and classify individual teacher-tree leaves from sidecar artifacts."""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ldm_tts.harness import HarnessInfraError

from ldm_rl.normalize import normalize_responses
from ldm_rl.tools.calls import parse_response


@dataclass
class LeafResult:
    profile_id: str
    turn_id: str
    status: Literal["ok", "policy_failure", "infra_failure"]
    failure: str | None
    resumed: bool
    submission: list[dict]


def _json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _turn_root(round_root: Path, profile_id: str, turn_id: str) -> Path:
    return round_root / "sessions" / profile_id / "turns" / turn_id


def _turn_messages(round_root: Path, profile_id: str) -> list[dict]:
    # forkFrom copies the parent's entries into the new Pi session. Exclude them.
    parent = _jsonl(round_root / "fork-sources" / profile_id / "session.jsonl")
    parent_ids = {entry["id"] for entry in parent if "id" in entry}
    session_dir = round_root / "sessions" / profile_id / "pi-session"
    return [
        entry["message"]
        for path in session_dir.glob("*.jsonl")
        for entry in _jsonl(path)
        if entry.get("type") == "message" and entry.get("id") not in parent_ids
    ]


def _resumed(messages: list[dict]) -> bool:
    prefix = "Continue the interrupted turn from your existing research and files."
    for message in messages:
        content = message.get("content", "")
        if message.get("role") == "user":
            if isinstance(content, str) and content.startswith(prefix):
                return True
            if isinstance(content, list) and any(
                part.get("type") == "text" and part.get("text", "").startswith(prefix) for part in content
            ):
                return True
    return False


def _submitted(messages: list[dict]) -> bool:
    return any(
        part.get("type") == "toolCall" and part.get("name") == "submit_candidates"
        for message in messages
        if message.get("role") == "assistant"
        for part in message.get("content", [])
    )


def read_submission(round_root: Path, profile_id: str, turn_id: str) -> list[dict]:
    """Return each committed snapshot path relative to this leaf's turn directory."""
    turn_root = _turn_root(round_root, profile_id, turn_id)
    commit = _json(round_root / "turns" / turn_id / "turn_committed.json", {})
    return [
        {
            "ordinal": ordinal,
            "relative_path": artifact["relativePath"],
            "file": (round_root / artifact["snapshotPath"]).relative_to(turn_root).as_posix(),
            "size_bytes": artifact["sizeBytes"],
        }
        for ordinal, artifact in enumerate(commit["submittedArtifacts"])
    ]


def _response(turn_root: Path, event: dict, replayed: dict | None = None) -> tuple[bool, str]:
    """Return whether an exchange succeeded and any provider error text."""
    if event.get("type") != "provider_exchange":
        return False, event.get("message", "")
    response = event["response"]
    status = response.get("status", 0)
    path = turn_root / response["artifact"]
    if not path.exists():
        return False, "missing provider response"
    if replayed is not None:
        message = replayed.get("message") or {}
        error = message.get("errorMessage") or ""
        if replayed.get("overflow"):
            error = "context_length_exceeded " + error
        return 200 <= status < 300 and message.get("stopReason") in ("stop", "length", "toolUse"), error
    try:
        parsed = parse_response(path.read_bytes())
    except (ValueError, UnicodeDecodeError):
        return False, "invalid provider response"
    error = parsed.get("error")
    return 200 <= status < 300 and parsed["status"] not in ("failed",), json.dumps(error or "")


def classify_leaf(
    round_root: Path,
    profile_id: str,
    turn_id: str,
    harness_error: str | Exception | None,
) -> LeafResult:
    turn_root = _turn_root(round_root, profile_id, turn_id)
    messages = _turn_messages(round_root, profile_id)
    resumed = _resumed(messages)
    commit = _json(round_root / "turns" / turn_id / "turn_committed.json", {})
    if commit.get("submissionStatus") == "accepted":
        return LeafResult(
            profile_id, turn_id, "ok", None, resumed, read_submission(round_root, profile_id, turn_id)
        )

    tool_backend = _json(turn_root / "tool_backend.json", {})
    if isinstance(tool_backend, dict) and tool_backend.get("synced") is False:
        return LeafResult(profile_id, turn_id, "infra_failure", "env_error", resumed, [])
    if isinstance(harness_error, HarnessInfraError) and (
        not isinstance(tool_backend, dict) or tool_backend.get("synced") is not True
    ):
        return LeafResult(profile_id, turn_id, "infra_failure", "env_error", resumed, [])

    events = _jsonl(turn_root / "provider_index.jsonl")
    # The campaign run metadata identifies the native Pi adapter for each exchange.
    run = _json(round_root.parents[2] / "run.json", {})
    replayed = {}
    if run.get("api") in ("anthropic-messages", "google-generative-ai"):
        items = []
        for index, event in enumerate(events):
            response = event.get("response", {})
            path = turn_root / response.get("artifact", "")
            if event.get("type") != "provider_exchange" or not path.is_file() or response.get("status") is None:
                continue
            headers = response.get("headers") or {}
            items.append({"id": index, "api": run["api"], "model": run["model"],
                          "context_window": run["context_window"], "status": response["status"],
                          "content_type": headers.get("content-type", "text/event-stream"),
                          "response_path": str(path.resolve())})
        replayed = normalize_responses(items)
    responses = [_response(turn_root, event, replayed.get(index)) for index, event in enumerate(events)]
    last = events[-1] if events else {}
    last_status = last.get("response", {}).get("status", 0)
    last_error = responses[-1][1] if responses else ""
    provider_error = re.compile(
        r"(?:\b(?:server_error|internal_server_error|overloaded_error|rate_limit_exceeded|"
        r"request_timeout|authentication_error|invalid_api_key|408|429|500|502|503|504)\b|"
        r"econnreset|econnrefused|etimedout|fetch failed|provider transport failed|"
        r"stream_read_error|stream ended before a terminal response)",
        re.IGNORECASE,
    )
    error_text = str(harness_error) if harness_error is not None else ""
    associated_error = ""
    if error_text and any(
        re.search(rf"(?<![\w-]){re.escape(identifier)}(?![\w-])", error_text)
        for identifier in (turn_id, profile_id)
    ):
        associated_error = error_text
    recovery = _json(turn_root / "history-recovery.json", {})
    if (
        not events
        and not tool_backend
        and not recovery
        and not (turn_root / "attempts").exists()
        and not provider_error.search(associated_error)
    ):
        return LeafResult(profile_id, turn_id, "infra_failure", "env_error", resumed, [])
    if (
        not any(success for success, _ in responses)
        or last.get("type") == "provider_transport_error"
        or last_status in (401, 403, 429)
        or last_status >= 500
        or provider_error.search(last_error)
        or provider_error.search(associated_error)
    ):
        return LeafResult(profile_id, turn_id, "infra_failure", "provider_error", resumed, [])

    failure = (recovery.get("failure") or {}).get("message", "")
    if re.search(r"wall[- ]time limit reached", failure, re.IGNORECASE):
        return LeafResult(profile_id, turn_id, "policy_failure", "timeout", resumed, [])
    if re.search(
        r"context_length_exceeded|maximum context length|context window.*(?:exceed|too (?:large|long))",
        last_error,
        re.IGNORECASE,
    ):
        return LeafResult(profile_id, turn_id, "policy_failure", "context_overflow", resumed, [])
    if (turn_root / "attempts").exists():
        return LeafResult(profile_id, turn_id, "policy_failure", "rejected", resumed, [])
    if recovery.get("continuations", 0) >= 2 and not _submitted(messages):
        return LeafResult(profile_id, turn_id, "policy_failure", "no_submission", resumed, [])
    return LeafResult(profile_id, turn_id, "infra_failure", "unknown", resumed, [])


def render_leaf_message(
    first_message: str,
    *,
    role: str,
    current_instruction: str,
    parent_id: str,
    node_selection_rule: str,
    history_from_seq: int,
    history_to_seq: int,
    new_observations: list[dict],
    requirements: list[str],
) -> str:
    observations = "\n".join(json.dumps(item, ensure_ascii=False) for item in new_observations[-12:])
    requirement_lines = "\n".join(f"- {requirement}" for requirement in requirements)
    separator = "\n" if first_message.endswith("\n") else "\n\n"
    return (
        f"{first_message}{separator}## Research branch\n"
        f"- Role: {role}. {current_instruction}\n"
        f"- Parent node: {parent_id} (selected by {node_selection_rule}).\n"
        f"- Measurements added since your parent node ({history_from_seq}..{history_to_seq}):\n"
        f"{observations}\n{requirement_lines}\n"
    )
