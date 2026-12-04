"""Classify Pi requests and extract per-call outputs from Responses API records."""

import gzip
import json
from pathlib import Path
from typing import Literal

# Pi 0.85.1: core/compaction/utils.js:139 and compaction/compaction.js:356,424,587.
SUMMARY_SYSTEM = "You are a context summarization assistant."
HISTORY_PROMPT = """The messages above are a conversation to summarize. Create a structured context checkpoint summary that another LLM will use to continue the work.

Use this EXACT format:

## Goal
[What is the user trying to accomplish? Can be multiple items if the session covers different tasks.]

## Constraints & Preferences
- [Any constraints, preferences, or requirements mentioned by user]
- [Or "(none)" if none were mentioned]

## Progress
### Done
- [x] [Completed tasks/changes]

### In Progress
- [ ] [Current work]

### Blocked
- [Issues preventing progress, if any]

## Key Decisions
- **[Decision]**: [Brief rationale]

## Next Steps
1. [Ordered list of what should happen next]

## Critical Context
- [Any data, examples, or references needed to continue]
- [Or "(none)" if not applicable]

Keep each section concise. Preserve exact file paths, function names, and error messages."""
UPDATE_INSTRUCTIONS = """Update the existing structured summary with new information. RULES:
- PRESERVE all existing information from the previous summary
- ADD new progress, decisions, and context from the new messages
- UPDATE the Progress section: move items from "In Progress" to "Done" when completed
- UPDATE "Next Steps" based on what was accomplished
- PRESERVE exact file paths, function names, and error messages
- If something is no longer relevant, you may remove it

Use this EXACT format:

## Goal
[Preserve existing goals, add new ones if the task expanded]

## Constraints & Preferences
- [Preserve existing, add new ones discovered]

## Progress
### Done
- [x] [Include previously done items AND newly completed items]

### In Progress
- [ ] [Current work - update based on progress]

### Blocked
- [Current blockers - remove if resolved]

## Key Decisions
- **[Decision]**: [Brief rationale] (preserve all previous, add new)

## Next Steps
1. [Update based on current state]

## Critical Context
- [Preserve important context, add new if needed]

Keep each section concise. Preserve exact file paths, function names, and error messages."""
UPDATE_PROMPT = (
    "The messages above are NEW conversation messages to incorporate into the existing summary "
    "provided in <previous-summary> tags.\n\n" + UPDATE_INSTRUCTIONS
)
TURN_PREFIX_PROMPT = """This is the PREFIX of a turn that was too large to keep. The SUFFIX (recent work) is retained.

Summarize the prefix to provide context for the retained suffix:

## Original Request
[What did the user ask for in this turn?]

## Early Progress
- [Key decisions and work done in the prefix]

## Context for Suffix
- [Information needed to understand the retained recent work]

Be concise. Focus on what's needed to understand the kept suffix."""


def _text(content):
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if part.get("type") in ("input_text", "text"))


def classify_kind(request_body: dict) -> Literal[
    "normal", "compaction_history", "compaction_turn_prefix", "other"
]:
    items = request_body.get("input", request_body.get("messages", []))
    systems = [
        _text(item.get("content", "")) for item in items if item.get("role") in ("system", "developer")
    ]
    system = request_body.get("instructions") or (systems[0] if systems else "")
    users = [_text(item.get("content", "")) for item in items if item.get("role") == "user"]
    if system.startswith(SUMMARY_SYSTEM) and not request_body.get("tools") and users:
        if users[-1].endswith((HISTORY_PROMPT, UPDATE_PROMPT)):
            return "compaction_history"
        if users[-1].endswith(TURN_PREFIX_PROMPT):
            return "compaction_turn_prefix"
    if system and not system.startswith(SUMMARY_SYSTEM) and request_body.get("tools"):
        return "normal"
    return "other"


def parse_response(raw: bytes) -> dict:
    """Parse a Responses JSON body or SSE stream, preserving provider usage and arguments."""
    if raw.startswith(b"\x1f\x8b"):
        raw = gzip.decompress(raw)
    payload = raw.decode("utf-8")
    items = {}
    if payload.lstrip().startswith("{"):
        response = json.loads(payload)
        if "choices" in response:
            return _parse_chat([response])
    else:
        response = {}
        pending = {}
        chat_events = []
        # SSE uses blank lines between events; data fields may span multiple lines.
        for block in payload.replace("\r\n", "\n").split("\n\n"):
            data = "\n".join(line[5:].lstrip(" ") for line in block.split("\n") if line.startswith("data:"))
            if not data or data == "[DONE]":
                continue
            event = json.loads(data)
            if "choices" in event or chat_events:
                chat_events.append(event)
                continue
            kind = event.get("type")
            if kind == "response.output_item.added":
                pending[event["output_index"]] = event["item"]
            elif kind == "response.output_item.done":
                index = event["output_index"]
                items[index] = event["item"]
                pending.pop(index, None)
            elif kind in ("response.output_text.delta", "response.refusal.delta"):
                item = pending.get(event["output_index"])
                if item is not None:
                    parts = item.setdefault("content", [])
                    if not parts:
                        parts.append({"type": "output_text", "text": ""})
                    parts[0]["text"] += event["delta"]
            elif kind in ("response.reasoning_text.delta", "response.reasoning_summary_text.delta"):
                item = pending.get(event["output_index"])
                if item is not None:
                    field = "summary" if kind == "response.reasoning_summary_text.delta" else "content"
                    parts = item.setdefault(field, [])
                    if not parts:
                        parts.append({"text": ""})
                    parts[0]["text"] += event["delta"]
            elif kind == "response.function_call_arguments.delta":
                item = pending.get(event["output_index"])
                if item is not None:
                    item["arguments"] = item.get("arguments", "") + event["delta"]
            elif kind == "response.function_call_arguments.done":
                item = pending.get(event["output_index"])
                if item is not None:
                    item["arguments"] = event["arguments"]
            elif kind in ("response.completed", "response.incomplete", "response.failed"):
                response = event["response"]
            elif kind == "error":
                response = {"status": "failed", "error": event}
        if chat_events:
            return _parse_chat(chat_events)
        for index, item in enumerate(response.get("output", [])):
            pending[index] = item
        for index, item in pending.items():
            items.setdefault(index, item)
        if not response:
            response = {"status": "failed", "error": {"message": "Stream ended without a terminal event"}}
    if not items:
        items = dict(enumerate(response.get("output", [])))
    reasoning, text, tool_calls = [], [], []
    for item in (items[index] for index in sorted(items)):
        if item.get("type") == "reasoning":
            # Pi prefers summary to reasoning content when both are present.
            parts = item.get("summary") or item.get("content") or []
            thought = "\n\n".join(part.get("text", "") for part in parts)
            if thought:
                reasoning.append(thought)
        elif item.get("type") == "message":
            text.extend(part.get("text", part.get("refusal", "")) for part in item.get("content", []))
        elif item.get("type") == "function_call":
            tool_calls.append({key: item[key] for key in ("call_id", "name", "arguments")})
    error = response.get("error")
    return {
        "reasoning": reasoning,
        "text": "".join(text),
        "tool_calls": tool_calls,
        "usage": response.get("usage") or {},
        "status": response.get("status", "failed" if error else ""),
        "error": error,
    }


def _parse_chat(events):
    text, reasoning, tools, finish, usage, error = "", "", {}, None, {}, None
    for event in events:
        error = event.get("error") or error
        usage = event.get("usage") or usage
        for choice in event.get("choices", []):
            if choice.get("index", 0) != 0:
                continue
            part = choice.get("delta") or choice.get("message") or {}
            text += part.get("content") or ""
            reasoning += part.get("reasoning_content") or ""
            for index, call in enumerate(part.get("tool_calls") or []):
                index = call.get("index", index)
                item = tools.setdefault(index, {"call_id": "", "name": "", "arguments": ""})
                item["call_id"] += call.get("id") or ""
                function = call.get("function") or {}
                item["name"] += function.get("name") or ""
                item["arguments"] += function.get("arguments") or ""
            finish = choice.get("finish_reason") or finish
    normalized = dict(usage)
    for source, target in (("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens")):
        if source in usage:
            normalized[target] = usage[source]
    for source, target in (("prompt_tokens_details", "input_tokens_details"),
                           ("completion_tokens_details", "output_tokens_details")):
        if source in usage:
            normalized[target] = usage[source]
    return {"reasoning": [reasoning] if reasoning else [], "text": text,
            "tool_calls": [tools[index] for index in sorted(tools)], "usage": normalized,
            "status": "failed" if error or finish is None else "incomplete" if finish == "length" else "completed",
            "error": error}


def build_call_row(
    *, call_id: str, node_id: str, seq: int, request_path: Path, response_path: Path,
    compaction_as_action: bool = True, extra: dict | None = None, next_request_path: Path | None = None,
) -> dict:
    request = json.loads(request_path.read_bytes())
    parsed = parse_response(response_path.read_bytes())
    kind = classify_kind(request)
    ids = {call["call_id"] for call in parsed["tool_calls"]}
    next_request = json.loads(next_request_path.read_bytes()) if next_request_path else {}
    results = [item for item in next_request.get("input", [])
               if item.get("type") == "function_call_output" and item.get("call_id") in ids]
    results += [{"call_id": item["tool_call_id"], "output": item.get("content")}
                for item in next_request.get("messages", [])
                if item.get("role") == "tool" and item.get("tool_call_id") in ids]
    return {
        "call_id": call_id,
        "node_id": node_id,
        "seq": seq,
        "kind": kind,
        "is_action": kind == "normal" or (kind.startswith("compaction_") and compaction_as_action),
        "request_path": str(request_path),
        "response_path": str(response_path),
        "output": {key: parsed[key] for key in ("reasoning", "text", "tool_calls")},
        "tool_results": results,
        "tool_results_missing": bool(ids - {item["call_id"] for item in results}),
        "usage": parsed["usage"],
        **(extra or {}),
    }


def successful_response(status, error, response_path):
    """Only complete or truncated provider responses are successful model calls."""
    if status is None or not 200 <= status < 300 or error or not response_path.is_file():
        return False
    try:
        parsed = parse_response(response_path.read_bytes())
    except (ValueError, UnicodeDecodeError, EOFError, OSError):
        return False
    return not parsed["error"] and parsed["status"] in ("completed", "incomplete")


def next_dialogue_request(paths):
    """Skip Pi's internal compaction calls to find the next conversation request."""
    for path in paths:
        if path.is_file() and not classify_kind(json.loads(path.read_bytes())).startswith("compaction_"):
            return path
    return None
