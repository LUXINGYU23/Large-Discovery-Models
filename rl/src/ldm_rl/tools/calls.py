"""Classify Pi requests and extract per-call outputs from Responses API records."""

import gzip
import json
from pathlib import Path
from typing import Literal

from ldm_rl.normalize import request_view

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


def classify_kind(request_body: dict, api: str | None = None) -> Literal[
    "normal", "compaction_history", "compaction_turn_prefix", "other"
]:
    view = request_view(api or ("openai-completions" if "messages" in request_body else "openai-responses"),
                        request_body)
    if view.system.startswith(SUMMARY_SYSTEM) and not view.has_tools and view.last_user:
        if view.last_user.endswith((HISTORY_PROMPT, UPDATE_PROMPT)):
            return "compaction_history"
        if view.last_user.endswith(TURN_PREFIX_PROMPT):
            return "compaction_turn_prefix"
    if view.system and not view.system.startswith(SUMMARY_SYSTEM) and view.has_tools:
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


def _model_from_event(event: object) -> str | None:
    if not isinstance(event, dict):
        return None
    for candidate in (
        event.get("modelVersion"),
        event.get("model"),
        event["response"].get("model") if isinstance(event.get("response"), dict) else None,
        event["message"].get("model") if isinstance(event.get("message"), dict) else None,
    ):
        if isinstance(candidate, str) and candidate:
            return candidate
    return None


def _extract_served_model(raw: bytes) -> str | None:
    if not raw:
        return None
    try:
        if raw.startswith(b"\x1f\x8b"):
            raw = gzip.decompress(raw)
        payload = raw.decode("utf-8")
    except (OSError, EOFError, UnicodeDecodeError):
        return None
    stripped = payload.lstrip()
    if stripped.startswith("{"):
        try:
            return _model_from_event(json.loads(stripped))
        except ValueError:
            return None
    found: str | None = None
    for block in payload.replace("\r\n", "\n").split("\n\n"):
        data = "\n".join(line[5:].lstrip(" ") for line in block.split("\n") if line.startswith("data:"))
        if not data or data == "[DONE]":
            continue
        try:
            event = json.loads(data)
        except ValueError:
            continue
        model = _model_from_event(event)
        if model:
            found = model
    return found


def build_call_row(
    *, call_id: str, node_id: str, seq: int, request_path: Path, response_path: Path,
    compaction_as_action: bool = True, extra: dict | None = None, next_request_path: Path | None = None,
    api: str | None = None, provider: str | None = None, model: str | None = None,
    reasoning_visibility: str | None = None, data_root: Path | None = None,
    index_row: dict | None = None, normalized: dict | None = None, context_window: int = 0,
) -> dict:
    """Build a row; supply replay results to reuse one subprocess across many calls.

    Omitting api retains the legacy Responses/Chat behavior until callers migrate.
    """
    request = json.loads(request_path.read_bytes())
    raw_response = response_path.read_bytes()
    kind = classify_kind(request, api)
    if api is None:
        parsed = parse_response(raw_response)
        output = {key: parsed[key] for key in ("reasoning", "text", "tool_calls")}
        usage = parsed["usage"]
    else:
        from ldm_rl.normalize import normalize_responses

        if normalized is None:
            index_row = index_row or {}
            normalized = normalize_responses([{
                "id": call_id, "api": api, "model": model, "context_window": context_window,
                "status": index_row.get("status", 200),
                "content_type": index_row.get("response_content_type", "text/event-stream"),
                "response_path": str(response_path.resolve()),
            }])[call_id]
        message = normalized["message"]
        content = message.get("content", [])
        output = {
            "reasoning": [part.get("thinking", "") for part in content
                          if part.get("type") == "thinking" and part.get("thinking")],
            "reasoning_opaque": any((part.get("type") == "thinking" and part.get("redacted")) or
                                    (part.get("type") == "thinking" and part.get("thinkingSignature")
                                     and not part.get("thinking")) for part in content),
            "text": "".join(part.get("text", "") for part in content if part.get("type") == "text"),
            "tool_calls": [{"call_id": part["id"].split("|", 1)[0] if api == "openai-responses" else part["id"],
                            "name": part["name"],
                            "arguments": json.dumps(part.get("arguments", {}), ensure_ascii=False,
                                                    separators=(",", ":"))}
                           for part in content if part.get("type") == "toolCall"],
        }
        u = message.get("usage") or {}
        cached, written = u.get("cacheRead", 0), u.get("cacheWrite", 0)
        usage = {"input_tokens": u.get("input", 0) + cached + written,
                 "output_tokens": u.get("output", 0), "cached_tokens": cached,
                 "cache_write_tokens": written, "total_tokens": u.get("totalTokens", 0)}
    ids = {call["call_id"] for call in output["tool_calls"]}
    next_request = json.loads(next_request_path.read_bytes()) if next_request_path else {}
    next_api = api or ("openai-completions" if "messages" in next_request else "openai-responses")
    results = [item for item in request_view(next_api, next_request).tool_results if item["call_id"] in ids]
    if next_api == "openai-responses":
        results = [item for item in next_request.get("input", [])
                   if item.get("type") == "function_call_output" and item.get("call_id") in ids]
    elif next_api == "google-generative-ai":
        # Google can omit IDs entirely. Pi then generates a fresh ID on every replay,
        # so pair only function responses added after this turn's model call.
        prior_contents = request.get("contents") if isinstance(request.get("contents"), list) else []
        next_contents = next_request.get("contents") if isinstance(next_request.get("contents"), list) else []
        start = (
            len(prior_contents)
            if prior_contents and next_contents[:len(prior_contents)] == prior_contents
            else 0
        )
        for idx in range(len(next_contents) - 1, start - 1, -1):
            item = next_contents[idx]
            if isinstance(item, dict) and item.get("role") == "model" and any(
                isinstance(part, dict) and "functionCall" in part for part in item.get("parts", [])
            ):
                start = idx + 1
                break
        responses = [part["functionResponse"] for item in next_contents[start:]
                     if isinstance(item, dict)
                     for part in item.get("parts", []) if isinstance(part, dict) and "functionResponse" in part]
        pending = list(output["tool_calls"])
        matched = {}
        for i, result in enumerate(responses):
            match = next((call for call in pending if call["call_id"] == result.get("id")), None)
            if match is not None:
                matched[i] = match
                pending.remove(match)
        for i, result in enumerate(responses):
            if i not in matched:
                match = next((call for call in pending if call["name"] == result.get("name")), None)
                if match is not None:
                    matched[i] = match
                    pending.remove(match)
        results = [{"call_id": matched[i]["call_id"], "output": result.get("response")}
                   for i, result in enumerate(responses) if i in matched]
    row = {
        "call_id": call_id, "node_id": node_id, "seq": seq, "kind": kind,
        "is_action": kind == "normal" or (kind.startswith("compaction_") and compaction_as_action),
        "request_path": str(request_path.relative_to(data_root) if data_root else request_path),
        "response_path": str(response_path.relative_to(data_root) if data_root else response_path),
        "output": output, "tool_results": results,
        "tool_results_missing": bool(ids - {item["call_id"] for item in results}), "usage": usage,
        **(extra or {}),
    }
    if api is not None:
        served_model = _extract_served_model(raw_response) or message.get("model") or model
        row.update({"provider": provider, "api": api, "model": model, "served_model": served_model,
                    "reasoning_visibility": reasoning_visibility,
                    "stop_reason": {"toolUse": "tool_use"}.get(message.get("stopReason"), message.get("stopReason")),
                    "attempts": (index_row or {}).get("attempts", 1),
                    "queue_wait_sec": (index_row or {}).get("queue_wait_sec", 0),
                    "normalizer": "pi-ai@0.85.1"})
    return row


def successful_response(status, error, response_path):
    """Only complete or truncated provider responses are successful model calls."""
    if status is None or not 200 <= status < 300 or error or not response_path.is_file():
        return False
    try:
        parsed = parse_response(response_path.read_bytes())
    except (ValueError, UnicodeDecodeError, EOFError, OSError):
        return False
    return not parsed["error"] and parsed["status"] in ("completed", "incomplete")


def next_dialogue_request(paths, api: str | None = None):
    """Skip Pi's internal compaction calls to find the next conversation request."""
    for path in paths:
        if path.is_file() and not classify_kind(json.loads(path.read_bytes()), api).startswith("compaction_"):
            return path
    return None
