"""Extract the protocol-independent parts of a provider request."""

from dataclasses import dataclass


@dataclass
class RequestView:
    system: str
    last_user: str
    has_tools: bool
    tool_results: list[dict]
    thinking_effective: str | None
    max_output_tokens_effective: int | None


def _text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        if value.get("type") not in (None, "text", "input_text"):
            return ""
        return _text(value.get("parts", value.get("content", value.get("text", ""))))
    if isinstance(value, list):
        return "".join(_text(part) for part in value)
    return ""


def request_view(api: str, body: dict) -> RequestView:
    results = []
    users = []
    system = ""
    thinking = None
    cap = None
    if api in ("openai-responses", "openai-completions"):
        items = body.get("input", []) if api == "openai-responses" else body.get("messages", [])
        if isinstance(items, str):
            items = [{"role": "user", "content": items}]
        system = body.get("instructions") or ""
        for item in items:
            role = item.get("role")
            if not system and role in ("system", "developer"):
                system = _text(item.get("content", ""))
            if role == "user":
                users.append(_text(item.get("content", "")))
            if item.get("type") == "function_call_output":
                results.append({"call_id": item["call_id"], "output": item.get("output")})
            if role == "tool":
                results.append({"call_id": item["tool_call_id"], "output": item.get("content")})
        if api == "openai-responses":
            thinking = (body.get("reasoning") or {}).get("effort")
            cap = body.get("max_output_tokens")
        else:
            thinking = body.get("reasoning_effort")
            cap = body.get("max_completion_tokens", body.get("max_tokens"))
    elif api == "anthropic-messages":
        system = _text(body.get("system", ""))
        for item in body.get("messages", []):
            if item.get("role") == "user":
                users.append(_text(item.get("content", "")))
            for part in item.get("content", []) if isinstance(item.get("content"), list) else []:
                if part.get("type") == "tool_result":
                    results.append({"call_id": part["tool_use_id"], "output": part.get("content")})
        config = body.get("thinking") or {}
        thinking = config.get("type")
        cap = body.get("max_tokens")
    elif api == "google-generative-ai":
        system = _text(body.get("systemInstruction", ""))
        for item in body.get("contents", []):
            if item.get("role") == "user":
                users.append(_text(item.get("parts", [])))
            for part in item.get("parts", []):
                response = part.get("functionResponse")
                if response is not None:
                    results.append({"call_id": response.get("id", response.get("name")),
                                    "output": response.get("response")})
        config = body.get("generationConfig") or {}
        thought = config.get("thinkingConfig") or {}
        thinking = thought.get("thinkingLevel")
        cap = config.get("maxOutputTokens")
    else:
        raise ValueError(f"Unsupported API: {api}")
    return RequestView(system, users[-1] if users else "", bool(body.get("tools")), results, thinking, cap)
