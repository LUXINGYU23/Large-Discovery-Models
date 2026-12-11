"""Extract the protocol-independent parts of a provider request."""
from dataclasses import make_dataclass

RequestView = make_dataclass("RequestView", [
    ("system", str), ("last_user", str), ("has_tools", bool), ("tool_results", list[dict]),
    ("thinking_effective", str | None), ("max_output_tokens_effective", int | None),
], namespace={"__module__": __name__})


def _text(v):
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        return "" if v.get("type") not in (None, "text", "input_text") else _text(v.get("parts", v.get("content", v.get("text", ""))))
    return "".join(_text(p) for p in v) if isinstance(v, list) else ""

def request_view(api: str, body: dict) -> RequestView:
    results, users, system = [], [], ""
    if api in ("openai-responses", "openai-completions"):
        items = body.get("input", []) if api == "openai-responses" else body.get("messages", [])
        items, system = ([{"role": "user", "content": items}] if isinstance(items, str) else items), body.get("instructions") or ""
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
        thinking = (body.get("reasoning") or {}).get("effort") if api == "openai-responses" else body.get("reasoning_effort")
        cap = body.get("max_output_tokens") if api == "openai-responses" else body.get("max_completion_tokens", body.get("max_tokens"))
    elif api == "anthropic-messages":
        system = _text(body.get("system", ""))
        for item in body.get("messages", []):
            if item.get("role") == "user":
                users.append(_text(item.get("content", "")))
            results.extend({"call_id": p["tool_use_id"], "output": p.get("content")} for p in (item.get("content") if isinstance(item.get("content"), list) else ()) if p.get("type") == "tool_result")
        thinking, cap = (body.get("thinking") or {}).get("type"), body.get("max_tokens")
    elif api == "google-generative-ai":
        system = _text(body.get("systemInstruction", ""))
        for item in body.get("contents", []):
            if item.get("role") == "user":
                users.append(_text(item.get("parts", [])))
            results.extend({"call_id": r.get("id", r.get("name")), "output": r.get("response")} for p in item.get("parts", []) if (r := p.get("functionResponse")) is not None)
        cfg = body.get("generationConfig") or {}
        thinking, cap = (cfg.get("thinkingConfig") or {}).get("thinkingLevel"), cfg.get("maxOutputTokens")
    else:
        raise ValueError(f"Unsupported API: {api}")
    return RequestView(system, users[-1] if users else "", bool(body.get("tools")), results, thinking, cap)
