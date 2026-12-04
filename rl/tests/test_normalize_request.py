import pytest

from ldm_rl.normalize import classify_call, request_view
from ldm_rl.tools.calls import classify_kind


@pytest.mark.parametrize("api,body,expected", [
    ("openai-responses", {"instructions": "sys", "input": [{"role": "user", "content": "hello"},
        {"type": "function_call_output", "call_id": "c", "output": "ok"}],
        "tools": [{}], "reasoning": {"effort": "high"}, "max_output_tokens": 9},
     ("sys", "hello", [{"call_id": "c", "output": "ok"}], "high", 9)),
    ("openai-completions", {"messages": [{"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"}, {"role": "tool", "tool_call_id": "c", "content": "ok"}],
        "tools": [{}], "reasoning_effort": "high", "max_completion_tokens": 9},
     ("sys", "hello", [{"call_id": "c", "output": "ok"}], "high", 9)),
    ("anthropic-messages", {"system": [{"type": "text", "text": "sys"}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"},
        {"type": "tool_result", "tool_use_id": "c", "content": "ok"}]}],
        "tools": [{}], "thinking": {"type": "enabled"}, "max_tokens": 9},
     ("sys", "hello", [{"call_id": "c", "output": "ok"}], "enabled", 9)),
    ("google-generative-ai", {"systemInstruction": {"parts": [{"text": "sys"}]},
        "contents": [{"role": "user", "parts": [{"text": "hello"},
        {"functionResponse": {"id": "c", "name": "f", "response": {"result": "ok"}}}]}],
        "tools": [{}], "generationConfig": {"thinkingConfig": {"thinkingLevel": "high"}, "maxOutputTokens": 9}},
     ("sys", "hello", [{"call_id": "c", "output": {"result": "ok"}}], "high", 9)),
])
def test_request_views(api, body, expected):
    view = request_view(api, body)
    assert (view.system, view.last_user, view.tool_results, view.thinking_effective,
            view.max_output_tokens_effective) == expected
    assert view.has_tools and classify_kind(body, api) == "normal"


@pytest.mark.parametrize("outcome,stop,overflow,expected", [
    ("ok", "stop", False, "completed"), ("ok", "toolUse", False, "completed"),
    ("ok", "length", False, "truncated"), ("upstream_4xx", "error", True, "context_overflow"),
    ("throttled", "error", False, "throttled"), ("upstream_5xx", "error", False, "provider_error"),
    ("ok", "error", False, "provider_error"),
])
def test_call_classification(outcome, stop, overflow, expected):
    assert classify_call({"outcome": outcome}, {"stopReason": stop}, overflow) == expected
