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


def test_row_from_pi_message_and_gateway_index(tmp_path):
    import json

    from ldm_rl.tools.calls import build_call_row

    request = tmp_path / "1.request.json"
    response = tmp_path / "1.response.bin"
    following = tmp_path / "2.request.json"
    request.write_text(json.dumps({"system": "sys", "messages": [], "tools": [{}]}))
    response.write_bytes(b"raw")
    following.write_text(json.dumps({"messages": [{"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "c", "content": "ok"}]}]}))
    message = {"model": "served", "stopReason": "toolUse", "content": [
        {"type": "thinking", "thinking": "thought"},
        {"type": "thinking", "thinking": "", "redacted": True, "thinkingSignature": "secret"},
        {"type": "text", "text": "hello"},
        {"type": "toolCall", "id": "c", "name": "f", "arguments": {"x": "é"}},
    ], "usage": {"input": 7, "cacheRead": 2, "cacheWrite": 1, "output": 3, "totalTokens": 13}}
    row = build_call_row(call_id="id", node_id="node", seq=1, request_path=request,
                         response_path=response, next_request_path=following, api="anthropic-messages",
                         provider="p", model="m", reasoning_visibility="plaintext", data_root=tmp_path,
                         index_row={"attempts": 2, "queue_wait_sec": 1.5}, normalized={"message": message})
    assert row["request_path"] == "1.request.json" and row["response_path"] == "1.response.bin"
    assert row["output"] == {"reasoning": ["thought"], "reasoning_opaque": True, "text": "hello",
                             "tool_calls": [{"call_id": "c", "name": "f", "arguments": '{"x":"é"}'}]}
    assert row["tool_results"] == [{"call_id": "c", "output": "ok"}]
    assert row["tool_results_missing"] is False and row["stop_reason"] == "tool_use"
    assert row["usage"] == {"input_tokens": 10, "output_tokens": 3, "cached_tokens": 2,
                            "cache_write_tokens": 1, "total_tokens": 13}
    assert row["attempts"] == 2 and row["queue_wait_sec"] == 1.5


def test_google_tool_results_without_stable_ids(tmp_path):
    import json

    from ldm_rl.tools.calls import build_call_row

    request, response, following = [tmp_path / name for name in ("req", "res", "next")]
    request.write_text('{}')
    response.write_bytes(b'raw')
    following.write_text(json.dumps({"contents": [{"role": "user", "parts": [
        {"functionResponse": {"name": "f", "response": {"output": "one"}}},
        {"functionResponse": {"name": "f", "id": "original-id", "response": {"output": "two"}}},
    ]}]}))
    message = {"model": "m", "stopReason": "toolUse", "usage": {}, "content": [
        {"type": "toolCall", "id": "replayed-1", "name": "f", "arguments": {}},
        {"type": "toolCall", "id": "replayed-2", "name": "f", "arguments": {}},
    ]}
    row = build_call_row(call_id="c", node_id="n", seq=1, request_path=request,
                         response_path=response, next_request_path=following, api="google-generative-ai",
                         normalized={"message": message})
    assert row["tool_results"] == [
        {"call_id": "replayed-1", "output": {"output": "one"}},
        {"call_id": "replayed-2", "output": {"output": "two"}},
    ]
    assert row["tool_results_missing"] is False


def test_responses_replay_strips_pi_item_id_for_tool_pairing(tmp_path):
    import json

    from ldm_rl.tools.calls import build_call_row

    request, response, following = [tmp_path / name for name in ("req", "res", "next")]
    request.write_text('{}')
    response.write_bytes(b'raw')
    following.write_text(json.dumps({"input": [{"type": "function_call_output", "call_id": "call_1", "output": "ok"}]}))
    message = {"model": "m", "stopReason": "toolUse", "usage": {}, "content": [
        {"type": "toolCall", "id": "call_1|fc_1", "name": "f", "arguments": {"x": 1}},
    ]}
    row = build_call_row(call_id="c", node_id="n", seq=1, request_path=request,
                         response_path=response, next_request_path=following, api="openai-responses",
                         normalized={"message": message})
    assert row["output"]["tool_calls"][0]["call_id"] == "call_1"
    assert row["tool_results"] == [{"type": "function_call_output", "call_id": "call_1", "output": "ok"}]
    assert not row["tool_results_missing"]
