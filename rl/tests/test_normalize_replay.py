"""Exercise the four Pi adapters with recorded protocol streams."""

import json
from pathlib import Path

import pytest

from ldm_rl.normalize import classify_call, normalize_responses


def sse(*events):
    return "".join((f"event: {event['type']}\n" if "type" in event else "") +
                   f"data: {json.dumps(event)}\n\n" for event in events).encode()


@pytest.mark.parametrize("api,body", [
    ("openai-responses", (Path(__file__).parent / "fixtures/calls/tool.response.bin").read_bytes()),
    ("openai-completions", sse(
        {"id": "x", "model": "fake", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hello"}, "finish_reason": None}]},
        {"id": "x", "model": "fake", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ) + b"data: [DONE]\n\n"),
    ("anthropic-messages", sse(
        {"type": "message_start", "message": {"id": "x", "type": "message", "role": "assistant", "model": "fake", "content": [], "stop_reason": None, "usage": {"input_tokens": 2, "output_tokens": 0}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hello"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 1}},
        {"type": "message_stop"},
    )),
    ("google-generative-ai", sse({"modelVersion": "fake", "candidates": [{"index": 0, "content": {"role": "model", "parts": [{"text": "hello"}]}, "finishReason": "STOP"}], "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 1, "totalTokenCount": 3}})),
])
def test_four_api_replay(tmp_path, api, body):
    path = tmp_path / "response.bin"
    path.write_bytes(body)
    result = normalize_responses([{"id": "one", "api": api, "model": "fake", "context_window": 32000,
                                   "status": 200, "content_type": "text/event-stream", "response_path": str(path)}])["one"]
    assert classify_call({"outcome": "ok"}, result["message"], result["overflow"]) == "completed", result
    assert result["message"]["content"], result


@pytest.mark.parametrize("api", ["openai-responses", "openai-completions", "anthropic-messages", "google-generative-ai"])
def test_error_replay_overflow_and_throttling(tmp_path, api):
    def error(message):
        if api == "anthropic-messages":
            return {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
        if api == "google-generative-ai":
            return {"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": message}}
        return {"error": {"type": "invalid_request_error", "message": message}}

    messages = {
        "openai-responses": "Your input exceeds the context window of this model",
        "openai-completions": "Your input exceeds the context window of this model",
        "anthropic-messages": "prompt is too long: 40000 tokens > 32000 maximum",
        "google-generative-ai": "The input token count (40000) exceeds the maximum number of tokens allowed (32000)",
    }
    items = []
    for name, status, message in [("overflow", 400, messages[api]), ("rate", 429, "Rate limit exceeded")]:
        path = tmp_path / name
        path.write_text(json.dumps(error(message)))
        items.append({"id": name, "api": api, "model": "fake", "context_window": 32000,
                      "status": status, "content_type": "application/json", "response_path": str(path)})
    result = normalize_responses(items)
    assert classify_call({"outcome": "upstream_4xx"}, result["overflow"]["message"],
                         result["overflow"]["overflow"]) == "context_overflow"
    assert classify_call({"outcome": "throttled"}, result["rate"]["message"],
                         result["rate"]["overflow"]) == "throttled"


@pytest.mark.parametrize("api,body", [
    ("openai-responses", sse({"type": "response.incomplete", "response": {
        "id": "x", "status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"},
        "output": [], "usage": {"input_tokens": 2, "output_tokens": 1, "total_tokens": 3}}})),
    ("openai-completions", sse({"id": "x", "model": "fake", "choices": [{"index": 0,
        "delta": {"content": "part"}, "finish_reason": "length"}]}) + b"data: [DONE]\n\n"),
    ("anthropic-messages", sse(
        {"type": "message_start", "message": {"id": "x", "type": "message", "role": "assistant", "model": "fake",
            "content": [], "stop_reason": None, "usage": {"input_tokens": 2, "output_tokens": 0}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "part"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "max_tokens", "stop_sequence": None},
         "usage": {"output_tokens": 1}},
        {"type": "message_stop"},
    )),
    ("google-generative-ai", sse({"candidates": [{"index": 0, "content": {"role": "model", "parts": [
        {"text": "part"}]}, "finishReason": "MAX_TOKENS"}],
        "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 1, "totalTokenCount": 3}})),
])
def test_four_api_truncation(tmp_path, api, body):
    path = tmp_path / "response.bin"
    path.write_bytes(body)
    result = normalize_responses([{"id": "one", "api": api, "model": "fake", "context_window": 32000,
                                   "status": 200, "content_type": "text/event-stream", "response_path": str(path)}])["one"]
    assert classify_call({"outcome": "ok"}, result["message"], result["overflow"]) == "truncated", result


def rich_stream(api):
    if api == "openai-completions":
        return sse({"id": "x", "model": "fake", "choices": [{"index": 0, "delta": {
            "reasoning_content": "think", "content": "hello", "tool_calls": [{"index": 0, "id": "c",
                "type": "function", "function": {"name": "f", "arguments": '{"x":1}'}}]},
            "finish_reason": "tool_calls"}]}) + b"data: [DONE]\n\n"
    if api == "anthropic-messages":
        return sse(
            {"type": "message_start", "message": {"id": "x", "type": "message", "role": "assistant", "model": "fake",
                "content": [], "stop_reason": None, "usage": {"input_tokens": 2, "output_tokens": 0}}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "think"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "hello"}},
            {"type": "content_block_stop", "index": 1},
            {"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "c", "name": "f", "input": {}}},
            {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": '{"x":1}'}},
            {"type": "content_block_stop", "index": 2},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None}, "usage": {"output_tokens": 1}},
            {"type": "message_stop"},
        )
    if api == "google-generative-ai":
        return sse({"candidates": [{"index": 0, "content": {"role": "model", "parts": [
            {"text": "think", "thought": True}, {"text": "hello"},
            {"functionCall": {"id": "c", "name": "f", "args": {"x": 1}}}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 1, "totalTokenCount": 3}})
    thought = {"id": "rs_1", "type": "reasoning", "summary": [{"type": "summary_text", "text": "think"}]}
    message = {"id": "msg_1", "type": "message", "role": "assistant", "status": "completed",
               "content": [{"type": "output_text", "text": "hello", "annotations": []}]}
    call = {"id": "fc_1", "type": "function_call", "call_id": "c", "name": "f", "arguments": '{"x":1}'}
    return sse(
        {"type": "response.output_item.added", "output_index": 0, "item": {**thought, "summary": []}},
        {"type": "response.reasoning_summary_text.delta", "output_index": 0, "delta": "think"},
        {"type": "response.output_item.done", "output_index": 0, "item": thought},
        {"type": "response.output_item.added", "output_index": 1, "item": {**message, "content": []}},
        {"type": "response.output_text.delta", "output_index": 1, "delta": "hello"},
        {"type": "response.output_item.done", "output_index": 1, "item": message},
        {"type": "response.output_item.added", "output_index": 2, "item": {**call, "arguments": ""}},
        {"type": "response.function_call_arguments.delta", "output_index": 2, "delta": '{"x":1}'},
        {"type": "response.output_item.done", "output_index": 2, "item": call},
        {"type": "response.completed", "response": {"id": "x", "status": "completed", "output": [thought, message, call],
            "usage": {"input_tokens": 2, "output_tokens": 1, "total_tokens": 3}}},
    )


@pytest.mark.parametrize("api", ["openai-responses", "openai-completions", "anthropic-messages", "google-generative-ai"])
def test_four_api_thinking_text_and_tool_call(tmp_path, api):
    path = tmp_path / "response.bin"
    path.write_bytes(rich_stream(api))
    result = normalize_responses([{"id": "one", "api": api, "model": "fake", "context_window": 32000,
                                   "status": 200, "content_type": "text/event-stream", "response_path": str(path)}])["one"]
    message = result["message"]
    assert classify_call({"outcome": "ok"}, message, result["overflow"]) == "completed", result
    assert [part["thinking"] for part in message["content"] if part["type"] == "thinking"] == ["think"]
    assert "".join(part["text"] for part in message["content"] if part["type"] == "text") == "hello"
    calls = [part for part in message["content"] if part["type"] == "toolCall"]
    assert len(calls) == 1 and calls[0]["name"] == "f" and calls[0]["arguments"] == {"x": 1}
