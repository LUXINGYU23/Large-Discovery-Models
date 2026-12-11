import gzip
import json
from pathlib import Path

import pytest

from ldm_rl.tools.calls import (
    HISTORY_PROMPT,
    SUMMARY_SYSTEM,
    UPDATE_PROMPT,
    build_call_row,
    classify_kind,
    parse_response,
)

FIXTURES = Path(__file__).parent / "fixtures" / "calls"


def test_gzip_responses_preserve_json_errors_and_stream_events():
    error = b'{"error":{"code":"context_length_exceeded"}}'
    stream = (FIXTURES / "tool.response.bin").read_bytes()
    assert parse_response(gzip.compress(error)) == parse_response(error)
    assert parse_response(gzip.compress(stream)) == parse_response(stream)


def request(name):
    return json.loads((FIXTURES / f"{name}.request.bin").read_bytes())


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("tool", "normal"),
        ("history", "compaction_history"),
        ("split-history", "compaction_history"),
        ("split-prefix", "compaction_turn_prefix"),
    ],
)
def test_real_pi_requests(name, kind):
    assert classify_kind(request(name)) == kind


def test_summary_requires_actual_system_no_tools_and_prompt_at_end():
    body = request("history")
    user = next(item for item in body["input"] if item.get("role") == "user")
    text = user["content"][0]["text"]
    assert text.endswith(HISTORY_PROMPT)
    user["content"][0]["text"] = text.removesuffix(HISTORY_PROMPT) + UPDATE_PROMPT
    assert classify_kind(body) == "compaction_history"
    user["content"][0]["text"] += " extra"
    assert classify_kind(body) == "other"
    user["content"][0]["text"] = text
    body["tools"] = [{"type": "function", "name": "bash"}]
    assert classify_kind(body) == "other"
    body["tools"] = []
    body["input"][0]["content"] = "Different system prompt"
    assert classify_kind(body) == "other"
    assert classify_kind({"input": [{"role": "user", "content": SUMMARY_SYSTEM}]}) == "other"


def test_real_sse_tool_call_and_row():
    parsed = parse_response((FIXTURES / "tool.response.bin").read_bytes())
    assert parsed["status"] == "completed"
    assert parsed["error"] is None
    assert parsed["usage"]["input_tokens"] == 50
    call = parsed["tool_calls"][0]
    assert call["name"] == "bash"
    assert json.loads(call["arguments"])["command"].startswith("printf")
    row = build_call_row(
        call_id="call-1", node_id="leaf-1", seq=2,
        request_path=FIXTURES / "tool.request.bin",
        response_path=FIXTURES / "tool.response.bin",
        next_request_path=FIXTURES / "tool-result.request.bin",
        extra={"rollout_id": "r1"},
    )
    assert row["kind"] == "normal" and row["is_action"]
    assert row["rollout_id"] == "r1"
    assert row["tool_results"][0]["call_id"] == call["call_id"]
    assert row["tool_results"][0]["output"]
    assert row["request_path"].endswith("tool.request.bin")
    assert not row["tool_results_missing"]
    missing = build_call_row(call_id="c", node_id="n", seq=1,
                             request_path=FIXTURES / "tool.request.bin", response_path=FIXTURES / "tool.response.bin")
    assert missing["tool_results"] == [] and missing["tool_results_missing"]


@pytest.mark.parametrize("name", ["history", "split-history", "split-prefix"])
def test_compaction_action_switch(name):
    paths = {key + "_path": FIXTURES / f"{name}.{key}.bin" for key in ("request", "response")}
    row = build_call_row(call_id="c", node_id="n", seq=1, **paths)
    disabled = build_call_row(call_id="c", node_id="n", seq=1, compaction_as_action=False, **paths)
    assert row["is_action"] is True and disabled["is_action"] is False
    assert row["output"]["text"] == "Summary of the conversation."
    assert row["output"] == disabled["output"]


def test_json_and_stream_errors_and_incomplete():
    assert parse_response(b'{"error":{"code":"invalid_api_key"}}')["error"] == {"code": "invalid_api_key"}
    assert parse_response(b'{"error":{"code":"invalid_api_key"}}')["status"] == "failed"
    error = b'data: {"type":"response.failed","response":{"status":"failed","error":{"code":"bad"}}}\n\n'
    assert parse_response(error)["error"] == {"code": "bad"}
    assert parse_response(b'data: [DONE]\n\n')["status"] == "failed"
    response = {
        "status": "incomplete", "usage": {"input_tokens": 4, "output_tokens_details": {"reasoning_tokens": 2}},
        "output": [
            {"type": "reasoning", "content": [{"text": "first"}, {"text": "second"}]},
            {"type": "message", "content": [{"type": "output_text", "text": "hello"}]},
            {"type": "function_call", "call_id": "call", "name": "bash", "arguments": '{"x":1}'},
        ],
    }
    parsed = parse_response(json.dumps(response).encode())
    assert parsed["status"] == "incomplete"
    assert parsed["reasoning"] == ["first\n\nsecond"]
    assert parsed["text"] == "hello"
    assert parsed["tool_calls"] == [{"call_id": "call", "name": "bash", "arguments": '{"x":1}'}]
    assert parsed["usage"]["output_tokens_details"]["reasoning_tokens"] == 2


def test_stream_deltas_when_done_item_is_omitted():
    events = [
        {"type": "response.output_item.added", "output_index": 0, "item": {"type": "message", "content": []}},
        {"type": "response.output_text.delta", "output_index": 0, "delta": "hel"},
        {"type": "response.output_text.delta", "output_index": 0, "delta": "lo"},
        {"type": "response.completed", "response": {"status": "completed", "output": []}},
    ]
    raw = "".join(f"data: {json.dumps(event)}\r\n\r\n" for event in events).encode()
    assert parse_response(raw)["text"] == "hello"


def test_chat_stream_tool_results_reasoning_and_truncation(tmp_path):
    events = [
        {"choices": [{"index": 0, "delta": {"reasoning_content": "think", "tool_calls": [
            {"index": 0, "id": "call_1", "function": {"name": "bash", "arguments": '{"x":'}}]}}]},
        {"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": "1}"}}]}, "finish_reason": "tool_calls"}]},
        {"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7,
                                  "prompt_tokens_details": {"cached_tokens": 2}}},
    ]
    raw = "".join(f"data: {json.dumps(event)}\n\n" for event in events).encode() + b"data: [DONE]\n\n"
    parsed = parse_response(raw)
    assert parsed["status"] == "completed" and parsed["reasoning"] == ["think"]
    assert parsed["tool_calls"] == [{"call_id": "call_1", "name": "bash", "arguments": '{"x":1}'}]
    assert parsed["usage"]["input_tokens"] == 4
    assert parsed["usage"]["input_tokens_details"]["cached_tokens"] == 2
    assert parse_response(json.dumps({"choices": [{"message": {"content": "x"},
                                                   "finish_reason": "length"}]}).encode())["status"] == "incomplete"
    request = tmp_path / "request"
    response = tmp_path / "response"
    following = tmp_path / "next"
    request.write_text(json.dumps({"messages": [{"role": "system", "content": "system"}], "tools": [{}]}))
    response.write_bytes(raw)
    following.write_text(json.dumps({"messages": [{"role": "tool", "tool_call_id": "call_1", "content": "ok"}]}))
    row = build_call_row(call_id="c", node_id="n", seq=1, request_path=request, response_path=response,
                         next_request_path=following)
    assert row["kind"] == "normal" and row["tool_results"] == [{"call_id": "call_1", "output": "ok"}]
