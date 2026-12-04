"""Encode the common scripted turn in the four supported wire protocols."""

import json
import uuid

from ldm_rl.testing.fake_model import _events, _response


def _json(value):
    return json.dumps(value, ensure_ascii=False)


def _args(call):
    value = call.get("arguments", {})
    return json.loads(value) if isinstance(value, str) else value


def encode(api, turn, model, streaming):
    usage = turn.get("usage", {})
    inp, out = usage.get("input", 0), usage.get("output", 0)
    calls = turn.get("function_calls", [])
    reasoning = turn.get("reasoning", "")
    if isinstance(reasoning, dict):
        reasoning = reasoning.get("text", reasoning.get("summary", ""))
    text = turn.get("text", "")
    truncated = turn.get("status") == "incomplete"
    if api == "openai-responses":
        response = _response(turn, model)
        if not streaming:
            return "application/json", [_json(response).encode()]
        chunks = [f"event: {event['type']}\ndata: {_json(event)}\n\n".encode() for event in _events(response)]
        return "text/event-stream", chunks + [b"data: [DONE]\n\n"]
    if api == "openai-completions":
        tool_calls = [{"id": f"call_{i}", "type": "function", "function": {"name": c["name"],
                       "arguments": _json(_args(c))}} for i, c in enumerate(calls)]
        finish = "length" if truncated else "tool_calls" if calls else "stop"
        msg = {"role": "assistant", "content": text or None}
        if reasoning:
            msg["reasoning_content"] = reasoning
        if calls:
            msg["tool_calls"] = tool_calls
        common = {"id": "chatcmpl-fake", "created": 0, "model": model}
        counts = {"prompt_tokens": inp, "completion_tokens": out, "total_tokens": inp + out,
                  "prompt_tokens_details": {"cached_tokens": usage.get("cached", 0)},
                  "completion_tokens_details": {"reasoning_tokens": usage.get("reasoning", 0)}}
        if not streaming:
            return "application/json", [_json({**common, "object": "chat.completion", "choices": [
                {"index": 0, "message": msg, "finish_reason": finish}], "usage": counts}).encode()]
        delta = dict(msg)
        if calls:
            delta["tool_calls"] = [{**call, "index": i} for i, call in enumerate(tool_calls)]
        events = [{**common, "object": "chat.completion.chunk", "choices": [
            {"index": 0, "delta": delta, "finish_reason": None}]},
            {**common, "object": "chat.completion.chunk", "choices": [
                {"index": 0, "delta": {}, "finish_reason": finish}], "usage": counts}]
        return "text/event-stream", [f"data: {_json(e)}\n\n".encode() for e in events] + [b"data: [DONE]\n\n"]
    if api == "anthropic-messages":
        blocks = []
        if reasoning:
            blocks.append({"type": "thinking", "thinking": reasoning, "signature": "fake-signature"})
        if text:
            blocks.append({"type": "text", "text": text})
        blocks.extend({"type": "tool_use", "id": f"toolu_{i}", "name": c["name"], "input": _args(c)}
                      for i, c in enumerate(calls))
        reason = "max_tokens" if truncated else "tool_use" if calls else "end_turn"
        counts = {"input_tokens": inp, "output_tokens": out, "cache_read_input_tokens": usage.get("cached", 0)}
        msg = {"id": "msg_fake", "type": "message", "role": "assistant", "model": model,
               "content": blocks, "stop_reason": reason, "stop_sequence": None, "usage": counts}
        if not streaming:
            return "application/json", [_json(msg).encode()]
        events = [{"type": "message_start", "message": {**msg, "content": [], "stop_reason": None}}]
        for i, block in enumerate(blocks):
            typ = block["type"]
            start = dict(block)
            if typ == "text":
                start["text"] = ""
                delta = {"type": "text_delta", "text": block["text"]}
            elif typ == "thinking":
                start.update(thinking="", signature="")
                delta = {"type": "thinking_delta", "thinking": block["thinking"]}
            else:
                start["input"] = {}
                delta = {"type": "input_json_delta", "partial_json": _json(block["input"])}
            events.extend([{"type": "content_block_start", "index": i, "content_block": start},
                           {"type": "content_block_delta", "index": i, "delta": delta}])
            if typ == "thinking":
                events.append({"type": "content_block_delta", "index": i,
                               "delta": {"type": "signature_delta", "signature": block["signature"]}})
            events.append({"type": "content_block_stop", "index": i})
        events.extend([{"type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": None},
                        "usage": {"output_tokens": out}}, {"type": "message_stop"}])
        return "text/event-stream", [f"event: {e['type']}\ndata: {_json(e)}\n\n".encode() for e in events]
    if api == "google-generative-ai":
        parts = []
        if reasoning:
            parts.append({"text": reasoning, "thought": True})
        if text:
            parts.append({"text": text})
        parts.extend({"functionCall": {"name": c["name"], "args": _args(c)}} for c in calls)
        response = {"responseId": "fake-" + uuid.uuid4().hex, "modelVersion": model,
                    "candidates": [{"index": 0, "content": {"role": "model", "parts": parts},
                                    "finishReason": "MAX_TOKENS" if truncated else "STOP"}],
                    "usageMetadata": {"promptTokenCount": inp, "candidatesTokenCount": out,
                                      "totalTokenCount": inp + out,
                                      "cachedContentTokenCount": usage.get("cached", 0),
                                      "thoughtsTokenCount": usage.get("reasoning", 0)}}
        if streaming:
            return "text/event-stream", [f"data: {_json(response)}\n\n".encode()]
        return "application/json", [_json(response).encode()]
    raise ValueError(f"Unknown API: {api}")
