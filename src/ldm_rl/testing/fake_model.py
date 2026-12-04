"""Scripted OpenAI Responses endpoint for Pi and the recording proxies.

A YAML file has ``turns`` and optional ``compaction`` response objects.  Alternatively
``routes`` maps URL prefixes to such scripts, with an optional ``default`` script.
Every route has its own normal-turn cursor; compaction does not advance it. Requests
without a prefix use ``default``. A single script is shared by all prefixes, while
still keeping independent cursors. ``POST /v1/responses`` and
``POST /<route>/v1/responses`` are accepted.

Pi 0.85.1 compaction is recognized by a system/developer input message (or
``instructions``) beginning with "You are a context summarization assistant."
and no tools. Its user prompt contains one of Pi's ordinary, update, or turn-prefix
summary instructions. This recognizes both calls of a split-turn compaction and
ignores route names, which differ between Episode and TTS.

Each turn supports ``reasoning`` (a string for summary, or a mapping with ``summary``
and/or ``text``), ``text``, ``function_calls`` (name and arguments), ``usage``
(input, output, reasoning, cached), ``status: incomplete``, ``delay`` in seconds,
and ``error`` (http_500, disconnect, context_overflow, or unauthorized). The
``compaction`` object has the same shape. Arguments may be YAML objects or JSON
strings. Recorded request bodies are the original bytes, one file per request;
the leading sequence number orders requests within a server run.
"""

import argparse
import asyncio
import json
import uuid
from pathlib import Path

import yaml
from aiohttp import web

SUMMARY_SYSTEM = "You are a context summarization assistant."
SUMMARY_PROMPTS = (
    "The messages above are a conversation to summarize.",
    "The messages above are NEW conversation messages",
    "This is the PREFIX of a turn that was too large to keep.",
)


def _text(content):
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if isinstance(part, dict))


def is_compaction(body):
    """Recognize Pi's summary system prompt, absent tools, and a summary user prompt."""
    if body.get("tools"):
        return False
    system = body.get("instructions") or ""
    user = ""
    for item in body.get("input", []):
        if item.get("role") in ("system", "developer"):
            system += _text(item.get("content", ""))
        elif item.get("role") == "user":
            user += _text(item.get("content", ""))
    return system.startswith(SUMMARY_SYSTEM) and any(prompt in user for prompt in SUMMARY_PROMPTS)


def _response(turn, model):
    output = []
    reasoning = turn.get("reasoning")
    if reasoning:
        if isinstance(reasoning, str):
            reasoning = {"summary": reasoning}
        item = {"id": "rs_" + uuid.uuid4().hex, "type": "reasoning", "summary": []}
        if "summary" in reasoning:
            item["summary"] = [{"type": "summary_text", "text": reasoning["summary"]}]
        if "text" in reasoning:
            item["content"] = [{"type": "reasoning_text", "text": reasoning["text"]}]
        output.append(item)
    if "text" in turn:
        output.append(
            {
                "id": "msg_" + uuid.uuid4().hex,
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": turn["text"], "annotations": []}],
            }
        )
    for call in turn.get("function_calls", []):
        arguments = call.get("arguments", {})
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments, ensure_ascii=False)
        output.append(
            {
                "id": "fc_" + uuid.uuid4().hex,
                "type": "function_call",
                "call_id": "call_" + uuid.uuid4().hex,
                "name": call["name"],
                "arguments": arguments,
                "status": "completed",
            }
        )
    usage = turn.get("usage", {})
    input_tokens, output_tokens = usage.get("input", 0), usage.get("output", 0)
    status = turn.get("status", "completed")
    return {
        "id": "resp_" + uuid.uuid4().hex,
        "object": "response",
        "created_at": 0,
        "model": model,
        "status": status,
        "error": None,
        "incomplete_details": {"reason": "max_output_tokens"} if status == "incomplete" else None,
        "output": output,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "input_tokens_details": {"cached_tokens": usage.get("cached", 0)},
            "output_tokens_details": {"reasoning_tokens": usage.get("reasoning", 0)},
        },
    }


def _events(response):
    yield {"type": "response.created", "response": {**response, "status": "in_progress", "output": []}}
    for index, item in enumerate(response["output"]):
        initial = dict(item)
        if item["type"] == "function_call":
            initial["arguments"] = ""
        elif item["type"] == "message":
            initial["content"] = []
        else:
            initial["summary"] = []
            initial.pop("content", None)
        yield {"type": "response.output_item.added", "output_index": index, "item": initial}
        if item["type"] == "message":
            yield {
                "type": "response.output_text.delta",
                "output_index": index,
                "content_index": 0,
                "item_id": item["id"],
                "delta": item["content"][0]["text"],
            }
        elif item["type"] == "function_call":
            yield {
                "type": "response.function_call_arguments.delta",
                "output_index": index,
                "item_id": item["id"],
                "delta": item["arguments"],
            }
            yield {
                "type": "response.function_call_arguments.done",
                "output_index": index,
                "item_id": item["id"],
                "arguments": item["arguments"],
            }
        else:
            for field, event_type in (
                ("summary", "response.reasoning_summary_text.delta"),
                ("content", "response.reasoning_text.delta"),
            ):
                for part in item.get(field, []):
                    yield {
                        "type": event_type,
                        "output_index": index,
                        "item_id": item["id"],
                        "delta": part["text"],
                    }
        yield {"type": "response.output_item.done", "output_index": index, "item": item}
    yield {"type": "response." + response["status"], "response": response}


class FakeModel:
    def __init__(self, script, record_dir=None):
        self.script = script
        self.record_dir = Path(record_dir) if record_dir else None
        self.cursors = {}
        self.request_count = 0
        if self.record_dir:
            self.record_dir.mkdir(parents=True, exist_ok=True)

    async def handle(self, request):
        raw = await request.read()
        if self.record_dir:
            self.request_count += 1
            name = f"{self.request_count:06d}-{uuid.uuid4().hex}.request.bin"
            (self.record_dir / name).write_bytes(raw)
        body = json.loads(raw)
        route = request.match_info.get("route") or "default"
        if "routes" in self.script:
            script = self.script["routes"].get(route, self.script.get("default"))
            if script is None:
                return web.json_response({"error": {"message": "Unknown route"}}, status=404)
        else:
            script = self.script
        if is_compaction(body):
            turn = script["compaction"]
        else:
            cursor = self.cursors.get(route, 0)
            if cursor >= len(script["turns"]):
                return web.json_response({"error": {"message": "Script exhausted"}}, status=400)
            turn = script["turns"][cursor]
            self.cursors[route] = cursor + 1
        if turn.get("delay"):
            await asyncio.sleep(turn["delay"])
        error = turn.get("error")
        if error == "disconnect":
            request.transport.close()
            return web.Response()
        errors = {
            "http_500": (500, "server_error", "The server had an error processing your request.", None),
            "context_overflow": (
                400,
                "invalid_request_error",
                "This model's maximum context length has been exceeded.",
                "context_length_exceeded",
            ),
            "unauthorized": (401, "invalid_request_error", "Incorrect API key provided.", "invalid_api_key"),
        }
        if error in errors:
            status, kind, message, code = errors[error]
            return web.json_response(
                {"error": {"message": message, "type": kind, "param": None, "code": code}}, status=status
            )
        response = _response(turn, body.get("model", "fake"))
        if not body.get("stream", False):
            return web.json_response(response)
        stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await stream.prepare(request)
        for event in _events(response):
            data = json.dumps(event, ensure_ascii=False)
            await stream.write(f"event: {event['type']}\ndata: {data}\n\n".encode())
        await stream.write(b"data: [DONE]\n\n")
        await stream.write_eof()
        return stream


def create_app(script, record_dir=None):
    app = web.Application()
    handler = FakeModel(script, record_dir).handle
    app.router.add_post("/v1/responses", handler)
    app.router.add_post("/{route}/v1/responses", handler)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen", required=True, help="HOST:PORT")
    parser.add_argument("--script", required=True, type=Path)
    parser.add_argument("--record-dir", type=Path)
    args = parser.parse_args()
    host, port = args.listen.rsplit(":", 1)
    with args.script.open(encoding="utf-8") as file:
        script = yaml.safe_load(file)
    web.run_app(create_app(script, args.record_dir), host=host, port=int(port))


if __name__ == "__main__":
    main()
