"""Scripted OpenAI Responses endpoint for Pi and the recording proxies."""
import argparse
import json
import uuid
from pathlib import Path

import yaml
from aiohttp import web

SUMMARY_SYSTEM = "You are a context summarization assistant."
SUMMARY_PROMPTS = ("The messages above are a conversation to summarize.",
                   "The messages above are NEW conversation messages",
                   "This is the PREFIX of a turn that was too large to keep.")
_ERRORS = {
    "http_500": (500, "server_error", "The server had an error processing your request.", None),
    "context_overflow": (400, "invalid_request_error",
                         "This model's maximum context length has been exceeded.", "context_length_exceeded"),
    "unauthorized": (401, "invalid_request_error", "Incorrect API key provided.", "invalid_api_key"),
}
_txt = lambda c: c if isinstance(c, str) else "".join(p.get("text", "") for p in c if isinstance(p, dict))
_uid = lambda p: p + uuid.uuid4().hex
def is_compaction(body):
    inp = body.get("input", [])
    sys_t = (body.get("instructions") or "") + "".join(
        _txt(x.get("content", "")) for x in inp if x.get("role") in ("system", "developer"))
    usr_t = "".join(_txt(x.get("content", "")) for x in inp if x.get("role") == "user")
    return not body.get("tools") and sys_t.startswith(SUMMARY_SYSTEM) and any(
        p in usr_t for p in SUMMARY_PROMPTS)
def _response(turn, model):
    out, r = [], turn.get("reasoning")
    if r:
        r = {"summary": r} if isinstance(r, str) else r
        out.append({"id": _uid("rs_"), "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": r["summary"]}] if "summary" in r else [],
                    **({"content": [{"type": "reasoning_text", "text": r["text"]}]} if "text" in r else {})})
    if "text" in turn:
        out.append({"id": _uid("msg_"), "type": "message", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": turn["text"], "annotations": []}]})
    out.extend({"id": _uid("fc_"), "type": "function_call", "call_id": _uid("call_"), "name": c["name"],
                "status": "completed", "arguments": a if isinstance(a := c.get("arguments", {}), str)
                else json.dumps(a, ensure_ascii=False)} for c in turn.get("function_calls", []))
    u, st = turn.get("usage", {}), turn.get("status", "completed")
    inp, out_t = u.get("input", 0), u.get("output", 0)
    return {"id": _uid("resp_"), "object": "response", "created_at": 0, "model": model, "status": st,
            "error": None, "output": out,
            "incomplete_details": {"reason": "max_output_tokens"} if st == "incomplete" else None,
            "usage": {"input_tokens": inp, "output_tokens": out_t, "total_tokens": inp + out_t,
            "input_tokens_details": {"cached_tokens": u.get("cached", 0)},
            "output_tokens_details": {"reasoning_tokens": u.get("reasoning", 0)}}}
def _events(response):
    ev = lambda k, **kw: {"type": "response." + k, **kw}
    yield ev("created", response={**response, "status": "in_progress", "output": []})
    for i, it in enumerate(response["output"]):
        t, iid = it["type"], it["id"]
        init = ({**it, "arguments": ""} if t == "function_call" else {**it, "content": []} if t == "message"
                else {k: v for k, v in it.items() if k != "content"} | {"summary": []})
        yield ev("output_item.added", output_index=i, item=init)
        if t == "message":
            yield ev("output_text.delta", output_index=i, content_index=0, item_id=iid,
                     delta=it["content"][0]["text"])
        elif t == "function_call":
            yield ev("function_call_arguments.delta", output_index=i, item_id=iid, delta=it["arguments"])
            yield ev("function_call_arguments.done", output_index=i, item_id=iid, arguments=it["arguments"])
        else:
            for f, et in (("summary", "reasoning_summary_text.delta"), ("content", "reasoning_text.delta")):
                yield from (ev(et, output_index=i, item_id=iid, delta=p["text"]) for p in it.get(f, []))
        yield ev("output_item.done", output_index=i, item=it)
    yield ev(response["status"], response=response)
class FakeModel:
    def __init__(self, script, record_dir=None):
        from ldm_rl.testing.fake_upstream.server import FakeUpstream
        self._up, self.request_count = FakeUpstream("openai-responses", script), 0
        self.record_dir = Path(record_dir) if record_dir else None
        self.record_dir and self.record_dir.mkdir(parents=True, exist_ok=True)
    async def handle(self, request):
        if self.record_dir:
            self.request_count += 1
            (self.record_dir / f"{self.request_count:06d}-{uuid.uuid4().hex}.request.bin").write_bytes(
                await request.read())
        return await self._up.handle(request)
def create_app(script, record_dir=None):
    app, h = web.Application(), FakeModel(script, record_dir).handle
    app.router.add_post("/v1/responses", h)
    app.router.add_post("/{route}/v1/responses", h)
    return app
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for a, kw in (("--listen", {"required": True}), ("--script", {"required": True, "type": Path}),
                  ("--record-dir", {"type": Path})):
        p.add_argument(a, **kw)
    a = p.parse_args()
    h, pt = a.listen.rsplit(":", 1)
    web.run_app(create_app(yaml.safe_load(a.script.read_text("utf-8")), a.record_dir), host=h, port=int(pt))
if __name__ == "__main__":
    main()
