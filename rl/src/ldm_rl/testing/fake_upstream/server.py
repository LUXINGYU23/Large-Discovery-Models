"""HTTP server for protocol-native scripted and byte-for-byte replay responses."""

import asyncio
import json
import random
from pathlib import Path

from aiohttp import web

from ldm_rl.testing.fake_model import SUMMARY_PROMPTS, SUMMARY_SYSTEM, is_compaction
from ldm_rl.testing.fake_upstream.wire import encode

APIS = ("openai-responses", "openai-completions", "anthropic-messages", "google-generative-ai")


def _compaction(body):
    if is_compaction(body):
        return True
    if body.get("tools"):
        return False
    # Pi's other adapters use messages/system or contents/systemInstruction.
    system = json.dumps(body.get("system", body.get("systemInstruction", "")), ensure_ascii=False)
    messages = json.dumps(body.get("messages", body.get("contents", [])), ensure_ascii=False)
    return SUMMARY_SYSTEM in system + messages and any(prompt in messages for prompt in SUMMARY_PROMPTS)


class FakeUpstream:
    def __init__(self, api, script=None, *, record_dir=None, replay_dir=None, faults=None, seed=0):
        if api not in APIS:
            raise ValueError(f"Unknown API: {api}")
        self.api = api
        self.script = script or {}
        self.record_dir = Path(record_dir) if record_dir else None
        if self.record_dir:
            self.record_dir.mkdir(parents=True, exist_ok=True)
        self.replay_files = sorted(Path(replay_dir).glob("*.bin")) if replay_dir else None
        self.faults = faults or {}
        self.random = random.Random(seed)
        self.requests = []
        self.cursors = {}
        self.inflight = 0
        self.max_inflight = 0

    def _fault(self, name, seq):
        setting = self.faults.get(name, {})
        if isinstance(setting, (int, float)):
            return False
        return seq in setting.get("sequences", []) or self.random.random() < setting.get("probability", 0)

    async def handle(self, request):
        raw = await request.read()
        seq = len(self.requests) + 1
        entry = {"method": request.method, "path": request.path_qs, "headers": dict(request.headers), "body": raw}
        self.requests.append(entry)
        if self.record_dir:
            (self.record_dir / f"{seq:06d}.request.bin").write_bytes(raw)
            (self.record_dir / f"{seq:06d}.request.json").write_text(
                json.dumps({k: v for k, v in entry.items() if k != "body"}, ensure_ascii=False), encoding="utf-8")
        self.inflight += 1
        self.max_inflight = max(self.max_inflight, self.inflight)
        try:
            delay = self.faults.get("first_byte_delay", 0)
            if delay:
                await asyncio.sleep(delay)
            if self._fault("reset", seq):
                request.transport.close()
                return web.Response()
            for name, status in (("http_429", 429), ("http_5xx", 500)):
                if self._fault(name, seq):
                    headers = {}
                    if name == "http_429" and self.faults[name].get("retry_after") is not None:
                        headers["Retry-After"] = str(self.faults[name]["retry_after"])
                    return web.json_response({"error": {"message": "injected " + name}}, status=status, headers=headers)
            if self.replay_files is not None:
                cursor = self.cursors.get("replay", 0)
                if cursor >= len(self.replay_files):
                    return web.json_response({"error": {"message": "Replay exhausted"}}, status=400)
                file = self.replay_files[cursor]
                self.cursors["replay"] = cursor + 1
                meta_path = file.with_suffix(".json")
                meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
                return web.Response(body=file.read_bytes(), status=meta.get("status", 200),
                                    headers=meta.get("headers", {"Content-Type": "text/event-stream"}))
            body = json.loads(raw)
            route = request.match_info.get("tail", "").split("/")[0]
            # Prefixes before the protocol endpoint provide independent script cursors.
            if route in ("v1", "v1beta", "responses", "chat", "models"):
                route = "default"
            script = self.script.get("routes", {}).get(route, self.script.get("default")) if "routes" in self.script else self.script
            if script is None:
                return web.json_response({"error": {"message": "Unknown route"}}, status=404)
            if _compaction(body):
                turn = script["compaction"]
            else:
                cursor = self.cursors.get(route, 0)
                if cursor >= len(script.get("turns", [])):
                    return web.json_response({"error": {"message": "Script exhausted"}}, status=400)
                turn = script["turns"][cursor]
                self.cursors[route] = cursor + 1
            if turn.get("delay"):
                await asyncio.sleep(turn["delay"])
            error = turn.get("error")
            if error == "disconnect":
                request.transport.close()
                return web.Response()
            if error:
                status = {"http_500": 500, "context_overflow": 400, "unauthorized": 401}[error]
                return web.json_response({"error": {"message": error, "code": "context_length_exceeded" if error == "context_overflow" else error}}, status=status)
            streaming = body.get("stream", False) or ":streamGenerateContent" in request.path
            model = body.get("model", "fake")
            content_type, chunks = encode(self.api, turn, model, streaming)
            if not streaming:
                return web.Response(body=b"".join(chunks), content_type=content_type)
            if len(chunks) == 1 and len(chunks[0]) > 1:
                midpoint = len(chunks[0]) // 2
                chunks = [chunks[0][:midpoint], chunks[0][midpoint:]]
            response = web.StreamResponse(headers={"Content-Type": content_type})
            await response.prepare(request)
            for index, chunk in enumerate(chunks):
                if index and self.faults.get("stream_delay", 0):
                    await asyncio.sleep(self.faults["stream_delay"])
                await response.write(chunk)
                if index == 0 and self._fault("stream_interrupt", seq):
                    request.transport.close()
                    return response
            await response.write_eof()
            return response
        finally:
            self.inflight -= 1


def create_app(api, script=None, **kwargs):
    upstream = FakeUpstream(api, script, **kwargs)
    app = web.Application()
    app[web.AppKey("fake_upstream", FakeUpstream)] = upstream
    app.router.add_route("*", "/{tail:.*}", upstream.handle)
    return app
