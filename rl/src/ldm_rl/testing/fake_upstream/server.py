"""HTTP server for protocol-native scripted and byte-for-byte replay responses."""
import asyncio
import json
import random
from pathlib import Path

from aiohttp import web

from ldm_rl._util import read_json, write_json
from ldm_rl.testing.fake_model import _ERRORS, SUMMARY_PROMPTS, SUMMARY_SYSTEM, is_compaction
from ldm_rl.testing.fake_upstream.wire import encode

APIS = ("openai-responses", "openai-completions", "anthropic-messages", "google-generative-ai")
_jerr = lambda m, s=400, h=None, **k: web.json_response({"error": {"message": m, **k}}, status=s, headers=h)
_mk = lambda d: None if not d else (p := Path(d)).mkdir(parents=True, exist_ok=True) or p
def _compaction(body):
    s = json.dumps(body.get("system", body.get("systemInstruction", "")), ensure_ascii=False)
    m = json.dumps(body.get("messages", body.get("contents", [])), ensure_ascii=False)
    return not body.get("tools") and (is_compaction(body) or (
        SUMMARY_SYSTEM in s + m and any(p in m for p in SUMMARY_PROMPTS)))
class FakeUpstream:
    def __init__(self, api, script=None, *, record_dir=None, replay_dir=None, faults=None, seed=0):
        if api not in APIS:
            raise ValueError(f"Unknown API: {api}")
        self.api, self.script, self.faults, self.record_dir = api, script or {}, faults or {}, _mk(record_dir)
        self.replay_files = sorted(Path(replay_dir).glob("*.bin")) if replay_dir else None
        self.random, self.requests, self.cursors = random.Random(seed), [], {}
        self.inflight = self.max_inflight = 0
    def _fault(self, name, seq):
        s = self.faults.get(name, {})
        return not isinstance(s, (int, float)) and (
            seq in s.get("sequences", []) or self.random.random() < s.get("probability", 0))
    async def handle(self, request):
        raw, seq = await request.read(), len(self.requests) + 1
        meta = {"method": request.method, "path": request.path_qs, "headers": dict(request.headers)}
        self.requests.append({**meta, "body": raw})
        if rd := self.record_dir:
            (rd / f"{seq:06d}.request.bin").write_bytes(raw)
            write_json(rd / f"{seq:06d}.request.json", meta, indent=None)
        self.inflight, self.max_inflight = self.inflight + 1, max(self.max_inflight, self.inflight + 1)
        try:
            (d := self.faults.get("first_byte_delay", 0)) and await asyncio.sleep(d)
            if self._fault("reset", seq):
                return request.transport.close() or web.Response()
            for nm, st in (("http_429", 429), ("http_5xx", 500)):
                if self._fault(nm, seq):
                    ra = self.faults[nm].get("retry_after") if nm == "http_429" else None
                    return _jerr("injected " + nm, st, {"Retry-After": str(ra)} if ra is not None else None)
            if self.replay_files is not None:
                if (cur := self.cursors.get("replay", 0)) >= len(self.replay_files):
                    return _jerr("Replay exhausted")
                f, self.cursors["replay"] = self.replay_files[cur], cur + 1
                m = read_json(f.with_suffix(".json")) if f.with_suffix(".json").exists() else {}
                return web.Response(body=f.read_bytes(), status=m.get("status", 200),
                                    headers=m.get("headers", {"Content-Type": "text/event-stream"}))
            body = json.loads(raw)
            rt = request.match_info.get("route") or request.match_info.get("tail", "").split("/")[0]
            rt, s = "default" if rt in ("", "v1", "v1beta", "responses", "chat", "models") else rt, self.script
            sc = s["routes"].get(rt, s.get("default")) if "routes" in s else s
            comp, cur = _compaction(body), self.cursors.get(rt, 0)
            if sc is None or (not comp and cur >= len(sc.get("turns", []))):
                return _jerr("Unknown route", 404) if sc is None else _jerr("Script exhausted")
            turn, self.cursors[rt] = (sc["compaction"], cur) if comp else (sc["turns"][cur], cur + 1)
            (d := turn.get("delay", 0)) and await asyncio.sleep(d)
            if err := turn.get("error"):
                return (request.transport.close() or web.Response()) if err == "disconnect" else _jerr(
                    _ERRORS[err][2], _ERRORS[err][0], type=_ERRORS[err][1], param=None, code=_ERRORS[err][3])
            streaming = body.get("stream", False) or ":streamGenerateContent" in request.path
            ct, chunks = encode(self.api, turn, body.get("model", "fake"), streaming)
            if not streaming:
                return web.Response(body=b"".join(chunks), content_type=ct)
            chunks = [c0[:n], c0[n:]] if len(chunks) == 1 and (n := len(c0 := chunks[0]) // 2) else chunks
            await (resp := web.StreamResponse(headers={"Content-Type": ct})).prepare(request)
            for idx, chunk in enumerate(chunks):
                idx and (sd := self.faults.get("stream_delay", 0)) and await asyncio.sleep(sd)
                await resp.write(chunk)
                if idx == 0 and self._fault("stream_interrupt", seq):
                    return request.transport.close() or resp
            return (await resp.write_eof()) or resp
        finally:
            self.inflight -= 1
def create_app(api, script=None, **kwargs):
    up, app = FakeUpstream(api, script, **kwargs), web.Application()
    app.__setitem__(web.AppKey("fake_upstream", FakeUpstream), up) or app.router.add_route("*", "/{tail:.*}", up.handle)
    return app
