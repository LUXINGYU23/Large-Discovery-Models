"""Test-only capture proxy: assumptions about the Y2/Y3 session interface.

The bearer token is a session ID, not the upstream API key. Both protocol paths
and request bodies are forwarded unchanged; storage is local to this process.
"""

import argparse
import json
from pathlib import Path

from aiohttp import ClientSession, ClientTimeout, web
from yarl import URL

from ldm_rl.gateway.server import headers_without as _headers


class CaptureStandin:
    def __init__(self, upstream, key, store):
        self.upstream, self.key, self.store = URL(upstream), key, Path(store)
        self.sequences = {}

    async def start(self, app):
        self.session = ClientSession(auto_decompress=False, timeout=ClientTimeout(total=None, sock_read=300))

    async def close(self, app):
        await self.session.close()

    async def forward(self, request):
        auth = request.headers.get("Authorization", "")
        session = auth.removeprefix("Bearer ") if auth.startswith("Bearer ") else ""
        if not session or session in (".", "..") or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in session):
            raise web.HTTPBadRequest(text="Invalid session ID")
        folder = self.store / session
        folder.mkdir(parents=True, exist_ok=True)
        if session not in self.sequences:
            self.sequences[session] = max((int(p.name.split('.')[0]) for p in folder.glob('*.request.json')),
                                          default=0)
        seq = self.sequences[session] = self.sequences[session] + 1
        body = await request.read()
        (folder / f"{seq}.request.json").write_bytes(body)
        headers = _headers(request.headers, {"authorization", "x-api-key", "api-key", "host", "content-length"})
        headers["Authorization"] = f"Bearer {self.key}"
        headers["Accept-Encoding"] = "identity"
        url = self.upstream.with_path(self.upstream.path.rstrip("/") + request.path).with_query(request.query_string)
        status = None
        try:
            async with self.session.request(request.method, url, data=body, headers=headers) as upstream:
                status = upstream.status
                response = web.StreamResponse(status=status, headers=_headers(upstream.headers))
                await response.prepare(request)
                with (folder / f"{seq}.response.bin").open("wb") as file:
                    async for chunk in upstream.content.iter_any():
                        file.write(chunk)
                        await response.write(chunk)
                await response.write_eof()
                return response
        finally:
            with (folder / "index.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps({"seq": seq, "path": request.path, "status": status}) + "\n")


def create_app(upstream, key, store):
    capture = CaptureStandin(upstream, key, store)
    app = web.Application()
    app.on_startup.append(capture.start)
    app.on_cleanup.append(capture.close)
    app.router.add_post("/v1/{tail:responses|chat/completions}", capture.forward)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen", required=True)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--key-file", required=True, type=Path)
    parser.add_argument("--store", required=True, type=Path)
    args = parser.parse_args()
    host, port = args.listen.rsplit(":", 1)
    web.run_app(create_app(args.upstream, args.key_file.read_text().strip(), args.store),
                host=host.strip("[]"), port=int(port), access_log=None)


if __name__ == "__main__":
    main()
