"""Record and forward model requests, with one URL prefix per episode."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from aiohttp import ClientError, ClientSession, ClientTimeout, web
from multidict import CIMultiDict
from yarl import URL

HOP_HEADERS = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailer", "transfer-encoding", "upgrade",
}


def _headers(headers, excluded=()):
    connection_headers = {name.strip().lower() for name in headers.get("Connection", "").split(",")}
    excluded = HOP_HEADERS | connection_headers | set(excluded)
    return CIMultiDict((name, value) for name, value in headers.items() if name.lower() not in excluded)


def _now():
    return datetime.now(UTC).isoformat()


class RecordProxy:
    def __init__(self, upstream, key):
        self.upstream = URL(upstream)
        self.key = key
        self.routes = {}
        self.session = None

    async def start(self, app):
        self.session = ClientSession(auto_decompress=False, timeout=ClientTimeout(total=None, sock_read=300))

    async def close(self, app):
        await self.session.close()

    async def register(self, request):
        data = await request.json()
        route = data["route"]
        if not isinstance(route, str) or not route or "/" in route or route in self.routes:
            raise web.HTTPBadRequest(text="Invalid or already registered route")
        overrides = data.get("request_overrides", {})
        if not isinstance(overrides, dict) or set(overrides) - {"max_output_tokens"}:
            raise web.HTTPBadRequest(text="Invalid request overrides")
        out_dir = Path(data["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        existing = [int(p.name.split(".", 1)[0]) for p in out_dir.glob("*.request.json")
                    if p.name.split(".", 1)[0].isdigit()]
        self.routes[route] = {"out_dir": out_dir, "overrides": overrides,
                              "next_seq": max(max(existing, default=0) + 1, data.get("start_seq", 1)),
                              "forward_key": data.get("forward_key", False)}
        return web.json_response({"route": route}, status=201)

    async def forward(self, request):
        route = self.routes.get(request.match_info["route"])
        if route is None:
            raise web.HTTPNotFound()
        t_start = _now()
        body = await request.json()
        body.update(route["overrides"])
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        seq = route["next_seq"]
        route["next_seq"] += 1
        out_dir = route["out_dir"]
        (out_dir / f"{seq}.request.json").write_bytes(payload)
        path = "/v1/" + request.match_info["tail"]
        url = self.upstream.with_path(self.upstream.path.rstrip("/") + path).with_query(request.query_string)
        headers = _headers(
            request.headers, {"authorization", "x-api-key", "api-key", "host", "content-length", "content-encoding"}
        )
        headers["Authorization"] = request.headers.get("Authorization", "") if route["forward_key"] else f"Bearer {self.key}"
        headers["Accept-Encoding"] = "identity"
        status = None
        error = None
        bytes_out = 0
        response = None
        try:
            with (out_dir / f"{seq}.response.bin").open("wb") as recorded:
                async with self.session.request(
                    request.method, url, data=payload, headers=headers, allow_redirects=False
                ) as upstream:
                    status = upstream.status
                    response = web.StreamResponse(status=status, headers=_headers(upstream.headers))
                    await response.prepare(request)
                    async for chunk in upstream.content.iter_any():
                        recorded.write(chunk)
                        bytes_out += len(chunk)
                        await response.write(chunk)
                    await response.write_eof()
        except (TimeoutError, ClientError, ConnectionError) as exc:
            error = type(exc).__name__
            status = None
            if response is None:
                response = web.Response(status=502, text="Upstream connection failed")
        finally:
            entry = {
                "seq": seq, "t_start": t_start, "t_end": _now(), "path": path,
                "status": status, "bytes_in": len(payload), "bytes_out": bytes_out, "error": error,
            }
            with (out_dir / "index.jsonl").open("a", encoding="utf-8") as index:
                index.write(json.dumps(entry) + "\n")
        return response


def create_app(upstream, key):
    proxy = RecordProxy(upstream, key)
    app = web.Application()
    app.on_startup.append(proxy.start)
    app.on_cleanup.append(proxy.close)
    app.router.add_post("/_routes", proxy.register)
    app.router.add_route("*", "/{route}/v1/{tail:.*}", proxy.forward)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen", required=True, help="HOST:PORT")
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--key-file", required=True, type=Path)
    args = parser.parse_args()
    host, port = args.listen.rsplit(":", 1)
    web.run_app(create_app(args.upstream, args.key_file.read_text(encoding="utf-8").strip()),
                host=host.strip("[]"), port=int(port), access_log=None)


if __name__ == "__main__":
    main()
