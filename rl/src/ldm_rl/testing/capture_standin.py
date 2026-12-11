"""Test-only capture proxy: assumptions about the Y2/Y3 session interface."""
import argparse
from pathlib import Path

from aiohttp import ClientSession as CS
from aiohttp import ClientTimeout as CT
from aiohttp import web

from ldm_rl.gateway.server import STRIP, append
from ldm_rl.gateway.server import headers_without as _hdrs


def create_app(upstream, key, store):
    up_base, store_dir, seqs, holder, app = upstream.rstrip("/"), Path(store), {}, [], web.Application()
    @app.cleanup_ctx.append
    async def lifecycle(_app):
        async with CS(auto_decompress=False, timeout=CT(total=None, sock_read=300)) as s:
            yield holder.append(s)
    async def forward(req):
        sid = a[7:] if (a := req.headers.get("Authorization", "")).startswith("Bearer ") else ""
        if not sid or any(not (c.isascii() and (c.isalnum() or c in "_-")) for c in sid):
            raise web.HTTPBadRequest(text="Invalid session ID")
        (d := store_dir / sid).mkdir(parents=True, exist_ok=True)
        n = seqs.get(sid) or max((int(p.name.split(".")[0]) for p in d.glob("*.request.json")), default=0)
        seq, body, status = (seqs.__setitem__(sid, n + 1) or n + 1), await req.read(), None
        (d / f"{seq}.request.json").write_bytes(body)
        hdrs = {**_hdrs(req.headers, STRIP), "Authorization": f"Bearer {key}", "Accept-Encoding": "identity"}
        url = up_base + req.path + (f"?{req.query_string}" if req.query_string else "")
        try:
            async with holder[0].request(req.method, url, data=body, headers=hdrs) as up:
                resp = web.StreamResponse(status=(status := up.status), headers=_hdrs(up.headers))
                await resp.prepare(req)
                with (d / f"{seq}.response.bin").open("wb") as f:
                    async for ch in up.content.iter_any():
                        await resp.write(ch if f.write(ch) >= 0 else ch)
                return (await resp.write_eof()) or resp
        finally:
            append(d / "index.jsonl", {"seq": seq, "path": req.path, "status": status})
    return app.router.add_post("/v1/{tail:responses|chat/completions}", forward) and app
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for a, t in (("--listen", str), ("--upstream", str), ("--key-file", Path), ("--store", Path)):
        p.add_argument(a, required=True, type=t)
    h, pt = (a := p.parse_args()).listen.rsplit(":", 1)
    web.run_app(create_app(a.upstream, a.key_file.read_text().strip(), a.store),
                host=h.strip("[]"), port=int(pt), access_log=None)
if __name__ == "__main__":
    main()
