import asyncio
import json
from contextlib import asynccontextmanager

from aiohttp import ClientSession, web

from ldm_rl.proxy.record_proxy import create_app
from ldm_rl.testing.capture_standin import create_app as capture_app


@asynccontextmanager
async def serve(app):
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        await runner.cleanup()


def read_index(directory):
    return [json.loads(line) for line in (directory / "index.jsonl").read_text().splitlines()]


def test_forward_record_and_concurrent_routes(tmp_path):
    async def exercise():
        received = []
        first_chunk_sent = asyncio.Event()
        first_chunk_received = asyncio.Event()
        finish_stream = asyncio.Event()
        first_chunk = b"data: first\n\n"
        second_chunk = b"data: second\n\ndata: [DONE]\n\n"

        async def upstream(request):
            received.append((request.path_qs, dict(request.headers), await request.json()))
            if request.path.endswith("stream"):
                response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await response.prepare(request)
                await response.write(first_chunk)
                first_chunk_sent.set()
                await finish_stream.wait()
                await response.write(second_chunk)
                return response
            if request.path.endswith("error"):
                return web.Response(status=500, body=b"provider failed")
            return web.Response(body=b'{"ok":true}', content_type="application/json")

        upstream_app = web.Application()
        upstream_app.router.add_post("/v1/{tail:.*}", upstream)
        async with (serve(upstream_app) as upstream_url,
                    serve(create_app(upstream_url, "real-secret-key")) as proxy_url,
                    ClientSession() as client):
            for route in ("one", "two"):
                response = await client.post(f"{proxy_url}/_routes", json={
                    "route": route, "out_dir": str(tmp_path / route),
                    "request_overrides": {"max_output_tokens": 123},
                })
                assert response.status == 201
                await response.read()

            headers = {"Authorization": "Bearer fake-container-key", "x-api-key": "fake-container-key"}
            async def post(route, path, data):
                async with client.post(
                    f"{proxy_url}/{route}/v1/{path}", json=data, headers=headers
                ) as response:
                    return response.status, await response.read()

            async def stream():
                async with client.post(
                    f"{proxy_url}/one/v1/stream", json={"stream": True}, headers=headers
                ) as response:
                    assert response.status == 200
                    assert await response.content.readexactly(len(first_chunk)) == first_chunk
                    first_chunk_received.set()
                    return first_chunk + await response.read()

            stream_task = asyncio.create_task(stream())
            await asyncio.wait_for(first_chunk_sent.wait(), timeout=5)
            await asyncio.wait_for(first_chunk_received.wait(), timeout=5)
            try:
                normal, failure = await asyncio.gather(
                    post("two", "responses?test=1", {"max_output_tokens": 2, "route": "two"}),
                    post("two", "error", {"route": "two"}),
                )
            finally:
                finish_stream.set()
            stream_bytes = await asyncio.wait_for(stream_task, timeout=5)
            assert stream_bytes == first_chunk + second_chunk
            assert normal == (200, b'{"ok":true}')
            assert failure == (500, b"provider failed")

        one = tmp_path / "one"
        two = tmp_path / "two"
        assert (one / "1.response.bin").read_bytes() == stream_bytes
        assert json.loads((one / "1.request.json").read_text()) == {"stream": True, "max_output_tokens": 123}
        assert [(entry["seq"], entry["status"], entry["error"]) for entry in read_index(one)] == [(1, 200, None)]
        entries = {entry["path"]: entry for entry in read_index(two)}
        assert {entry["seq"] for entry in entries.values()} == {1, 2}
        assert (entries["/v1/responses"]["status"], entries["/v1/responses"]["error"]) == (200, None)
        assert (entries["/v1/error"]["status"], entries["/v1/error"]["error"]) == (500, None)
        normal_seq = entries["/v1/responses"]["seq"]
        error_seq = entries["/v1/error"]["seq"]
        assert (two / f"{normal_seq}.response.bin").read_bytes() == normal[1]
        assert (two / f"{error_seq}.response.bin").read_bytes() == failure[1]
        assert json.loads((two / f"{normal_seq}.request.json").read_text()) == {
            "route": "two", "max_output_tokens": 123
        }
        for directory in (one, two):
            for entry in read_index(directory):
                assert entry["bytes_in"] == (directory / f'{entry["seq"]}.request.json').stat().st_size
                assert entry["bytes_out"] == (directory / f'{entry["seq"]}.response.bin').stat().st_size
                assert entry["t_start"] <= entry["t_end"]
        assert {item[0] for item in received} == {"/v1/stream", "/v1/responses?test=1", "/v1/error"}
        for _, headers, body in received:
            assert headers["Authorization"] == "Bearer real-secret-key"
            assert "fake-container-key" not in str(headers)
            assert body["max_output_tokens"] == 123
            assert "reasoning" not in body
        for file in tmp_path.rglob("*"):
            if file.is_file():
                assert b"real-secret-key" not in file.read_bytes()
                assert b"fake-container-key" not in file.read_bytes()

    asyncio.run(exercise())


def test_connection_failure_and_resume_sequence(tmp_path):
    async def exercise():
        # Reserve an ephemeral port, then close its server so connection is refused.
        async with serve(web.Application()) as closed_url:
            pass
        (tmp_path / "1.request.json").write_text("{}")
        async with serve(create_app(closed_url, "real-secret-key")) as proxy_url, ClientSession() as client:
            async with client.post(f"{proxy_url}/_routes", json={
                "route": "episode", "out_dir": str(tmp_path), "request_overrides": {},
            }) as response:
                assert response.status == 201
            async with client.post(f"{proxy_url}/episode/v1/responses", json={}) as response:
                assert response.status == 502
                await response.read()
        entry, = read_index(tmp_path)
        assert entry["seq"] == 2
        assert entry["status"] is None
        assert entry["error"] == "ClientConnectorError"
        assert entry["bytes_out"] == 0
        assert (tmp_path / "2.response.bin").read_bytes() == b""
        assert b"real-secret-key" not in (tmp_path / "index.jsonl").read_bytes()

    asyncio.run(exercise())


def test_upstream_requests_identity_encoding(tmp_path):
    async def exercise():
        received = []

        async def upstream(request):
            received.append(request.headers["Accept-Encoding"])
            return web.Response(body=b"uncompressed response")

        app = web.Application()
        app.router.add_post("/v1/responses", upstream)
        async with (serve(app) as upstream_url, serve(create_app(upstream_url, "secret")) as proxy_url,
                    ClientSession() as client):
            async with client.post(f"{proxy_url}/_routes", json={
                "route": "episode", "out_dir": str(tmp_path),
            }) as response:
                assert response.status == 201
            async with client.post(f"{proxy_url}/episode/v1/responses", json={},
                                   headers={"Accept-Encoding": "gzip"}) as response:
                assert await response.read() == b"uncompressed response"
        assert received == ["identity"]
        assert (tmp_path / "1.response.bin").read_bytes() == b"uncompressed response"

    asyncio.run(exercise())


def test_capture_chain_preserves_session_and_bodies(tmp_path):
    async def exercise():
        received = []

        async def upstream(request):
            received.append((request.path, request.headers["Authorization"], await request.read()))
            return web.Response(body=b'{"choices":[]}', content_type="application/json")

        app = web.Application()
        app.router.add_post("/v1/{tail:.*}", upstream)
        store = tmp_path / "capture"
        async with (serve(app) as upstream_url, serve(capture_app(upstream_url, "real-key", store)) as capture_url,
                    serve(create_app(capture_url, "teacher-key")) as proxy_url, ClientSession() as client):
            for session, path in (("rollout-a", "responses"), ("rollout-b", "chat/completions")):
                recording = tmp_path / session
                async with client.post(f"{proxy_url}/_routes", json={
                    "route": session, "out_dir": str(recording), "forward_key": True,
                }) as response:
                    assert response.status == 201
                async with client.post(f"{proxy_url}/{session}/v1/{path}", json={"model": "x"},
                                       headers={"Authorization": f"Bearer {session}"}) as response:
                    assert response.status == 200
                    await response.read()
                assert (recording / "1.request.json").read_bytes() == (store / session / "1.request.json").read_bytes()
                assert (recording / "1.response.bin").read_bytes() == (store / session / "1.response.bin").read_bytes()
        assert [item[:2] for item in received] == [("/v1/responses", "Bearer real-key"),
                                                  ("/v1/chat/completions", "Bearer real-key")]

    asyncio.run(exercise())
