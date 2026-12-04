import asyncio
import json

import aiohttp
import pytest
from aiohttp import web

from ldm_rl.testing.fake_upstream import FakeUpstream

APIS = {
    "openai-responses": "/v1/responses",
    "openai-completions": "/v1/chat/completions",
    "anthropic-messages": "/v1/messages",
    "google-generative-ai": "/v1beta/models/fake:streamGenerateContent?alt=sse",
}
TURN = {"text": "hello", "function_calls": [{"name": "bash", "arguments": {"command": "echo hi"}}]}


def run_test(api, test, **kwargs):
    async def run():
        upstream = FakeUpstream(api, {"turns": [TURN] * 12}, **kwargs)
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", upstream.handle)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as session:
                await test(session, f"http://127.0.0.1:{port}", upstream)
        finally:
            await runner.cleanup()
    asyncio.run(run())


@pytest.mark.parametrize("api", APIS)
def test_pi_stream_parses_text_and_tool(api):
    async def check(session, base, upstream):
        base_url = base + ("/v1beta" if api == "google-generative-ai" else "" if api == "anthropic-messages" else "/v1")
        process = await asyncio.create_subprocess_exec(
            "node", "src/ldm_rl/testing/scripts/pi_parse.mjs", api, base_url,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await process.communicate()
        assert process.returncode == 0, (stdout.decode(), stderr.decode())
        assert upstream.requests
    run_test(api, check)


@pytest.mark.parametrize("api,path", APIS.items())
def test_protocol_stream_and_request_record(api, path, tmp_path):
    async def check(session, base, upstream):
        raw = b'{ "model": "fake", "stream": true }'
        async with session.post(base + path, data=raw, headers={"x-test": "present"}) as response:
            assert response.status == 200
            assert response.content_type == "text/event-stream"
            assert b"hello" in await response.read()
        assert upstream.requests[0]["body"] == raw
        assert upstream.requests[0]["headers"]["x-test"] == "present"
        assert (tmp_path / "000001.request.bin").read_bytes() == raw
        assert json.loads((tmp_path / "000001.request.json").read_text())["path"] == path
    run_test(api, check, record_dir=tmp_path)


def test_faults_and_retries():
    async def check(session, base, upstream):
        for expected in (429, 500, 200):
            async with session.post(base + APIS["openai-responses"], json={}) as response:
                assert response.status == expected
                if expected == 429:
                    assert response.headers["Retry-After"] == "2"
        assert len(upstream.requests) == 3
    run_test("openai-responses", check, faults={"http_429": {"sequences": [1], "retry_after": 2},
                                                 "http_5xx": {"sequences": [2]}})


def test_probabilistic_429_without_retry_after():
    async def check(session, base, upstream):
        async with session.post(base + "/responses", json={}) as response:
            assert response.status == 429
            assert "Retry-After" not in response.headers
    run_test("openai-responses", check, faults={"http_429": {"probability": 1}})


def test_connection_reset():
    async def check(session, base, upstream):
        with pytest.raises(aiohttp.ServerDisconnectedError):
            await session.post(base + "/responses", json={})
    run_test("openai-responses", check, faults={"reset": {"sequences": [1]}})


def test_stream_interruption():
    async def check(session, base, upstream):
        async with session.post(base + "/responses", json={"stream": True}) as response:
            with pytest.raises(aiohttp.ClientPayloadError):
                await response.read()
    run_test("openai-responses", check, faults={"stream_interrupt": {"sequences": [1]}})


def test_delays():
    async def check(session, base, upstream):
        start = asyncio.get_running_loop().time()
        async with session.post(base + "/responses", json={"stream": True}) as response:
            first = asyncio.get_running_loop().time()
            await response.read()
        end = asyncio.get_running_loop().time()
        assert first - start >= 0.05
        assert end - first >= 0.05
    run_test("openai-responses", check, faults={"first_byte_delay": 0.06, "stream_delay": 0.06})


def test_replay_is_exact_and_sequential(tmp_path):
    (tmp_path / "01.bin").write_bytes(b"first\x00\xff")
    (tmp_path / "01.json").write_text(json.dumps({"status": 400, "headers": {"Content-Type": "application/json"}}))
    (tmp_path / "02.bin").write_bytes(b"second")
    async def check(session, base, upstream):
        for status, raw in [(400, b"first\x00\xff"), (200, b"second"), (400, None)]:
            async with session.post(base + "/responses", data=b"{}") as response:
                assert response.status == status
                if raw is not None:
                    assert await response.read() == raw
    run_test("openai-responses", check, replay_dir=tmp_path)


@pytest.mark.parametrize("api", ["anthropic-messages", "google-generative-ai"])
def test_pi_parses_replay_fixture(api):
    async def check(session, base, upstream):
        base_url = base + ("/v1beta" if api == "google-generative-ai" else "")
        process = await asyncio.create_subprocess_exec(
            "node", "src/ldm_rl/testing/scripts/pi_parse.mjs", api, base_url,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await process.communicate()
        assert process.returncode == 0, (stdout.decode(), stderr.decode())
    run_test(api, check, replay_dir=f"tests/fixtures/wire/{api}")


@pytest.mark.parametrize("api,path", APIS.items())
def test_non_streaming(api, path):
    if api == "google-generative-ai":
        path = "/v1beta/models/fake:generateContent"
    async def check(session, base, upstream):
        async with session.post(base + path, json={"model": "fake"}) as response:
            assert response.status == 200
            assert response.content_type == "application/json"
            assert "hello" in json.dumps(await response.json())
    run_test(api, check)


@pytest.mark.parametrize("api", ["openai-responses", "openai-completions"])
def test_recorded_deepseek_replay(api):
    from pathlib import Path

    fixture_dir = Path("tests/fixtures/wire") / api
    expected = sorted(fixture_dir.glob("*.bin"))

    async def check(session, base, upstream):
        for file in expected:
            async with session.post(base + "/any", json={}) as response:
                assert response.status == (400 if file.name == "12-real-overflow.bin" else 200)
                assert await response.read() == file.read_bytes()
        assert b"hello" in (fixture_dir / "10-real-text.bin").read_bytes()
        truncated = (fixture_dir / "11-real-truncated.bin").read_bytes()
        assert (b"response.incomplete" if api == "openai-responses" else b'"finish_reason":"length"') in truncated
        assert b"maximum context length" in (fixture_dir / "12-real-overflow.bin").read_bytes()

    run_test(api, check, replay_dir=fixture_dir)
