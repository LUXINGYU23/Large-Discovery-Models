import asyncio
import json

import aiohttp
import pytest
from aiohttp import web

from ldm_rl.testing.fake_model import SUMMARY_SYSTEM, create_app


def run_server_test(script, test, record_dir=None):
    async def run():
        runner = web.AppRunner(create_app(script, record_dir))
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as session:
                await test(session, f"http://127.0.0.1:{port}")
        finally:
            await runner.cleanup()

    asyncio.run(run())


def test_stream_response_and_recording(tmp_path):
    turn = {
        "reasoning": {"summary": "think", "text": "private thought"},
        "text": "hello",
        "function_calls": [
            {"name": "bash", "arguments": {"command": "echo hi"}},
            {"name": "write", "arguments": {"path": "a", "content": "b"}},
        ],
        "usage": {"input": 200000, "output": 20, "reasoning": 7, "cached": 42},
        "status": "incomplete",
    }
    raw = b'{ "model": "test", "stream": true, "input": [] }'

    async def check(session, base):
        async with session.post(base + "/v1/responses", data=raw) as result:
            assert result.status == 200
            assert result.content_type == "text/event-stream"
            chunks = (await result.text()).split("\n\n")
        events = [
            json.loads(chunk.split("data: ", 1)[1])
            for chunk in chunks
            if "data: " in chunk and "[DONE]" not in chunk
        ]
        items = [e["item"] for e in events if e["type"] == "response.output_item.done"]
        assert [i["type"] for i in items] == ["reasoning", "message", "function_call", "function_call"]
        assert items[0]["summary"][0]["text"] == "think"
        assert items[0]["content"][0]["text"] == "private thought"
        assert items[1]["content"][0]["text"] == "hello"
        assert [(i["name"], json.loads(i["arguments"])) for i in items[2:]] == [
            (c["name"], c["arguments"]) for c in turn["function_calls"]
        ]
        assert {e["type"] for e in events} >= {
            "response.reasoning_summary_text.delta",
            "response.reasoning_text.delta",
            "response.output_text.delta",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
            "response.incomplete",
        }
        deltas = [(e["type"], e["delta"]) for e in events if "delta" in e]
        assert deltas == [
            ("response.reasoning_summary_text.delta", "think"),
            ("response.reasoning_text.delta", "private thought"),
            ("response.output_text.delta", "hello"),
            ("response.function_call_arguments.delta", json.dumps(turn["function_calls"][0]["arguments"])),
            ("response.function_call_arguments.delta", json.dumps(turn["function_calls"][1]["arguments"])),
        ]
        response = events[-1]["response"]
        assert response["status"] == "incomplete"
        assert response["incomplete_details"]["reason"] == "max_output_tokens"
        assert response["usage"] == {
            "input_tokens": 200000,
            "output_tokens": 20,
            "total_tokens": 200020,
            "input_tokens_details": {"cached_tokens": 42},
            "output_tokens_details": {"reasoning_tokens": 7},
        }
        recorded = list(tmp_path.iterdir())
        assert len(recorded) == 1
        assert recorded[0].name.startswith("000001-")
        assert recorded[0].read_bytes() == raw

    run_server_test({"turns": [turn]}, check, tmp_path)


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        ("http_500", 500, None),
        ("context_overflow", 400, "context_length_exceeded"),
        ("unauthorized", 401, "invalid_api_key"),
    ],
)
def test_http_faults(error, status, code):
    async def check(session, base):
        async with session.post(base + "/v1/responses", json={}) as result:
            assert result.status == status
            body = await result.json()
            assert body["error"]["code"] == code
            assert body["error"]["message"]

    run_server_test({"turns": [{"error": error}]}, check)


def test_disconnect():
    async def check(session, base):
        with pytest.raises(aiohttp.ServerDisconnectedError):
            await session.post(base + "/v1/responses", json={})

    run_server_test({"turns": [{"error": "disconnect"}]}, check)


def test_delay():
    async def check(session, base):
        start = asyncio.get_running_loop().time()
        async with session.post(base + "/v1/responses", json={}) as result:
            assert result.status == 200
        assert asyncio.get_running_loop().time() - start >= 0.1

    run_server_test({"turns": [{"delay": 0.1, "text": "done"}]}, check)


def test_routes_compaction_and_non_streaming(tmp_path):
    script = {"turns": [{"text": "first"}, {"text": "second"}], "compaction": {"text": "summary"}}
    requests = [
        "The messages above are a conversation to summarize.",
        "The messages above are NEW conversation messages to incorporate",
        "This is the PREFIX of a turn that was too large to keep.",
    ]

    async def send(session, url, body):
        async with session.post(url, json=body) as result:
            assert result.status == 200
            return (await result.json())["output"][0]["content"][0]["text"]

    async def check(session, base):
        a, b = base + "/a/v1/responses", base + "/b/v1/responses"
        assert await send(session, a, {"input": []}) == "first"
        for prompt in requests:
            body = {
                "input": [
                    {"role": "developer", "content": SUMMARY_SYSTEM + " extra"},
                    {"role": "user", "content": [{"type": "input_text", "text": prompt}]},
                ]
            }
            assert await send(session, a, body) == "summary"
        assert await send(session, b, {"input": []}) == "first"
        assert await send(session, a, {"input": []}) == "second"
        assert await send(session, b, {"input": []}) == "second"
        records = sorted(tmp_path.iterdir())
        assert [p.name[:6] for p in records] == [f"{n:06d}" for n in range(1, 8)]
        assert json.loads(records[0].read_bytes())["input"] == []

    run_server_test(script, check, tmp_path)


def test_named_scripts_and_tools_exclude_compaction():
    scripts = {
        "routes": {
            "one": {"turns": [{"text": "one"}], "compaction": {"text": "summary"}},
            "two": {"turns": [{"text": "two"}]},
        }
    }

    async def check(session, base):
        body = {
            "instructions": SUMMARY_SYSTEM,
            "tools": [{"type": "function"}],
            "input": [{"role": "user", "content": "The messages above are a conversation to summarize."}],
        }
        for route in ("one", "two"):
            async with session.post(f"{base}/{route}/v1/responses", json=body) as result:
                assert (await result.json())["output"][0]["content"][0]["text"] == route

    run_server_test(scripts, check)
