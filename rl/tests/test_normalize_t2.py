"""Replay the shared wire fixtures when they are present in the checkout."""

from pathlib import Path

import pytest

from ldm_rl.normalize import classify_call, normalize_responses

FIXTURES = Path(__file__).parent / "fixtures/wire"


@pytest.mark.parametrize("api,filename,status,expected,content_type", [
    ("openai-responses", "01-text.bin", 200, "completed", "text/event-stream"),
    ("openai-responses", "02-reasoning-tool.bin", 200, "completed", "text/event-stream"),
    ("openai-responses", "10-real-text.bin", 200, "completed", "text/event-stream"),
    ("openai-responses", "11-real-truncated.bin", 200, "truncated", "text/event-stream"),
    ("openai-responses", "12-real-overflow.bin", 400, "context_overflow", "application/json"),
    ("openai-completions", "01-tool.bin", 200, "completed", "text/event-stream"),
    ("openai-completions", "10-real-text.bin", 200, "completed", "text/event-stream"),
    ("openai-completions", "11-real-truncated.bin", 200, "truncated", "text/event-stream"),
    ("openai-completions", "12-real-overflow.bin", 400, "context_overflow", "application/json"),
    ("anthropic-messages", "01-text-tool.bin", 200, "completed", "text/event-stream"),
    ("anthropic-messages", "02-thinking.bin", 200, "completed", "text/event-stream"),
    ("anthropic-messages", "03-truncated.bin", 200, "truncated", "text/event-stream"),
    ("anthropic-messages", "04-overflow.bin", 400, "context_overflow", "application/json"),
    ("google-generative-ai", "01-text-tool.bin", 200, "completed", "text/event-stream"),
    ("google-generative-ai", "02-thinking.bin", 200, "completed", "text/event-stream"),
    ("google-generative-ai", "03-truncated.bin", 200, "truncated", "text/event-stream"),
    ("google-generative-ai", "04-overflow.bin", 400, "context_overflow", "application/json"),
])
def test_shared_wire_fixtures(api, filename, status, expected, content_type):
    path = FIXTURES / api / filename
    if not FIXTURES.is_dir():
        pytest.skip("shared wire fixtures have not been merged")
    assert path.is_file()
    replay = normalize_responses([{"id": "case", "api": api, "model": "fake", "context_window": 262144,
                                   "status": status, "content_type": content_type, "response_path": str(path)}])["case"]
    outcome = "ok" if status == 200 else "upstream_4xx"
    assert classify_call({"outcome": outcome}, replay["message"], replay["overflow"]) == expected, replay
    blocks = replay["message"]["content"]
    if "thinking" in filename or "reasoning" in filename:
        assert any(block["type"] == "thinking" and block["thinking"] for block in blocks)
    if "tool" in filename:
        assert any(block["type"] == "toolCall" for block in blocks)
