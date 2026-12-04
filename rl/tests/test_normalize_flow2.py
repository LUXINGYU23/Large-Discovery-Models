"""Opt-in regression against the recorded flow2 episodes on the compute host."""

import json
import os
from pathlib import Path

import pytest

from ldm_rl.normalize import normalize_responses
from ldm_rl.tools.calls import build_call_row, next_dialogue_request, parse_response


def compare_replay(root, api, count):
    files = sorted(root.glob("episodes/**/calls.jsonl"))
    originals = []
    replay_items = []
    for calls in files:
        episode = calls.parent
        proxy = episode / "raw/proxy"
        record = json.loads((episode / "record.json").read_text())
        model = record["versions"]["model"]
        entries = [json.loads(line) for line in (proxy / "index.jsonl").read_text().splitlines()]
        for row in (json.loads(line) for line in calls.read_text().splitlines()):
            seq = row["seq"]
            request = proxy / f"{seq}.request.json"
            response = proxy / f"{seq}.response.bin"
            body = json.loads(request.read_bytes())
            if ("messages" in body) != (api == "openai-completions"):
                continue
            following = next_dialogue_request([proxy / f"{entry['seq']}.request.json"
                                               for entry in entries if entry["seq"] > seq], api)
            key = str(calls) + ":" + str(seq)
            replay_items.append({"id": key, "api": api, "model": model,
                                 "context_window": 262144, "status": 200,
                                 "content_type": "text/event-stream", "response_path": str(response)})
            originals.append((row, request, response, following, key))
    assert len(originals) == count
    normalized = normalize_responses(replay_items)
    for old, request, response, following, key in originals:
        new = build_call_row(call_id=old["call_id"], node_id=old["node_id"], seq=old["seq"],
                             request_path=request, response_path=response, next_request_path=following,
                             api=api, normalized=normalized[key])
        for field in ("kind", "is_action", "tool_results", "tool_results_missing"):
            assert new[field] == old[field], (key, field)
        for field in ("reasoning", "text"):
            assert new["output"][field] == old["output"][field], (key, field)
        old_tools = old["output"]["tool_calls"]
        new_tools = new["output"]["tool_calls"]
        assert len(old_tools) == len(new_tools), key
        for before, after in zip(old_tools, new_tools, strict=True):
            assert before["call_id"] == after["call_id"] and before["name"] == after["name"], key
            assert json.loads(before["arguments"]) == json.loads(after["arguments"]), key
        for field in ("input_tokens", "output_tokens", "total_tokens"):
            assert new["usage"][field] == old["usage"].get(field, 0), (key, field)
        details = (old["usage"].get("input_tokens_details") or
                   old["usage"].get("prompt_tokens_details") or {})
        assert new["usage"]["cached_tokens"] == details.get("cached_tokens", 0), key
        legacy = parse_response(response.read_bytes())
        assert new["output"]["reasoning"] == legacy["reasoning"], key
        assert new["output"]["text"] == legacy["text"], key
        assert len(new_tools) == len(legacy["tool_calls"]), key
        for before, after in zip(legacy["tool_calls"], new_tools, strict=True):
            assert before["call_id"] == after["call_id"] and before["name"] == after["name"], key
            assert json.loads(before["arguments"]) == json.loads(after["arguments"]), key
        for field in ("input_tokens", "output_tokens", "total_tokens"):
            assert new["usage"][field] == legacy["usage"].get(field, 0), (key, field)
        details = (legacy["usage"].get("input_tokens_details") or
                   legacy["usage"].get("prompt_tokens_details") or {})
        assert new["usage"]["cached_tokens"] == details.get("cached_tokens", 0), key


@pytest.mark.skipif(not os.environ.get("LDMRL_FLOW2_ROOT"), reason="recorded flow2 data not configured")
def test_flow2_replay_matches_existing_rows():
    root = Path(os.environ["LDMRL_FLOW2_ROOT"])
    assert len(list(root.glob("episodes/**/calls.jsonl"))) == 76
    compare_replay(root, "openai-responses", 618)


@pytest.mark.skipif(not os.environ.get("LDMRL_D044_ROOT"), reason="recorded D044 data not configured")
def test_d044_chat_replay_matches_existing_rows():
    compare_replay(Path(os.environ["LDMRL_D044_ROOT"]), "openai-completions", 29)


@pytest.mark.skipif(not os.environ.get("LDMRL_D044_SECOND_ROOT"), reason="second recorded D044 data set not configured")
def test_d044_second_chat_replay_matches_existing_rows():
    compare_replay(Path(os.environ["LDMRL_D044_SECOND_ROOT"]), "openai-completions", 32)
