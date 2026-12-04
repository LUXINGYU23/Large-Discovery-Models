import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from ldm_rl.tools.diff_requests import diff_requests, diff_sessions, probe_usage, reasoning_replay


def request():
    return {
        "model": "fake", "stream": True, "prompt_cache_key": "random-a",
        "tools": [{"name": "read"}, {"name": "bash"}],
        "input": [
            {"role": "developer", "content": "System\nCurrent working directory: /one"},
            {"role": "user", "content": [{"type": "input_text", "text": "Task"}]},
        ],
    }


def test_first_prefix_history_and_parameters():
    episode = request()
    leaf = copy.deepcopy(episode)
    leaf["input"][0]["content"] = "System\nCurrent working directory: /two"
    leaf["input"].insert(1, {"role": "assistant", "content": "main history"})
    leaf["input"][-1]["content"][0]["text"] = "Task\nBranch instruction"
    leaf["prompt_cache_key"] = "random-b"
    assert diff_requests(leaf, episode, mode="first").ok
    leaf["tools"].reverse()
    leaf["input"][-1]["content"][0]["text"] = "Wrong task"
    report = diff_requests(leaf, episode, mode="first")
    assert "$.tools[0].name" in str(report)
    assert "last_user.content" in str(report)
    assert not diff_requests(episode, leaf, mode="first").ok


def test_first_does_not_hide_other_differences():
    a = request()
    b = copy.deepcopy(a)
    b["input"][0]["content"] = "Changed system"
    b["temperature"] = 0.5
    report = str(diff_requests(a, b, mode="first"))
    assert "$.input[0].content" in report and "--- a" in report
    assert "$.temperature" in report
    assert not diff_requests({"input": []}, {"input": []}, mode="first").ok


def test_whitelist_does_not_remove_tool_schema_properties():
    a = request()
    a["tools"][0]["parameters"] = {"properties": {"call_id": {"type": "string"}}}
    b = copy.deepcopy(a)
    b["tools"][0]["parameters"]["properties"]["call_id"]["type"] = "integer"
    assert "call_id" in str(diff_requests(a, b, mode="first"))


def test_compaction_preserves_structure_and_summary_instructions():
    a = request()
    a["input"][-1]["content"][0]["text"] = "<conversation>old</conversation>\nSummarize accurately"
    b = copy.deepcopy(a)
    b["input"][-1]["content"][0]["text"] = "<conversation>different</conversation>\nSummarize accurately"
    assert diff_requests(a, b, mode="compaction").ok
    b["input"][-1]["content"][0]["text"] += " differently"
    assert not diff_requests(a, b, mode="compaction").ok
    b = copy.deepcopy(a)
    b["input"][-1]["content"][0]["type"] = "other"
    assert not diff_requests(a, b, mode="compaction").ok
    b = copy.deepcopy(a)
    b["max_output_tokens"] = 10
    assert not diff_requests(a, b, mode="compaction").ok


@pytest.mark.parametrize("mode", ["tool_result", "submission"])
def test_tool_results(mode):
    a = {"input": [{"type": "function_call_output", "call_id": "one", "output": "ok"}]}
    b = {"input": [{"type": "function_call_output", "call_id": "two", "output": "ok"}]}
    assert diff_requests(a, b, mode=mode).ok
    b["input"][0]["output"] = "error"
    assert not diff_requests(a, b, mode=mode).ok
    assert not diff_requests({"input": []}, {"input": []}, mode=mode).ok


def test_host_kernel_only_for_tool_result():
    a = {"input": [{"type": "function_call_output", "call_id": "one", "output": "Linux host-a 1.0 x86_64"}]}
    b = {"input": [{"type": "function_call_output", "call_id": "two", "output": "Linux host-b 2.0 x86_64"}]}
    assert diff_requests(a, b, mode="tool_result").ok
    assert not diff_requests(a, b, mode="submission").ok
    b["input"][0]["output"] = "Linux host-b 2.0 arm64"
    assert not diff_requests(a, b, mode="tool_result").ok


def test_nudges_compare_text_and_count():
    a = {"input": [{"role": "user", "content": "task"}, {"role": "user", "content": "nudge"}]}
    b = copy.deepcopy(a)
    assert diff_requests(a, b, mode="nudge").ok
    b["input"].append({"role": "user", "content": "nudge"})
    assert not diff_requests(a, b, mode="nudge").ok
    assert not diff_requests({"input": []}, {"input": []}, mode="nudge").ok


def test_session_compaction_trigger_summary_and_post_structure():
    fixtures = Path(__file__).parent / "fixtures" / "calls"
    summary = json.loads((fixtures / "history.request.bin").read_bytes())
    normal = request()
    after = copy.deepcopy(normal)
    after["input"].append({"role": "assistant", "content": "summary"})
    a = [normal, summary, after]
    b = copy.deepcopy(a)
    responses = [{"usage": {"input_tokens": 200000, "output_tokens": 2}}, {}, {}]

    def compare(left, right, other_responses=None):
        return diff_sessions(left, right, mode="compaction", responses_a=responses,
                             responses_b=responses if other_responses is None else other_responses)

    b[1]["input"][-1]["content"][0]["text"] = b[1]["input"][-1]["content"][0]["text"].replace(
        "First turn complete.", "Different history."
    )
    assert compare(a, b).ok
    b[1]["max_output_tokens"] = 123
    assert "max_output_tokens" in str(compare(a, b))
    b = copy.deepcopy(a)
    b[2]["tools"].reverse()
    assert "post_compaction.tools" in str(compare(a, b))
    b = copy.deepcopy(a)
    b.insert(1, copy.deepcopy(normal))
    assert "request_number" in str(compare(a, b, [responses[0], *responses]))
    different_usage = copy.deepcopy(responses)
    different_usage[0]["usage"]["input_tokens"] = 190000
    assert "preceding_usage" in str(compare(a, a, different_usage))
    assert "response required" in str(diff_sessions(a, a, mode="compaction"))
    assert not diff_sessions([normal], [normal], mode="compaction").ok
    assert not diff_sessions(a[:2], a[:2], mode="compaction").ok


def test_session_compaction_loads_paired_response_files(tmp_path):
    summary = (Path(__file__).parent / "fixtures" / "calls" / "history.request.bin").read_bytes()
    normal = json.dumps(request()).encode()
    paths = []
    for side, extension in (("tts", "bin"), ("episode", "json")):
        directory = tmp_path / side
        directory.mkdir()
        seq = [directory / f"{i}.request.{extension}" for i in range(3)]
        for path, body in zip(seq, (normal, summary, normal)):
            path.write_bytes(body)
        # The previous response can be an SSE recording, not only a JSON object.
        (directory / "0.response.bin").write_text(
            'event: response.completed\ndata: {"type":"response.completed",'
            '"response":{"status":"completed","usage":{"input_tokens":200000}}}\n\n'
        )
        paths.append(seq)
    assert diff_sessions(*paths, mode="compaction").ok
    (tmp_path / "episode" / "0.response.bin").unlink()
    assert "response file not found" in str(diff_sessions(*paths, mode="compaction"))


def test_session_nudges_ignore_inherited_history_and_check_text_and_count():
    start = request()
    start["input"].insert(1, {"role": "user", "content": "inherited history"})
    start["input"].insert(2, {"role": "assistant", "content": "old answer"})

    def advance(prior, text):
        result = copy.deepcopy(prior)
        result["input"].extend([{"role": "assistant", "content": "done"},
                                {"role": "user", "content": text}])
        return result

    one = advance(start, "Please submit")
    two = advance(one, "Please submit")
    episode = request()
    episode_one = advance(episode, "Please submit")
    episode_two = advance(episode_one, "Please submit")
    assert diff_sessions([start], [episode], mode="nudge").ok
    assert diff_sessions([start, one, two], [episode, episode_one, episode_two], mode="nudge").ok
    assert not diff_sessions([start, one, two], [episode, episode_one], mode="nudge").ok
    episode_two["input"][-1]["content"] = "Changed"
    assert "Changed" in str(diff_sessions([start, one, two], [episode, episode_one, episode_two], mode="nudge"))
    tool = copy.deepcopy(start)
    tool["input"].extend([{"type": "function_call", "name": "submit_candidates"},
                          {"role": "user", "content": "not a nudge"}])
    assert diff_sessions([start, tool], [episode], mode="nudge").ok


def test_cli_session_mode(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps([request()]))
    b.write_text(a.read_text())
    args = [sys.executable, "-m", "ldm_rl.tools.diff_requests", str(a), str(b), "--mode", "nudge", "--session"]
    assert subprocess.run(args, capture_output=True, text=True, check=False).returncode == 0


def test_cli_paths_and_exit_status(tmp_path):
    a, b = tmp_path / "a.bin", tmp_path / "b.json"
    a.write_text(json.dumps(request()))
    changed = request()
    changed["model"] = "different"
    b.write_text(json.dumps(changed))
    args = [sys.executable, "-m", "ldm_rl.tools.diff_requests", str(a), str(b), "--mode", "first"]
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    assert result.returncode == 1 and "$.model" in result.stdout
    b.write_bytes(a.read_bytes())
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    assert result.returncode == 0 and "No differences" in result.stdout


def test_real_pi_recordings():
    directory = Path(__file__).parent / "fixtures" / "diff"
    a, b, changed = (directory / name for name in ("pi-a.json", "pi-b.json", "pi-changed.json"))
    assert diff_requests(a, b, mode="first").ok
    report = diff_requests(a, changed, mode="first")
    assert not report.ok and "Shared instruction" in str(report) and "Changed instruction" in str(report)


@pytest.mark.parametrize("api,body", [
    ("openai-completions", {"messages": [{"role": "system", "content": "System"},
                                         {"role": "user", "content": "Task"}],
                             "tools": [{"type": "function", "function": {"name": "read"}}],
                             "max_completion_tokens": 12}),
    ("anthropic-messages", {"system": [{"type": "text", "text": "System"}],
                            "messages": [{"role": "user", "content": [{"type": "text", "text": "Task"}]}],
                            "tools": [{"name": "read"}], "max_tokens": 12}),
    ("google-generative-ai", {"systemInstruction": {"parts": [{"text": "System"}]},
                               "contents": [{"role": "user", "parts": [{"text": "Task"}]}],
                               "tools": [{"functionDeclarations": [{"name": "read"}]}],
                               "generationConfig": {"maxOutputTokens": 12}}),
])
def test_native_first_checks_prefix_and_raw_fields(api, body):
    episode = copy.deepcopy(body)
    leaf = copy.deepcopy(body)
    seq_key = "contents" if api == "google-generative-ai" else "messages"
    content_key = "parts" if api == "google-generative-ai" else "content"
    user = leaf[seq_key][-1]
    if isinstance(user[content_key], str):
        user[content_key] += " branch"
    else:
        user[content_key][0]["text"] += " branch"
    assert diff_requests(leaf, episode, mode="first", api=api).ok
    changed = copy.deepcopy(leaf)
    changed["tools"][0]["unexpected"] = True
    assert not diff_requests(changed, episode, mode="first", api=api).ok
    assert not diff_requests(episode, leaf, mode="first", api=api).ok


@pytest.mark.parametrize("api,body", [
    ("openai-completions", {"messages": [{"role": "tool", "tool_call_id": "a", "content": "ok"}]}),
    ("anthropic-messages", {"messages": [{"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "a", "content": "ok"}]}]}),
    ("google-generative-ai", {"contents": [{"role": "user", "parts": [
        {"functionResponse": {"name": "read", "id": "a", "response": {"output": "ok"}}}]}]}),
])
def test_native_tool_results_check_wire_and_semantics(api, body):
    assert diff_requests(body, body, mode="submission", api=api).ok
    changed = copy.deepcopy(body)
    if api == "openai-completions":
        changed["messages"][0]["content"] = "error"
    elif api == "anthropic-messages":
        changed["messages"][0]["content"][0]["content"] = "error"
    else:
        changed["contents"][0]["parts"][0]["functionResponse"]["response"]["output"] = "error"
    report = diff_requests(body, changed, mode="submission", api=api)
    assert "raw_results" in str(report) and "view.tool_results" in str(report)


@pytest.mark.parametrize("api", ["openai-completions", "anthropic-messages", "google-generative-ai"])
def test_native_session_compaction_and_nudges(api):
    from ldm_rl.tools.calls import HISTORY_PROMPT, SUMMARY_SYSTEM

    def body(system, user, tools=True):
        if api == "openai-completions":
            result = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        elif api == "anthropic-messages":
            result = {"system": system, "messages": [{"role": "user", "content": [{"type": "text", "text": user}]}]}
        else:
            result = {"systemInstruction": {"parts": [{"text": system}]},
                      "contents": [{"role": "user", "parts": [{"text": user}]}]}
        if tools:
            result["tools"] = [{"name": "read"}]
        return result

    normal = body("System", "Task")
    summary = body(SUMMARY_SYSTEM, "<conversation>history</conversation>\n" + HISTORY_PROMPT, tools=False)
    responses = [{"usage": {"input": 200000}}, {}, {}]
    sequence = [normal, summary, normal]
    assert diff_sessions(sequence, copy.deepcopy(sequence), mode="compaction", api=api,
                         responses_a=responses, responses_b=responses).ok
    changed = copy.deepcopy(sequence)
    changed[-1]["tools"] = [{"name": "write"}]
    assert "post_compaction" in str(diff_sessions(sequence, changed, mode="compaction", api=api,
                                                   responses_a=responses, responses_b=responses))
    next_request = copy.deepcopy(normal)
    key = "contents" if api == "google-generative-ai" else "messages"
    if api == "google-generative-ai":
        next_request[key].extend([{"role": "model", "parts": [{"text": "Done"}]},
                                  {"role": "user", "parts": [{"text": "Submit"}]}])
    else:
        next_request[key].extend([{"role": "assistant", "content": "Done"},
                                  {"role": "user", "content": "Submit"}])
    assert diff_sessions([normal, next_request], [normal, next_request], mode="nudge", api=api).ok
    assert not diff_sessions([normal, next_request], [normal], mode="nudge", api=api).ok


@pytest.mark.parametrize("api,key,system", [
    ("openai-completions", "messages", {"role": "system", "content": "System"}),
    ("anthropic-messages", "messages", None),
    ("google-generative-ai", "contents", None),
])
def test_native_nudge_compares_text_and_count(api, key, system):
    def message(text):
        if api == "google-generative-ai":
            return {"role": "user", "parts": [{"text": text}]}
        return {"role": "user", "content": text}

    body = {key: ([system] if system else []) + [message("Task"), message("Submit")]}
    assert diff_requests(body, body, mode="nudge", api=api).ok
    changed = copy.deepcopy(body)
    changed[key].append(message("Again"))
    assert not diff_requests(body, changed, mode="nudge", api=api).ok


def test_anthropic_nudge_tracks_moving_cache_breakpoint():
    def user(text, cached=False):
        part = {"type": "text", "text": text}
        if cached:
            part["cache_control"] = {"type": "ephemeral"}
        return {"role": "user", "content": [part]}

    first = {"system": "System", "tools": [{"name": "read"}], "messages": [user("Task", True)]}
    second = copy.deepcopy(first)
    second["messages"][0] = user("Task")
    second["messages"].extend([{"role": "assistant", "content": [{"type": "text", "text": "Done"}]},
                               user("Submit", True)])
    assert diff_sessions([first, second], [first, copy.deepcopy(second)], mode="nudge", api="anthropic-messages").ok
    changed = copy.deepcopy(second)
    changed["messages"][-1] = user("Submit")
    report = diff_sessions([first, second], [first, changed], mode="nudge", api="anthropic-messages")
    assert not report.ok and "cache_control" in str(report)


def test_reasoning_replay_requires_new_occurrence(tmp_path):
    request1 = tmp_path / "1.request.json"
    request2 = tmp_path / "2.request.json"
    thought = {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "same thought"}]}
    request1.write_text(json.dumps({"input": [thought]}))
    request2.write_text(json.dumps({"input": [thought]}))
    rows = [{"request_path": "1.request.json", "output": {"reasoning": ["same thought"]}}]
    assert reasoning_replay(tmp_path, rows, "openai-responses") == (1, 0, 0)
    request2.write_text(json.dumps({"input": [thought, thought]}))
    assert reasoning_replay(tmp_path, rows, "openai-responses") == (1, 1, 0)


def test_probe_usage_combines_anthropic_start_and_delta():
    events = [{"type": "message_start", "message": {"usage": {"input_tokens": 10, "output_tokens": 0}}},
              {"type": "message_delta", "usage": {"output_tokens": 16}}]
    assert probe_usage(events) == {"input_tokens": 10, "output_tokens": 16}
    assert probe_usage([{"error": {"message": "overflow"}}, {"type": "error", "message": "failed"}]) is None
