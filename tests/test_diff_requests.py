import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from ldm_rl.tools.diff_requests import diff_requests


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
    a = {"input": [{"type": "function_call_output", "output": "Linux host-a 1.0 x86_64"}]}
    b = {"input": [{"type": "function_call_output", "output": "Linux host-b 2.0 x86_64"}]}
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
