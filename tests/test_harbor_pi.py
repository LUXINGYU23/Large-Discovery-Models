import asyncio
from pathlib import PurePosixPath
from types import SimpleNamespace
from unittest.mock import AsyncMock

from ldm_rl.episode.harbor_pi import LdmPi


def agent():
    obj = object.__new__(LdmPi)
    obj.options = SimpleNamespace(model_api="openai-responses", reasoning_effort="high")
    return obj


def test_models_match_sidecar():
    obj = agent()
    result = obj._build_custom_models_json(SimpleNamespace(execution_base_url="http://proxy/v1"), "m")
    assert result == {"providers": {"harbor-endpoint": {
        "baseUrl": "http://proxy/v1", "apiKey": "$LDM_MODEL_KEY", "api": "openai-responses",
        "models": [{"id": "m", "name": "m", "reasoning": True,
                    "compat": {"supportsStrictMode": True},
                    "thinkingLevelMap": {"off": "none", "minimal": "minimal", "low": "low",
                                         "medium": "medium", "high": "high", "xhigh": "xhigh",
                                         "max": "max"},
                    "input": ["text"], "cost": {"input": 0, "output": 0, "cacheRead": 0,
                                                "cacheWrite": 0},
                    "contextWindow": 262144, "maxTokens": 32768}],
    }}}


def test_run_command(monkeypatch):
    obj = agent()
    obj.model_name = "harbor-endpoint/model"
    obj.environment_logs_dir = PurePosixPath("/logs/agent")
    obj._prompt_template_path = None
    obj._model_connection = None
    access = SimpleNamespace(execution_base_url="http://proxy/v1", env={"LDM_MODEL_KEY": "fake"})
    monkeypatch.setattr(LdmPi, "model_connection", property(lambda self: access))
    obj._write_custom_models_json = AsyncMock()
    obj.exec_as_agent = AsyncMock()
    asyncio.run(obj.run("hello 'world'", object(), object()))
    command = obj.exec_as_agent.await_args_list[-1].args[1]
    assert "PI_CODING_AGENT_DIR=/tmp/harbor-pi-agent" in command
    assert "--tools read,bash,edit,write,submit_candidates" in command
    assert "--no-extensions -e /opt/ldm-agent/submit_candidates.ts" in command
    assert "--no-skills" in command and command.count("--skill ") == 3
    assert "--no-prompt-templates" in command and "--thinking high" in command
    assert '"$(cat /opt/ldm-agent/runtime.md)"' in command
    assert "--continue" not in command
    assert "hello 'world'" not in command
    assert obj.exec_as_agent.await_args_list[-1].kwargs["env"]["LDM_PI_INSTRUCTION"] == "hello 'world'"
    assert obj.exec_as_agent.await_args_list[-1].kwargs["cwd"] == "/workspace"
