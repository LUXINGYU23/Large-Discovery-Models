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


def test_model_limits_follow_profile(monkeypatch):
    monkeypatch.setenv("LDM_PROFILE_CONTEXT_WINDOW", "120000")
    monkeypatch.setenv("LDM_PROFILE_MAX_TOKENS", "8192")
    model = agent()._build_custom_models_json(SimpleNamespace(execution_base_url="http://proxy/v1"), "m")
    settings = model["providers"]["harbor-endpoint"]["models"][0]
    assert settings["contextWindow"] == 120000 and settings["maxTokens"] == 8192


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
    models = obj._write_custom_models_json.await_args.args[1]
    assert models["providers"]["harbor-endpoint"]["models"][0]["id"] == "model"
    assert "--provider harbor-endpoint --model model " in command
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


def test_harbor_fake_model_smoke(tmp_path):
    """Opt-in H20 smoke using the merged profile and fake model."""
    import json
    import os
    import socket
    import subprocess
    import sys
    import time
    import uuid
    from pathlib import Path

    import pytest

    from ldm_rl.episode.make_task import make_task

    if os.environ.get("LDM_HARBOR_SMOKE") != "1":
        pytest.skip("set LDM_HARBOR_SMOKE=1 on H20 to build the test image and run Harbor")

    profile = Path("src/ldm_rl/profile/v1")
    assert (profile / "profile.yaml").is_file()
    assert Path("src/ldm_rl/testing/fake_model.py").is_file()
    image = f"ldmrl-dev-hb-{uuid.uuid4().hex[:12]}"
    (tmp_path / "Dockerfile").write_text(
        "FROM node:22\nRUN npm install -g @earendil-works/pi-coding-agent@0.85.1\n"
        "WORKDIR /workspace\n"
    )
    server = None
    try:
        build = subprocess.run(
            ["docker", "build", "-t", image, str(tmp_path)], check=False,
            capture_output=True, text=True, timeout=600,
        )
        assert build.returncode == 0, build.stdout + build.stderr
        gateway = subprocess.check_output(
            ["docker", "network", "inspect", "bridge", "--format", "{{range .IPAM.Config}}{{.Gateway}}{{end}}"],
            text=True,
        ).strip()
        with socket.socket() as sock:
            sock.bind(("0.0.0.0", 0))
            port = sock.getsockname()[1]
        script = {
            "turns": [
                {"function_calls": [{"name": "bash", "arguments": {
                    "command": "echo '{\"value\": 1}' > /workspace/candidate.json"
                }}]},
                {"function_calls": [{"name": "submit_candidates", "arguments": {
                    "candidates": ["candidate.json"]
                }}]},
                {"text": "Done."},
            ]
        }
        script_path = tmp_path / "fake.json"
        script_path.write_text(json.dumps(script))
        requests = tmp_path / "requests"
        server = subprocess.Popen(
            [sys.executable, "-m", "ldm_rl.testing.fake_model", "--listen", f"0.0.0.0:{port}",
             "--script", str(script_path), "--record-dir", str(requests)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        for _ in range(100):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    break
            except OSError:
                time.sleep(0.1)
        else:
            raise AssertionError("fake model did not start")
        snapshot = tmp_path / "snapshot"
        (snapshot / "visible").mkdir(parents=True)
        (snapshot / "meta.json").write_text(json.dumps({"case_id": "smoke", "source_run": "test", "round": 0}))
        (snapshot / "visible/task.md").write_text("Submit a JSON candidate.")
        (snapshot / "visible/state.json").write_text(json.dumps({
            "round": 0, "rounds_total": 1, "remaining_evaluations": 1,
            "direction": "maximize", "metric": "score",
        }))
        (snapshot / "visible/history.json").write_text('{"observations": []}')
        case = {"version": "1", "images": {"agent": image}, "candidate": {
            "submit_max": 1, "suffixes": [".json"], "max_bytes": 1024,
        }}
        task = make_task(snapshot, case, profile, tmp_path / "tasks", allowed_hosts=[gateway])
        env = {**os.environ, "LDM_MODEL_KEY": "smoke-key"}
        result = subprocess.run(
            ["harbor", "run", "-p", str(task), "-a", "ldm_rl.episode.harbor_pi:LdmPi",
             "-m", "harbor-endpoint/fake", "--base-url", f"http://{gateway}:{port}/v1",
             "--api-key-name", "LDM_MODEL_KEY", "--ak", "model_api=openai-responses",
             "--ak", "thinking=high", "--jobs-dir", str(tmp_path / "jobs"),
             "--n-attempts", "1", "--max-retries", "0", "--n-concurrent", "1"],
            check=False, env=env, capture_output=True, text=True, timeout=600,
        )
        trial_results = list((tmp_path / "jobs").glob("*/*/result.json"))
        assert len(trial_results) == 1, result.stdout + result.stderr
        trial = trial_results[0].parent
        outcome = json.loads(trial_results[0].read_text())
        assert outcome["exception_info"] is None, json.dumps(outcome["exception_info"])
        submission = json.loads((trial / "agent/submission/submission.json").read_text())
        assert json.loads((trial / "agent/submission" / submission[0]["file"]).read_text()) == {"value": 1}
        assert len(list(requests.iterdir())) >= 3
    finally:
        if server is not None:
            server.terminate()
            server.wait(timeout=10)
        subprocess.run(["docker", "image", "rm", image], check=False, capture_output=True, timeout=60)
