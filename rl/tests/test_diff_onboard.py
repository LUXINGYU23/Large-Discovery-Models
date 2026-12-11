"""Opt-in H20 onboarding exercises for official DeepSeek or a scripted upstream."""

import os
import subprocess
import uuid
from pathlib import Path

import pytest
import yaml


@pytest.mark.skipif(os.environ.get("LDM_ONBOARD_RUN") != "1", reason="opt-in H20 onboarding")
def test_onboard_provider(tmp_path):
    api = os.environ.get("LDM_ONBOARD_API", "openai-responses")
    real = os.environ.get("LDM_ONBOARD_REAL") == "1"
    names = {"openai-responses": "openai", "openai-completions": "deepseek",
             "anthropic-messages": "anthropic", "google-generative-ai": "google"}
    provider = "deepseek" if real else os.environ.get("LDM_ONBOARD_PROVIDER", names[api])
    model = "deepseek-v4-flash" if real else "fake"
    ref = f"{provider}/{model}"
    runs_root = os.environ.get("LDM_RL_RUNS_ROOT")
    root = (Path(runs_root) if runs_root else tmp_path / "runs") / f"onboard-check-{uuid.uuid4().hex[:12]}"
    root.mkdir(parents=True)
    host = subprocess.check_output(["docker", "network", "inspect", "bridge", "--format",
                                    "{{range .IPAM.Config}}{{.Gateway}}{{end}}"], text=True).strip()
    urls = {"openai-responses": "https://api.openai.com/v1",
            "openai-completions": "https://api.deepseek.com/v1",
            "anthropic-messages": "https://api.anthropic.com",
            "google-generative-ai": "https://generativelanguage.googleapis.com/v1beta"}
    if real:
        api = "openai-responses"
    model_spec = {"context_window": 262144, "max_output_tokens": 32768,
                  "thinking": "high", "reasoning_visibility": "plaintext",
                  "capabilities": {"tools": True, "streaming": True},
                  "pi": {"reasoning": True, "input": ["text"], "compat": {"supportsStrictMode": True},
                         "thinking_level_map": {"off": "none", "high": "high"}}}
    if real:
        key_file = os.environ.get("LDM_RL_DEEPSEEK_KEY_FILE")
        if not key_file:
            pytest.skip("LDM_RL_DEEPSEEK_KEY_FILE is required when LDM_ONBOARD_REAL=1")
        auth = {"scheme": "bearer", "key_file": key_file}
    else:
        auth = {"scheme": "none"}
    config = {"providers": {provider: {"api": api, "base_url": "https://api.deepseek.com/v1" if real else urls[api],
                                      "auth": auth, "retry": {"max": 0}, "models": {model: model_spec}}}}
    if provider == "example":
        document = Path("docs/providers/onboarding.md").read_text()
        example = yaml.safe_load(document.split("```yaml\n", 1)[1].split("\n```", 1)[0])
        config = {"providers": {"existing": {"api": "openai-responses", "base_url": urls["openai-responses"],
                     "auth": {"scheme": "none"}, "models": {"fake": model_spec}}}}
        config["providers"].update(example["providers"])
    config_path = tmp_path / "providers.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    sidecar_image = os.environ.get("LDM_TTS_SIDECAR_IMAGE")
    if not sidecar_image:
        pytest.skip("LDM_TTS_SIDECAR_IMAGE is required for H20 onboarding")
    guest_cache = os.environ.get("LDM_TTS_GUEST_CACHE") or str(
        Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "ldm-rl/gondolin"
    )
    deploy = {"data_root": str(root), "providers": str(config_path), "storage": {"backend": "local"},
              "database": {"url": "sqlite:///{data_root}/index/ldmrl.sqlite"},
              "gateway": {"listen": "0.0.0.0:8900", "url": f"http://{host}:8900", "state_dir": "{data_root}/gateway"},
              "scheduler": {"slots": {"episode": 1, "campaign": 1, "scorer": 1}, "duty_cycle": 1.0,
                            "lease_sec": 120, "heartbeat_sec": 30, "retry_backoff_sec": 1, "throttle_ratio": 0.2},
              "tts": {"sidecar_image": sidecar_image,
                      "guest_dir": str(Path("src/ldm_rl/cases/dev_d085/guest").resolve()),
                      "guest_cache": guest_cache, "guest_task_id": "dev_d085"},
              "verify": {"real_providers": [ref] if real else []}}
    deploy_path = tmp_path / "deploy.yaml"
    deploy_path.write_text(yaml.safe_dump(deploy, sort_keys=False))
    report = root / "report.md"
    command = ["bash", "scripts/onboard_provider.sh", ref, "--deploy", str(deploy_path), "--report", str(report)]
    if not real and os.environ.get("LDM_ONBOARD_AUTO") != "1":
        command.append("--replay")
    print(f"ONBOARD_DATA={root}", flush=True)
    result = subprocess.run(command, check=False)
    assert result.returncode == 0
    text = report.read_text()
    assert "TTS: 3 rounds" in text and "Episode group: m=4" in text
    assert ("Measured against the official DeepSeek" if real else "Replay, not verified") in text
