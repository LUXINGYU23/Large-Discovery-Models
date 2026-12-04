import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from ldm_rl.providers import API_DEFAULTS, load_deploy, load_providers, pi_models_entry, resolve

ROOT = Path(__file__).resolve().parents[1]


def test_examples_and_pi_entry(monkeypatch):
    providers = load_providers(ROOT / "config/providers.example.yaml")
    provider, model = resolve(providers, "deepseek/replace-with-model-id")
    assert provider.base_url == "https://api.deepseek.com/v1"
    assert pi_models_entry(model) == {
        "id": model.id, "name": model.id, "reasoning": True,
        "compat": {"supportsStrictMode": True},
        "thinkingLevelMap": {"off": "none", "minimal": "minimal", "low": "low", "medium": "medium",
                             "high": "high", "xhigh": "xhigh", "max": "max"},
        "input": ["text"], "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        "contextWindow": 262144, "maxTokens": 32768,
    }
    from ldm_rl.episode.harbor_pi import LdmPi

    monkeypatch.setenv("LDM_PI_MODEL_ENTRY", json.dumps(pi_models_entry(model)))
    agent = SimpleNamespace(options=SimpleNamespace(model_api=provider.api))
    access = SimpleNamespace(execution_base_url="http://gateway")
    existing = LdmPi._build_custom_models_json(agent, access, model.id)
    assert pi_models_entry(model) == existing["providers"]["harbor-endpoint"]["models"][0]
    deploy = load_deploy(ROOT / "config/deploy.example.yaml")
    assert deploy["gateway"]["state_dir"] == deploy["data_root"] + "/gateway"
    assert deploy["database"]["url"] == "sqlite:///" + deploy["data_root"] + "/index/ldmrl.sqlite"


@pytest.mark.parametrize("api,url,auth,cap", [
    ("openai-responses", "https://api.openai.com/v1", "bearer", "max_output_tokens"),
    ("openai-completions", "https://api.openai.com/v1", "bearer", "max_completion_tokens"),
    ("anthropic-messages", "https://api.anthropic.com", "x-api-key", "max_tokens"),
    ("google-generative-ai", "https://generativelanguage.googleapis.com/v1beta", "x-goog-api-key",
     "generationConfig.maxOutputTokens"),
])
def test_api_defaults(tmp_path, api, url, auth, cap):
    path = tmp_path / "providers.yaml"
    path.write_text(yaml.safe_dump({"providers": {"example": {"api": api, "models": {}}}}))
    provider = load_providers(path)["example"]
    assert API_DEFAULTS[api] == {"base_url": url, "auth_scheme": auth, "output_cap_field": cap}
    assert (provider.base_url, provider.auth_scheme, provider.output_cap_field) == (url, auth, cap)


def test_session_and_validation(tmp_path):
    path = tmp_path / "providers.yaml"
    model = {"context_window": 10, "max_output_tokens": 5, "thinking": "off",
             "reasoning_visibility": "none", "capabilities": {}, "pi": {}}
    provider = {"api": "openai-responses", "auth": {"scheme": "session"},
                "retry": {"max": 1}, "output_cap_field": None, "models": {"model": model}}

    def write():
        path.write_text(yaml.safe_dump({"providers": {"student": provider}}))

    write()
    with pytest.raises(ValueError, match="session requires"):
        load_providers(path)
    provider["retry"]["max"] = 0
    write()
    assert load_providers(path)["student"].output_cap_field is None
    provider["auth"]["scheme"] = "unknown"
    write()
    with pytest.raises(ValueError, match="unknown auth.scheme"):
        load_providers(path)
    provider["auth"]["scheme"] = "none"
    del model["thinking"]
    write()
    with pytest.raises(ValueError, match="missing required field thinking"):
        load_providers(path)


def test_thinking_requires_string(tmp_path):
    path = tmp_path / "providers.yaml"
    path.write_text("""providers:
  example:
    api: openai-responses
    models:
      model:
        context_window: 10
        max_output_tokens: 5
        thinking: false
        reasoning_visibility: none
        capabilities: {}
        pi: {}
""")
    with pytest.raises(ValueError, match='example/model: thinking must be a string.*"off"'):
        load_providers(path)
    path.write_text(path.read_text().replace("thinking: false", 'thinking: "off"'))
    assert load_providers(path)["example"].models["model"].thinking == "off"


def test_resolve_and_recursive_expansion(tmp_path):
    with pytest.raises(ValueError, match="provider/model"):
        resolve({}, "bad")
    with pytest.raises(ValueError, match="unknown"):
        resolve({}, "missing/model")
    path = tmp_path / "deploy.yaml"
    path.write_text('data_root: /data\nlist: ["{data_root}/one", {nested: "{data_root}/two"}]\n')
    assert load_deploy(path)["list"] == ["/data/one", {"nested": "/data/two"}]
