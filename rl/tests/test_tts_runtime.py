"""Teacher runtime builds a task-isolated sidecar configuration."""

import json
from types import SimpleNamespace

import pytest
from ldm_tts.harness.research_runtime import research_contract

from ldm_rl.profile import load_profile
from ldm_rl.providers.config import ModelSpec
from ldm_rl.tts import runtime


@pytest.mark.parametrize("gateway_host", ["172.17.0.1", "gateway.example"])
def test_teacher_client_alignment_and_secret(tmp_path, monkeypatch, gateway_host):
    guest = tmp_path / "guest"
    guest.mkdir()
    (guest / "env.json").write_text(json.dumps({"PATH": "/usr/bin", "HOME": "/root"}))
    monkeypatch.setattr(runtime, "load_pi_guest_runtime", lambda *_: SimpleNamespace(to_dict=dict))
    monkeypatch.setenv("LDM_TTS_GUEST_TASK_ID", "dev_d085")
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    cache = tmp_path / "guest-cache"
    (cache / "images").mkdir(parents=True)
    (cache / "task-builds").mkdir()
    endpoint = SimpleNamespace(base_url=f"http://{gateway_host}:12345/r/campaign-route", model="fake")
    profile = load_profile()
    profile.pop("model", None)
    teacher = runtime.TeacherPi(
        SimpleNamespace(case_id="dev_d085", campaign={"leaves": 4}), profile, endpoint, tmp_path / "run",
        provider=SimpleNamespace(api="openai-responses"),
        model=ModelSpec("fake", 131072, 32768, "high", "plaintext", {}, {}),
        task_id="dev_d085", sidecar_image="fake-image", guest_dir=guest, guest_cache=cache,
        sidecar_cpu_overhead=2, sidecar_memory_overhead_mb=2048,
    )
    monkeypatch.setattr(teacher, "cleanup", lambda: None)
    with teacher:
        profiles = teacher.profiles(ids=("main_research",))
        client = teacher.client(tmp_path / "pool", inputs, profiles, research_contract())
        config = client.config
        assert client._api_key == "unused"
        assert "fake-secret" not in str(client.command)
        assert "fake-secret" not in json.dumps(config.initialize_payload())
        assert config.alignment["readOnlyMounts"] == {"/workspace/inputs": "/inputs"}
        assert config.alignment["contextWindow"] == 131072
        assert config.alignment["compaction"] == json.loads((runtime.PROFILE_DIR / "settings.json").read_text())["compaction"]
        assert config.alignment["builtinTools"] == ["read", "bash", "edit", "write"]
        assert config.alignment["guestResources"] == {"cpus": 4, "memoryMb": 8192}
        assert config.task_id == "dev_d085"
        assert "submit_research" in config.alignment["continuationText"]
        assert not config.provider_request_body
        assert config.alignment["gateway"] is True
        assert not config.tool_extensions and not config.mcp_servers and not config.context7_enabled
        assert "--cpus=18" in client.command
        assert "--memory=34816m" in client.command
        assert teacher.sidecar_resources == {"cpus": 18, "memory_mb": 34816,
                                             "cpu_overhead": 2, "memory_overhead_mb": 2048}
        assert "--network=none" in client.command
        assert config.base_url == "http://127.0.0.1:12345/r/campaign-route"
        assert teacher.url.hostname == gateway_host
        assert all(not arg.startswith("--add-host=") for arg in client.command)
        client.close()


def test_teacher_reads_compaction_from_shared_settings(tmp_path, monkeypatch):
    profile_dir = tmp_path / "profile"
    profile_dir.mkdir()
    (profile_dir / "runtime.md").write_text("runtime")
    compaction = {"enabled": True, "reserveTokens": 24000, "keepRecentTokens": 8000}
    (profile_dir / "settings.json").write_text(json.dumps({"compaction": compaction}))
    guest = tmp_path / "guest"
    guest.mkdir()
    (guest / "env.json").write_text("{}")
    monkeypatch.setattr(runtime, "PROFILE_DIR", profile_dir)
    monkeypatch.setattr(runtime, "load_pi_guest_runtime", lambda *_: None)
    profile = load_profile()
    profile.pop("model", None)
    teacher = runtime.TeacherPi(
        SimpleNamespace(campaign={"leaves": 4}), profile,
        SimpleNamespace(base_url="http://localhost:1234/v1"), tmp_path / "run",
        provider=SimpleNamespace(api="openai-responses"),
        model=ModelSpec("fake", 131072, 32768, "high", "plaintext", {}, {}),
        sidecar_image="image", guest_dir=guest, guest_cache=tmp_path,
    )
    assert teacher.alignment["contextWindow"] == 131072
    assert teacher.alignment["compaction"] == compaction


def test_ensure_sandbox_env_strips_secrets_and_refreshes_provider_env(tmp_path, monkeypatch):
    from ldm_rl.sandbox.layout import TaskLayout

    captured = {
        "PATH": "/usr/local/bin:/usr/bin",
        "BIO_TOOL_GATEWAY_URL": "http://172.18.0.1:11111",
        "BIO_TOOL_GATEWAY_TOKEN": "secret-round-1",
    }
    monkeypatch.setattr(TaskLayout, "apply", staticmethod(lambda *a, **kw: {"user": "ldmagent", "readonly": "permissions", "egress": "open"}))
    monkeypatch.setattr(TaskLayout, "capture_env", staticmethod(lambda *a, **kw: dict(captured)))

    class _FakeProv:
        def __init__(self, url, tok):
            self.env = {"BIO_TOOL_GATEWAY_URL": url, "BIO_TOOL_GATEWAY_TOKEN": tok}
            self.secret_env_keys = frozenset({"BIO_TOOL_GATEWAY_TOKEN"})
        def guest_env_overrides(self):
            return dict(self.env)
        def guest_secret_env_keys(self):
            return self.secret_env_keys
        def create(self, spec):
            return "sid-probe"
        def kill(self, sid):
            return None

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    profile = load_profile()
    profile.pop("model", None)
    case = SimpleNamespace(case_id="m0003", campaign={"leaves": 4}, images={"agent": "ldmrl-bio-agent:v2"})
    endpoint = SimpleNamespace(base_url="http://127.0.0.1:9999/r/r0", model="fake")
    model = ModelSpec("fake", 131072, 32768, "high", "plaintext", {}, {})
    sb_profile = {"provider": "docker", "cpu": 2, "memory": "4Gi"}
    transport = SimpleNamespace(kind="process", resources=lambda: runtime.PROFILE_DIR, base_url=lambda u: u, close=lambda: None)

    t1 = runtime.TeacherPi(
        case, profile, endpoint, run_dir, provider=SimpleNamespace(api="openai-responses"), model=model,
        transport=transport, tool_backend="remote",
        sandbox_provider=_FakeProv("http://172.18.0.1:11111", "secret-round-1"),
        sandbox_profile=sb_profile, sandbox_provider_name="docker", sandbox_profile_name="docker-perm",
    )
    env1 = t1._ensure_sandbox_env()
    persisted = json.loads((run_dir / "sandbox_env.json").read_text(encoding="utf-8"))
    assert persisted == {"PATH": "/usr/local/bin:/usr/bin"}
    assert "BIO_TOOL_GATEWAY_TOKEN" not in persisted
    assert "BIO_TOOL_GATEWAY_URL" not in persisted
    # Dynamic gateway URL/token MUST stay out of alignment.guestEnv so Pi Harness initializationSha256 is stable.
    assert env1 == {"PATH": "/usr/local/bin:/usr/bin"}
    assert t1.alignment["guestEnv"] == env1

    # Resume with legacy token+stale URL on disk and a new live gateway URL/token.
    (run_dir / "sandbox_env.json").write_text(json.dumps({
        "PATH": "/usr/local/bin:/usr/bin",
        "BIO_TOOL_GATEWAY_URL": "http://172.18.0.1:11111",
        "BIO_TOOL_GATEWAY_TOKEN": "stale-legacy-secret",
        "MY_EXTRA_API_KEY": "dropped-even-when-unset",
    }), encoding="utf-8")
    t2 = runtime.TeacherPi(
        case, profile, endpoint, run_dir, provider=SimpleNamespace(api="openai-responses"), model=model,
        transport=transport, tool_backend="remote",
        sandbox_provider=_FakeProv("http://172.18.0.1:22222", "secret-round-2"),
        sandbox_profile=sb_profile, sandbox_provider_name="docker", sandbox_profile_name="docker-perm",
    )
    # Pre-__enter__ alignment must already be scrubbed.
    assert "stale-legacy-secret" not in json.dumps(t2.alignment["guestEnv"])
    env2 = t2._ensure_sandbox_env()
    assert env2 == {"PATH": "/usr/local/bin:/usr/bin"}
    assert t2.alignment["guestEnv"] == t1.alignment["guestEnv"]
    # Legacy sandbox_env.json must be rewritten cleanly on disk.
    rewritten = json.loads((run_dir / "sandbox_env.json").read_text(encoding="utf-8"))
    assert rewritten == {"PATH": "/usr/local/bin:/usr/bin"}


def test_delta_host_env_never_leaks_into_teacher_alignment(tmp_path, monkeypatch):
    from ldm_rl.sandbox.delta import DeltaCliSandbox
    from ldm_rl.sandbox.layout import TaskLayout
    from ldm_rl.sandbox.ledger import LedgerProvider

    monkeypatch.setenv("HF_TOKEN", "HOST_SENTINEL_HF_123")
    monkeypatch.setenv("GITHUB_TOKEN", "HOST_SENTINEL_GH_456")
    delta_wrapped = LedgerProvider(DeltaCliSandbox(cli_bin="delta-cli"), "cloud", tmp_path / "ledger.jsonl")
    run_dir = tmp_path / "run_delta"
    run_dir.mkdir()
    monkeypatch.setattr(TaskLayout, "apply", staticmethod(lambda *a, **kw: {"user": "ldmagent", "readonly": "permissions", "egress": "open"}))
    monkeypatch.setattr(TaskLayout, "capture_env", staticmethod(lambda *a, **kw: {"PATH": "/usr/bin"}))
    monkeypatch.setattr(delta_wrapped.provider, "create", lambda spec: "sid-d")
    monkeypatch.setattr(delta_wrapped.provider, "kill", lambda sid: None)

    profile = load_profile()
    profile.pop("model", None)
    case = SimpleNamespace(case_id="m0003", campaign={"leaves": 2}, images={"agent": "bio-agent:v1"})
    endpoint = SimpleNamespace(base_url="http://127.0.0.1:9999/r/r0", model="fake")
    model = ModelSpec("fake", 131072, 32768, "high", "plaintext", {}, {})
    transport = SimpleNamespace(kind="process", resources=lambda: runtime.PROFILE_DIR, base_url=lambda u: u, close=lambda: None)

    t = runtime.TeacherPi(
        case, profile, endpoint, run_dir, provider=SimpleNamespace(api="openai-responses"), model=model,
        transport=transport, tool_backend="remote",
        sandbox_provider=delta_wrapped,
        sandbox_profile={"provider": "cloud", "cpu": 2, "memory": "4Gi"},
        sandbox_provider_name="cloud", sandbox_profile_name="cloud-perm",
    )
    env = t._ensure_sandbox_env()
    assert env == {"PATH": "/usr/bin"}
    assert "HOST_SENTINEL_HF_123" not in json.dumps(t.alignment["guestEnv"])
    assert "HOST_SENTINEL_GH_456" not in json.dumps(t.alignment["guestEnv"])
    assert "HOST_SENTINEL_HF_123" not in (run_dir / "sandbox_env.json").read_text(encoding="utf-8")


def test_sanitize_campaign_artifacts_and_key_rules(tmp_path):
    run_dir = tmp_path / "camp"
    run_dir.mkdir()
    (run_dir / "sandbox_env.json").write_text(json.dumps({
        "PATH": "/usr/bin",
        "EOS_TOKEN": "<eos>",
        "SERVICE_TOKEN": "svc-secret",
        "CUSTOM_TOK": "custom-secret",
        "AWS_SECRET_ACCESS_KEY": "aws-secret",
        "BIO_TOOL_GATEWAY_TOKEN": "gw-secret",
        "BIO_TOOL_GATEWAY_URL": "http://172.18.0.1:9999",
    }), encoding="utf-8")
    (run_dir / "run.json").write_text(json.dumps({
        "state": "completed",
        "alignment": {"guestEnv": {"PATH": "/usr/bin", "EOS_TOKEN": "<eos>", "SERVICE_TOKEN": "svc-secret", "AWS_SECRET_ACCESS_KEY": "aws-secret", "BIO_TOOL_GATEWAY_URL": "http://172.18.0.1:9999"}},
    }), encoding="utf-8")
    runtime.sanitize_campaign_artifacts(run_dir, stripped_keys={"CUSTOM_TOK"})
    sb = json.loads((run_dir / "sandbox_env.json").read_text(encoding="utf-8"))
    rj = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert sb == {"PATH": "/usr/bin", "EOS_TOKEN": "<eos>"}
    assert rj["alignment"]["guestEnv"] == {"PATH": "/usr/bin", "EOS_TOKEN": "<eos>"}

    # Fails closed on corrupt sandbox_env.json
    (run_dir / "sandbox_env.json").write_text('["not-a-dict"]', encoding="utf-8")
    with pytest.raises(ValueError, match="sandbox_env.json"):
        runtime.sanitize_campaign_artifacts(run_dir)
