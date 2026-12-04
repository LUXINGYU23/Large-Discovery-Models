"""Teacher runtime builds a task-isolated sidecar configuration."""

import json
from types import SimpleNamespace

from ldm_tts.harness.research_runtime import research_contract

from ldm_rl.profile import load_profile
from ldm_rl.tts import runtime


def test_teacher_client_alignment_and_secret(tmp_path, monkeypatch):
    guest = tmp_path / "guest"
    guest.mkdir()
    (guest / "env.json").write_text(json.dumps({"PATH": "/usr/bin", "HOME": "/root"}))
    monkeypatch.setattr(runtime, "load_pi_guest_runtime", lambda *_: SimpleNamespace(to_dict=dict))
    monkeypatch.setenv("LDM_TTS_GUEST_TASK_ID", "dev_d085")
    key = tmp_path / "key"
    key.write_text("fake-secret")
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    cache = tmp_path / "guest-cache"
    (cache / "images").mkdir(parents=True)
    (cache / "task-builds").mkdir()
    endpoint = SimpleNamespace(base_url="http://127.0.0.1:12345/v1", model="fake")
    profile = load_profile()
    profile["model"]["context_window"] = 131072
    teacher = runtime.TeacherPi(
        SimpleNamespace(case_id="dev_d085", campaign={"leaves": 4}), profile, endpoint, tmp_path / "run",
        key_file=key, sidecar_image="fake-image", guest_dir=guest, guest_cache=cache,
        sidecar_cpu_overhead=2, sidecar_memory_overhead_mb=2048,
    )
    monkeypatch.setattr(teacher, "cleanup", lambda: None)
    with teacher:
        profiles = teacher.profiles(ids=("main_research",))
        client = teacher.client(tmp_path / "pool", inputs, profiles, research_contract())
        config = client.config
        assert client._api_key == "fake-secret"
        assert "fake-secret" not in str(client.command)
        assert "fake-secret" not in json.dumps(config.initialize_payload())
        assert config.alignment["readOnlyMounts"] == {"/workspace/inputs": "/inputs"}
        assert config.alignment["contextWindow"] == 131072
        assert config.alignment["compaction"] == json.loads((runtime.PROFILE_DIR / "settings.json").read_text())["compaction"]
        assert config.alignment["builtinTools"] == ["read", "bash", "edit", "write"]
        assert config.alignment["guestResources"] == {"cpus": 4, "memoryMb": 8192}
        assert config.task_id == "dev_d085"
        assert "submit_research" in config.alignment["continuationText"]
        assert config.provider_request_body == {"max_output_tokens": 32768}
        assert not config.tool_extensions and not config.mcp_servers and not config.context7_enabled
        assert "--cpus=18" in client.command
        assert "--memory=34816m" in client.command
        assert teacher.sidecar_resources == {"cpus": 18, "memory_mb": 34816,
                                             "cpu_overhead": 2, "memory_overhead_mb": 2048}
        assert "--network=none" in client.command
        assert "--add-host=127.0.0.1:127.0.0.1" in client.command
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
    profile["model"]["context_window"] = 131072
    teacher = runtime.TeacherPi(
        SimpleNamespace(campaign={"leaves": 4}), profile,
        SimpleNamespace(base_url="http://localhost:1234/v1"), tmp_path / "run",
        key_file=tmp_path / "key", sidecar_image="image", guest_dir=guest, guest_cache=tmp_path,
    )
    assert teacher.alignment["contextWindow"] == 131072
    assert teacher.alignment["compaction"] == compaction
