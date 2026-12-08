from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest

from ldm_tts.sandbox.config import (
    build_provider,
    default_layout_for_provider,
    default_local_runtime_config,
    load_runtime_config,
    resolve_image,
    resolve_profile,
)
from ldm_tts.sandbox.delta import DeltaCliSandbox
from ldm_tts.sandbox.docker import DockerSandbox
from ldm_tts.sandbox.ledger import LedgerProvider

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_default_local_runtime_config_is_immutable() -> None:
    cfg = default_local_runtime_config()
    assert cfg.mode == "local_gondolin"
    assert cfg.sidecar.transport == "docker"
    assert cfg.policy_executor.backend == "docker"
    assert cfg.policy_executor.timeout_seconds == 10
    assert load_runtime_config({}) == cfg
    assert load_runtime_config(cfg) is cfg
    with pytest.raises(FrozenInstanceError):
        cfg.mode = "remote_sandbox"  # type: ignore[misc]


def test_example_configs_load_cleanly_and_have_no_hardcoded_real_images() -> None:
    delta_path = REPO_ROOT / "config" / "sandbox" / "delta.example.yaml"
    docker_path = REPO_ROOT / "config" / "sandbox" / "docker.example.yaml"

    delta_cfg = load_runtime_config(delta_path)
    assert delta_cfg.mode == "remote_sandbox"
    assert delta_cfg.sidecar.transport == "process"
    assert delta_cfg.sidecar.harness_dir == "{repo_root}/harnesses/pi"
    assert delta_cfg.sandbox.provider == "delta"
    assert delta_cfg.sandbox.profile == "task-cpu"
    assert delta_cfg.sandbox.policy_profile == "policy-cpu"
    assert delta_cfg.sandbox.ledger == "{run_dir}/sandbox_ledger.jsonl"
    assert delta_cfg.sandbox.layout == {
        "user": "ldmagent",
        "readonly": "permissions",
        "egress": "open",
        "hide_platform_dirs": False,
    }
    assert delta_cfg.policy_executor.backend == "sandbox"
    assert delta_cfg.policy_executor.timeout_seconds == 30
    assert resolve_profile("task-cpu", delta_cfg)["cpu"] == 4
    assert resolve_image("nucleobench", delta_cfg) == "<platform-nucleobench-image>"
    assert resolve_image("unknown_task", delta_cfg) == "<platform-cpu-python-image>"

    docker_cfg = load_runtime_config(docker_path)
    assert docker_cfg.mode == "remote_sandbox"
    assert docker_cfg.sandbox.provider == "local_docker"
    assert docker_cfg.sandbox.layout is not None
    assert docker_cfg.sandbox.layout["readonly"] == "bind_mount"
    assert docker_cfg.sandbox.layout["user"] == "ldmagent"
    assert resolve_image("reasyn", docker_cfg) == "<local-reasyn-image>"

    # MEDIUM-2: removing `caps` from docker.example.yaml automatically falls back to permissions/ldmagent.
    import yaml

    raw_docker = yaml.safe_load(docker_path.read_text(encoding="utf-8"))
    raw_docker["sandbox"]["providers"]["local_docker"].pop("caps", None)
    docker_no_caps = load_runtime_config(raw_docker)
    assert docker_no_caps.sandbox.layout == {
        "user": "ldmagent",
        "readonly": "permissions",
        "egress": "open",
        "hide_platform_dirs": False,
    }

    # Both example configs explicitly warn against discovery-bench-*-agent images.
    for path in (delta_path, docker_path):
        text = path.read_text(encoding="utf-8")
        assert "discovery-bench-*-agent" in text


def test_default_layout_for_provider() -> None:
    assert default_layout_for_provider({"type": "delta_cli"}) == {
        "user": "ldmagent",
        "readonly": "permissions",
        "egress": "open",
        "hide_platform_dirs": False,
    }
    assert default_layout_for_provider({"type": "docker", "caps": ["SYS_ADMIN"]}) == {
        "user": "ldmagent",
        "readonly": "bind_mount",
        "egress": "open",
        "hide_platform_dirs": False,
    }
    assert default_layout_for_provider({"type": "docker", "caps": []}) == {
        "user": "ldmagent",
        "readonly": "permissions",
        "egress": "open",
        "hide_platform_dirs": False,
    }
    with pytest.raises(ValueError):
        default_layout_for_provider({"type": "unsupported"})


def test_build_provider_resolve_profile_and_image(tmp_path: Path) -> None:
    cfg_file = tmp_path / "runtime.json"
    ledger_file = tmp_path / "ledger.jsonl"
    cfg_file.write_text(
        json.dumps(
            {
                "mode": "remote_sandbox",
                "sandbox": {
                    "provider": "delta",
                    "profile": "cpu",
                    "ledger": str(ledger_file),
                    "providers": {
                        "delta": {
                            "type": "delta_cli",
                            "cli_bin": "/opt/bin/delta-cli",
                            "bypass_proxy": True,
                            "no_proxy": ["10.0.0.1"],
                        },
                        "dock": {
                            "type": "docker",
                            "docker_bin": "docker-alt",
                            "docker_host": "unix:///var/run/alt.sock",
                            "caps": ["SYS_ADMIN"],
                        },
                    },
                    "profiles": {
                        "cpu": {"cpu": 2, "memory": "4Gi", "gpu": 0, "gpu_mem": 8000, "gpu_type": "H20"},
                    },
                    "images": {
                        "delta": {"nucleobench": "custom-nb-img"},
                        "dock": {"default": "fallback-dock-img"},
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    cfg = load_runtime_config(cfg_file)
    assert cfg.sandbox.layout == {
        "user": "ldmagent",
        "readonly": "permissions",
        "egress": "open",
        "hide_platform_dirs": False,
    }

    p_delta = build_provider("delta", cfg, owner="worker")
    assert isinstance(p_delta, LedgerProvider)
    assert isinstance(p_delta.provider, DeltaCliSandbox)
    assert p_delta.provider.cli_bin == "/opt/bin/delta-cli"
    assert p_delta.ledger == ledger_file and p_delta.owner == "worker"

    explicit_ledger = tmp_path / "explicit.jsonl"
    p_dock = build_provider("dock", cfg, ledger_path=explicit_ledger)
    assert isinstance(p_dock, LedgerProvider)
    assert isinstance(p_dock.provider, DockerSandbox)
    assert p_dock.provider.docker_bin == "docker-alt"
    assert p_dock.provider.docker_host == "unix:///var/run/alt.sock"
    assert p_dock.provider.caps == ("SYS_ADMIN",)
    assert p_dock.ledger == explicit_ledger

    # No-ledger config returns raw provider.
    cfg_no_ledger = load_runtime_config(
        {
            "mode": "remote_sandbox",
            "sandbox": {
                "provider": "dock",
                "profile": "cpu",
                "ledger": False,
                "providers": {"dock": {"type": "docker"}},
                "profiles": {"cpu": {"cpu": 2, "memory": "4Gi"}},
            },
        }
    )
    assert isinstance(build_provider("dock", cfg_no_ledger), DockerSandbox)

    # Unexpanded placeholder in ledger requires explicit ledger_path.
    cfg_placeholder = load_runtime_config(
        {
            "mode": "remote_sandbox",
            "sandbox": {
                "provider": "dock",
                "profile": "cpu",
                "ledger": "{run_dir}/sandbox_ledger.jsonl",
                "providers": {"dock": {"type": "docker"}},
                "profiles": {"cpu": {"cpu": 2, "memory": "4Gi"}},
            },
        }
    )
    with pytest.raises(ValueError, match="unexpanded"):
        build_provider("dock", cfg_placeholder)

    with pytest.raises(ValueError, match="unknown sandbox provider"):
        build_provider("missing", cfg)

    profile = resolve_profile("cpu", cfg)
    assert profile["cpu"] == 2 and profile["gpu_type"] == "H20"
    profile["cpu"] = 999
    assert resolve_profile("cpu", cfg)["cpu"] == 2
    with pytest.raises(ValueError, match="unknown sandbox profile"):
        resolve_profile("missing", cfg)

    assert resolve_image("nucleobench", cfg) == "custom-nb-img"
    assert resolve_image("anything", cfg, provider_name="dock") == "fallback-dock-img"
    with pytest.raises(ValueError, match="no sandbox image configured"):
        resolve_image("other_task", cfg)
    with pytest.raises(ValueError, match="provider name is required"):
        resolve_image("nucleobench", default_local_runtime_config())


@pytest.mark.parametrize(
    "payload",
    [
        {"unknown": 1},
        {"mode": "bogus"},
        {"sidecar": "not-a-dict"},
        {"sidecar": {"transport": "ssh"}},
        {"sidecar": {"docker_host": 123}},
        {"sidecar": {"container_user": 123}},
        {"policy_executor": "bad"},
        {"policy_executor": {"backend": "k8s"}},
        {"policy_executor": {"timeout_seconds": 0}},
        {"policy_executor": {"timeout_seconds": True}},
        {"mode": "remote_sandbox", "sandbox": {}},
        {
            "mode": "remote_sandbox",
            "sandbox": {"provider": "missing", "profile": "p", "providers": {}, "profiles": {"p": {"cpu": 1, "memory": "1Gi"}}},
        },
        {
            "mode": "remote_sandbox",
            "sandbox": {
                "provider": "d",
                "profile": "missing",
                "providers": {"d": {"type": "docker"}},
                "profiles": {},
            },
        },
        {
            "mode": "remote_sandbox",
            "sandbox": {
                "provider": "d",
                "profile": "p",
                "policy_profile": "missing",
                "providers": {"d": {"type": "docker"}},
                "profiles": {"p": {"cpu": 1, "memory": "1Gi"}},
            },
        },
        {"sandbox": {"providers": {"d": {"type": "invalid"}}}},
        {"sandbox": {"providers": {"d": {"type": "delta_cli", "bypass_proxy": "yes"}}}},
        {"sandbox": {"providers": {"d": {"type": "docker", "caps": "not-a-list"}}}},
        {"sandbox": {"profiles": {"p": {"cpu": 0, "memory": "1Gi"}}}},
        {"sandbox": {"profiles": {"p": {"cpu": 1}}}},
        {"sandbox": {"profiles": {"p": {"cpu": 1, "memory": "1Gi", "shared_workspace": "no"}}}},
        {"sandbox": {"images": {"d": {"default": ""}}}},
        {"sandbox": {"ledger": 123}},
        {"sandbox": {"layout": {"user": "root"}}},
        {"sandbox": {"layout": {"readonly": "invalid"}}},
        {"sandbox": {"layout": {"egress": "gateway_only"}}},
        {"sandbox": {"layout": {"hide_platform_dirs": True}}},
    ],
)
def test_load_runtime_config_validation_errors(payload: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        load_runtime_config(payload)


def test_load_runtime_config_file_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not found"):
        load_runtime_config(tmp_path / "missing.yaml")

    bad_ext = tmp_path / "cfg.toml"
    bad_ext.write_text("mode = 'local_gondolin'\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported"):
        load_runtime_config(bad_ext)

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        load_runtime_config(bad_json)

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("a: [1, 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid YAML"):
        load_runtime_config(bad_yaml)

    list_json = tmp_path / "list.json"
    list_json.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a mapping"):
        load_runtime_config(list_json)
