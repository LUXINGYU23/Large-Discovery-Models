"""Regression tests for ReaSyn HarnessRuntime integration and cloud sandbox support."""

from __future__ import annotations

from contextlib import ExitStack
import json
import os
import shutil
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from ldm_tts.harness import (
    DockerPolicyExecutor,
    HarnessRuntime,
    RemoteToolHost,
    SandboxPolicyExecutor,
)
from ldm_tts.harness.runtime import RUNTIME_CONFIG_ENV, YAML_SANDBOX_ENV
from ldm_tts.harness.ucb_diagnostics import DIAGNOSTICS_PATH
from ldm_tts.registration.dependencies import check_plan, has_failures
from ldm_tts.sandbox import FakeSandboxProvider
from tasks.reasyn.core import harness_runtime
from tasks.reasyn.core.surrogate import MoleculeEncoder
from tasks.reasyn.core.workflow_args import jsonable_args, parse_args
from tasks.reasyn.ldm_task.dependencies import check_dependencies

REPO_ROOT = Path(__file__).resolve().parents[3]


def _make_fake_harness_dir(root: Path) -> Path:
    harness_dir = root / "harnesses" / "pi"
    (harness_dir / "dist").mkdir(parents=True, exist_ok=True)
    (harness_dir / "dist" / "main.js").write_text("// sidecar\n", encoding="utf-8")
    (harness_dir / "dist" / "policy-mcp.js").write_text("// policy mcp\n", encoding="utf-8")
    (harness_dir / "dist" / "sidecar-resolve.js").write_text("// resolve hook\n", encoding="utf-8")
    (harness_dir / "policy_runner.py").write_text("# runner\n", encoding="utf-8")
    return harness_dir


def _remote_config(
    harness_dir: Path,
    *,
    sidecar_image: str | None = None,
    transport: str = "process",
    node: str = "node",
) -> dict[str, object]:
    sidecar: dict[str, object] = {
        "transport": transport,
        "harness_dir": str(harness_dir),
        "node": node,
    }
    if sidecar_image is not None:
        sidecar["image"] = sidecar_image
    return {
        "mode": "remote_sandbox",
        "sidecar": sidecar,
        "sandbox": {
            "provider": "delta",
            "profile": "task-cpu",
            "policy_profile": "policy-cpu",
            "providers": {
                "delta": {"type": "delta_cli", "cli_bin": "delta-cli", "bypass_proxy": False},
            },
            "profiles": {
                "task-cpu": {"cpu": 4, "memory": "8Gi", "max_life_min": 60, "ready_timeout_sec": 300},
                "policy-cpu": {"cpu": 2, "memory": "4Gi", "max_life_min": 15, "ready_timeout_sec": 120},
            },
            "images": {
                "delta": {
                    "default": "delta-default:v1",
                    "reasyn": "delta-reasyn:v1",
                    "policy_runner": "delta-policy:v1",
                },
            },
        },
        "policy_executor": {"backend": "sandbox", "timeout_seconds": 30},
    }


def test_cli_sidecar_image_precedence_and_suppress_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(YAML_SANDBOX_ENV, raising=False)
    monkeypatch.delenv(RUNTIME_CONFIG_ENV, raising=False)

    default_args = parse_args(["--mock"])
    assert default_args.harness_sidecar_image == "ldm-pi-harness:latest"
    assert "harness_runtime_config" not in vars(default_args)
    assert "harness_sidecar_transport" not in vars(default_args)
    assert "harness_runtime_config" not in jsonable_args(default_args)
    assert "harness_sidecar_transport" not in jsonable_args(default_args)

    harness_dir = _make_fake_harness_dir(tmp_path)
    yaml_cfg_path = tmp_path / "yaml_runtime.json"
    yaml_cfg_path.write_text(
        json.dumps(_remote_config(harness_dir, sidecar_image="yaml/reasyn:v1", transport="docker")),
        encoding="utf-8",
    )
    cli_cfg_path = tmp_path / "cli_runtime.json"
    cli_cfg_path.write_text(
        json.dumps(_remote_config(harness_dir, sidecar_image="cli-cfg/reasyn:v2", transport="docker")),
        encoding="utf-8",
    )

    monkeypatch.setenv(YAML_SANDBOX_ENV, str(yaml_cfg_path))
    from_yaml = parse_args(["--mock"])
    assert from_yaml.harness_sidecar_image == "yaml/reasyn:v1"

    cli_overrides_yaml_with_default_name = parse_args(
        ["--mock", "--harness-sidecar-image", "ldm-pi-harness:latest"]
    )
    assert cli_overrides_yaml_with_default_name.harness_sidecar_image == "ldm-pi-harness:latest"

    cli_cfg_beats_yaml = parse_args(["--mock", "--harness-runtime-config", str(cli_cfg_path)])
    assert cli_cfg_beats_yaml.harness_sidecar_image == "cli-cfg/reasyn:v2"


def test_remote_sandbox_check_dependencies_passes_without_docker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness_dir = _make_fake_harness_dir(tmp_path)
    cfg_path = tmp_path / "remote.json"
    cfg_path.write_text(json.dumps(_remote_config(harness_dir)), encoding="utf-8")

    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()
    plan_bin = tmp_path / "plan_bin"
    plan_bin.mkdir()
    for name, body in (
        ("node", "#!/bin/sh\necho v24.1.0\n"),
        ("delta-cli", "#!/bin/sh\nexit 0\n"),
    ):
        script = plan_bin / name
        script.write_text(body, encoding="utf-8")
        script.chmod(stat.S_IRWXU)

    monkeypatch.setenv("PATH", str(empty_bin))
    assert shutil.which("docker") is None
    assert shutil.which("docker", path=str(plan_bin)) is None

    checks = check_dependencies(
        {
            "task": "reasyn",
            "mode": "mock",
            "argv": [
                "--mock",
                "--search-method",
                "ldm_harness_compiled",
                "--harness-runtime-config",
                str(cfg_path),
            ],
            "cwd": str(tmp_path),
            "env_overrides": {
                "PATH": str(plan_bin),
                "LLM_BASE_URL": "https://provider.example/v1",
                "LLM_MODEL_NAME": "fixture-model",
            },
        },
        include_optional=False,
    )
    assert not has_failures(checks), checks
    by_name = {item.name: item for item in checks}
    assert by_name["harness_node"].status == "ok"
    assert by_name["harness_sidecar_bundle"].status == "ok"
    assert by_name["sandbox_delta_cli"].status == "ok"
    assert "harness_container_runtime" not in by_name


def test_process_remote_sandbox_assembly_for_proposals_and_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness_dir = _make_fake_harness_dir(tmp_path)
    cfg_path = tmp_path / "remote.json"
    cfg_path.write_text(json.dumps(_remote_config(harness_dir)), encoding="utf-8")

    fake_provider = FakeSandboxProvider()
    monkeypatch.setattr(
        HarnessRuntime,
        "_build_sandbox_provider",
        lambda self, *, base_dir, owner: fake_provider,
    )

    captured: list[tuple[list[str], dict[str, object]]] = []

    class CaptureClient:
        def __init__(self, command, **kwargs):
            self.command = command
            self.kwargs = kwargs
            self.config = kwargs["config"]
            self.started = False
            self.closed = False
            captured.append((command, kwargs))

        def start(self):
            self.started = True

        def close(self):
            self.closed = True
            on_close = self.kwargs.get("on_close")
            if callable(on_close):
                on_close()

    monkeypatch.setattr(harness_runtime, "HarnessClient", CaptureClient)
    monkeypatch.setattr(harness_runtime, "preflight_provider", lambda _args: {"status": "ok"})

    args = parse_args([
        "--mock",
        "--benchmark",
        "tdc",
        "--search-method",
        "ldm_harness_compiled",
        "--llm-url",
        "https://provider.example/v1",
        "--llm-model",
        "fixture",
        "--harness-runtime-config",
        str(cfg_path),
    ])
    args.provider_api_key = "fixture-secret"

    # 1) Proposal client in process + remote_sandbox mode
    proposal_root = tmp_path / "run" / "harness"
    proposal_client = harness_runtime.create_client(args, proposal_root, "camp-1", "")
    assert proposal_client.command[0] == "env"
    assert proposal_client.command[-2:] == ["node", str(harness_dir / "dist" / "main.js")]
    env_map = dict(item.split("=", 1) for item in proposal_client.command[1:-2])
    assert env_map["LDM_REASYN_CONTEXT"] == str(proposal_root.resolve() / "context.json")
    assert env_map["LDM_REASYN_HISTORY"] == str(proposal_root.resolve() / "measured_history.json")
    assert proposal_client.config.tool_backend == "remote"
    assert proposal_client.config.guest_runtime is None
    assert proposal_client.config.artifact_root == proposal_root.resolve()
    assert isinstance(proposal_client.kwargs["tool_handler"], RemoteToolHost)
    assert proposal_client.kwargs["on_close"] == proposal_client.kwargs["tool_handler"].close
    proposal_client.close()

    # 2) Policy client in process + remote_sandbox mode
    policy_root = tmp_path / "run" / "policy_harness"
    policy_client = harness_runtime.create_client(args, policy_root, "camp-1", "", policy=True)
    pol_env_map = dict(item.split("=", 1) for item in policy_client.command[1:-2])
    assert pol_env_map["LDM_REASYN_HISTORY"] == str(proposal_root.resolve() / "measured_history.json")
    pol_mcp = policy_client.config.mcp_servers[-1]
    pol_mcp_env = {k: v.value for k, v in pol_mcp.env}
    assert pol_mcp_env["LDM_POLICY_DIAGNOSTICS"] == os.path.realpath(DIAGNOSTICS_PATH)
    assert pol_mcp_env["LDM_POLICY_RUNNER"] == str(harness_dir / "policy_runner.py")
    policy_client.close()

    # 3) open_proposals wires main_research_profile with host path + open_policy uses SandboxPolicyExecutor
    fake_runtime = SimpleNamespace(
        run_dir=tmp_path / "full_run",
        run_id="camp-full",
        consume=lambda *_a, **_kw: None,
        consume_many=lambda *_a, **_kw: None,
        record=lambda *_a, **_kw: None,
    )
    monkeypatch.setattr(
        harness_runtime,
        "DockerPolicyExecutor",
        lambda *_a, **_kw: pytest.fail("DockerPolicyExecutor must not be used in remote_sandbox mode"),
    )
    with ExitStack() as stack:
        source = harness_runtime.open_proposals(args, fake_runtime, "", stack=stack, api_key="fixture-secret")
        assert source.coordinator is not None
        main_client = source.coordinator.main_client()
        expected_main_agents = (fake_runtime.run_dir / "harness" / "main").resolve() / "main-research.md"
        assert main_client.config.profiles[0].agents_path == expected_main_agents
        main_client.close()

        _, controller = harness_runtime.open_policy(
            args,
            fake_runtime,
            "",
            MoleculeEncoder(mock=True),
            stack=stack,
            api_key="fixture-secret",
        )
        assert isinstance(controller.executor, SandboxPolicyExecutor)
        assert controller.executor.spec.image == "delta-policy:v1"
        assert controller.executor.provider is fake_provider


def test_check_plan_resolves_relative_env_and_cli_runtime_config_from_plan_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness_dir = _make_fake_harness_dir(tmp_path)
    plan_cwd = tmp_path / "plan_cwd"
    plan_cwd.mkdir()
    (plan_cwd / "runtime.json").write_text(json.dumps(_remote_config(harness_dir)), encoding="utf-8")

    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()
    plan_bin = tmp_path / "plan_bin"
    plan_bin.mkdir()
    for name, body in (
        ("node", "#!/bin/sh\necho v24.1.0\n"),
        ("delta-cli", "#!/bin/sh\nexit 0\n"),
    ):
        script = plan_bin / name
        script.write_text(body, encoding="utf-8")
        script.chmod(stat.S_IRWXU)

    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setenv("PATH", str(empty_bin))
    monkeypatch.delenv(YAML_SANDBOX_ENV, raising=False)
    monkeypatch.delenv(RUNTIME_CONFIG_ENV, raising=False)

    env_checks = check_plan(
        {
            "task": "reasyn",
            "mode": "mock",
            "argv": ["--mock", "--search-method", "ldm_harness_compiled"],
            "cwd": str(plan_cwd),
            "env_overrides": {
                "PATH": str(plan_bin),
                "LLM_BASE_URL": "https://provider.example/v1",
                "LLM_MODEL_NAME": "fixture-model",
                RUNTIME_CONFIG_ENV: "runtime.json",
            },
        },
        include_optional=False,
    )
    assert not has_failures(env_checks), env_checks
    env_by_name = {item.name: item for item in env_checks}
    assert env_by_name["harness_node"].status == "ok"
    assert env_by_name["sandbox_delta_cli"].status == "ok"

    cli_checks = check_plan(
        {
            "task": "reasyn",
            "mode": "mock",
            "argv": [
                "--mock",
                "--search-method",
                "ldm_harness_compiled",
                "--harness-runtime-config",
                "missing.json",
                "--harness-runtime-config",
                "runtime.json",
            ],
            "cwd": str(plan_cwd),
            "env_overrides": {
                "PATH": str(plan_bin),
                "LLM_BASE_URL": "https://provider.example/v1",
                "LLM_MODEL_NAME": "fixture-model",
            },
        },
        include_optional=False,
    )
    assert not has_failures(cli_checks), cli_checks


def test_open_policy_inherits_yaml_sidecar_docker_host_and_container_user(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(RUNTIME_CONFIG_ENV, raising=False)
    captured_commands: list[list[str]] = []

    class CaptureClient:
        def __init__(self, command, **kwargs):
            self.command = command
            self.config = kwargs["config"]
            captured_commands.append(command)

        def start(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(harness_runtime, "HarnessClient", CaptureClient)

    yaml_cfg_path = tmp_path / "local_custom_docker.json"
    yaml_cfg_path.write_text(
        json.dumps({
            "mode": "local_gondolin",
            "sidecar": {"docker_host": "unix:///custom/docker.sock"},
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv(YAML_SANDBOX_ENV, str(yaml_cfg_path))
    args = parse_args([
        "--mock",
        "--benchmark",
        "tdc",
        "--search-method",
        "ldm_harness_compiled",
        "--llm-url",
        "https://provider.example/v1",
        "--llm-model",
        "fixture",
        "--harness-cache-dir",
        str(tmp_path / "cache"),
    ])
    fake_runtime = SimpleNamespace(
        run_dir=tmp_path / "run_docker_host",
        run_id="camp-dh",
        consume_many=lambda *_a, **_kw: None,
    )
    with ExitStack() as stack:
        _, controller = harness_runtime.open_policy(
            args,
            fake_runtime,
            "",
            MoleculeEncoder(mock=True),
            stack=stack,
            api_key="fixture-secret",
        )
    assert isinstance(controller.executor, DockerPolicyExecutor)
    assert controller.executor.docker_host == "unix:///custom/docker.sock"
    assert "--host" in captured_commands[-1]
    assert "unix:///custom/docker.sock" in captured_commands[-1]

    yaml_cfg_user = tmp_path / "local_custom_user.json"
    yaml_cfg_user.write_text(
        json.dumps({
            "mode": "local_gondolin",
            "sidecar": {
                "docker_host": "unix:///custom/docker.sock",
                "container_user": "1001:1001",
            },
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv(YAML_SANDBOX_ENV, str(yaml_cfg_user))
    args_user = parse_args([
        "--mock",
        "--benchmark",
        "tdc",
        "--search-method",
        "ldm_harness_compiled",
        "--llm-url",
        "https://provider.example/v1",
        "--llm-model",
        "fixture",
        "--harness-cache-dir",
        str(tmp_path / "cache"),
    ])
    fake_runtime_user = SimpleNamespace(
        run_dir=tmp_path / "run_docker_user",
        run_id="camp-du",
        consume_many=lambda *_a, **_kw: None,
    )
    with ExitStack() as stack:
        _, controller_user = harness_runtime.open_policy(
            args_user,
            fake_runtime_user,
            "",
            MoleculeEncoder(mock=True),
            stack=stack,
            api_key="fixture-secret",
        )
    assert isinstance(controller_user.executor, DockerPolicyExecutor)
    assert controller_user.executor.docker_host == "unix:///custom/docker.sock"
    assert controller_user.executor.container_user == "1001:1001"
