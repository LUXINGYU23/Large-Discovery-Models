"""Regression tests for Iron Mind HarnessRuntime wiring, CLI precedence, and dependencies."""

from __future__ import annotations

import json
import os
import stat
import sys
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import pytest

from ldm_tts.engine.run_store import CampaignRuntime
from ldm_tts.harness import (
    HarnessMcpServer,
    HarnessMcpValue,
    RemoteToolHost,
    SandboxPolicyExecutor,
)
from ldm_tts.harness.container import pi_sidecar_command, resolve_container_user
from ldm_tts.harness.mcp import ResolvedHarnessMcpConfig
from ldm_tts.harness.runtime import RUNTIME_CONFIG_ENV, YAML_SANDBOX_ENV
from ldm_tts.harness.ucb_diagnostics import DIAGNOSTICS_PATH
from ldm_tts.registration.dependencies import has_failures
from ldm_tts.registration.experiment import load_experiment_contract
from ldm_tts.sandbox import FakeSandboxProvider
from tasks.iron_mind.core import dependencies, harness_runtime, workflow
from tasks.iron_mind.core.workflow_args import parse_args
from tasks.iron_mind.core.workflow_support import jsonable_args
from tasks.iron_mind.tests.test_dependencies import _dependency_fixture

TASK_ROOT = Path(__file__).resolve().parents[1]


def _make_fake_harness_dir(root: Path) -> Path:
    harness_dir = root / "harnesses" / "pi"
    (harness_dir / "dist").mkdir(parents=True, exist_ok=True)
    (harness_dir / "dist" / "main.js").write_text("// sidecar\n", encoding="utf-8")
    (harness_dir / "dist" / "policy-mcp.js").write_text("// policy mcp\n", encoding="utf-8")
    (harness_dir / "dist" / "sidecar-resolve.js").write_text("// resolve hook\n", encoding="utf-8")
    (harness_dir / "policy_runner.py").write_text("# runner\n", encoding="utf-8")
    return harness_dir


def _remote_runtime_config(
    harness_dir: Path,
    *,
    transport: str = "process",
    sidecar_image: str = "ldm-pi-harness:latest",
    provider_type: str = "delta_cli",
) -> dict[str, object]:
    provider_name = "delta" if provider_type == "delta_cli" else "local_docker"
    provider_cfg: dict[str, object] = (
        {"type": "delta_cli", "cli_bin": "delta-cli", "bypass_proxy": False}
        if provider_type == "delta_cli"
        else {"type": "docker", "docker_bin": "docker", "docker_host": "", "caps": []}
    )
    return {
        "mode": "remote_sandbox",
        "sidecar": {
            "transport": transport,
            "harness_dir": str(harness_dir),
            "node": "node",
            "image": sidecar_image,
        },
        "sandbox": {
            "provider": provider_name,
            "profile": "task-cpu",
            "policy_profile": "policy-cpu",
            "ledger": "",
            "providers": {provider_name: provider_cfg},
            "profiles": {
                "task-cpu": {"cpu": 4, "memory": "8Gi", "max_life_min": 90, "ready_timeout_sec": 600},
                "policy-cpu": {"cpu": 2, "memory": "4Gi", "max_life_min": 15, "ready_timeout_sec": 300},
            },
            "images": {
                provider_name: {
                    "default": "delta-default:v1",
                    "iron_mind": "delta-iron-mind:v1",
                    "policy_runner": "delta-policy:v1",
                }
            },
        },
        "policy_executor": {"backend": "sandbox", "timeout_seconds": 30},
    }


def _env_from_process_command(command: Sequence[str]) -> dict[str, str]:
    assert command[0] == "env"
    return dict(item.split("=", 1) for item in command[1:-2])


def test_local_default_zero_regression_and_legacy_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(RUNTIME_CONFIG_ENV, raising=False)
    monkeypatch.delenv(YAML_SANDBOX_ENV, raising=False)

    cache_dir = tmp_path / "cache"
    args = parse_args([
        "--mock",
        "--search-method",
        "ldm_harness_compiled",
        "--harness-cache-dir",
        str(cache_dir),
    ])
    assert "harness_runtime_config" not in vars(args)
    assert "harness_sidecar_transport" not in vars(args)
    assert args.harness_sidecar_image == "ldm-pi-harness:latest"

    serialized = jsonable_args(args)
    assert "harness_runtime_config" not in serialized
    assert "harness_sidecar_transport" not in serialized
    assert serialized["harness_sidecar_image"] == "ldm-pi-harness:latest"

    # Simulate resuming a legacy run persisted with the tracked experiment.json and no new CLI keys.
    task_spec = workflow.describe_ldm_task(args)
    contract = load_experiment_contract(TASK_ROOT / "experiment.json")
    run_dir = tmp_path / "legacy_run"
    CampaignRuntime.open(
        run_dir,
        task="iron_mind",
        config=serialized,
        task_spec=task_spec,
        contract_snapshot=contract.to_dict(),
        contract_sha256=contract.digest,
        resume=False,
    )
    saved_cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert "harness_runtime_config" not in saved_cfg
    assert "harness_sidecar_transport" not in saved_cfg

    resumed_args = parse_args([
        "--mock",
        "--search-method",
        "ldm_harness_compiled",
        "--harness-cache-dir",
        str(cache_dir),
        "--resume-from",
        str(run_dir),
    ])
    resumed_rt = CampaignRuntime.open(
        run_dir,
        task="iron_mind",
        config=jsonable_args(resumed_args),
        task_spec=workflow.describe_ldm_task(resumed_args),
        contract_sha256=contract.digest,
        resume=True,
    )
    assert resumed_rt.run_dir == run_dir

    # Local create_client / open_proposals / open_policy preserve monkeypatch hooks and Docker args.
    captured_clients: list[tuple[list[str], dict[str, object]]] = []

    class _FakeClient:
        def __init__(self, command: list[str], **kwargs: object) -> None:
            self.command = command
            self.kwargs = kwargs
            self.config = kwargs["config"]
            captured_clients.append((command, kwargs))

        def start(self) -> None:
            pass

        def close(self) -> None:
            pass

    captured_executors: list[tuple[object, ...]] = []
    monkeypatch.setattr(harness_runtime, "HarnessClient", _FakeClient)
    monkeypatch.setattr(
        harness_runtime,
        "DockerPolicyExecutor",
        lambda *pos: captured_executors.append(pos) or SimpleNamespace(args=pos),
    )

    table = workflow._load_mock_table(workflow._schema_for("buchwald_hartwig"))
    provider = SimpleNamespace(
        base_url="https://provider.example/v1",
        model="test-model",
        api_key="secret-key",
    )
    runtime_stub = SimpleNamespace(
        run_dir=tmp_path / "run",
        run_id="camp-local",
        consume_many=lambda *_a, **_kw: None,
    )
    with ExitStack() as stack:
        client, coordinator, _branch = harness_runtime.open_proposals(
            args,
            runtime_stub,
            provider,
            table,
            ResolvedHarnessMcpConfig(),
            stack=stack,
        )
        assert coordinator is not None
        main_client = coordinator.main_client()
        assert main_client.config.profiles[0].agents_path == Path("/artifacts/main-research.md")
        controller, _adapter = harness_runtime.open_policy(
            args,
            runtime_stub,
            provider,
            table,
            ResolvedHarnessMcpConfig(),
            client,
            stack=stack,
        )

    assert len(captured_executors) == 1
    assert captured_executors[0] == (
        "ldm-pi-harness:latest",
        "",
        resolve_container_user(args.harness_container_user, args.harness_docker_host),
    )
    assert controller is not None
    assert controller.executor.args == captured_executors[0]

    expected_cmd = pi_sidecar_command(
        (tmp_path / "run" / "harness").resolve(),
        "ldm-pi-harness:latest",
        cache_root=cache_dir,
        docker_host="",
        container_user=args.harness_container_user,
        environment={
            "LDM_IRON_MIND_CATALOG": "/artifacts/reaction_space.json",
            "LDM_IRON_MIND_HISTORY": "/artifacts/measured_history/observations.json",
        },
        mounts=(((TASK_ROOT / "resources" / "harness").resolve(), "/resources", True),),
        kvm=True,
    )
    assert captured_clients[0][0] == expected_cmd
    assert "tool_handler" not in captured_clients[0][1]
    assert "on_close" not in captured_clients[0][1]


def test_cli_sidecar_image_precedence_over_yaml(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(RUNTIME_CONFIG_ENV, raising=False)
    monkeypatch.delenv(YAML_SANDBOX_ENV, raising=False)

    harness_dir = _make_fake_harness_dir(tmp_path)
    yaml_path = tmp_path / "runtime.json"
    yaml_path.write_text(
        json.dumps(
            _remote_runtime_config(
                harness_dir,
                transport="docker",
                sidecar_image="review/custom-sidecar:v2",
                provider_type="docker",
            )
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv(YAML_SANDBOX_ENV, str(yaml_path))
    monkeypatch.setattr(
        "ldm_tts.harness.runtime.build_provider",
        lambda *_a, **_kw: FakeSandboxProvider(),
    )

    table = workflow._load_mock_table(workflow._schema_for("buchwald_hartwig"))
    provider = SimpleNamespace(
        base_url="https://provider.example/v1",
        model="test-model",
        api_key="secret-key",
    )
    runtime_stub = SimpleNamespace(run_dir=tmp_path / "run", run_id="camp-img")

    # 1) Omitting --harness-sidecar-image inherits YAML sidecar.image.
    args_yaml = parse_args(["--mock", "--search-method", "ldm_harness_compiled"])
    assert args_yaml.harness_sidecar_image == "review/custom-sidecar:v2"
    client_yaml = harness_runtime.create_client(
        args_yaml,
        runtime_stub,
        provider,
        table,
        ResolvedHarnessMcpConfig(),
    )
    assert client_yaml.command[-1] == "review/custom-sidecar:v2"

    # 2) Explicitly passing --harness-sidecar-image ldm-pi-harness:latest overrides YAML.
    args_cli = parse_args([
        "--mock",
        "--search-method",
        "ldm_harness_compiled",
        "--harness-sidecar-image",
        "ldm-pi-harness:latest",
    ])
    assert args_cli.harness_sidecar_image == "ldm-pi-harness:latest"
    client_cli = harness_runtime.create_client(
        args_cli,
        runtime_stub,
        provider,
        table,
        ResolvedHarnessMcpConfig(),
    )
    assert client_cli.command[-1] == "ldm-pi-harness:latest"


def test_remote_sandbox_process_assembly_and_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(RUNTIME_CONFIG_ENV, raising=False)
    monkeypatch.delenv(YAML_SANDBOX_ENV, raising=False)

    harness_dir = _make_fake_harness_dir(tmp_path)
    cfg_path = tmp_path / "delta_runtime.json"
    cfg_path.write_text(json.dumps(_remote_runtime_config(harness_dir)), encoding="utf-8")

    fake_provider = FakeSandboxProvider()
    monkeypatch.setattr(
        "ldm_tts.harness.runtime.build_provider",
        lambda *_a, **_kw: fake_provider,
    )

    args = parse_args([
        "--mock",
        "--search-method",
        "ldm_harness_compiled",
        "--harness-runtime-config",
        str(cfg_path),
    ])
    table = workflow._load_mock_table(workflow._schema_for("buchwald_hartwig"))
    provider = SimpleNamespace(
        base_url="https://provider.example/v1",
        model="test-model",
        api_key="secret-key",
    )
    run_dir = tmp_path / "run"
    runtime_stub = SimpleNamespace(
        run_dir=run_dir,
        run_id="camp-remote",
        consume_many=lambda *_a, **_kw: None,
    )

    # 1) Proposal client assembly in process + remote_sandbox mode.
    proposal_client = harness_runtime.create_client(
        args,
        runtime_stub,
        provider,
        table,
        ResolvedHarnessMcpConfig(),
    )
    assert proposal_client.command[0] == "env"
    assert "docker" not in proposal_client.command[0]
    assert "/dev/kvm" not in " ".join(proposal_client.command)
    assert tuple(proposal_client.command[-2:]) == ("node", str(harness_dir / "dist" / "main.js"))
    assert proposal_client.config.tool_backend == "remote"
    assert proposal_client.config.guest_runtime is None
    assert proposal_client.config.remote_environment is not None
    assert proposal_client.config.remote_environment["image"] == "delta-iron-mind:v1"
    assert proposal_client.config.remote_environment["transport"] == "process"
    assert proposal_client.config.artifact_root == (run_dir / "harness").resolve()
    assert proposal_client.config.profiles[0].agents_path.is_file()
    assert all(skill.is_dir() for skill in proposal_client.config.profiles[0].skill_dirs)
    assert all(ext.path.is_file() for ext in proposal_client.config.tool_extensions)
    assert isinstance(proposal_client._tool_handler, RemoteToolHost)
    assert proposal_client._tool_handler.provider is fake_provider
    assert proposal_client._on_close == proposal_client._tool_handler.close

    env_map = _env_from_process_command(proposal_client.command)
    harness_root = (run_dir / "harness").resolve()
    assert env_map["LDM_IRON_MIND_CATALOG"] == str(harness_root / "reaction_space.json")
    assert env_map["LDM_IRON_MIND_HISTORY"] == str(harness_root / "measured_history" / "observations.json")

    # 2) open_proposals (main_history_1plus3) + open_policy with /public/* and /measured_history remapping.
    class _StubClient:
        def __init__(self, command: list[str], **kwargs: object) -> None:
            self.command = command
            self.kwargs = kwargs
            self.config = kwargs["config"]

        def start(self) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(harness_runtime, "HarnessClient", _StubClient)
    public_probe_mcp = ResolvedHarnessMcpConfig(
        servers=(
            HarnessMcpServer(
                server_id="public_probe",
                transport="stdio",
                tools=("inspect",),
                config_sha256="b" * 64,
                command="echo-mcp",
                args=("/public/reaction_schemas.json",),
                env=(("SCHEMA_PATH", HarnessMcpValue(value="/public/reaction_schemas.json")),),
            ),
        )
    )
    with ExitStack() as stack:
        base_client, coordinator, _branch = harness_runtime.open_proposals(
            args,
            runtime_stub,
            provider,
            table,
            ResolvedHarnessMcpConfig(),
            stack=stack,
        )
        assert coordinator is not None
        main_client = coordinator.main_client()
        expected_main_agents = Path(os.path.abspath(run_dir / "harness" / "main" / "main-research.md"))
        assert main_client.config.profiles[0].agents_path == expected_main_agents
        assert main_client.config.profiles[0].agents_path.is_file()
        assert main_client.config.tool_backend == "remote"

        controller, _adapter = harness_runtime.open_policy(
            args,
            runtime_stub,
            provider,
            table,
            public_probe_mcp,
            base_client,
            stack=stack,
        )
        assert controller is not None
        policy_client = controller.client
        executor = controller.executor

    assert isinstance(policy_client, _StubClient)
    policy_env = _env_from_process_command(policy_client.command)
    assert policy_env["LDM_IRON_MIND_CATALOG"] == str((run_dir / "policy_harness" / "reaction_space.json").resolve())
    assert policy_env["LDM_IRON_MIND_HISTORY"] == str(
        (run_dir / "harness" / "measured_history" / "observations.json").resolve()
    )
    by_id = {srv.server_id: srv for srv in policy_client.config.mcp_servers}
    pol_mcp_env = {k: v.value for k, v in by_id["ldm_policy"].env}
    real_policy_root = Path(os.path.realpath(run_dir / "policy_harness"))
    assert pol_mcp_env["LDM_POLICY_ROOT"] == str(real_policy_root)
    assert pol_mcp_env["LDM_POLICY_WORKSPACE"] == str(
        real_policy_root / "sessions" / "policy_architect" / "workspace"
    )
    assert pol_mcp_env["LDM_POLICY_DIAGNOSTICS"] == os.path.realpath(DIAGNOSTICS_PATH)
    assert pol_mcp_env["LDM_POLICY_RUNNER"] == str(harness_dir / "policy_runner.py")
    assert pol_mcp_env["LDM_POLICY_PYTHON"] == sys.executable
    assert by_id["public_probe"].args == (str((TASK_ROOT / "resources" / "reaction_schemas.json").resolve()),)
    assert dict(by_id["public_probe"].env)["SCHEMA_PATH"].value == str(
        (TASK_ROOT / "resources" / "reaction_schemas.json").resolve()
    )

    assert isinstance(executor, SandboxPolicyExecutor)
    assert executor.provider is fake_provider
    assert executor.spec.image == "delta-policy:v1"
    assert executor.timeout_seconds == 30
    assert executor.runner_script == harness_dir / "policy_runner.py"


def test_dependencies_backend_aware_without_docker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(RUNTIME_CONFIG_ENV, raising=False)
    monkeypatch.delenv(YAML_SANDBOX_ENV, raising=False)
    data_root, _ = _dependency_fixture(tmp_path, monkeypatch)

    harness_dir = _make_fake_harness_dir(tmp_path)
    cfg_path = tmp_path / "delta.json"
    cfg_path.write_text(json.dumps(_remote_runtime_config(harness_dir)), encoding="utf-8")

    mock_bin = tmp_path / "bin"
    mock_bin.mkdir()
    for name, body in (
        ("node", "#!/bin/sh\necho v22.15.0\n"),
        ("delta-cli", "#!/bin/sh\nexit 0\n"),
    ):
        exe = mock_bin / name
        exe.write_text(body, encoding="utf-8")
        exe.chmod(stat.S_IRWXU)

    plan = {
        "task": "iron_mind",
        "argv": [
            "--data-dir",
            str(data_root),
            "--dataset-id",
            "buchwald_hartwig",
            "--harness-runtime-config",
            str(cfg_path),
        ],
        "cwd": str(data_root),
        "mode": "real",
        "env_overrides": {
            "LLM_BASE_URL": "https://example.invalid/v1",
            "LLM_MODEL_NAME": "test-model",
            "LLM_API_KEY": "test-key",
            "PATH": str(mock_bin),
        },
    }
    checks = dependencies.check_task_dependencies(plan)
    assert not has_failures(checks)
    by_name = {c.name: c.status for c in checks}
    assert by_name["harness_node"] == "ok"
    assert by_name["harness_sidecar_bundle"] == "ok"
    assert by_name["sandbox_delta_cli"] == "ok"
    assert "harness_docker" not in by_name

    # Missing delta-cli fails preflight cleanly.
    (mock_bin / "delta-cli").unlink()
    failed = {c.name: c.status for c in dependencies.check_task_dependencies(plan)}
    assert failed["sandbox_delta_cli"] == "fail"
