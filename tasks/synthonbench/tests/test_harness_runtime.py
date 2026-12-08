"""Regression tests for SynthonBench HarnessRuntime wiring, CLI precedence, and dependencies."""

from __future__ import annotations

import importlib.util
import json
import os
import stat
import sys
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np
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
from ldm_tts.registration.dependencies import check_plan, has_failures, ok
from ldm_tts.registration.experiment import load_experiment_contract
from ldm_tts.sandbox import FakeSandboxProvider
from tasks.synthonbench.core import dependencies, harness_runtime, policy_features
from tasks.synthonbench.core.workflow_args import parse_args
from tasks.synthonbench.core.workflow_support import jsonable_args

TASK_ROOT = Path(__file__).resolve().parents[1]


class _StubSpace:
    def __init__(self) -> None:
        self._records = {
            ("r1", 1, 1): "C[U]",
            ("r1", 1, 2): "CC[U]",
            ("r1", 2, 11): "[U]N",
            ("r1", 2, 12): "[U]O",
        }

    def positions(self, reaction_id: str) -> tuple[int, ...]:
        return tuple(sorted({key[1] for key in self._records if key[0] == reaction_id}))

    def synthon_ids(self, reaction_id: str, position: int) -> tuple[int, ...]:
        return tuple(
            sorted(key[2] for key in self._records if key[:2] == (reaction_id, position))
        )

    def synthon_smiles(self, reaction_id: str, position: int, synthon_id: int) -> str:
        return self._records[(reaction_id, position, synthon_id)]

    def product_count_estimate(self, reaction_id: str) -> int:
        total = 1
        for position in self.positions(reaction_id):
            total *= len(self.synthon_ids(reaction_id, position))
        return total


def _stub_benchmark() -> SimpleNamespace:
    return SimpleNamespace(
        task=SimpleNamespace(space=_StubSpace(), allowed_reactions=("r1",)),
        data_dir=None,
        target="kif11",
    )


def _patch_rdkit_descriptors_if_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    if importlib.util.find_spec("rdkit") is not None:
        return

    def fake_load(space, reactions, positions_by_reaction):
        descriptors = {}
        for reaction_id in reactions:
            for position in positions_by_reaction[reaction_id]:
                for synthon_id in space.synthon_ids(reaction_id, position):
                    vec = np.arange(len(policy_features.DESCRIPTOR_NAMES), dtype=float) + float(synthon_id)
                    vec.setflags(write=False)
                    descriptors[(reaction_id, position, synthon_id)] = vec
        return descriptors, "a" * 64, "stub_descriptors_v1"

    monkeypatch.setattr(policy_features, "_load_public_descriptors", fake_load)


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
                    "synthonbench": "delta-synthonbench:v1",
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
    _patch_rdkit_descriptors_if_missing(monkeypatch)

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
    contract = load_experiment_contract(TASK_ROOT / "experiment.json")
    run_dir = tmp_path / "legacy_run"
    CampaignRuntime.open(
        run_dir,
        task="synthonbench",
        config=serialized,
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
        task="synthonbench",
        config=jsonable_args(resumed_args),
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

    captured_executors: list[dict[str, object]] = []

    def kw_only_executor(*, image: str, docker_host: str, container_user: str) -> SimpleNamespace:
        record = {
            "image": image,
            "docker_host": docker_host,
            "container_user": container_user,
        }
        captured_executors.append(record)
        return SimpleNamespace(**record)

    monkeypatch.setattr(harness_runtime, "HarnessClient", _FakeClient)
    monkeypatch.setattr(harness_runtime, "DockerPolicyExecutor", kw_only_executor)

    benchmark = _stub_benchmark()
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
            benchmark,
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
            benchmark,
            ResolvedHarnessMcpConfig(),
            client,
            stack=stack,
        )

    assert captured_executors == [
        {
            "image": "ldm-pi-harness:latest",
            "docker_host": "",
            "container_user": resolve_container_user(
                args.harness_container_user,
                args.harness_docker_host,
            ),
        }
    ]
    assert controller is not None
    assert controller.executor.image == "ldm-pi-harness:latest"
    assert controller.executor.docker_host == ""
    assert controller.executor.container_user == captured_executors[0]["container_user"]

    expected_cmd = pi_sidecar_command(
        (tmp_path / "run" / "harness").resolve(),
        "ldm-pi-harness:latest",
        cache_root=cache_dir,
        docker_host="",
        container_user=args.harness_container_user,
        environment={
            "LDM_SYNTHON_SPACE_CATALOG": "/artifacts/synthon_space.json",
            "LDM_SYNTHONBENCH_HISTORY": "/artifacts/measured_history/observations.json",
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

    benchmark = _stub_benchmark()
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
        benchmark,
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
        benchmark,
        ResolvedHarnessMcpConfig(),
    )
    assert client_cli.command[-1] == "ldm-pi-harness:latest"


def test_remote_sandbox_process_assembly_and_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(RUNTIME_CONFIG_ENV, raising=False)
    monkeypatch.delenv(YAML_SANDBOX_ENV, raising=False)
    _patch_rdkit_descriptors_if_missing(monkeypatch)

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
    benchmark = _stub_benchmark()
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
        benchmark,
        ResolvedHarnessMcpConfig(),
    )
    assert proposal_client.command[0] == "env"
    assert "docker" not in proposal_client.command[0]
    assert "/dev/kvm" not in " ".join(proposal_client.command)
    assert tuple(proposal_client.command[-2:]) == ("node", str(harness_dir / "dist" / "main.js"))
    assert proposal_client.config.tool_backend == "remote"
    assert proposal_client.config.guest_runtime is None
    assert proposal_client.config.remote_environment is not None
    assert proposal_client.config.remote_environment["image"] == "delta-synthonbench:v1"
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
    assert env_map["LDM_SYNTHON_SPACE_CATALOG"] == str(harness_root / "synthon_space.json")
    assert env_map["LDM_SYNTHONBENCH_HISTORY"] == str(harness_root / "measured_history" / "observations.json")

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
                config_sha256="c" * 64,
                command="echo-mcp",
                args=("/public/verification_record.json",),
                env=(("RECORD_PATH", HarnessMcpValue(value="/public/verification_record.json")),),
            ),
        )
    )
    with ExitStack() as stack:
        base_client, coordinator, _branch = harness_runtime.open_proposals(
            args,
            runtime_stub,
            provider,
            benchmark,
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
            benchmark,
            public_probe_mcp,
            base_client,
            stack=stack,
        )
        assert controller is not None
        policy_client = controller.client
        executor = controller.executor

    assert isinstance(policy_client, _StubClient)
    policy_env = _env_from_process_command(policy_client.command)
    assert policy_env["LDM_SYNTHON_SPACE_CATALOG"] == str((run_dir / "policy_harness" / "synthon_space.json").resolve())
    assert policy_env["LDM_SYNTHONBENCH_HISTORY"] == str(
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
    assert by_id["public_probe"].args == (str((TASK_ROOT / "resources" / "verification_record.json").resolve()),)
    assert dict(by_id["public_probe"].env)["RECORD_PATH"].value == str(
        (TASK_ROOT / "resources" / "verification_record.json").resolve()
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
    monkeypatch.setattr(dependencies, "_package_check", lambda task, mod: ok(task, mod, "ok"))
    monkeypatch.setattr(
        dependencies,
        "_prepared_data_checks",
        lambda task, _args: [ok(task, "prepared official data", "ok")],
    )

    # 1) Default local plan leaves checks unchanged.
    local_plan = {
        "task": "synthonbench",
        "mode": "real",
        "argv": [],
        "env_overrides": {
            "LLM_BASE_URL": "https://example.invalid/v1",
            "LLM_MODEL_NAME": "test-model",
            "LLM_API_KEY": "test-key",
        },
    }
    local_checks = dependencies.check_task_dependencies(local_plan)
    assert not has_failures(local_checks)
    assert all(not c.name.startswith(("harness_", "sandbox_")) for c in local_checks)

    # 2) remote_sandbox + delta_cli + process passes in an environment without docker.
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

    remote_plan = {
        "task": "synthonbench",
        "mode": "real",
        "argv": ["--harness-runtime-config", str(cfg_path)],
        "env_overrides": {
            "LLM_BASE_URL": "https://example.invalid/v1",
            "LLM_MODEL_NAME": "test-model",
            "LLM_API_KEY": "test-key",
            "PATH": str(mock_bin),
        },
    }
    remote_checks = dependencies.check_task_dependencies(remote_plan)
    assert not has_failures(remote_checks)
    by_name = {c.name: c.status for c in remote_checks}
    assert by_name["harness_node"] == "ok"
    assert by_name["harness_sidecar_bundle"] == "ok"
    assert by_name["sandbox_delta_cli"] == "ok"
    assert "harness_docker" not in by_name

    # 3) Missing delta-cli fails preflight cleanly.
    (mock_bin / "delta-cli").unlink()
    failed = {c.name: c.status for c in dependencies.check_task_dependencies(remote_plan)}
    assert failed["sandbox_delta_cli"] == "fail"


def test_check_plan_resolves_relative_runtime_config_against_plan_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(RUNTIME_CONFIG_ENV, raising=False)
    monkeypatch.delenv(YAML_SANDBOX_ENV, raising=False)
    monkeypatch.setattr(dependencies, "_package_check", lambda task, mod: ok(task, mod, "ok"))
    monkeypatch.setattr(
        dependencies,
        "_prepared_data_checks",
        lambda task, _args: [ok(task, "prepared official data", "ok")],
    )

    repo_root = TASK_ROOT.parents[1]
    monkeypatch.chdir(repo_root)

    task_cwd = tmp_path / "task_cwd"
    task_cwd.mkdir()
    harness_dir = _make_fake_harness_dir(tmp_path)
    (task_cwd / "runtime.json").write_text(
        json.dumps(_remote_runtime_config(harness_dir)),
        encoding="utf-8",
    )

    mock_bin = tmp_path / "bin"
    mock_bin.mkdir()
    for name, body in (
        ("node", "#!/bin/sh\necho v22.15.0\n"),
        ("delta-cli", "#!/bin/sh\nexit 0\n"),
    ):
        exe = mock_bin / name
        exe.write_text(body, encoding="utf-8")
        exe.chmod(stat.S_IRWXU)

    base_env = {
        "LLM_BASE_URL": "https://example.invalid/v1",
        "LLM_MODEL_NAME": "test-model",
        "LLM_API_KEY": "test-key",
        "PATH": str(mock_bin),
    }

    for plan in (
        {
            "task": "synthonbench",
            "mode": "real",
            "cwd": str(task_cwd),
            "argv": ["--harness-runtime-config", "./runtime.json"],
            "env_overrides": base_env,
        },
        {
            "task": "synthonbench",
            "mode": "real",
            "cwd": str(task_cwd),
            "argv": [
                "--harness-runtime-config",
                "./missing.json",
                "--harness-runtime-config",
                "./runtime.json",
            ],
            "env_overrides": base_env,
        },
        {
            "task": "synthonbench",
            "mode": "real",
            "cwd": str(task_cwd),
            "argv": [],
            "env_overrides": {**base_env, RUNTIME_CONFIG_ENV: "./runtime.json"},
        },
    ):
        checks = check_plan(plan)
        assert not has_failures(checks), checks
        by_name = {c.name: c.status for c in checks}
        assert by_name["harness_node"] == "ok"
        assert by_name["harness_sidecar_bundle"] == "ok"
        assert by_name["sandbox_delta_cli"] == "ok"


def test_open_policy_propagates_yaml_docker_host_and_container_user(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(RUNTIME_CONFIG_ENV, raising=False)
    monkeypatch.delenv(YAML_SANDBOX_ENV, raising=False)
    _patch_rdkit_descriptors_if_missing(monkeypatch)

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
    benchmark = _stub_benchmark()
    provider = SimpleNamespace(
        base_url="https://provider.example/v1",
        model="test-model",
        api_key="secret-key",
    )

    cfg_host_only = tmp_path / "host_only.json"
    cfg_host_only.write_text(
        json.dumps({
            "mode": "local_gondolin",
            "sidecar": {
                "transport": "docker",
                "docker_host": "unix:///custom/docker.sock",
            },
        }),
        encoding="utf-8",
    )
    args_host = parse_args([
        "--mock",
        "--search-method",
        "ldm_harness_compiled",
        "--harness-cache-dir",
        str(tmp_path / "cache"),
        "--harness-runtime-config",
        str(cfg_host_only),
    ])
    runtime_stub = SimpleNamespace(
        run_dir=tmp_path / "run_host",
        run_id="camp-host",
        consume_many=lambda *_a, **_kw: None,
    )
    with ExitStack() as stack:
        base_client = harness_runtime.create_client(
            args_host,
            runtime_stub,
            provider,
            benchmark,
            ResolvedHarnessMcpConfig(),
        )
        controller, _adapter = harness_runtime.open_policy(
            args_host,
            runtime_stub,
            provider,
            benchmark,
            ResolvedHarnessMcpConfig(),
            base_client,
            stack=stack,
        )
    assert controller is not None
    assert "--host" in controller.client.command
    assert "unix:///custom/docker.sock" in controller.client.command
    assert controller.executor.docker_host == "unix:///custom/docker.sock"
    assert controller.executor.container_user == ""

    cfg_user = tmp_path / "host_and_user.json"
    cfg_user.write_text(
        json.dumps({
            "mode": "local_gondolin",
            "sidecar": {
                "transport": "docker",
                "docker_host": "unix:///custom/docker.sock",
                "container_user": "1234:5678",
            },
        }),
        encoding="utf-8",
    )
    args_user = parse_args([
        "--mock",
        "--search-method",
        "ldm_harness_compiled",
        "--harness-cache-dir",
        str(tmp_path / "cache"),
        "--harness-runtime-config",
        str(cfg_user),
    ])
    with ExitStack() as stack:
        base_client_u = harness_runtime.create_client(
            args_user,
            SimpleNamespace(run_dir=tmp_path / "run_user", run_id="camp-user"),
            provider,
            benchmark,
            ResolvedHarnessMcpConfig(),
        )
        controller_u, _adapter = harness_runtime.open_policy(
            args_user,
            SimpleNamespace(
                run_dir=tmp_path / "run_user",
                run_id="camp-user",
                consume_many=lambda *_a, **_kw: None,
            ),
            provider,
            benchmark,
            ResolvedHarnessMcpConfig(),
            base_client_u,
            stack=stack,
        )
    assert controller_u is not None
    assert controller_u.executor.docker_host == "unix:///custom/docker.sock"
    assert controller_u.executor.container_user == "1234:5678"

    # CLI flags still override YAML.
    args_cli = parse_args([
        "--mock",
        "--search-method",
        "ldm_harness_compiled",
        "--harness-cache-dir",
        str(tmp_path / "cache"),
        "--harness-runtime-config",
        str(cfg_user),
        "--harness-docker-host",
        "tcp://cli-daemon:2375",
        "--harness-container-user",
        "999:999",
    ])
    with ExitStack() as stack:
        base_client_c = harness_runtime.create_client(
            args_cli,
            SimpleNamespace(run_dir=tmp_path / "run_cli", run_id="camp-cli"),
            provider,
            benchmark,
            ResolvedHarnessMcpConfig(),
        )
        controller_c, _adapter = harness_runtime.open_policy(
            args_cli,
            SimpleNamespace(
                run_dir=tmp_path / "run_cli",
                run_id="camp-cli",
                consume_many=lambda *_a, **_kw: None,
            ),
            provider,
            benchmark,
            ResolvedHarnessMcpConfig(),
            base_client_c,
            stack=stack,
        )
    assert controller_c is not None
    assert controller_c.executor.docker_host == "tcp://cli-daemon:2375"
    assert controller_c.executor.container_user == "999:999"
