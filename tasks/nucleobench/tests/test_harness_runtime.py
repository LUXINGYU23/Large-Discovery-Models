"""Regression tests for NucleoBench HarnessRuntime wiring, CLI precedence, and dependencies."""

from __future__ import annotations

import json
import os
import stat
import subprocess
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
    parse_tool_call_budgets,
)
from ldm_tts.harness.container import pi_sidecar_command, resolve_container_user
from ldm_tts.harness.mcp import ResolvedHarnessMcpConfig
from ldm_tts.harness.runtime import RUNTIME_CONFIG_ENV, YAML_SANDBOX_ENV
from ldm_tts.harness.ucb_diagnostics import DIAGNOSTICS_PATH
from ldm_tts.registration.dependencies import check_plan, has_failures
from ldm_tts.registration.experiment import load_experiment_contract
from ldm_tts.sandbox import FakeSandboxProvider
from tasks.nucleobench.core import dependencies, harness_runtime
from tasks.nucleobench.core.digests import canonical_json_sha256
from tasks.nucleobench.core.harness import HARNESS_SKILL_IDS, harness_profiles
from tasks.nucleobench.core.mock import MOCK_CONTEXT
from tasks.nucleobench.core.provider import ProviderSettings
from tasks.nucleobench.core.workflow import describe_ldm_task
from tasks.nucleobench.core.workflow_args import (
    gp_config,
    jsonable_args,
    method_preset_sha256,
    parse_args,
)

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
                    "nucleobench": "delta-nucleobench:v1",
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
        "--case-id",
        "malinois_k562",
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

    task_spec = describe_ldm_task(args)
    expected_method_payload = {
        "task_spec": task_spec.to_dict(),
        "proposal": {
            "mode": args.proposal_mode,
            "samples": args.proposal_samples,
            "candidates_per_request": args.proposal_candidates_per_request,
            "max_workers": args.proposal_max_workers,
            "request_limit": args.proposal_request_limit,
        },
        "provider": {
            "base_url": args.llm_url,
            "model": args.llm_model_name,
            "wire_api": args.llm_wire_api,
            "reasoning": args.llm_reasoning,
            "temperature": args.llm_temperature,
            "max_tokens": args.llm_max_tokens,
            "extra_body": {},
        },
        "harness": {
            "research_mode": "open_research",
            "image": "ldm-pi-harness:latest",
            "profile_ids": [profile.profile_id for profile in harness_profiles()],
            "profile_roles": list(args.harness_profile),
            "session_count": 4,
            "candidates_per_session": args.harness_candidates_per_session,
            "unique_candidates_per_session": False,
            "thinking": "max",
            "surrogate_query": False,
            "wall_time_seconds": args.harness_wall_time_seconds,
            "response_timeout_seconds": args.harness_response_timeout,
            "tool_call_budgets": parse_tool_call_budgets(
                args.harness_tool_budget,
                excluded_tools=("submit_candidates",),
            ),
            "context7_enabled": True,
            "mcp_configured": False,
            "skills_loaded": True,
            "skill_ids": list(HARNESS_SKILL_IDS),
            "sol_pi": None,
            "main_research": True,
            "research_strategy": args.harness_research_strategy_identity,
            "policy_session": {
                "profile_id": "policy_architect",
                "skills_loaded": True,
                "editable_components": ["prior_mean", "alpha", "eta"],
            },
        },
        "compiled_policy": {
            "capabilities": args.policy_capability,
            "tool_call_budgets": parse_tool_call_budgets(
                args.policy_tool_budget,
                excluded_tools=("submit_optimization_policy",),
            ),
            "max_submission_attempts": args.policy_max_submission_attempts,
        },
    }
    assert method_preset_sha256(args, task_spec) == canonical_json_sha256(expected_method_payload)

    # Simulate resuming a legacy run persisted with the tracked experiment.json and no new CLI keys.
    contract = load_experiment_contract(TASK_ROOT / "experiment.json")
    run_dir = tmp_path / "legacy_run"
    CampaignRuntime.open(
        run_dir,
        task="nucleobench",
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
        "--case-id",
        "malinois_k562",
        "--search-method",
        "ldm_harness_compiled",
        "--harness-cache-dir",
        str(cache_dir),
        "--resume-from",
        str(run_dir),
    ])
    resumed_rt = CampaignRuntime.open(
        run_dir,
        task="nucleobench",
        config=jsonable_args(resumed_args),
        task_spec=describe_ldm_task(resumed_args),
        contract_sha256=contract.digest,
        resume=True,
    )
    assert resumed_rt.run_dir == run_dir

    # Local create_client and open_policy preserve monkeypatch hooks and exact Docker args.
    captured_clients: list[tuple[list[str], dict[str, object]]] = []

    class _FakeClient:
        def __init__(self, command: list[str], **kwargs: object) -> None:
            self.command = command
            self.kwargs = kwargs
            self.config = kwargs["config"]
            captured_clients.append((command, kwargs))

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *_exc: object) -> None:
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

    provider = ProviderSettings("https://provider.example/v1", "test-model", "secret-key")
    runtime_stub = SimpleNamespace(
        run_dir=tmp_path / "run",
        run_id="camp-local",
        consume_many=lambda *_a, **_kw: None,
    )
    prepared = SimpleNamespace(context=MOCK_CONTEXT)

    with ExitStack() as stack:
        expander = harness_runtime.open_proposals(
            args,
            runtime_stub,
            provider,
            prepared,
            ResolvedHarnessMcpConfig(),
            stack=stack,
            benchmark_clock=None,
            gp_config=gp_config(args),
        )
        main_client = expander.coordinator.main_client()
        assert main_client.config.profiles[0].agents_path == Path("/artifacts/main-research.md")
        _adapter, controller = harness_runtime.open_policy(
            args,
            runtime_stub,
            provider,
            prepared,
            ResolvedHarnessMcpConfig(),
            stack=stack,
            benchmark_clock=None,
            gp_config=gp_config(args),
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
    assert controller.executor.image == "ldm-pi-harness:latest"
    assert controller.executor.docker_host == ""
    assert controller.executor.container_user == captured_executors[0]["container_user"]

    expected_main_cmd = pi_sidecar_command(
        (tmp_path / "run" / "harness" / "main").resolve(),
        "ldm-pi-harness:latest",
        cache_root=cache_dir,
        docker_host="",
        container_user=args.harness_container_user,
        environment={
            "LDM_NUCLEOBENCH_CONTEXT": "/artifacts/sequence_context.json",
            "LDM_NUCLEOBENCH_HISTORY": "/artifacts/measured_history/observations.json",
        },
        mounts=(((TASK_ROOT / "resources" / "harness").resolve(), "/resources", True),),
        kvm=True,
    )
    assert captured_clients[0][0] == expected_main_cmd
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

    provider = ProviderSettings("https://provider.example/v1", "test-model", "secret-key")
    runtime_stub = SimpleNamespace(run_dir=tmp_path / "run", run_id="camp-img")
    prepared = SimpleNamespace(context=MOCK_CONTEXT)

    # 1) Omitting --harness-sidecar-image inherits YAML sidecar.image.
    args_yaml = parse_args(["--case-id", "malinois_k562", "--search-method", "ldm_harness_compiled"])
    assert args_yaml.harness_sidecar_image == "review/custom-sidecar:v2"
    assert harness_runtime.describe(args_yaml)["image"] == "review/custom-sidecar:v2"
    client_yaml = harness_runtime.create_client(
        args_yaml,
        runtime_stub,
        provider,
        prepared,
        harness_profiles(),
        ResolvedHarnessMcpConfig(),
    )
    assert client_yaml.command[-1] == "review/custom-sidecar:v2"

    # 2) Explicitly passing --harness-sidecar-image ldm-pi-harness:latest overrides YAML.
    args_cli = parse_args([
        "--case-id",
        "malinois_k562",
        "--search-method",
        "ldm_harness_compiled",
        "--harness-sidecar-image",
        "ldm-pi-harness:latest",
    ])
    assert args_cli.harness_sidecar_image == "ldm-pi-harness:latest"
    assert harness_runtime.describe(args_cli)["image"] == "ldm-pi-harness:latest"
    client_cli = harness_runtime.create_client(
        args_cli,
        runtime_stub,
        provider,
        prepared,
        harness_profiles(),
        ResolvedHarnessMcpConfig(),
    )
    assert client_cli.command[-1] == "ldm-pi-harness:latest"


def test_remote_sandbox_process_assembly_surrogate_pythonpath_and_policy(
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
        "--case-id",
        "malinois_k562",
        "--search-method",
        "ldm_harness_compiled",
        "--harness-surrogate-query",
        "--harness-runtime-config",
        str(cfg_path),
    ])
    provider = ProviderSettings("https://provider.example/v1", "test-model", "secret-key")
    run_dir = tmp_path / "run"
    runtime_stub = SimpleNamespace(
        run_dir=run_dir,
        run_id="camp-remote",
        consume_many=lambda *_a, **_kw: None,
    )
    prepared = SimpleNamespace(context=MOCK_CONTEXT)

    # 1) Proposal client with surrogate_query enabled.
    proposal_client = harness_runtime.create_client(
        args,
        runtime_stub,
        provider,
        prepared,
        harness_profiles(),
        ResolvedHarnessMcpConfig(),
    )
    assert proposal_client.command[0] == "env"
    assert "docker" not in proposal_client.command[0]
    assert "/dev/kvm" not in " ".join(proposal_client.command)
    assert tuple(proposal_client.command[-2:]) == ("node", str(harness_dir / "dist" / "main.js"))

    assert proposal_client.config.tool_backend == "remote"
    assert proposal_client.config.guest_runtime is None
    assert proposal_client.config.remote_environment is not None
    assert proposal_client.config.remote_environment["provider"] == "delta"
    assert proposal_client.config.remote_environment["transport"] == "process"
    assert proposal_client.config.remote_environment["image"] == "delta-nucleobench:v1"
    assert proposal_client.config.artifact_root == (run_dir / "harness").resolve()
    assert proposal_client.config.profiles[0].agents_path.is_file()
    assert all(skill.is_dir() for skill in proposal_client.config.profiles[0].skill_dirs)
    assert all(ext.path.is_file() for ext in proposal_client.config.tool_extensions)
    assert isinstance(proposal_client._tool_handler, RemoteToolHost)
    assert proposal_client._tool_handler.provider is fake_provider
    assert proposal_client._on_close == proposal_client._tool_handler.close

    env_map = _env_from_process_command(proposal_client.command)
    harness_root = (run_dir / "harness").resolve()
    assert env_map["LDM_NUCLEOBENCH_CONTEXT"] == str(harness_root / "sequence_context.json")
    assert env_map["LDM_NUCLEOBENCH_HISTORY"] == str(harness_root / "measured_history" / "observations.json")
    assert env_map["LDM_NUCLEOBENCH_SURROGATE"] == str(harness_root / "surrogate")
    assert env_map["PATH"].split(os.pathsep)[0] == os.path.dirname(os.path.abspath(sys.executable))

    # PYTHONPATH maps /task_runtime -> hamming_posterior.py host parent and can import hamming_posterior.
    pythonpath_entries = env_map["PYTHONPATH"].split(os.pathsep)
    assert str((TASK_ROOT / "core").resolve()) in pythonpath_entries
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import hamming_posterior; assert callable(hamming_posterior.residual_moments)",
        ],
        cwd=tmp_path,
        env={"PATH": env_map["PATH"], "PYTHONPATH": env_map["PYTHONPATH"]},
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr

    # 2) open_proposals (main_history_1plus3) + open_policy in process + remote_sandbox mode.
    captured_policy: dict[str, object] = {}

    class _StubClient:
        def __init__(self, command: list[str], **kwargs: object) -> None:
            self.command = command
            self.kwargs = kwargs
            self.config = kwargs["config"]

        def __enter__(self) -> _StubClient:
            return self

        def __exit__(self, *_exc: object) -> None:
            pass

    monkeypatch.setattr(harness_runtime, "HarnessClient", _StubClient)
    public_probe_mcp = ResolvedHarnessMcpConfig(
        servers=(
            HarnessMcpServer(
                server_id="public_probe",
                transport="stdio",
                tools=("inspect",),
                config_sha256="a" * 64,
                command="echo-mcp",
                args=("/public/case_catalog.json",),
                env=(("CATALOG_PATH", HarnessMcpValue(value="/public/case_catalog.json")),),
            ),
        )
    )
    with ExitStack() as stack:
        expander = harness_runtime.open_proposals(
            args,
            runtime_stub,
            provider,
            prepared,
            ResolvedHarnessMcpConfig(),
            stack=stack,
            benchmark_clock=None,
            gp_config=gp_config(args),
        )
        main_client = expander.coordinator.main_client()
        expected_main_agents = Path(os.path.abspath(run_dir / "harness" / "main" / "main-research.md"))
        assert main_client.config.profiles[0].agents_path == expected_main_agents
        assert main_client.config.profiles[0].agents_path.is_file()
        assert main_client.config.tool_backend == "remote"

        _adapter, controller = harness_runtime.open_policy(
            args,
            runtime_stub,
            provider,
            prepared,
            public_probe_mcp,
            stack=stack,
            benchmark_clock=None,
            gp_config=gp_config(args),
        )
        captured_policy["client"] = controller.client
        captured_policy["executor"] = controller.executor

    policy_client = captured_policy["client"]
    assert isinstance(policy_client, _StubClient)
    policy_env = _env_from_process_command(policy_client.command)
    assert policy_env["LDM_NUCLEOBENCH_HISTORY"] == str(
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
    assert by_id["public_probe"].args == (str((TASK_ROOT / "resources" / "cases" / "catalog.json").resolve()),)

    executor = captured_policy["executor"]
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
    monkeypatch.setattr(
        dependencies.metadata,
        "version",
        lambda _name: dependencies.UPSTREAM_PACKAGE_VERSION,
    )

    # 1) Default local plan leaves checks identical to origin/main.
    local_checks = dependencies.check_task_dependencies(
        {"task": "nucleobench", "mode": "real", "argv": []}
    )
    assert [c.name for c in local_checks] == ["tracked contract", "official runtime"]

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
        "task": "nucleobench",
        "mode": "real",
        "argv": ["--harness-runtime-config", str(cfg_path)],
        "env_overrides": {"PATH": str(mock_bin)},
    }
    remote_checks = dependencies.check_task_dependencies(remote_plan)
    assert not has_failures(remote_checks)
    by_name = {c.name: c.status for c in remote_checks}
    assert by_name["harness_node"] == "ok"
    assert by_name["harness_sidecar_bundle"] == "ok"
    assert by_name["sandbox_delta_cli"] == "ok"
    assert "harness_docker" not in by_name

    # 3) Missing delta-cli fails cleanly in preflight.
    (mock_bin / "delta-cli").unlink()
    failed_checks = {c.name: c.status for c in dependencies.check_task_dependencies(remote_plan)}
    assert failed_checks["sandbox_delta_cli"] == "fail"


def test_check_plan_resolves_relative_runtime_config_against_plan_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(RUNTIME_CONFIG_ENV, raising=False)
    monkeypatch.delenv(YAML_SANDBOX_ENV, raising=False)
    monkeypatch.setattr(
        dependencies.metadata,
        "version",
        lambda _name: dependencies.UPSTREAM_PACKAGE_VERSION,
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

    for plan in (
        {
            "task": "nucleobench",
            "mode": "real",
            "cwd": str(task_cwd),
            "argv": ["--harness-runtime-config", "./runtime.json"],
            "env_overrides": {"PATH": str(mock_bin)},
        },
        {
            "task": "nucleobench",
            "mode": "real",
            "cwd": str(task_cwd),
            "argv": [
                "--harness-runtime-config",
                "./missing.json",
                "--harness-runtime-config",
                "./runtime.json",
            ],
            "env_overrides": {"PATH": str(mock_bin)},
        },
        {
            "task": "nucleobench",
            "mode": "real",
            "cwd": str(task_cwd),
            "argv": [],
            "env_overrides": {
                "PATH": str(mock_bin),
                RUNTIME_CONFIG_ENV: "./runtime.json",
            },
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

    class _StubClient:
        def __init__(self, command: list[str], **kwargs: object) -> None:
            self.command = command
            self.kwargs = kwargs
            self.config = kwargs["config"]

        def __enter__(self) -> _StubClient:
            return self

        def __exit__(self, *_exc: object) -> None:
            pass

    monkeypatch.setattr(harness_runtime, "HarnessClient", _StubClient)
    provider = ProviderSettings("https://provider.example/v1", "test-model", "secret-key")
    prepared = SimpleNamespace(context=MOCK_CONTEXT)

    # 1) YAML sets only sidecar.docker_host: policy executor receives it and host uid/gid is not injected.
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
        "--case-id",
        "malinois_k562",
        "--search-method",
        "ldm_harness_compiled",
        "--harness-cache-dir",
        str(tmp_path / "cache"),
        "--harness-runtime-config",
        str(cfg_host_only),
    ])
    assert args_host.harness_container_user is None
    runtime_stub = SimpleNamespace(
        run_dir=tmp_path / "run_host",
        run_id="camp-host",
        consume_many=lambda *_a, **_kw: None,
    )
    with ExitStack() as stack:
        _adapter, controller = harness_runtime.open_policy(
            args_host,
            runtime_stub,
            provider,
            prepared,
            ResolvedHarnessMcpConfig(),
            stack=stack,
            benchmark_clock=None,
            gp_config=gp_config(args_host),
        )
    assert "--host" in controller.client.command
    assert "unix:///custom/docker.sock" in controller.client.command
    assert "--user" not in controller.client.command
    assert controller.executor.docker_host == "unix:///custom/docker.sock"
    assert controller.executor.container_user == ""

    # 2) YAML sets sidecar.container_user on local daemon: not overwritten by host uid/gid.
    cfg_user = tmp_path / "user_only.json"
    cfg_user.write_text(
        json.dumps({
            "mode": "local_gondolin",
            "sidecar": {
                "transport": "docker",
                "container_user": "1234:5678",
            },
        }),
        encoding="utf-8",
    )
    args_user = parse_args([
        "--case-id",
        "malinois_k562",
        "--search-method",
        "ldm_harness_compiled",
        "--harness-cache-dir",
        str(tmp_path / "cache"),
        "--harness-runtime-config",
        str(cfg_user),
    ])
    assert args_user.harness_container_user == "1234:5678"
    with ExitStack() as stack:
        _adapter, controller_user = harness_runtime.open_policy(
            args_user,
            SimpleNamespace(
                run_dir=tmp_path / "run_user",
                run_id="camp-user",
                consume_many=lambda *_a, **_kw: None,
            ),
            provider,
            prepared,
            ResolvedHarnessMcpConfig(),
            stack=stack,
            benchmark_clock=None,
            gp_config=gp_config(args_user),
        )
    assert controller_user.executor.docker_host == ""
    assert controller_user.executor.container_user == "1234:5678"

    # 3) Explicit CLI flags override YAML docker_host and container_user.
    args_cli = parse_args([
        "--case-id",
        "malinois_k562",
        "--search-method",
        "ldm_harness_compiled",
        "--harness-cache-dir",
        str(tmp_path / "cache"),
        "--harness-runtime-config",
        str(cfg_host_only),
        "--harness-docker-host",
        "tcp://cli-daemon:2375",
        "--harness-container-user",
        "999:999",
    ])
    with ExitStack() as stack:
        _adapter, controller_cli = harness_runtime.open_policy(
            args_cli,
            SimpleNamespace(
                run_dir=tmp_path / "run_cli",
                run_id="camp-cli",
                consume_many=lambda *_a, **_kw: None,
            ),
            provider,
            prepared,
            ResolvedHarnessMcpConfig(),
            stack=stack,
            benchmark_clock=None,
            gp_config=gp_config(args_cli),
        )
    assert controller_cli.executor.docker_host == "tcp://cli-daemon:2375"
    assert controller_cli.executor.container_user == "999:999"
