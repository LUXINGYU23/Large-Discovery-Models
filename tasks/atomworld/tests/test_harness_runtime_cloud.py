"""Regression tests for AtomWorld HarnessRuntime integration and cloud sandbox support."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from ldm_tts.contracts import Candidate
from ldm_tts.harness import (
    DockerPolicyExecutor,
    HarnessRuntime,
    RemoteToolHost,
    SandboxPolicyExecutor,
    canonical_sha256,
    file_sha256,
)
from ldm_tts.harness.container import pi_sidecar_command
from ldm_tts.harness.runtime import RUNTIME_CONFIG_ENV, YAML_SANDBOX_ENV
from ldm_tts.harness.ucb_diagnostics import DIAGNOSTICS_PATH
from ldm_tts.registration.dependencies import check_plan, has_failures
from ldm_tts.sandbox import FakeSandboxProvider
from tasks.atomworld.core import compiled_policy, harness_runtime, optimization_policy, provenance
from tasks.atomworld.core.data import TASK_ROOT, sha256_file
from tasks.atomworld.core.harness import RESOURCE_ROOT, TOOL_NAMES
from tasks.atomworld.core.workflow_args import parse_args
from tasks.atomworld.ldm_task.dependencies import check_dependencies

REPO_ROOT = Path(__file__).resolve().parents[3]
BASELINE_PUBLIC_CONTEXT_SHA256 = "d37e5e1eb0895827c1c2248a578a0d3cc217c716fa0c7f4a208df872b09488fd"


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
) -> dict[str, object]:
    sidecar: dict[str, object] = {
        "transport": transport,
        "harness_dir": str(harness_dir),
        "node": "node",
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
                    "atomworld": "delta-atomworld:v1",
                    "policy_runner": "delta-policy:v1",
                },
            },
        },
        "policy_executor": {"backend": "sandbox", "timeout_seconds": 30},
    }


def _sample() -> dict[str, object]:
    return json.loads((TASK_ROOT / "resources/mock_fixture.json").read_text(encoding="utf-8"))["public"][0]


def test_cli_sidecar_image_precedence_and_suppress_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(YAML_SANDBOX_ENV, raising=False)
    monkeypatch.delenv(RUNTIME_CONFIG_ENV, raising=False)

    default_args = parse_args(["--mock"])
    assert default_args.harness_sidecar_image == "ldm-pi-harness:latest"
    assert "harness_runtime_config" not in vars(default_args)
    assert "harness_sidecar_transport" not in vars(default_args)

    harness_dir = _make_fake_harness_dir(tmp_path)
    yaml_cfg_path = tmp_path / "yaml_runtime.json"
    yaml_cfg_path.write_text(
        json.dumps(_remote_config(harness_dir, sidecar_image="yaml/atomworld:v1", transport="docker")),
        encoding="utf-8",
    )
    monkeypatch.setenv(YAML_SANDBOX_ENV, str(yaml_cfg_path))

    from_yaml = parse_args(["--mock"])
    assert from_yaml.harness_sidecar_image == "yaml/atomworld:v1"

    cli_override = parse_args(["--mock", "--harness-sidecar-image", "ldm-pi-harness:latest"])
    assert cli_override.harness_sidecar_image == "ldm-pi-harness:latest"


def test_default_docker_command_and_initialization_identity_match_baseline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(YAML_SANDBOX_ENV, raising=False)
    monkeypatch.delenv(RUNTIME_CONFIG_ENV, raising=False)
    monkeypatch.setenv("LLM_API_KEY", "fixture-secret")

    public_context_path = RESOURCE_ROOT / "tools" / "public_context.mjs"
    assert file_sha256(public_context_path) == BASELINE_PUBLIC_CONTEXT_SHA256
    assert "LDM_ATOMWORLD_SCHEMA_PATH" not in public_context_path.read_text(encoding="utf-8")

    captured: dict[str, object] = {}

    class CaptureClient:
        def __init__(self, command, **kwargs):
            captured["command"] = command
            captured["kwargs"] = kwargs

    monkeypatch.setattr(harness_runtime, "HarnessClient", CaptureClient)
    cache_dir = tmp_path / "cache"
    args = parse_args([
        "--mock",
        "--search-method",
        "harness",
        "--llm-url",
        "https://provider.example/v1",
        "--llm-model-name",
        "fixture-model",
        "--harness-cache-dir",
        str(cache_dir),
    ])
    root = tmp_path / "run" / "harness" / "sample_000000"
    harness_runtime.create_client(args, root, _sample(), campaign_id="camp-baseline")

    expected_cmd = pi_sidecar_command(
        root.resolve(),
        "ldm-pi-harness:latest",
        cache_root=cache_dir,
        docker_host="",
        container_user=None,
        environment={"LDM_ATOMWORLD_PUBLIC_ROOT": "/artifacts"},
        mounts=((RESOURCE_ROOT, "/resources", True),),
    )
    assert captured["command"] == expected_cmd
    assert "LDM_ATOMWORLD_SCHEMA_PATH" not in " ".join(captured["command"])

    payload = captured["kwargs"]["config"].initialize_payload()
    assert payload["toolExtensions"] == [
        {
            "path": "/resources/tools/public_context.mjs",
            "sha256": BASELINE_PUBLIC_CONTEXT_SHA256,
            "toolNames": list(TOOL_NAMES),
        }
    ]

    # Legacy schedule.json created before public_context_process.mjs must resume cleanly in Docker mode.
    run_dir = tmp_path / "legacy_run"
    run_dir.mkdir()
    config_map = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if not k.startswith("_")}
    baseline_resources = {
        str(path.relative_to(RESOURCE_ROOT)): sha256_file(path)
        for path in sorted(RESOURCE_ROOT.rglob("*"))
        if path.is_file()
        and "__pycache__" not in path.parts
        and str(path.relative_to(RESOURCE_ROOT)) != "tools/public_context_process.mjs"
    }
    provenance.bind_schedule(
        args,
        run_dir,
        [_sample()],
        {"dataset_kind": "synthetic_mock"},
        config_map,
        proposal_samples=len(args.harness_profile),
        encoder=None,
        ldm_mode=False,
        harness_mode=True,
    )
    saved_schedule = json.loads((run_dir / "schedule.json").read_text(encoding="utf-8"))
    assert saved_schedule["harness_resources_sha256"] == canonical_sha256(baseline_resources)
    args.resume = True
    provenance.bind_schedule(
        args,
        run_dir,
        [_sample()],
        {"dataset_kind": "synthetic_mock"},
        config_map,
        proposal_samples=len(args.harness_profile),
        encoder=None,
        ldm_mode=False,
        harness_mode=True,
    )


def test_process_remote_sandbox_client_remaps_schema_path_and_policy_mcp(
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
    captured: dict[str, object] = {}

    class CaptureClient:
        def __init__(self, command, **kwargs):
            captured["command"] = command
            captured["kwargs"] = kwargs
            self.command = command
            self.config = kwargs["config"]
            self.kwargs = kwargs

        def close(self):
            on_close = self.kwargs.get("on_close")
            if callable(on_close):
                on_close()

    monkeypatch.setattr(harness_runtime, "HarnessClient", CaptureClient)
    monkeypatch.setenv("LLM_API_KEY", "fixture-secret")

    args = parse_args([
        "--mock",
        "--search-method",
        "ldm_harness_compiled",
        "--llm-url",
        "https://provider.example/v1",
        "--llm-model-name",
        "fixture-model",
        "--harness-runtime-config",
        str(cfg_path),
    ])
    root = tmp_path / "run" / "policy_harness" / "sample_000000"
    client = harness_runtime.create_client(args, root, _sample(), campaign_id="camp-aw", policy=True)
    try:
        assert client.command[0] == "env"
        assert client.command[-2:] == ["node", str(harness_dir / "dist" / "main.js")]
        env_map = dict(item.split("=", 1) for item in client.command[1:-2])
        assert env_map["LDM_ATOMWORLD_PUBLIC_ROOT"] == str(root.resolve())
        assert env_map["LDM_ATOMWORLD_SCHEMA_PATH"] == str(
            (RESOURCE_ROOT / "image" / "atomworld_tools" / "schema.py").resolve()
        )
        assert client.config.tool_extensions[0].path == (
            RESOURCE_ROOT / "tools" / "public_context_process.mjs"
        ).resolve()
        assert client.config.tool_backend == "remote"
        assert client.config.guest_runtime is None
        assert isinstance(client.kwargs["tool_handler"], RemoteToolHost)
        pol_mcp_env = {k: v.value for k, v in client.config.mcp_servers[-1].env}
        assert pol_mcp_env["LDM_POLICY_DIAGNOSTICS"] == os.path.realpath(DIAGNOSTICS_PATH)
        assert pol_mcp_env["LDM_POLICY_RUNNER"] == str(harness_dir / "policy_runner.py")
    finally:
        client.close()


def test_dual_policy_entrypoints_inject_sandbox_policy_executor_without_docker(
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
    empty_bin = tmp_path / "no_docker"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))

    def forbid_docker(*_a, **_kw):
        pytest.fail("DockerPolicyExecutor must not be instantiated under remote_sandbox")

    monkeypatch.setattr(compiled_policy, "DockerPolicyExecutor", forbid_docker)
    monkeypatch.setattr(optimization_policy, "DockerPolicyExecutor", forbid_docker)
    monkeypatch.setattr(harness_runtime, "DockerPolicyExecutor", forbid_docker)

    # Entry 1: compiled_policy.compiled_controller
    compiled_args = parse_args([
        "--mock",
        "--search-method",
        "ldm_harness_compiled",
        "--harness-runtime-config",
        str(cfg_path),
    ])
    run_dir = tmp_path / "compiled_run"
    (run_dir / "proposal_pools").mkdir(parents=True)
    (run_dir / "proposal_pools" / "000001.json").write_text(
        json.dumps({"history": []}),
        encoding="utf-8",
    )
    policy_root = run_dir / "policy_harness" / "sample_000000"
    policy_root.mkdir(parents=True)
    expander_compiled = SimpleNamespace(
        args=compiled_args,
        run_dir=run_dir,
        policy_executor=None,
        controllers={},
        runtime=None,
        _client=lambda _index, policy=False: (SimpleNamespace(), policy_root),
    )
    candidate = Candidate(
        "c-0",
        {"generated_output": "<cif>data_a</cif>"},
        "c-0",
        metadata={"rationale": "public test"},
    )
    controller = compiled_policy.compiled_controller(expander_compiled, 0, 1, [candidate])
    assert isinstance(controller.executor, SandboxPolicyExecutor)
    assert controller.executor.spec.image == "delta-policy:v1"
    assert controller.executor.provider is fake_provider

    # Entry 2: optimization_policy.select_public_answer
    audit_args = parse_args([
        "--mock",
        "--search-method",
        "harness_public_audit",
        "--harness-runtime-config",
        str(cfg_path),
    ])
    audit_root = tmp_path / "audit_run" / "policy_harness" / "sample_000000"
    audit_root.mkdir(parents=True)
    expander_audit = SimpleNamespace(
        args=audit_args,
        run_dir=tmp_path / "audit_run",
        policy_executor=None,
        controllers={},
        runtime=None,
        _client=lambda _index, policy=False: (SimpleNamespace(), audit_root),
    )
    seen_executors: list[object] = []

    class FakeController:
        def __init__(self, *, executor, **_kwargs):
            self.executor = executor
            seen_executors.append(executor)

        def resolve(self, _round_input):
            import numpy as np

            return SimpleNamespace(
                query_prior_mean=np.asarray([0.1, 0.9]),
                source="artifact",
                degraded=False,
                epoch_id="epoch_000",
                artifact_digest="a" * 64,
            )

    monkeypatch.setattr(optimization_policy, "PolicyResearchController", FakeController)
    answers = [
        SimpleNamespace(submission={"generated_output": "<cif>data_a</cif>", "rationale": "first"}),
        SimpleNamespace(submission={"generated_output": "<cif>data_b</cif>", "rationale": "second"}),
    ]
    selected, metadata = optimization_policy.select_public_answer(
        expander_audit,
        0,
        0,
        _sample(),
        answers,
        [],
    )
    assert selected == 1
    assert metadata["source"] == "artifact"
    assert len(seen_executors) == 1
    assert isinstance(seen_executors[0], SandboxPolicyExecutor)
    assert seen_executors[0].spec.image == "delta-policy:v1"
    assert seen_executors[0].provider is fake_provider


def test_public_context_process_mjs_reads_schema_env_and_falls_back_in_real_node(tmp_path: Path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required for the public_context_process.mjs integration test")

    schema_path = RESOURCE_ROOT / "image" / "atomworld_tools" / "schema.py"
    tool_path = RESOURCE_ROOT / "tools" / "public_context_process.mjs"
    sample = _sample()
    (tmp_path / "public_task.json").write_text(json.dumps(sample), encoding="utf-8")
    (tmp_path / "public_history.json").write_text(json.dumps({"drafts": []}), encoding="utf-8")

    script = r"""
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";
const tools = new Map();
const { default: register } = await import(pathToFileURL(process.argv[1]));
register({ registerTool(tool) { tools.set(tool.name, tool); } });
const task = (await tools.get("get_public_task").execute("id", {})).details;
const hist = (await tools.get("get_public_history").execute("id", {})).details;
const geom = (await tools.get("get_geometry_contract").execute("id", {})).details;
assert.equal(hist.total, 0);
console.log(JSON.stringify({ sample_id: task.sample_id, instruction_source: geom.instruction_source }));
"""
    completed = subprocess.run(
        [node, "--input-type=module", "-e", script, str(tool_path)],
        env={
            **os.environ,
            "LDM_ATOMWORLD_PUBLIC_ROOT": str(tmp_path),
            "LDM_ATOMWORLD_SCHEMA_PATH": str(schema_path),
        },
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["sample_id"] == sample["sample_id"]
    assert payload["instruction_source"] == schema_path.read_text(encoding="utf-8")

    # Without LDM_ATOMWORLD_SCHEMA_PATH, falls back to /resources/image/atomworld_tools/schema.py.
    fallback_env = {k: v for k, v in os.environ.items() if k != "LDM_ATOMWORLD_SCHEMA_PATH"}
    fallback_env["LDM_ATOMWORLD_PUBLIC_ROOT"] = str(tmp_path)
    fallback = subprocess.run(
        [node, "--input-type=module", "-e", script, str(tool_path)],
        env=fallback_env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if Path("/resources/image/atomworld_tools/schema.py").is_file():
        assert fallback.returncode == 0, fallback.stderr
    else:
        assert fallback.returncode != 0
        assert "/resources/image/atomworld_tools/schema.py" in fallback.stderr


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
            "task": "atomworld",
            "mode": "mock",
            "argv": [
                "--mock",
                "--search-method",
                "ldm_harness_compiled",
                "--harness-runtime-config",
                str(cfg_path),
                "--llm-url",
                "https://provider.example/v1",
                "--llm-model-name",
                "fixture-model",
            ],
            "cwd": str(tmp_path),
            "env_overrides": {
                "PATH": str(plan_bin),
                "LLM_API_KEY": "fixture-secret",
            },
        },
        include_optional=False,
    )
    assert not has_failures(checks), checks
    by_name = {item.name: item for item in checks}
    assert by_name["harness_node"].status == "ok"
    assert by_name["harness_sidecar_bundle"].status == "ok"
    assert by_name["sandbox_delta_cli"].status == "ok"
    assert "Harness Docker client" not in by_name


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
            "task": "atomworld",
            "mode": "mock",
            "argv": [
                "--mock",
                "--search-method",
                "ldm_harness_compiled",
                "--llm-url",
                "https://provider.example/v1",
                "--llm-model-name",
                "fixture-model",
            ],
            "cwd": str(plan_cwd),
            "env_overrides": {
                "PATH": str(plan_bin),
                "LLM_API_KEY": "fixture-secret",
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
            "task": "atomworld",
            "mode": "mock",
            "argv": [
                "--mock",
                "--search-method",
                "ldm_harness_compiled",
                "--harness-runtime-config",
                "missing.json",
                "--harness-runtime-config",
                "runtime.json",
                "--llm-url",
                "https://provider.example/v1",
                "--llm-model-name",
                "fixture-model",
            ],
            "cwd": str(plan_cwd),
            "env_overrides": {
                "PATH": str(plan_bin),
                "LLM_API_KEY": "fixture-secret",
            },
        },
        include_optional=False,
    )
    assert not has_failures(cli_checks), cli_checks


def test_policy_executor_inherits_yaml_sidecar_docker_host_and_container_user(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(RUNTIME_CONFIG_ENV, raising=False)
    yaml_cfg_path = tmp_path / "local_custom_docker.json"
    yaml_cfg_path.write_text(
        json.dumps({
            "mode": "local_gondolin",
            "sidecar": {"docker_host": "unix:///custom/docker.sock"},
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv(YAML_SANDBOX_ENV, str(yaml_cfg_path))
    args = parse_args(["--mock", "--search-method", "ldm_harness_compiled"])
    executor = harness_runtime.build_policy_executor(args)
    assert isinstance(executor, DockerPolicyExecutor)
    assert executor.docker_host == "unix:///custom/docker.sock"
    assert executor.container_user == ""

    yaml_cfg_with_user = tmp_path / "local_custom_user.json"
    yaml_cfg_with_user.write_text(
        json.dumps({
            "mode": "local_gondolin",
            "sidecar": {
                "docker_host": "unix:///custom/docker.sock",
                "container_user": "1001:1001",
            },
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv(YAML_SANDBOX_ENV, str(yaml_cfg_with_user))
    args_user = parse_args(["--mock", "--search-method", "ldm_harness_compiled"])
    executor_user = harness_runtime.build_policy_executor(args_user)
    assert isinstance(executor_user, DockerPolicyExecutor)
    assert executor_user.docker_host == "unix:///custom/docker.sock"
    assert executor_user.container_user == "1001:1001"
