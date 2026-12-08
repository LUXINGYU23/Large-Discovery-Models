"""Unit and regression tests for HarnessRuntime, sidecar transports, and CLI wiring."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ldm_tts.engine.run_store import _validate_resume_snapshot
from ldm_tts.harness import (
    DockerPolicyExecutor,
    DockerSidecarTransport,
    HarnessClient,
    HarnessLimits,
    HarnessMcpServer,
    HarnessMcpValue,
    HarnessProfile,
    HarnessRuntime,
    HarnessSubmissionContract,
    HarnessToolExtension,
    PolicyInfraError,
    ProcessSidecarTransport,
    RemoteToolHost,
    SandboxPolicyExecutor,
    SidecarTransport,
    add_runtime_cli_args,
    canonical_sha256,
    file_sha256,
)
from ldm_tts.harness.container import pi_sidecar_command
from ldm_tts.harness.pi import PiGuestRuntime, PiHarnessConfig, policy_mcp_server
from ldm_tts.harness.runtime import RUNTIME_CONFIG_ENV, YAML_SANDBOX_ENV
from ldm_tts.registration.dependencies import has_failures
from ldm_tts.sandbox import FakeSandboxProvider, LedgerProvider, load_runtime_config


def _remote_config_dict(
    *,
    provider_type: str = "delta_cli",
    transport: str = "process",
    harness_dir: str | None = None,
    node: str = "node",
    policy_backend: str = "sandbox",
    policy_profile: str | None = "policy-cpu",
    include_policy_image: bool = True,
    ledger: str | None = None,
) -> dict[str, object]:
    provider_name = "delta" if provider_type == "delta_cli" else "local_docker"
    provider_cfg: dict[str, object]
    if provider_type == "delta_cli":
        provider_cfg = {"type": "delta_cli", "cli_bin": "delta-cli", "bypass_proxy": False}
    else:
        provider_cfg = {"type": "docker", "docker_bin": "docker", "docker_host": "", "caps": []}
    images: dict[str, str] = {
        "default": f"{provider_name}-default:v1",
        "nucleobench": f"{provider_name}-nucleobench:v1",
    }
    if include_policy_image:
        images["policy_runner"] = f"{provider_name}-policy:v1"
    sidecar: dict[str, object] = {"transport": transport, "node": node}
    if harness_dir is not None:
        sidecar["harness_dir"] = harness_dir
    sandbox: dict[str, object] = {
        "provider": provider_name,
        "profile": "task-cpu",
        "providers": {provider_name: provider_cfg},
        "profiles": {
            "task-cpu": {"cpu": 4, "memory": "8Gi", "max_life_min": 90, "ready_timeout_sec": 600},
            "policy-cpu": {"cpu": 2, "memory": "4Gi", "max_life_min": 15, "ready_timeout_sec": 300},
        },
        "images": {provider_name: images},
    }
    if policy_profile is not None:
        sandbox["policy_profile"] = policy_profile
    if ledger is not None:
        sandbox["ledger"] = ledger
    return {
        "mode": "remote_sandbox",
        "sidecar": sidecar,
        "sandbox": sandbox,
        "policy_executor": {"backend": policy_backend, "timeout_seconds": 30 if policy_backend == "sandbox" else 10},
    }


def _make_pi_config(
    *,
    task_id: str = "nucleobench",
    mcp_servers: tuple[HarnessMcpServer, ...] = (),
    tool_extensions: tuple[HarnessToolExtension, ...] = (),
    sol_pi: dict[str, object] | None = None,
    agents_path: Path = Path("/resources/profiles/research/AGENTS.md"),
    skill_dirs: tuple[Path, ...] = (Path("/resources/skills/research"),),
) -> PiHarnessConfig:
    digest = "a" * 64
    contract = HarnessSubmissionContract(
        contract_id="candidates",
        tool_name="submit_candidates",
        payload_schema={
            "type": "object",
            "additionalProperties": False,
            "properties": {"artifact_path": {"type": "string"}},
            "required": ["artifact_path"],
        },
    )
    return PiHarnessConfig(
        artifact_root=Path("/artifacts"),
        profiles=(
            HarnessProfile(
                profile_id="research_01",
                agents_path=agents_path,
                skill_dirs=skill_dirs,
                agents_sha256=digest,
                skill_dir_sha256=tuple(digest for _ in skill_dirs),
            ),
        ),
        campaign_id="camp-1",
        task_id=task_id,
        case_id="case-1",
        seed=7,
        submission_contract=contract,
        limits=HarnessLimits(wall_time_seconds=600),
        base_url="https://provider.example/v1",
        model="test-model",
        guest_runtime=PiGuestRuntime(
            task_id=task_id,
            image_ref="local-guest:v1",
            image_manifest_path=Path("/resources/image/guest-image.json"),
            image_manifest_sha256=digest,
        ),
        tool_extensions=tool_extensions,
        mcp_servers=mcp_servers,
        sol_pi=sol_pi,
    )


def _make_fake_harness_dir(root: Path, *, with_main_js: bool = True) -> Path:
    harness_dir = root / "harnesses" / "pi"
    (harness_dir / "dist").mkdir(parents=True, exist_ok=True)
    if with_main_js:
        (harness_dir / "dist" / "main.js").write_text("// sidecar\n", encoding="utf-8")
    (harness_dir / "dist" / "policy-mcp.js").write_text("// policy mcp\n", encoding="utf-8")
    (harness_dir / "dist" / "sidecar-resolve.js").write_text("// resolve hook\n", encoding="utf-8")
    (harness_dir / "policy_runner.py").write_text("# runner\n", encoding="utf-8")
    return harness_dir


def test_harness_package_exports_runtime_and_sandbox_symbols() -> None:
    assert HarnessClient is not None
    assert HarnessRuntime is not None
    assert DockerSidecarTransport is not None
    assert ProcessSidecarTransport is not None
    assert SidecarTransport is not None
    assert RemoteToolHost is not None
    assert SandboxPolicyExecutor is not None
    assert PolicyInfraError is not None
    assert callable(add_runtime_cli_args)


def test_config_priority_cli_gt_yaml_gt_env_gt_default_and_transport_override(tmp_path: Path) -> None:
    cli_cfg_path = tmp_path / "cli.json"
    yaml_cfg_path = tmp_path / "yaml.json"
    env_cfg_path = tmp_path / "env.json"

    cli_cfg = _remote_config_dict(provider_type="delta_cli", transport="process")
    cli_cfg["sandbox"]["images"]["delta"]["default"] = "cli-image:v1"  # type: ignore[index]
    yaml_cfg = _remote_config_dict(provider_type="delta_cli", transport="process")
    yaml_cfg["sandbox"]["images"]["delta"]["default"] = "yaml-image:v1"  # type: ignore[index]
    env_cfg = _remote_config_dict(provider_type="docker", transport="docker")
    env_cfg["sandbox"]["images"]["local_docker"]["default"] = "env-image:v1"  # type: ignore[index]

    cli_cfg_path.write_text(json.dumps(cli_cfg), encoding="utf-8")
    yaml_cfg_path.write_text(json.dumps(yaml_cfg), encoding="utf-8")
    env_cfg_path.write_text(json.dumps(env_cfg), encoding="utf-8")

    # Tier 4: default (local_gondolin)
    rt_default = HarnessRuntime.from_args(argparse.Namespace(), env={})
    assert not rt_default.is_remote_sandbox
    assert rt_default.config.mode == "local_gondolin"
    assert rt_default.config.sidecar.transport == "docker"
    assert rt_default.config.policy_executor.backend == "docker"
    assert rt_default.config.policy_executor.timeout_seconds == 10

    # Tier 3: env LDM_HARNESS_RUNTIME_CONFIG
    rt_env = HarnessRuntime.from_args(
        argparse.Namespace(),
        env={RUNTIME_CONFIG_ENV: str(env_cfg_path)},
    )
    assert rt_env.is_remote_sandbox
    assert rt_env.config.sandbox.provider == "local_docker"
    assert rt_env.config.sandbox.images["local_docker"]["default"] == "env-image:v1"

    # Tier 2a: env LDM_HARNESS_YAML_SANDBOX beats LDM_HARNESS_RUNTIME_CONFIG
    rt_yaml_env = HarnessRuntime.from_args(
        argparse.Namespace(),
        env={
            YAML_SANDBOX_ENV: str(yaml_cfg_path),
            RUNTIME_CONFIG_ENV: str(env_cfg_path),
        },
    )
    assert rt_yaml_env.config.sandbox.images["delta"]["default"] == "yaml-image:v1"

    # Tier 2b: inline JSON in LDM_HARNESS_YAML_SANDBOX beats LDM_HARNESS_RUNTIME_CONFIG
    rt_yaml_json = HarnessRuntime.from_args(
        argparse.Namespace(),
        env={
            YAML_SANDBOX_ENV: json.dumps(yaml_cfg),
            RUNTIME_CONFIG_ENV: str(env_cfg_path),
        },
    )
    assert rt_yaml_json.config.sandbox.images["delta"]["default"] == "yaml-image:v1"

    # Tier 2c: explicit yaml_sandbox mapping kwarg beats env LDM_HARNESS_RUNTIME_CONFIG
    rt_yaml_kwarg = HarnessRuntime.from_args(
        argparse.Namespace(),
        yaml_sandbox=yaml_cfg,
        env={RUNTIME_CONFIG_ENV: str(env_cfg_path)},
    )
    assert rt_yaml_kwarg.config.sandbox.images["delta"]["default"] == "yaml-image:v1"

    # Tier 1: CLI beats YAML sandbox and env
    parser = argparse.ArgumentParser()
    add_runtime_cli_args(parser)
    cli_args = parser.parse_args(["--harness-runtime-config", str(cli_cfg_path)])
    rt_cli = HarnessRuntime.from_args(
        cli_args,
        yaml_sandbox=yaml_cfg_path,
        env={
            YAML_SANDBOX_ENV: str(yaml_cfg_path),
            RUNTIME_CONFIG_ENV: str(env_cfg_path),
        },
    )
    assert rt_cli.config.sandbox.images["delta"]["default"] == "cli-image:v1"
    assert rt_cli.config.sidecar.transport == "process"

    # CLI --harness-sidecar-transport overrides selected config transport
    override_args = parser.parse_args([
        "--harness-runtime-config",
        str(cli_cfg_path),
        "--harness-sidecar-transport",
        "docker",
    ])
    rt_override = HarnessRuntime.from_args(override_args, env={})
    assert rt_override.is_remote_sandbox
    assert rt_override.config.sidecar.transport == "docker"
    assert isinstance(rt_override.transport, DockerSidecarTransport)
    assert rt_override.transport.kvm is False

    # Mapping-style args (from plan_check_context) with hyphenated CLI names
    rt_map = HarnessRuntime.from_args(
        {"harness-runtime-config": [str(env_cfg_path), str(cli_cfg_path)], "harness-sidecar-transport": "docker"},
        env={},
    )
    assert rt_map.config.sandbox.images["delta"]["default"] == "cli-image:v1"
    assert rt_map.config.sidecar.transport == "docker"

    # Invalid inline JSON and invalid transport override raise ValueError
    with pytest.raises(ValueError, match="invalid inline runtime config JSON"):
        HarnessRuntime.from_args(env={YAML_SANDBOX_ENV: "{broken"})
    with pytest.raises(ValueError, match="must be a mapping"):
        HarnessRuntime.from_args(env={YAML_SANDBOX_ENV: "[1, 2]"})
    with pytest.raises(ValueError, match="unsupported runtime config source"):
        HarnessRuntime.from_args(yaml_sandbox=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="harness_sidecar_transport"):
        HarnessRuntime.from_args({"harness-sidecar-transport": "invalid"}, env={})


def test_add_runtime_cli_args_uses_suppress_and_preserves_legacy_resume(tmp_path: Path) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--search-method", default="ldm_harness_compiled")
    parser.add_argument("--seed", type=int, default=0)
    add_runtime_cli_args(parser)

    default_args = parser.parse_args([])
    assert "harness_runtime_config" not in vars(default_args)
    assert "harness_sidecar_transport" not in vars(default_args)
    assert vars(default_args) == {"search_method": "ldm_harness_compiled", "seed": 0}

    # Simulate resuming a legacy experiment config.json saved before DC6.
    saved_config = tmp_path / "config.json"
    saved_config.write_text(
        json.dumps({"search_method": "ldm_harness_compiled", "seed": 0}),
        encoding="utf-8",
    )
    _validate_resume_snapshot(saved_config, vars(default_args), config=True)

    # Passing flags populates only the explicitly passed attributes.
    only_cfg = parser.parse_args(["--harness-runtime-config", str(tmp_path / "rt.yaml")])
    assert only_cfg.harness_runtime_config == tmp_path / "rt.yaml"
    assert "harness_sidecar_transport" not in vars(only_cfg)

    only_transport = parser.parse_args(["--harness-sidecar-transport", "process"])
    assert only_transport.harness_sidecar_transport == "process"
    assert "harness_runtime_config" not in vars(only_transport)


def test_local_default_build_client_and_policy_executor_match_golden_main(tmp_path: Path) -> None:
    artifact_root = tmp_path / "harness"
    artifact_root.mkdir()
    cache_root = tmp_path / "cache"
    res_dir = tmp_path / "resources"
    res_dir.mkdir()
    mounts = ((res_dir, "/resources", True),)
    env = {"LDM_NUCLEOBENCH_CONTEXT": "/artifacts/sequence_context.json"}
    config = _make_pi_config()

    runtime = HarnessRuntime.from_args(argparse.Namespace(), env={})
    assert runtime.transport.sidecar_path(res_dir / "x", "/resources/x") == Path("/resources/x")

    captured: dict[str, object] = {}

    def fake_client_cls(command: list[str], **kwargs: object) -> SimpleNamespace:
        captured["command"] = command
        captured["kwargs"] = kwargs
        return SimpleNamespace(command=command, kwargs=kwargs)

    client = runtime.build_client(
        task_id="nucleobench",
        artifact_root=artifact_root,
        config=config,
        api_key="test-key",
        mounts=mounts,
        environment=env,
        named_secrets={"s": "v"},
        response_timeout_seconds=120.0,
        cache_root=cache_root,
        sidecar_image="custom-sidecar:v2",
        docker_host="tcp://127.0.0.1:2375",
        container_user="1000:1000",
        client_cls=fake_client_cls,  # type: ignore[arg-type]
    )
    expected_cmd = pi_sidecar_command(
        artifact_root,
        "custom-sidecar:v2",
        cache_root=cache_root,
        docker_host="tcp://127.0.0.1:2375",
        container_user="1000:1000",
        environment=env,
        mounts=mounts,
        kvm=True,
    )
    assert client.command == expected_cmd
    assert captured["kwargs"] == {
        "api_key": "test-key",
        "config": config,
        "named_secrets": {"s": "v"},
        "response_timeout_seconds": 120.0,
    }
    assert runtime.remap_config(config, artifact_root=artifact_root, mounts=mounts) is config

    # Docker policy_mcp_server matches origin/main byte-for-byte.
    diag = tmp_path / "ucb_diagnostics.py"
    diag.write_text("# diag\n", encoding="utf-8")
    sha = file_sha256(diag)
    assert runtime.transport.policy_mcp_server(
        artifact_root,
        diagnostics_host_path=diag,
        diagnostics_container_path="/task_runtime/ucb_diagnostics.py",
        diagnostics_sha256=sha,
    ) == policy_mcp_server(
        "/artifacts",
        "policy_architect",
        diagnostics_path="/task_runtime/ucb_diagnostics.py",
        diagnostics_sha256=sha,
    )

    # Local DockerPolicyExecutor uses positional args (compatible with ReaSyn lambda *args: ...).
    seen_pos: list[tuple[object, ...]] = []
    executor = runtime.build_policy_executor(
        task_id="reasyn",
        image="policy-img:v1",
        docker_host="tcp://host:2375",
        container_user="1000:1000",
        docker_executor_cls=lambda *args: seen_pos.append(args) or SimpleNamespace(args=args),  # type: ignore[arg-type]
    )
    assert seen_pos == [("policy-img:v1", "tcp://host:2375", "1000:1000")]
    assert executor.args == ("policy-img:v1", "tcp://host:2375", "1000:1000")

    # Explicit timeout_seconds passes 4 positional args.
    seen_pos.clear()
    runtime.build_policy_executor(
        task_id="reasyn",
        image="policy-img:v1",
        docker_host="",
        container_user="1000:1000",
        timeout_seconds=25,
        docker_executor_cls=lambda *args: seen_pos.append(args) or SimpleNamespace(args=args),  # type: ignore[arg-type]
    )
    assert seen_pos == [("policy-img:v1", "", "1000:1000", 25)]


def test_process_sidecar_transport_symlinks_path_pythonpath_policy_and_t3_mcp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_root = tmp_path / "real"
    link_root = tmp_path / "link"
    real_root.mkdir()
    link_root.symlink_to(real_root, target_is_directory=True)

    _make_fake_harness_dir(real_root)
    symlink_harness_dir = link_root / "harnesses" / "pi"

    # Symlinked artifact_root, resources, task_runtime files, t3-mcp.mjs, and sockets dir
    real_artifacts = real_root / "run" / "harness"
    real_artifacts.mkdir(parents=True)
    sym_artifacts = link_root / "run" / "harness"

    real_resources = real_root / "task" / "resources" / "harness"
    (real_resources / "tools").mkdir(parents=True)
    sym_resources = link_root / "task" / "resources" / "harness"

    real_core = real_root / "task" / "core"
    real_core.mkdir(parents=True)
    (real_core / "hamming_posterior.py").write_text("x = 1\n", encoding="utf-8")
    sym_hamming = link_root / "task" / "core" / "hamming_posterior.py"

    real_diag_dir = real_root / "diag_pkg"
    real_diag_dir.mkdir(parents=True)
    (real_diag_dir / "ucb_diagnostics.py").write_text("y = 2\n", encoding="utf-8")
    sym_diag = link_root / "diag_pkg" / "ucb_diagnostics.py"
    diag_sha = file_sha256(sym_diag)

    (real_resources / "tools" / "t3-mcp.mjs").write_text("// t3\n", encoding="utf-8")
    sym_t3 = link_root / "task" / "resources" / "harness" / "tools" / "t3-mcp.mjs"

    real_sockets = real_root / "sockets"
    real_sockets.mkdir()
    sym_sockets = link_root / "sockets"

    # Symlinked venv python to verify PATH prepends symlinked venv bin (without .resolve())
    real_venv = real_root / "venv" / "bin"
    real_venv.mkdir(parents=True)
    (real_venv / "python3").write_text("#!/bin/sh\n", encoding="utf-8")
    sym_python = str(link_root / "venv" / "bin" / "python3")
    monkeypatch.setattr(sys, "executable", sym_python)
    monkeypatch.setenv("PYTHONPATH", "/existing/pylib")
    monkeypatch.setenv("PATH", "/usr/local/bin:/usr/bin")

    transport = ProcessSidecarTransport(harness_dir=symlink_harness_dir, node="/custom/node")
    assert transport.harness_dir == symlink_harness_dir
    assert transport.sidecar_path(sym_artifacts / "main-research.md", "/artifacts/main-research.md") == (
        sym_artifacts / "main-research.md"
    )

    mounts = (
        (sym_resources, "/resources", True),
        (sym_hamming, "/task_runtime/hamming_posterior.py", True),
        (sym_diag, "/task_runtime/ucb_diagnostics.py", True),
        (sym_t3, "/app/t3-mcp.mjs", True),
        (sym_sockets, "/t3-host", False),
    )

    cmd = transport.command(
        sym_artifacts,
        mounts=mounts,
        environment={
            "LDM_NUCLEOBENCH_CONTEXT": "/artifacts/sequence_context.json",
            "LDM_ATOMWORLD_PUBLIC_ROOT": "/artifacts",
            "LDM_RESOURCES_DIR": "/resources/image/atomworld_tools",
            "LDM_UNTOUCHED": "/resources_other/keep",
            "LDM_TASK_DIR": "/task_runtime",
            "PYTHONPATH": "/task_runtime:/custom/extra",
        },
    )
    assert cmd[0] == "env"
    assert cmd[-2:] == ["/custom/node", str(symlink_harness_dir / "dist" / "main.js")]
    env_map = dict(item.split("=", 1) for item in cmd[1:-2])

    # Symlinks preserved everywhere (no .resolve() to real_root)
    assert str(link_root) in env_map["LDM_NUCLEOBENCH_CONTEXT"]
    assert str(real_root) not in env_map["LDM_NUCLEOBENCH_CONTEXT"]
    assert env_map["LDM_NUCLEOBENCH_CONTEXT"] == str(sym_artifacts / "sequence_context.json")
    assert env_map["LDM_ATOMWORLD_PUBLIC_ROOT"] == str(sym_artifacts)
    assert env_map["LDM_RESOURCES_DIR"] == str(sym_resources / "image" / "atomworld_tools")
    assert env_map["LDM_UNTOUCHED"] == "/resources_other/keep"
    assert env_map["LDM_TASK_DIR"] == os.pathsep.join([str(sym_hamming.parent), str(sym_diag.parent)])

    # PYTHONPATH maps /task_runtime -> both file mount parents, preserves custom + existing PYTHONPATH
    assert env_map["PYTHONPATH"] == os.pathsep.join([
        str(sym_hamming.parent),
        str(sym_diag.parent),
        "/custom/extra",
        "/existing/pylib",
    ])

    # PATH prepends symlinked venv bin directory
    assert env_map["PATH"].split(os.pathsep)[0] == str(link_root / "venv" / "bin")
    assert "/usr/bin" in env_map["PATH"].split(os.pathsep)

    # Missing dist/main.js raises actionable FileNotFoundError
    missing_dir = _make_fake_harness_dir(tmp_path / "missing_bundle", with_main_js=False)
    broken_transport = ProcessSidecarTransport(harness_dir=missing_dir)
    with pytest.raises(FileNotFoundError, match=r"npm --prefix harnesses/pi ci && npm --prefix harnesses/pi run build"):
        broken_transport.command(sym_artifacts, mounts=(), environment={})

    # policy_mcp_server injects LDM_POLICY_RUNNER, LDM_POLICY_PYTHON, host paths, custom node
    pol_mcp = transport.policy_mcp_server(
        sym_artifacts,
        diagnostics_host_path=sym_diag,
        diagnostics_container_path="/task_runtime/ucb_diagnostics.py",
        diagnostics_sha256=diag_sha,
    )
    pol_env = {k: v.value for k, v in pol_mcp.env}
    assert pol_mcp.command == "/custom/node"
    assert pol_mcp.args == (str(symlink_harness_dir / "dist" / "policy-mcp.js"), "stdio")
    assert pol_env["LDM_POLICY_ROOT"] == str(sym_artifacts)
    assert pol_env["LDM_POLICY_WORKSPACE"] == str(sym_artifacts / "sessions" / "policy_architect" / "workspace")
    assert pol_env["LDM_POLICY_DIAGNOSTICS"] == str(sym_diag)
    assert pol_env["LDM_POLICY_DIAGNOSTICS_SHA256"] == diag_sha
    assert pol_env["LDM_POLICY_RUNNER"] == str(symlink_harness_dir / "policy_runner.py")
    assert pol_env["LDM_POLICY_PYTHON"] == sym_python

    # remap_config remaps profiles, extensions, policy MCP, t3 MCP (+ sidecar-resolve.js + config_sha256)
    t3_fields = {
        "server_id": "t3",
        "transport": "stdio",
        "tools": ("get_contract",),
        "command": "node",
        "args": ("/app/t3-mcp.mjs", "stdio"),
        "socket": "/t3-host/host.sock",
    }
    t3_orig_sha = canonical_sha256(t3_fields)
    t3_server = HarnessMcpServer(
        server_id="t3",
        transport="stdio",
        tools=("get_contract",),
        config_sha256=t3_orig_sha,
        command="node",
        args=("/app/t3-mcp.mjs", "stdio"),
        env=(
            ("LDM_T3_HOST_SOCKET", HarnessMcpValue(value="/t3-host/host.sock")),
            ("API_TOKEN", HarnessMcpValue(secret_name="mcp.t3.tok", secret_source="secret_env:TOK")),
        ),
    )
    http_server = HarnessMcpServer(
        server_id="remote_http",
        transport="streamable_http",
        tools=("ping",),
        config_sha256="b" * 64,
        url="https://mcp.example/v1",
    )
    plain_stdio = HarnessMcpServer(
        server_id="plain_tool",
        transport="stdio",
        tools=("echo",),
        config_sha256="c" * 64,
        command="echo-mcp",
        args=("serve",),
    )
    container_policy_mcp = policy_mcp_server(
        "/artifacts",
        "policy_architect",
        diagnostics_path="/task_runtime/ucb_diagnostics.py",
        diagnostics_sha256=diag_sha,
    )
    pi_cfg = _make_pi_config(
        tool_extensions=(
            HarnessToolExtension(
                Path("/resources/tools/sequence_context.mjs"),
                "d" * 64,
                ("describe_sequence",),
            ),
        ),
        mcp_servers=(container_policy_mcp, t3_server, http_server, plain_stdio),
    )

    rt_cfg = load_runtime_config(
        _remote_config_dict(
            provider_type="delta_cli",
            transport="process",
            harness_dir=str(symlink_harness_dir),
            node="/custom/node",
        )
    )
    runtime = HarnessRuntime(rt_cfg)
    remapped = runtime.remap_config(pi_cfg, artifact_root=sym_artifacts, mounts=mounts)

    assert remapped.tool_backend == "remote"
    assert remapped.guest_runtime is None
    assert remapped.remote_environment == {
        "provider": "delta",
        "profile": "task-cpu",
        "image": "delta-nucleobench:v1",
        "layout": {
            "user": "ldmagent",
            "readonly": "permissions",
            "egress": "open",
            "hide_platform_dirs": False,
        },
        "transport": "process",
    }
    assert remapped.artifact_root == sym_artifacts
    assert remapped.profiles[0].agents_path == sym_resources / "profiles" / "research" / "AGENTS.md"
    assert remapped.profiles[0].skill_dirs == (sym_resources / "skills" / "research",)
    assert remapped.tool_extensions[0].path == sym_resources / "tools" / "sequence_context.mjs"

    by_id = {srv.server_id: srv for srv in remapped.mcp_servers}
    assert by_id["ldm_policy"] == pol_mcp
    assert by_id["remote_http"] == http_server
    assert by_id["plain_tool"] == plain_stdio

    remapped_t3 = by_id["t3"]
    assert remapped_t3.command == "/custom/node"
    assert remapped_t3.args == (
        "--import",
        str(symlink_harness_dir / "dist" / "sidecar-resolve.js"),
        str(sym_t3),
        "stdio",
    )
    t3_env = dict(remapped_t3.env)
    assert t3_env["LDM_T3_HOST_SOCKET"].value == str(sym_sockets / "host.sock")
    assert t3_env["API_TOKEN"].secret_name == "mcp.t3.tok"
    assert remapped_t3.config_sha256 != t3_orig_sha

    # Calling remap_config a second time is idempotent (no duplicate --import, same hashes).
    remapped_twice = runtime.remap_config(remapped, artifact_root=sym_artifacts, mounts=mounts)
    assert remapped_twice == remapped


def test_remote_sandbox_build_client_and_policy_executor_wiring(tmp_path: Path) -> None:
    harness_dir = _make_fake_harness_dir(tmp_path)
    artifact_root = tmp_path / "run" / "harness"
    artifact_root.mkdir(parents=True)
    sandbox_input = tmp_path / "inputs"
    sandbox_input.mkdir()

    # 1) remote_sandbox + process transport + default ledger under artifact_root
    cfg = load_runtime_config(
        _remote_config_dict(
            provider_type="delta_cli",
            transport="process",
            harness_dir=str(harness_dir),
            ledger="{run_dir}/sandbox_ledger.jsonl",
        )
    )
    runtime = HarnessRuntime(cfg)
    captured: dict[str, object] = {}

    def capture_client(command: list[str], **kwargs: object) -> SimpleNamespace:
        captured["command"] = command
        captured["kwargs"] = kwargs
        return SimpleNamespace(command=command, kwargs=kwargs)

    pi_cfg = _make_pi_config()
    runtime.build_client(
        task_id="nucleobench",
        artifact_root=artifact_root,
        config=pi_cfg,
        api_key="k",
        mounts=(),
        environment={"LDM_CONTEXT": "/artifacts/ctx.json"},
        sandbox_mounts={"/workspace/inputs": sandbox_input},
        client_cls=capture_client,  # type: ignore[arg-type]
    )
    kwargs = captured["kwargs"]
    assert isinstance(kwargs, dict)
    tool_host = kwargs["tool_handler"]
    assert isinstance(tool_host, RemoteToolHost)
    assert kwargs["on_close"] == tool_host.close
    assert isinstance(tool_host.provider, LedgerProvider)
    assert tool_host.provider.ledger == artifact_root / "sandbox_ledger.jsonl"
    assert tool_host.mounts == {"/workspace/inputs": sandbox_input.resolve()}
    spec_a = tool_host.spec_for("research_01")
    spec_b = tool_host.spec_for("research_01")
    assert spec_a.image == "delta-nucleobench:v1"
    assert spec_a.cpu == 4 and spec_a.memory == "8Gi"
    assert spec_a.key != spec_b.key
    tool_host.close()

    # 2) remote_sandbox + docker sidecar transport uses kvm=False and cache_root=None
    docker_cfg = load_runtime_config(
        _remote_config_dict(provider_type="docker", transport="docker")
    )
    docker_runtime = HarnessRuntime(docker_cfg, provider=FakeSandboxProvider())
    with patch("ldm_tts.harness.runtime.pi_sidecar_command", wraps=pi_sidecar_command) as spy_cmd:
        docker_runtime.build_client(
            task_id="nucleobench",
            artifact_root=artifact_root,
            config=pi_cfg,
            api_key="k",
            cache_root=tmp_path / "ignored-cache",
            client_cls=capture_client,  # type: ignore[arg-type]
        )
    spy_cmd.assert_called_once()
    assert spy_cmd.call_args.kwargs["kvm"] is False
    assert spy_cmd.call_args.kwargs["cache_root"] is None
    assert "/dev/kvm" not in captured["command"]  # type: ignore[operator]
    docker_client_cfg = captured["kwargs"]["config"]  # type: ignore[index]
    assert docker_client_cfg.tool_backend == "remote"
    assert docker_client_cfg.guest_runtime is None
    assert docker_client_cfg.artifact_root == Path("/artifacts")

    # 3) remote_sandbox rejects sol_pi explicitly
    sol_pi_cfg = _make_pi_config(sol_pi={"actionFusion": True})
    with pytest.raises(ValueError, match="does not support sol_pi"):
        runtime.remap_config(sol_pi_cfg, artifact_root=artifact_root, mounts=())

    # 4) build_policy_executor uses policy_profile and policy_runner image
    policy_root = tmp_path / "run" / "policy_harness"
    policy_root.mkdir(parents=True)
    pol_exec = runtime.build_policy_executor(
        task_id="nucleobench",
        image="ignored-local-image",
        ledger_root=policy_root,
    )
    assert isinstance(pol_exec, SandboxPolicyExecutor)
    assert pol_exec.spec.image == "delta-policy:v1"
    assert pol_exec.spec.cpu == 2
    assert pol_exec.spec.memory == "4Gi"
    assert pol_exec.timeout_seconds == 30
    assert isinstance(pol_exec.provider, LedgerProvider)
    assert pol_exec.provider.ledger == policy_root / "sandbox_ledger.jsonl"
    assert pol_exec.runner_script == harness_dir / "policy_runner.py"

    # 5) build_policy_executor falls back to profile and task_id image when policy_* omitted
    fallback_cfg = load_runtime_config(
        _remote_config_dict(
            provider_type="delta_cli",
            transport="process",
            harness_dir=str(harness_dir),
            policy_profile=None,
            include_policy_image=False,
            ledger="",
        )
    )
    fallback_rt = HarnessRuntime(fallback_cfg, provider=FakeSandboxProvider())
    fallback_exec = fallback_rt.build_policy_executor(
        task_id="nucleobench",
        image="ignored",
        timeout_seconds=45,
    )
    assert isinstance(fallback_exec, SandboxPolicyExecutor)
    assert fallback_exec.spec.image == "delta-nucleobench:v1"
    assert fallback_exec.spec.cpu == 4
    assert fallback_exec.timeout_seconds == 45


def test_check_dependencies_is_backend_aware(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    harness_dir = _make_fake_harness_dir(tmp_path)

    # 1) delta_cli + process with NO docker installed -> all ok
    cfg = load_runtime_config(
        _remote_config_dict(
            provider_type="delta_cli",
            transport="process",
            harness_dir=str(harness_dir),
        )
    )
    rt = HarnessRuntime(cfg)

    def which_no_docker(name: str) -> str | None:
        if name == "docker":
            return None
        if name == "node":
            return "/usr/local/bin/node"
        if name == "delta-cli":
            return "/usr/local/bin/delta-cli"
        return None

    node_ok = subprocess.CompletedProcess(["/usr/local/bin/node", "--version"], 0, stdout="v24.1.0\n", stderr="")
    monkeypatch.setattr("ldm_tts.harness.runtime.shutil.which", which_no_docker)
    monkeypatch.setattr("ldm_tts.harness.runtime.subprocess.run", lambda *a, **kw: node_ok)

    checks = rt.check_dependencies("nucleobench")
    assert not has_failures(checks)
    assert {c.name: c.status for c in checks} == {
        "harness_node": "ok",
        "harness_sidecar_bundle": "ok",
        "sandbox_delta_cli": "ok",
    }

    # 2) Node too old (< 22.15) -> fail
    node_old = subprocess.CompletedProcess(["/usr/local/bin/node", "--version"], 0, stdout="v22.14.9\n", stderr="")
    monkeypatch.setattr("ldm_tts.harness.runtime.subprocess.run", lambda *a, **kw: node_old)
    checks_old = {c.name: c for c in rt.check_dependencies("nucleobench")}
    assert checks_old["harness_node"].status == "fail"
    assert "22.15" in checks_old["harness_node"].message

    # 3) Node missing & dist/main.js missing & delta-cli missing -> all fail
    missing_dir = _make_fake_harness_dir(tmp_path / "unbuilt", with_main_js=False)
    rt_missing = HarnessRuntime(
        load_runtime_config(
            _remote_config_dict(
                provider_type="delta_cli",
                transport="process",
                harness_dir=str(missing_dir),
            )
        )
    )
    monkeypatch.setattr("ldm_tts.harness.runtime.shutil.which", lambda _name: None)
    checks_missing = {c.name: c for c in rt_missing.check_dependencies("nucleobench")}
    assert checks_missing["harness_node"].status == "fail"
    assert checks_missing["harness_sidecar_bundle"].status == "fail"
    assert checks_missing["sandbox_delta_cli"].status == "fail"

    # 4) remote_sandbox + docker sandbox + docker sidecar checks docker without /dev/kvm
    rt_docker_remote = HarnessRuntime(
        load_runtime_config(_remote_config_dict(provider_type="docker", transport="docker"))
    )
    monkeypatch.setattr(
        "ldm_tts.harness.runtime.shutil.which",
        lambda name: "/usr/bin/docker" if name == "docker" else None,
    )
    remote_docker_checks = {c.name: c for c in rt_docker_remote.check_dependencies("reasyn")}
    assert remote_docker_checks["harness_docker"].status == "ok"
    assert remote_docker_checks["sandbox_docker"].status == "ok"
    assert "harness_kvm" not in remote_docker_checks

    # 5) local_gondolin checks docker and warns/ok on /dev/kvm
    rt_local = HarnessRuntime.from_args(env={})
    local_checks = {c.name: c for c in rt_local.check_dependencies("atomworld")}
    assert local_checks["harness_docker"].status == "ok"
    assert local_checks["harness_kvm"].status in {"ok", "warn"}
    assert not has_failures(list(local_checks.values()))

    monkeypatch.setattr("ldm_tts.harness.runtime.shutil.which", lambda _name: None)
    local_no_docker = {c.name: c for c in rt_local.check_dependencies("atomworld")}
    assert local_no_docker["harness_docker"].status == "fail"
    assert has_failures(list(local_no_docker.values()))

    # 6) remote_sandbox + delta_cli + process + docker policy backend also checks policy_docker
    hybrid_cfg = load_runtime_config(
        _remote_config_dict(
            provider_type="delta_cli",
            transport="process",
            harness_dir=str(harness_dir),
            policy_backend="docker",
        )
    )
    monkeypatch.setattr("ldm_tts.harness.runtime.shutil.which", which_no_docker)
    monkeypatch.setattr("ldm_tts.harness.runtime.subprocess.run", lambda *a, **kw: node_ok)
    hybrid_checks = {c.name: c for c in HarnessRuntime(hybrid_cfg).check_dependencies("reasyn")}
    assert hybrid_checks["policy_docker"].status == "fail"


def test_harness_runtime_expands_repo_root_in_example_delta_config() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    example = repo_root / "config" / "sandbox" / "delta.example.yaml"
    rt = HarnessRuntime.from_args(yaml_sandbox=example, env={})
    assert rt.is_remote_sandbox
    assert isinstance(rt.transport, ProcessSidecarTransport)
    assert rt.transport.harness_dir == Path(os.path.abspath(repo_root / "harnesses" / "pi"))
    assert "{repo_root}" not in str(rt.transport.harness_dir)


def test_build_client_with_default_local_mode_and_process_transport_override(tmp_path: Path) -> None:
    harness_dir = _make_fake_harness_dir(tmp_path)
    artifact_root = tmp_path / "local_proc_harness"
    artifact_root.mkdir()
    res_dir = tmp_path / "resources"
    res_dir.mkdir()
    cfg = load_runtime_config({
        "mode": "local_gondolin",
        "sidecar": {"transport": "process", "harness_dir": str(harness_dir)},
    })
    rt = HarnessRuntime(cfg)
    pi_cfg = _make_pi_config()
    remapped = rt.remap_config(
        pi_cfg,
        artifact_root=artifact_root,
        mounts=((res_dir, "/resources", True),),
    )
    assert remapped.tool_backend == "gondolin"
    assert remapped.guest_runtime == pi_cfg.guest_runtime
    assert remapped.artifact_root == Path(os.path.abspath(artifact_root))
    assert remapped.profiles[0].agents_path == Path(os.path.abspath(res_dir)) / "profiles" / "research" / "AGENTS.md"


def test_runtime_edge_cases_coverage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    harness_dir = _make_fake_harness_dir(tmp_path)
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    diag = tmp_path / "diag.py"
    diag.write_text("# diag\n", encoding="utf-8")
    diag_sha = file_sha256(diag)

    # 1) remap_config with explicit diagnostics_host_path + custom policy profile_id + extra policy env
    pol_custom = policy_mcp_server(
        "/artifacts",
        "custom_policy",
        diagnostics_path="/task_runtime/ucb_diagnostics.py",
        diagnostics_sha256=diag_sha,
        extra_env={"EXTRA_PATH": "/artifacts/extra.json"},
    )
    other_stdio = HarnessMcpServer(
        server_id="custom_mcp",
        transport="stdio",
        tools=("run_tool",),
        config_sha256="e" * 64,
        command="/resources/bin/mcp_srv",
        args=("/artifacts/input.json", "relative/arg"),
        env=(("CFG_PATH", HarnessMcpValue(value="/artifacts/cfg.yaml")),),
    )
    rt = HarnessRuntime(
        load_runtime_config(
            _remote_config_dict(
                provider_type="delta_cli",
                transport="process",
                harness_dir=str(harness_dir),
                ledger=str(tmp_path / "explicit_ledger.jsonl"),
            )
        )
    )
    pi_cfg = _make_pi_config(mcp_servers=(pol_custom, other_stdio))
    remapped = rt.remap_config(
        pi_cfg,
        artifact_root=artifact_root,
        mounts=((tmp_path / "resources_uncreated", "/resources", True),),
        diagnostics_host_path=diag,
        diagnostics_container_path="/task_runtime/ucb_diagnostics.py",
    )
    by_id = {srv.server_id: srv for srv in remapped.mcp_servers}
    pol_env = {k: v.value for k, v in by_id["ldm_policy"].env}
    assert pol_env["LDM_POLICY_WORKSPACE"] == str(artifact_root / "sessions" / "custom_policy" / "workspace")
    assert pol_env["LDM_POLICY_DIAGNOSTICS"] == str(diag)
    assert pol_env["EXTRA_PATH"] == str(artifact_root / "extra.json")
    assert by_id["custom_mcp"].command == str(tmp_path / "resources_uncreated" / "bin" / "mcp_srv")
    assert by_id["custom_mcp"].args == (str(artifact_root / "input.json"), "relative/arg")
    assert dict(by_id["custom_mcp"].env)["CFG_PATH"].value == str(artifact_root / "cfg.yaml")

    # 2) Ledger path variants: relative ledger, unexpanded {run_dir} with ledger_root=None
    pol_exec = rt.build_policy_executor(task_id="nucleobench", image="ignored")
    assert isinstance(pol_exec, SandboxPolicyExecutor)
    assert isinstance(pol_exec.provider, LedgerProvider)
    assert pol_exec.provider.ledger == tmp_path / "explicit_ledger.jsonl"

    rel_rt = HarnessRuntime(
        load_runtime_config(
            _remote_config_dict(
                provider_type="delta_cli",
                transport="process",
                harness_dir=str(harness_dir),
                ledger="nested/ledger.jsonl",
            )
        )
    )
    rel_exec = rel_rt.build_policy_executor(task_id="nucleobench", image="ignored", ledger_root=artifact_root)
    assert isinstance(rel_exec, SandboxPolicyExecutor)
    assert isinstance(rel_exec.provider, LedgerProvider)
    assert rel_exec.provider.ledger == artifact_root / "nested" / "ledger.jsonl"

    unexpanded_rt = HarnessRuntime(
        load_runtime_config(
            _remote_config_dict(
                provider_type="delta_cli",
                transport="process",
                harness_dir=str(harness_dir),
                ledger="{run_dir}/sandbox_ledger.jsonl",
            )
        )
    )
    with pytest.raises(ValueError, match="unexpanded placeholders"):
        unexpanded_rt.build_policy_executor(task_id="nucleobench", image="ignored")

    # 3) Local default build_policy_executor constructs real DockerPolicyExecutor
    local_rt = HarnessRuntime.from_args(env={})
    real_docker_exec = local_rt.build_policy_executor(
        task_id="nucleobench",
        image="ldm-pi-harness:latest",
        docker_host="",
        container_user="1000:1000",
    )
    assert isinstance(real_docker_exec, DockerPolicyExecutor)
    assert real_docker_exec.timeout_seconds == 10

    # 4) check_dependencies node errors (OSError, unparseable output), docker sandbox missing, policy_docker ok
    monkeypatch.setattr(
        "ldm_tts.harness.runtime.shutil.which",
        lambda name: f"/usr/bin/{name}" if name in {"node", "delta-cli", "docker"} else None,
    )
    monkeypatch.setattr(
        "ldm_tts.harness.runtime.subprocess.run",
        lambda *a, **kw: (_ for _ in ()).throw(OSError("spawn failed")),
    )
    err_checks = {c.name: c for c in rt.check_dependencies("nucleobench")}
    assert err_checks["harness_node"].status == "fail"
    assert "spawn failed" in err_checks["harness_node"].message

    bad_ver = subprocess.CompletedProcess(["node", "--version"], 0, stdout="weird\n", stderr="")
    monkeypatch.setattr("ldm_tts.harness.runtime.subprocess.run", lambda *a, **kw: bad_ver)
    bad_ver_checks = {c.name: c for c in rt.check_dependencies("nucleobench")}
    assert bad_ver_checks["harness_node"].status == "fail"

    # Docker sandbox missing docker binary -> fail
    docker_sb_rt = HarnessRuntime(
        load_runtime_config(_remote_config_dict(provider_type="docker", transport="process", harness_dir=str(harness_dir)))
    )
    node_ok = subprocess.CompletedProcess(["node", "--version"], 0, stdout="v24.0.0\n", stderr="")
    monkeypatch.setattr("ldm_tts.harness.runtime.subprocess.run", lambda *a, **kw: node_ok)
    monkeypatch.setattr(
        "ldm_tts.harness.runtime.shutil.which",
        lambda name: "/usr/bin/node" if name == "node" else None,
    )
    no_docker_sb = {c.name: c for c in docker_sb_rt.check_dependencies("reasyn")}
    assert no_docker_sb["sandbox_docker"].status == "fail"

    # Hybrid delta_cli + process + docker policy backend with docker available -> policy_docker ok
    hybrid_rt = HarnessRuntime(
        load_runtime_config(
            _remote_config_dict(
                provider_type="delta_cli",
                transport="process",
                harness_dir=str(harness_dir),
                policy_backend="docker",
            )
        )
    )
    monkeypatch.setattr(
        "ldm_tts.harness.runtime.shutil.which",
        lambda name: f"/usr/bin/{name}" if name in {"node", "delta-cli", "docker"} else None,
    )
    hybrid_ok = {c.name: c for c in hybrid_rt.check_dependencies("reasyn")}
    assert hybrid_ok["policy_docker"].status == "ok"

    # Local mode with docker_host set skips /dev/kvm check
    remote_docker_local = HarnessRuntime(
        load_runtime_config({"mode": "local_gondolin", "sidecar": {"docker_host": "tcp://1.2.3.4:2375"}})
    )
    remote_docker_checks = {c.name: c for c in remote_docker_local.check_dependencies("atomworld")}
    assert "harness_kvm" not in remote_docker_checks
    assert remote_docker_checks["harness_docker"].status == "ok"
