"""Regression tests for AlphaBench HarnessRuntime integration, stable sockets, and real Node MCP."""

from __future__ import annotations

import json
import os
import shutil
import socket
import stat
import subprocess
import tempfile
from pathlib import Path

import pytest

from ldm_tts.engine.expansion import ExpansionRequest
from ldm_tts.engine.run_store import CampaignRuntime
from ldm_tts.harness import (
    DockerPolicyExecutor,
    HarnessRuntime,
    RemoteToolHost,
    SandboxPolicyExecutor,
)
from ldm_tts.harness.runtime import RUNTIME_CONFIG_ENV, YAML_SANDBOX_ENV
from ldm_tts.registration.dependencies import check_plan, has_failures
from ldm_tts.sandbox import FakeSandboxProvider, load_runtime_config
from tasks.alphabench.core import harness_runtime
from tasks.alphabench.core.collection import AcceptedActions
from tasks.alphabench.core.gateway import OracleGateway
from tasks.alphabench.core.harness import HarnessMeter
from tasks.alphabench.core.harness_tools import HarnessToolService
from tasks.alphabench.core.policy import T3PolicyAdapter
from tasks.alphabench.core.protocol import T3Protocol
from tasks.alphabench.ldm_task.dependencies import check_dependencies
from tasks.alphabench.ldm_task.procedure import parse_args, resolve_protocol

REPO_ROOT = Path(__file__).resolve().parents[3]
REAL_HARNESS_DIR = REPO_ROOT / "harnesses" / "pi"
TASK_ROOT = REPO_ROOT / "tasks" / "alphabench"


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
                    "alphabench": "delta-alphabench:v1",
                    "policy_runner": "delta-policy:v1",
                },
            },
        },
        "policy_executor": {"backend": "sandbox", "timeout_seconds": 30},
    }


def test_protocol_identity_unchanged_and_sidecar_image_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(YAML_SANDBOX_ENV, raising=False)
    monkeypatch.delenv(RUNTIME_CONFIG_ENV, raising=False)

    baseline_identity = T3Protocol().identity
    default_args = parse_args([])
    assert default_args.harness_sidecar_image == "ldm-pi-t3:local"
    assert "harness_runtime_config" not in vars(default_args)
    assert "harness_sidecar_transport" not in vars(default_args)
    assert resolve_protocol(default_args).identity == baseline_identity

    harness_dir = _make_fake_harness_dir(tmp_path)
    no_img_cfg = tmp_path / "no_img.json"
    no_img_cfg.write_text(json.dumps(_remote_config(harness_dir)), encoding="utf-8")
    custom_img_cfg = tmp_path / "custom_img.json"
    custom_img_cfg.write_text(
        json.dumps(_remote_config(harness_dir, sidecar_image="yaml/t3:v2", transport="docker")),
        encoding="utf-8",
    )

    monkeypatch.setenv(YAML_SANDBOX_ENV, str(no_img_cfg))
    args_no_img = parse_args([])
    assert args_no_img.harness_sidecar_image == "ldm-pi-t3:local"
    assert resolve_protocol(args_no_img).identity == baseline_identity

    monkeypatch.setenv(YAML_SANDBOX_ENV, str(custom_img_cfg))
    args_yaml_img = parse_args([])
    assert args_yaml_img.harness_sidecar_image == "yaml/t3:v2"
    assert resolve_protocol(args_yaml_img).identity == baseline_identity

    args_cli_override = parse_args(["--harness-sidecar-image", "ldm-pi-t3:local"])
    assert args_cli_override.harness_sidecar_image == "ldm-pi-t3:local"
    assert resolve_protocol(args_cli_override).identity == baseline_identity

    args_cli_cfg = parse_args([
        "--harness-runtime-config",
        str(no_img_cfg),
        "--harness-sidecar-transport",
        "process",
    ])
    assert args_cli_cfg.harness_sidecar_image == "ldm-pi-t3:local"
    assert resolve_protocol(args_cli_cfg).identity == baseline_identity


def test_process_mode_stable_socket_path_survives_restart_and_stale_socket(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness_dir = _make_fake_harness_dir(tmp_path)
    sock_runtime_root = Path(tempfile.mkdtemp(prefix="ab-rt-"))
    monkeypatch.setenv("ALPHABENCH_RUNTIME_ROOT", str(sock_runtime_root))

    try:
        rt = HarnessRuntime(
            load_runtime_config(_remote_config(harness_dir)),
            provider=FakeSandboxProvider(),
        )
        protocol = T3Protocol(method="ldm_harness_compiled")
        runtime = CampaignRuntime.open(tmp_path / "run", task="alphabench", budget_limits={})
        gateway = OracleGateway(protocol, runtime, mock=True)
        collection = AcceptedActions(runtime.run_dir)

        client1, tools1, expander1 = harness_runtime.build_harness(
            protocol,
            gateway,
            collection,
            api_key="fixture-key",
            sidecar_image="ldm-pi-t3:local",
            harness_runtime=rt,
        )
        try:
            sock1 = tools1.socket_path
            t3_mcp1 = client1.config.mcp_servers[0]
            env1 = dict(t3_mcp1.env)
            assert sock1.parent == sock_runtime_root / "sockets"
            assert sock1.name.startswith("t3-") and sock1.name.endswith(".sock")
            assert env1["LDM_T3_HOST_SOCKET"].value == str(sock1)
            assert t3_mcp1.args == (
                "--import",
                str(harness_dir / "dist" / "sidecar-resolve.js"),
                str((TASK_ROOT / "resources" / "harness" / "tools" / "t3-mcp.mjs").resolve()),
                "stdio",
            )
            assert client1.config.tool_backend == "remote"
            assert client1.config.guest_runtime is None
            assert isinstance(client1._tool_handler, RemoteToolHost)
            assert expander1.coordinator is not None

            # Active socket must not be clobbered by a duplicate process for the same run.
            with pytest.raises(OSError, match="already active"):
                HarnessToolService(
                    protocol,
                    gateway,
                    sock_runtime_root / "sockets",
                    surrogate_query=False,
                    stable_socket_id=sock1.stem.removeprefix("t3-"),
                )
        finally:
            client1.close()
            tools1.close()

        assert not sock1.exists()
        assert (sock_runtime_root / "sockets").is_dir()

        # Simulate a stale socket left behind after SIGKILL and restart for the exact same run.
        stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        stale.bind(str(sock1))
        stale.close()
        assert sock1.exists()

        client2, tools2, _ = harness_runtime.build_harness(
            protocol,
            gateway,
            collection,
            api_key="fixture-key",
            sidecar_image="ldm-pi-t3:local",
            harness_runtime=rt,
        )
        try:
            t3_mcp2 = client2.config.mcp_servers[0]
            assert tools2.socket_path == sock1
            assert dict(t3_mcp2.env)["LDM_T3_HOST_SOCKET"].value == str(sock1)
            assert t3_mcp2.config_sha256 == t3_mcp1.config_sha256
        finally:
            client2.close()
            tools2.close()

        # Non-socket file at deterministic socket path must not be unlinked.
        regular = sock_runtime_root / "sockets" / "t3-regularfile.sock"
        regular.write_text("do-not-delete", encoding="utf-8")
        with pytest.raises(ValueError, match="non-socket"):
            HarnessToolService(
                protocol,
                gateway,
                sock_runtime_root / "sockets",
                surrogate_query=False,
                stable_socket_id="regularfile",
            )
        assert regular.read_text(encoding="utf-8") == "do-not-delete"

        # Overlong deterministic socket path (>= 108 bytes) raises ValueError.
        with pytest.raises(ValueError, match="Unix limit"):
            HarnessToolService(
                protocol,
                gateway,
                sock_runtime_root / "sockets",
                surrogate_query=False,
                stable_socket_id="x" * 120,
            )

        # Policy harness in remote_sandbox mode injects SandboxPolicyExecutor and remaps ldm_policy MCP.
        pol_client, controller = harness_runtime.build_policy_harness(
            protocol,
            gateway,
            T3PolicyAdapter(protocol),
            HarnessMeter(runtime, gateway.host),
            api_key="fixture-key",
            sidecar_image="ldm-pi-t3:local",
            harness_runtime=rt,
        )
        try:
            assert pol_client.config.tool_backend == "remote"
            assert isinstance(controller.executor, SandboxPolicyExecutor)
            assert controller.executor.spec.image == "delta-policy:v1"
            assert pol_client.config.mcp_servers[0].tools == (
                "inspect_policy_contract",
                "validate_policy_draft",
            )
        finally:
            pol_client.close()
    finally:
        shutil.rmtree(sock_runtime_root, ignore_errors=True)


def test_t3_mcp_starts_under_real_node_with_sidecar_resolve_no_module_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    node_bin = shutil.which("node")
    resolve_hook = REAL_HARNESS_DIR / "dist" / "sidecar-resolve.js"
    if node_bin is None or not resolve_hook.is_file():
        pytest.skip("requires real node and built harnesses/pi/dist/sidecar-resolve.js")

    sock_runtime_root = Path(tempfile.mkdtemp(prefix="ab-mcp-"))
    monkeypatch.setenv("ALPHABENCH_RUNTIME_ROOT", str(sock_runtime_root))

    try:
        rt = HarnessRuntime(
            load_runtime_config(
                _remote_config(REAL_HARNESS_DIR, transport="process", node=node_bin)
            ),
            provider=FakeSandboxProvider(),
        )
        protocol = T3Protocol(method="ldm_harness")
        runtime = CampaignRuntime.open(tmp_path / "run", task="alphabench", budget_limits={
            "dynamic_checks": 2,
            "oracle_job_slots": 4,
        })
        gateway = OracleGateway(protocol, runtime, mock=True)
        client, tools, _ = harness_runtime.build_harness(
            protocol,
            gateway,
            AcceptedActions(runtime.run_dir),
            api_key="fixture-key",
            sidecar_image="ldm-pi-t3:local",
            harness_runtime=rt,
        )
        try:
            t3_mcp = client.config.mcp_servers[0]
            assert t3_mcp.command is not None
            server_env = {
                **os.environ,
                **{k: v.value for k, v in t3_mcp.env if v.value is not None},
            }

            def run_mcp_roundtrip():
                tools.prepare(ExpansionRequest(0, 4))
                proc = subprocess.Popen(
                    [t3_mcp.command, *t3_mcp.args],
                    cwd=str(TASK_ROOT),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    env=server_env,
                )
                try:
                    assert proc.stdin is not None and proc.stdout is not None
                    proc.stdin.write(
                        json.dumps({
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "initialize",
                            "params": {
                                "protocolVersion": "2025-03-26",
                                "capabilities": {},
                                "clientInfo": {"name": "dc8-t3-mcp-test", "version": "1.0.0"},
                            },
                        })
                        + "\n"
                    )
                    proc.stdin.flush()
                    init_line = proc.stdout.readline()
                    assert init_line, f"t3-mcp exited early: {proc.stderr.read() if proc.stderr else ''}"
                    init_resp = json.loads(init_line)
                    assert init_resp["id"] == 1 and "result" in init_resp

                    proc.stdin.write(
                        json.dumps({
                            "jsonrpc": "2.0",
                            "method": "notifications/initialized",
                            "params": {},
                        })
                        + "\n"
                    )
                    proc.stdin.write(
                        json.dumps({
                            "jsonrpc": "2.0",
                            "id": 2,
                            "method": "tools/call",
                            "params": {"name": "get_contract", "arguments": {}},
                        })
                        + "\n"
                    )
                    proc.stdin.flush()
                    contract_line = proc.stdout.readline()
                    assert contract_line, f"t3-mcp closed before get_contract: {proc.stderr.read() if proc.stderr else ''}"
                    contract_resp = json.loads(contract_line)

                    proc.stdin.write(
                        json.dumps({
                            "jsonrpc": "2.0",
                            "id": 3,
                            "method": "tools/call",
                            "params": {
                                "name": "validate_expression",
                                "arguments": {"expression": "Mean( $close , 5 )"},
                            },
                        })
                        + "\n"
                    )
                    proc.stdin.flush()
                    validate_line = proc.stdout.readline()
                    assert validate_line, f"t3-mcp closed before validate_expression: {proc.stderr.read() if proc.stderr else ''}"
                    validate_resp = json.loads(validate_line)
                    return contract_resp, validate_resp
                finally:
                    if proc.stdin is not None:
                        proc.stdin.close()
                    proc.wait(timeout=10)
                    stderr_text = proc.stderr.read() if proc.stderr else ""
                    assert "ERR_MODULE_NOT_FOUND" not in stderr_text
                    tools.clear()

            contract_resp, validate_resp = gateway.host.run(run_mcp_roundtrip)
            assert not contract_resp["result"].get("isError"), contract_resp
            assert contract_resp["result"]["structuredContent"]["backend"] == "qlib"
            assert not validate_resp["result"].get("isError"), validate_resp
            assert validate_resp["result"]["structuredContent"]["canonical_expression"] == "Mean($close,5)"
        finally:
            client.close()
            tools.close()
    finally:
        shutil.rmtree(sock_runtime_root, ignore_errors=True)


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
            "task": "alphabench",
            "mode": "mock",
            "argv": [
                "--mock",
                "--method",
                "ldm_harness_compiled",
                "--harness-runtime-config",
                str(cfg_path),
            ],
            "cwd": str(tmp_path),
            "env_overrides": {"PATH": str(plan_bin)},
        },
        include_optional=False,
    )
    assert not has_failures(checks), checks
    by_name = {item.name: item for item in checks}
    assert by_name["adapter"].status == "ok"
    assert by_name["harness_node"].status == "ok"
    assert by_name["harness_sidecar_bundle"].status == "ok"
    assert by_name["sandbox_delta_cli"].status == "ok"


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
            "task": "alphabench",
            "mode": "mock",
            "argv": ["--mock", "--method", "ldm_harness_compiled"],
            "cwd": str(plan_cwd),
            "env_overrides": {
                "PATH": str(plan_bin),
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
            "task": "alphabench",
            "mode": "mock",
            "argv": [
                "--mock",
                "--method",
                "ldm_harness_compiled",
                "--harness-runtime-config",
                "missing.json",
                "--harness-runtime-config",
                "runtime.json",
            ],
            "cwd": str(plan_cwd),
            "env_overrides": {"PATH": str(plan_bin)},
        },
        include_optional=False,
    )
    assert not has_failures(cli_checks), cli_checks


def test_policy_harness_inherits_yaml_sidecar_docker_host_and_container_user(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(RUNTIME_CONFIG_ENV, raising=False)
    monkeypatch.setenv("ALPHABENCH_RUNTIME_ROOT", str(tmp_path / "ab_rt"))
    protocol = T3Protocol(method="ldm_harness_compiled")
    runtime = CampaignRuntime.open(tmp_path / "run", task="alphabench", budget_limits={})
    gateway = OracleGateway(protocol, runtime, mock=True)

    rt_host = HarnessRuntime(
        load_runtime_config({
            "mode": "local_gondolin",
            "sidecar": {"docker_host": "unix:///custom/docker.sock"},
        })
    )
    client_host, controller_host = harness_runtime.build_policy_harness(
        protocol,
        gateway,
        T3PolicyAdapter(protocol),
        HarnessMeter(runtime, gateway.host),
        api_key="fixture-key",
        sidecar_image="ldm-pi-t3:local",
        harness_runtime=rt_host,
    )
    try:
        assert isinstance(controller_host.executor, DockerPolicyExecutor)
        assert controller_host.executor.docker_host == "unix:///custom/docker.sock"
        assert controller_host.executor.container_user == ""
        assert "--host" in client_host.command
        assert "unix:///custom/docker.sock" in client_host.command
    finally:
        client_host.close()

    rt_user = HarnessRuntime(
        load_runtime_config({
            "mode": "local_gondolin",
            "sidecar": {
                "docker_host": "unix:///custom/docker.sock",
                "container_user": "1001:1001",
            },
        })
    )
    client_user, controller_user = harness_runtime.build_policy_harness(
        protocol,
        gateway,
        T3PolicyAdapter(protocol),
        HarnessMeter(runtime, gateway.host),
        api_key="fixture-key",
        sidecar_image="ldm-pi-t3:local",
        harness_runtime=rt_user,
    )
    try:
        assert isinstance(controller_user.executor, DockerPolicyExecutor)
        assert controller_user.executor.docker_host == "unix:///custom/docker.sock"
        assert controller_user.executor.container_user == "1001:1001"
        assert "--user" in client_user.command
        assert "1001:1001" in client_user.command
    finally:
        client_user.close()
