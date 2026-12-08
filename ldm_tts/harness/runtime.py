"""Unified harness runtime assembly, sidecar transports, and dependency checks."""

from __future__ import annotations

import argparse
import json
import os
import posixpath
import re
import shutil
import subprocess
import sys
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

from ldm_tts.harness.client import HarnessClient
from ldm_tts.harness.container import pi_sidecar_command
from ldm_tts.harness.pi import PiHarnessConfig
from ldm_tts.harness.pi import policy_mcp_server as _build_policy_mcp_server
from ldm_tts.harness.policy_execution import (
    DockerPolicyExecutor,
    PolicyExecutor,
    SandboxPolicyExecutor,
)
from ldm_tts.harness.protocol import (
    HarnessMcpServer,
    HarnessMcpValue,
    HarnessProfile,
    HarnessToolExtension,
    canonical_sha256,
)
from ldm_tts.harness.tool_host import RemoteToolHost
from ldm_tts.registration.dependencies import DependencyCheck, fail, ok, warn
from ldm_tts.repository import resolve_repository_root
from ldm_tts.sandbox.base import SandboxProvider, SandboxSpec
from ldm_tts.sandbox.config import (
    HarnessRuntimeConfig,
    build_provider,
    default_layout_for_provider,
    default_local_runtime_config,
    load_runtime_config,
    resolve_image,
    resolve_profile,
)

RUNTIME_CONFIG_ENV = "LDM_HARNESS_RUNTIME_CONFIG"
YAML_SANDBOX_ENV = "LDM_HARNESS_YAML_SANDBOX"
_DEFAULT_SIDECAR_IMAGE = "ldm-pi-harness:latest"
_MIN_NODE_VERSION = (22, 15, 0)
_NODE_VERSION_RE = re.compile(r"v?(\d+)\.(\d+)\.(\d+)")


def _abspath(path: Path | str) -> Path:
    return Path(os.path.abspath(os.path.expanduser(os.fspath(path))))


def _realpath(path: Path | str) -> Path:
    return Path(os.path.realpath(os.fspath(_abspath(path))))


def _is_path_under(norm: str, base: str) -> bool:
    return norm == base or (base != "/" and norm.startswith(base + "/"))


def _is_within_dir(path: Path, directory: Path) -> bool:
    try:
        _abspath(path).relative_to(_abspath(directory))
        return True
    except ValueError:
        pass
    try:
        _realpath(path).relative_to(_realpath(directory))
        return True
    except ValueError:
        return False


def _default_repo_root() -> Path:
    candidate = _abspath(Path(os.path.abspath(__file__)).parents[2])
    if (candidate / "harnesses" / "pi").is_dir():
        return candidate
    return _abspath(resolve_repository_root(source_file=Path(__file__)))


def _default_harness_dir() -> Path:
    return _abspath(_default_repo_root() / "harnesses" / "pi")


def _expand_harness_dir(harness_dir: Path | str | None) -> Path:
    if harness_dir is None:
        return _default_harness_dir()
    raw = os.fspath(harness_dir)
    if "{repo_root}" in raw:
        raw = raw.replace("{repo_root}", str(_default_repo_root()))
    return _abspath(raw)


def _extract_arg(args: Any, attr_name: str, cli_name: str) -> Any:
    if args is None:
        return None
    if isinstance(args, Mapping):
        value = args.get(attr_name)
        if value is None:
            value = args.get(cli_name)
        if isinstance(value, list):
            value = value[-1] if value else None
        return value
    return getattr(args, attr_name, None)


def _normalize_optional_source(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return value


def _try_parse_json_mapping(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return None
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _load_config_source(source: Any) -> HarnessRuntimeConfig:
    if isinstance(source, (HarnessRuntimeConfig, Mapping, Path)):
        return load_runtime_config(source)
    if isinstance(source, str):
        stripped = source.strip()
        parsed_mapping = _try_parse_json_mapping(stripped)
        if parsed_mapping is not None:
            return load_runtime_config(parsed_mapping)
        return load_runtime_config(Path(stripped))
    raise ValueError(f"unsupported runtime config source: {type(source).__name__}")


def add_runtime_cli_args(parser: argparse.ArgumentParser) -> None:
    """Register optional harness runtime flags without polluting default vars(args)."""
    parser.add_argument(
        "--harness-runtime-config",
        type=Path,
        default=argparse.SUPPRESS,
        help="Optional YAML/JSON runtime configuration selecting local or remote sandbox execution.",
    )
    parser.add_argument(
        "--harness-sidecar-transport",
        choices=("docker", "process"),
        default=argparse.SUPPRESS,
        help="Optional override for the Pi harness sidecar transport ('docker' or 'process').",
    )


class _MountPathMapper:
    """Remap container paths and environment variables to host paths preserving symlinks."""

    def __init__(
        self,
        artifact_root: Path,
        mounts: Sequence[tuple[Path, str, bool]] = (),
        *,
        extra_file_mounts: Mapping[str, Path] | None = None,
    ) -> None:
        self.artifact_root = _abspath(artifact_root)
        dir_mounts: dict[str, Path] = {}
        file_mounts: dict[str, Path] = {}
        file_parents: dict[str, list[Path]] = {}

        def _register_file(container_path: str, host_path: Path) -> None:
            norm = posixpath.normpath(container_path)
            host = _abspath(host_path)
            file_mounts[norm] = host
            parent_dir = posixpath.dirname(norm)
            if parent_dir and parent_dir != "/":
                entries = file_parents.setdefault(parent_dir, [])
                if host.parent not in entries:
                    entries.append(host.parent)

        for raw_host, raw_container, _readonly in mounts:
            norm = posixpath.normpath(raw_container)
            host = _abspath(raw_host)
            is_file = (
                False
                if host.is_dir()
                else True
                if host.is_file()
                else bool(PurePosixPath(norm).suffix)
            )
            if is_file:
                _register_file(norm, host)
            else:
                dir_mounts[norm] = host

        if extra_file_mounts:
            for container_path, host_path in extra_file_mounts.items():
                _register_file(container_path, host_path)

        dir_mounts.setdefault("/artifacts", self.artifact_root)
        self._dir_mounts = sorted(dir_mounts.items(), key=lambda item: len(item[0]), reverse=True)
        self._file_mounts = file_mounts
        self._file_parents = {
            parent: tuple(paths)
            for parent, paths in file_parents.items()
            if parent not in dir_mounts
        }

    def map_path(self, raw_path: str) -> str:
        if not raw_path.startswith("/"):
            return raw_path
        norm = posixpath.normpath(raw_path)
        for container_file, host_file in self._file_mounts.items():
            host_str = str(host_file)
            if norm == host_str and norm != container_file:
                return raw_path
        for container_dir, host_dir in self._dir_mounts:
            host_str = str(host_dir)
            if _is_path_under(norm, host_str) and not _is_path_under(container_dir, host_str):
                return raw_path
        if norm in self._file_mounts:
            return str(self._file_mounts[norm])
        for container_dir, host_dir in self._dir_mounts:
            if norm == container_dir:
                return str(host_dir)
            if container_dir != "/" and norm.startswith(container_dir + "/"):
                rel = norm[len(container_dir) + 1 :]
                return str(host_dir / rel)
        return raw_path

    def map_env_value(self, key: str, value: str, *, base_pythonpath: str = "") -> str:
        if key == "PYTHONPATH":
            mapped: list[str] = []
            for entry in value.split(os.pathsep):
                if not entry:
                    continue
                remapped_entries = self._map_dir_or_path_entries(entry)
                for item in remapped_entries:
                    if item and item not in mapped:
                        mapped.append(item)
            for existing in base_pythonpath.split(os.pathsep):
                if existing and existing not in mapped:
                    mapped.append(existing)
            return os.pathsep.join(mapped)
        remapped = self.map_path(value)
        if remapped != value:
            return remapped
        if value.startswith("/"):
            norm = posixpath.normpath(value)
            parents = self._file_parents.get(norm)
            if parents:
                return os.pathsep.join(str(parent) for parent in parents)
        return value

    def _map_dir_or_path_entries(self, entry: str) -> list[str]:
        remapped = self.map_path(entry)
        if remapped != entry:
            return [remapped]
        if entry.startswith("/"):
            norm = posixpath.normpath(entry)
            parents = self._file_parents.get(norm)
            if parents:
                return [str(parent) for parent in parents]
        return [entry]


class SidecarTransport(Protocol):
    kind: str  # "docker" | "process"

    def command(
        self,
        artifact_root: Path,
        *,
        mounts: Sequence[tuple[Path, str, bool]],
        environment: Mapping[str, str],
        cache_root: Path | None = None,
    ) -> list[str]: ...

    def sidecar_path(self, host_path: Path, container_path: str) -> Path: ...

    def policy_mcp_server(
        self,
        artifact_root: Path,
        *,
        profile_id: str = "policy_architect",
        diagnostics_host_path: Path | None = None,
        diagnostics_container_path: str | None = None,
        diagnostics_sha256: str | None = None,
        draft_execution_enabled: bool = True,
    ) -> HarnessMcpServer: ...


class DockerSidecarTransport:
    """Launch the Pi sidecar inside a Docker container."""

    kind: str = "docker"

    def __init__(
        self,
        *,
        image: str = _DEFAULT_SIDECAR_IMAGE,
        docker_host: str = "",
        container_user: str | None = None,
        kvm: bool = True,
    ) -> None:
        self.image = image
        self.docker_host = docker_host
        self.container_user = container_user
        self.kvm = bool(kvm)

    def command(
        self,
        artifact_root: Path,
        *,
        mounts: Sequence[tuple[Path, str, bool]],
        environment: Mapping[str, str],
        cache_root: Path | None = None,
    ) -> list[str]:
        env_dict = dict(environment) if environment else None
        return pi_sidecar_command(
            artifact_root,
            self.image,
            cache_root=cache_root if self.kvm else None,
            docker_host=self.docker_host,
            container_user=self.container_user,
            environment=env_dict,
            mounts=mounts,
            kvm=self.kvm,
        )

    def sidecar_path(self, host_path: Path, container_path: str) -> Path:
        del host_path
        return Path(container_path)

    def policy_mcp_server(
        self,
        artifact_root: Path,
        *,
        profile_id: str = "policy_architect",
        diagnostics_host_path: Path | None = None,
        diagnostics_container_path: str | None = None,
        diagnostics_sha256: str | None = None,
        draft_execution_enabled: bool = True,
    ) -> HarnessMcpServer:
        del artifact_root, diagnostics_host_path
        return _build_policy_mcp_server(
            "/artifacts",
            profile_id,
            diagnostics_path=diagnostics_container_path,
            diagnostics_sha256=diagnostics_sha256,
            draft_execution_enabled=draft_execution_enabled,
        )


class ProcessSidecarTransport:
    """Launch the Pi sidecar directly as a host Node process without Docker or KVM."""

    kind: str = "process"

    def __init__(
        self,
        *,
        harness_dir: Path | str | None = None,
        node: str = "node",
    ) -> None:
        self.harness_dir = _expand_harness_dir(harness_dir)
        self.node = os.path.expanduser(str(node))

    def command(
        self,
        artifact_root: Path,
        *,
        mounts: Sequence[tuple[Path, str, bool]],
        environment: Mapping[str, str],
        cache_root: Path | None = None,
    ) -> list[str]:
        del cache_root
        main_js = self.harness_dir / "dist" / "main.js"
        if not main_js.is_file():
            raise FileNotFoundError(
                f"Pi sidecar bundle not found: {main_js}. "
                "Build it with: npm --prefix harnesses/pi ci && npm --prefix harnesses/pi run build"
            )
        host_artifact_root = _abspath(artifact_root)
        host_artifact_root.mkdir(parents=True, exist_ok=True)
        mapper = _MountPathMapper(host_artifact_root, mounts)
        base_pythonpath = os.environ.get("PYTHONPATH", "")
        remapped_env: dict[str, str] = {}
        for key, value in dict(environment).items():
            remapped_env[str(key)] = mapper.map_env_value(
                str(key),
                str(value),
                base_pythonpath=base_pythonpath,
            )

        venv_bin = os.path.dirname(os.path.abspath(sys.executable))
        base_path = remapped_env.get("PATH") or os.environ.get("PATH", "")
        path_parts = [part for part in base_path.split(os.pathsep) if part and part != venv_bin]
        remapped_env["PATH"] = os.pathsep.join([venv_bin, *path_parts])

        env_assignments = [f"{key}={value}" for key, value in sorted(remapped_env.items())]
        return ["env", *env_assignments, self.node, str(main_js)]

    def sidecar_path(self, host_path: Path, container_path: str) -> Path:
        del container_path
        return _abspath(host_path)

    def policy_mcp_server(
        self,
        artifact_root: Path,
        *,
        profile_id: str = "policy_architect",
        diagnostics_host_path: Path | None = None,
        diagnostics_container_path: str | None = None,
        diagnostics_sha256: str | None = None,
        draft_execution_enabled: bool = True,
        extra_env: Mapping[str, str] | None = None,
        tools: Sequence[str] | None = None,
    ) -> HarnessMcpServer:
        # policy-mcp.ts checks realpath(child) against LDM_POLICY_ROOT / LDM_POLICY_WORKSPACE,
        # so normalize the policy root and diagnostics path with realpath for symlinked runs.
        host_root = _realpath(artifact_root)
        if diagnostics_host_path is not None:
            diagnostics_path: str | None = str(_realpath(diagnostics_host_path))
        elif diagnostics_container_path is not None:
            diagnostics_path = str(_realpath(diagnostics_container_path))
        else:
            diagnostics_path = None
        merged_env = {
            **(dict(extra_env) if extra_env else {}),
            "LDM_POLICY_RUNNER": str(self.harness_dir / "policy_runner.py"),
            "LDM_POLICY_PYTHON": sys.executable,
        }
        base_server = _build_policy_mcp_server(
            str(host_root),
            profile_id,
            diagnostics_path=diagnostics_path,
            diagnostics_sha256=diagnostics_sha256,
            draft_execution_enabled=draft_execution_enabled,
            script_path=str(self.harness_dir / "dist" / "policy-mcp.js"),
            extra_env=merged_env,
            node_bin=self.node,
        )
        effective_tools = tuple(tools) if tools is not None else base_server.tools
        logical_fields: dict[str, Any] = {
            "server_id": "ldm_policy",
            "transport": "stdio",
            "tools": list(effective_tools),
            "profile_id": profile_id,
            "draft_execution_enabled": draft_execution_enabled,
        }
        if diagnostics_sha256 is not None:
            logical_fields["diagnostics_sha256"] = diagnostics_sha256
        if extra_env:
            logical_fields["extra_env_keys"] = sorted(extra_env.keys())
        return HarnessMcpServer(
            server_id=base_server.server_id,
            transport=base_server.transport,
            tools=effective_tools,
            config_sha256=canonical_sha256(logical_fields),
            command=base_server.command,
            args=base_server.args,
            env=base_server.env,
        )

    def remap_mcp_server(
        self,
        server: HarnessMcpServer,
        *,
        artifact_root: Path,
        mapper: _MountPathMapper,
        diagnostics_host_path: Path | None = None,
        diagnostics_container_path: str | None = None,
    ) -> HarnessMcpServer:
        if server.transport != "stdio":
            return server
        if server.server_id == "ldm_policy":
            return self._remap_policy_mcp_server(
                server,
                artifact_root=artifact_root,
                mapper=mapper,
                diagnostics_host_path=diagnostics_host_path,
                diagnostics_container_path=diagnostics_container_path,
            )

        assert server.command is not None
        expanded_cmd = os.path.expanduser(server.command)
        is_node = server.command in {"node", self.node} or expanded_cmd == self.node
        new_command = self.node if is_node else mapper.map_path(server.command)
        resolve_hook = str(self.harness_dir / "dist" / "sidecar-resolve.js")

        orig_args = server.args
        has_resolve_hook = any(
            orig_args[i] == "--import"
            and i + 1 < len(orig_args)
            and _abspath(orig_args[i + 1]) == _abspath(resolve_hook)
            for i in range(len(orig_args))
        )
        if is_node and orig_args and not has_resolve_hook and not orig_args[0].startswith("-"):
            first_remapped = mapper.map_path(orig_args[0])
            if (
                first_remapped.endswith(".mjs")
                and Path(first_remapped).is_absolute()
                and not _is_within_dir(Path(first_remapped), self.harness_dir)
            ):
                new_args = (
                    "--import",
                    resolve_hook,
                    first_remapped,
                    *(mapper.map_path(arg) for arg in orig_args[1:]),
                )
            else:
                new_args = tuple(mapper.map_path(arg) for arg in orig_args)
        else:
            new_args = tuple(mapper.map_path(arg) for arg in orig_args)

        base_pythonpath = os.environ.get("PYTHONPATH", "")
        new_env_entries: list[tuple[str, HarnessMcpValue]] = []
        for name, item in server.env:
            if item.value is not None:
                remapped_val = mapper.map_env_value(
                    name,
                    item.value,
                    base_pythonpath=base_pythonpath,
                )
                new_env_entries.append((name, HarnessMcpValue(value=remapped_val)))
            else:
                new_env_entries.append((name, item))
        new_env = tuple(new_env_entries)

        if (
            new_command == server.command
            and new_args == server.args
            and new_env == server.env
        ):
            return server

        # Keep the logical config_sha256 invariant across snapshot/venv/host path moves.
        return HarnessMcpServer(
            server_id=server.server_id,
            transport=server.transport,
            tools=server.tools,
            config_sha256=server.config_sha256,
            command=new_command,
            args=new_args,
            env=new_env,
        )

    def _remap_policy_mcp_server(
        self,
        server: HarnessMcpServer,
        *,
        artifact_root: Path,
        mapper: _MountPathMapper,
        diagnostics_host_path: Path | None = None,
        diagnostics_container_path: str | None = None,
    ) -> HarnessMcpServer:
        env_literals = {name: item.value for name, item in server.env if item.value is not None}
        workspace = env_literals.get("LDM_POLICY_WORKSPACE", "")
        profile_id = _extract_policy_profile_id(workspace)
        draft_execution_enabled = "evaluate_policy_draft" in server.tools
        diag_sha = env_literals.get("LDM_POLICY_DIAGNOSTICS_SHA256")
        raw_diag = env_literals.get("LDM_POLICY_DIAGNOSTICS")
        resolved_diag_host: Path | None = None
        if diagnostics_host_path is not None and (
            raw_diag is not None or diagnostics_container_path is not None
        ):
            resolved_diag_host = _abspath(diagnostics_host_path)
        elif raw_diag is not None:
            resolved_diag_host = _abspath(mapper.map_path(raw_diag))
        elif diagnostics_container_path is not None and diag_sha is not None:
            resolved_diag_host = _abspath(mapper.map_path(diagnostics_container_path))

        managed_keys = {
            "LDM_POLICY_ROOT",
            "LDM_POLICY_WORKSPACE",
            "LDM_POLICY_DIAGNOSTICS",
            "LDM_POLICY_DIAGNOSTICS_SHA256",
            "LDM_POLICY_RUNNER",
            "LDM_POLICY_PYTHON",
        }
        base_pythonpath = os.environ.get("PYTHONPATH", "")
        extra_env = {
            name: mapper.map_env_value(name, value, base_pythonpath=base_pythonpath)
            for name, value in env_literals.items()
            if name not in managed_keys
        }
        return self.policy_mcp_server(
            artifact_root,
            profile_id=profile_id,
            diagnostics_host_path=resolved_diag_host,
            diagnostics_sha256=diag_sha if resolved_diag_host is not None else None,
            draft_execution_enabled=draft_execution_enabled,
            extra_env=extra_env or None,
            tools=server.tools,
        )


def _extract_policy_profile_id(workspace: str) -> str:
    if workspace:
        parts = PurePosixPath(workspace).parts
        if len(parts) >= 3 and parts[-1] == "workspace" and parts[-3] == "sessions":
            return parts[-2]
    return "policy_architect"


def _parse_node_version(raw: str) -> tuple[int, int, int] | None:
    match = _NODE_VERSION_RE.search(raw.strip())
    if match is None:
        return None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def _resolve_which(binary: str, env: Mapping[str, str]) -> str | None:
    expanded = os.path.expanduser(binary)
    if "PATH" in env:
        return shutil.which(expanded, path=env["PATH"])
    return shutil.which(expanded)


class HarnessRuntime:
    """Unified factory for Pi sidecars, remote tool hosts, policy executors, and preflight."""

    def __init__(
        self,
        config: HarnessRuntimeConfig,
        *,
        transport: SidecarTransport | None = None,
        provider: SandboxProvider | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.config = config
        self._injected_provider = provider
        self._env: dict[str, str] | None = dict(env) if env is not None else None
        if transport is not None:
            self.transport: SidecarTransport = transport
        elif config.sidecar.transport == "process":
            self.transport = ProcessSidecarTransport(
                harness_dir=config.sidecar.harness_dir,
                node=config.sidecar.node,
            )
        else:
            self.transport = DockerSidecarTransport(
                image=config.sidecar.image,
                docker_host=config.sidecar.docker_host,
                container_user=config.sidecar.container_user,
                kvm=(config.mode != "remote_sandbox"),
            )

    @classmethod
    def from_args(
        cls,
        args: Any = None,
        *,
        yaml_sandbox: Mapping[str, Any] | str | Path | HarnessRuntimeConfig | None = None,
        env: Mapping[str, str] | None = None,
    ) -> HarnessRuntime:
        environ = os.environ if env is None else env
        cli_source = _normalize_optional_source(
            _extract_arg(args, "harness_runtime_config", "harness-runtime-config")
        )
        yaml_source = _normalize_optional_source(yaml_sandbox)
        if yaml_source is None:
            yaml_source = _normalize_optional_source(environ.get(YAML_SANDBOX_ENV))
        env_source = _normalize_optional_source(environ.get(RUNTIME_CONFIG_ENV))

        if cli_source is not None:
            config = _load_config_source(cli_source)
        elif yaml_source is not None:
            config = _load_config_source(yaml_source)
        elif env_source is not None:
            config = _load_config_source(env_source)
        else:
            config = default_local_runtime_config()

        cli_transport = _normalize_optional_source(
            _extract_arg(args, "harness_sidecar_transport", "harness-sidecar-transport")
        )
        if cli_transport is not None:
            if cli_transport not in {"docker", "process"}:
                raise ValueError(
                    f"harness_sidecar_transport must be 'docker' or 'process', got {cli_transport!r}"
                )
            config = replace(config, sidecar=replace(config.sidecar, transport=cli_transport))

        cli_image = _normalize_optional_source(
            _extract_arg(args, "harness_sidecar_image", "harness-sidecar-image")
        )
        if cli_image is not None:
            config = replace(config, sidecar=replace(config.sidecar, image=str(cli_image)))

        return cls(config, env=env)

    @property
    def is_remote_sandbox(self) -> bool:
        return self.config.mode == "remote_sandbox"

    def _effective_layout(self) -> dict[str, Any]:
        if self.config.sandbox.layout is not None:
            return dict(self.config.sandbox.layout)
        provider_cfg = self.config.sandbox.providers[self.config.sandbox.provider]
        return default_layout_for_provider(provider_cfg)

    def _remote_environment(self, task_id: str) -> dict[str, Any]:
        return {
            "provider": self.config.sandbox.provider,
            "profile": self.config.sandbox.profile,
            "image": resolve_image(task_id, self.config),
            "layout": self._effective_layout(),
            "transport": self.transport.kind,
        }

    def _resolve_ledger_path(self, base_dir: Path | None) -> Path | None:
        raw_ledger = self.config.sandbox.ledger
        if raw_ledger == "":
            return None
        if raw_ledger is None:
            return (_abspath(base_dir) / "sandbox_ledger.jsonl") if base_dir is not None else None
        expanded = raw_ledger.replace("{repo_root}", str(_default_repo_root()))
        if base_dir is not None:
            base_text = str(_abspath(base_dir))
            expanded = expanded.replace("{run_dir}", base_text).replace(
                "{artifact_root}", base_text
            )
        if "{" in expanded or "}" in expanded:
            return None
        candidate = Path(expanded).expanduser()
        if candidate.is_absolute():
            return _abspath(candidate)
        if base_dir is not None:
            return _abspath(_abspath(base_dir) / candidate)
        return _abspath(candidate)

    def _build_sandbox_provider(self, *, base_dir: Path | None, owner: str) -> SandboxProvider:
        if self._injected_provider is not None:
            return self._injected_provider
        ledger_path = self._resolve_ledger_path(base_dir)
        cfg = self.config
        if ledger_path is None and cfg.sandbox.ledger:
            # Template ledger (e.g. "{run_dir}/sandbox_ledger.jsonl") cannot be expanded without
            # base_dir; skip ledger wrapping instead of raising on the template placeholder.
            cfg = replace(cfg, sandbox=replace(cfg.sandbox, ledger=""))
        return build_provider(
            cfg.sandbox.provider,
            cfg,
            ledger_path=ledger_path,
            owner=owner,
        )

    def _transport_for_client(
        self,
        *,
        sidecar_image: str | None,
        docker_host: str,
        container_user: str | None,
    ) -> SidecarTransport:
        if isinstance(self.transport, DockerSidecarTransport):
            effective_image = (
                sidecar_image
                if sidecar_image is not None and sidecar_image.strip()
                else self.transport.image
            )
            effective_docker_host = docker_host or self.transport.docker_host
            effective_user = (
                container_user if container_user is not None else self.transport.container_user
            )
            return DockerSidecarTransport(
                image=effective_image,
                docker_host=effective_docker_host,
                container_user=effective_user,
                kvm=self.transport.kvm,
            )
        return self.transport

    def remap_config(
        self,
        config: PiHarnessConfig,
        *,
        artifact_root: Path,
        mounts: Sequence[tuple[Path, str, bool]],
        diagnostics_host_path: Path | None = None,
        diagnostics_container_path: str | None = None,
        _task_id_override: str | None = None,
    ) -> PiHarnessConfig:
        if not self.is_remote_sandbox and self.transport.kind == "docker":
            return config

        updates: dict[str, Any] = {}
        if isinstance(self.transport, ProcessSidecarTransport):
            host_root = _abspath(artifact_root)
            extra_files: dict[str, Path] = {}
            if diagnostics_host_path is not None and diagnostics_container_path is not None:
                extra_files[diagnostics_container_path] = _abspath(diagnostics_host_path)
            mapper = _MountPathMapper(host_root, mounts, extra_file_mounts=extra_files)
            updates["artifact_root"] = host_root
            updates["profiles"] = tuple(
                HarnessProfile(
                    profile_id=profile.profile_id,
                    agents_path=Path(mapper.map_path(str(profile.agents_path))),
                    skill_dirs=tuple(
                        Path(mapper.map_path(str(skill_dir)))
                        for skill_dir in profile.skill_dirs
                    ),
                    agents_sha256=profile.agents_sha256,
                    skill_dir_sha256=profile.skill_dir_sha256,
                )
                for profile in config.profiles
            )
            updates["tool_extensions"] = tuple(
                HarnessToolExtension(
                    path=Path(mapper.map_path(str(ext.path))),
                    sha256=ext.sha256,
                    tool_names=ext.tool_names,
                )
                for ext in config.tool_extensions
            )
            updates["mcp_servers"] = tuple(
                self.transport.remap_mcp_server(
                    server,
                    artifact_root=host_root,
                    mapper=mapper,
                    diagnostics_host_path=diagnostics_host_path,
                    diagnostics_container_path=diagnostics_container_path,
                )
                for server in config.mcp_servers
            )

        if self.is_remote_sandbox:
            target_task = _task_id_override or config.task_id
            updates["guest_runtime"] = None
            updates["tool_backend"] = "remote"
            updates["remote_environment"] = self._remote_environment(target_task)

        return replace(config, **updates) if updates else config

    def build_client(
        self,
        *,
        task_id: str,
        artifact_root: Path,
        config: PiHarnessConfig,
        api_key: str,
        mounts: Sequence[tuple[Path, str, bool]] = (),
        environment: Mapping[str, str] | Sequence[tuple[str, str]] = (),
        named_secrets: Mapping[str, str] | None = None,
        response_timeout_seconds: float = 2100.0,
        cache_root: Path | None = None,
        sidecar_image: str | None = None,
        docker_host: str = "",
        container_user: str | None = None,
        sandbox_mounts: Mapping[str, Path] | Sequence[tuple[str, Path]] = (),
        client_cls: type[HarnessClient] = HarnessClient,
    ) -> HarnessClient:
        env_mapping = dict(environment) if environment else {}
        transport = self._transport_for_client(
            sidecar_image=sidecar_image,
            docker_host=docker_host,
            container_user=container_user,
        )
        command = transport.command(
            artifact_root,
            mounts=mounts,
            environment=env_mapping,
            cache_root=cache_root,
        )
        effective_config = self.remap_config(
            config,
            artifact_root=artifact_root,
            mounts=mounts,
            _task_id_override=task_id,
        )

        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "config": effective_config,
            "response_timeout_seconds": response_timeout_seconds,
        }
        if named_secrets is not None:
            client_kwargs["named_secrets"] = named_secrets

        if self.is_remote_sandbox:
            profile_cfg = resolve_profile(self.config.sandbox.profile, self.config)
            image = resolve_image(task_id, self.config)
            layout = self._effective_layout()
            owner = f"{task_id}:{config.campaign_id}"
            provider = self._build_sandbox_provider(base_dir=artifact_root, owner=owner)

            def spec_for(profile_id: str) -> SandboxSpec:
                return SandboxSpec(
                    image=image,
                    cpu=profile_cfg["cpu"],
                    memory=profile_cfg["memory"],
                    gpu=profile_cfg["gpu"],
                    gpu_mem=profile_cfg["gpu_mem"],
                    gpu_type=profile_cfg["gpu_type"],
                    max_life_min=profile_cfg["max_life_min"],
                    ready_timeout_sec=profile_cfg["ready_timeout_sec"],
                    shared_workspace=profile_cfg["shared_workspace"],
                    key=f"tool-{task_id}-{profile_id}-{uuid.uuid4().hex[:12]}",
                )

            tool_host = RemoteToolHost(
                provider,
                spec_for,
                layout,
                artifact_root=_abspath(artifact_root),
                mounts=dict(sandbox_mounts) if sandbox_mounts else (),
                owner=owner,
            )
            client_kwargs["tool_handler"] = tool_host
            client_kwargs["on_close"] = tool_host.close

        return client_cls(command, **client_kwargs)

    def build_policy_executor(
        self,
        *,
        task_id: str,
        image: str,
        docker_host: str = "",
        container_user: str = "",
        timeout_seconds: int | None = None,
        ledger_root: Path | None = None,
        docker_executor_cls: type[DockerPolicyExecutor] = DockerPolicyExecutor,
    ) -> PolicyExecutor:
        if self.config.policy_executor.backend == "sandbox":
            provider_name = self.config.sandbox.provider
            provider_images = self.config.sandbox.images.get(provider_name, {})
            if "policy_runner" in provider_images:
                resolved_image = resolve_image("policy_runner", self.config)
            else:
                resolved_image = resolve_image(task_id, self.config)
            profile_name = self.config.sandbox.policy_profile or self.config.sandbox.profile
            profile_cfg = resolve_profile(profile_name, self.config)
            spec = SandboxSpec(
                image=resolved_image,
                cpu=profile_cfg["cpu"],
                memory=profile_cfg["memory"],
                gpu=profile_cfg["gpu"],
                gpu_mem=profile_cfg["gpu_mem"],
                gpu_type=profile_cfg["gpu_type"],
                max_life_min=profile_cfg["max_life_min"],
                ready_timeout_sec=profile_cfg["ready_timeout_sec"],
                shared_workspace=profile_cfg["shared_workspace"],
            )
            layout = self._effective_layout()
            provider = self._build_sandbox_provider(
                base_dir=ledger_root,
                owner=f"{task_id}:policy",
            )
            effective_timeout = (
                timeout_seconds
                if timeout_seconds is not None
                else self.config.policy_executor.timeout_seconds
            )
            runner_script = (
                self.transport.harness_dir / "policy_runner.py"
                if isinstance(self.transport, ProcessSidecarTransport)
                else None
            )
            return SandboxPolicyExecutor(
                provider=provider,
                spec=spec,
                layout=layout,
                runner_script=runner_script,
                timeout_seconds=effective_timeout,
            )

        effective_timeout = timeout_seconds
        if effective_timeout is None and self.config.policy_executor.timeout_seconds != 10:
            effective_timeout = self.config.policy_executor.timeout_seconds
        if effective_timeout is None:
            return docker_executor_cls(image, docker_host, container_user)
        return docker_executor_cls(image, docker_host, container_user, effective_timeout)

    def check_dependencies(
        self,
        task: str,
        env: Mapping[str, str] | None = None,
    ) -> list[DependencyCheck]:
        effective_env = (
            dict(env)
            if env is not None
            else (dict(self._env) if self._env is not None else dict(os.environ))
        )
        checks: list[DependencyCheck] = []
        checked_docker = False

        if self.config.sidecar.transport == "process":
            checks.extend(self._check_process_sidecar_dependencies(task, effective_env))
        else:
            checked_docker = True
            docker_bin = _resolve_which("docker", effective_env)
            if docker_bin:
                checks.append(
                    ok(task, "harness_docker", "Docker CLI is available.", docker_bin)
                )
            else:
                checks.append(
                    fail(
                        task,
                        "harness_docker",
                        "Docker CLI is required for Docker sidecar transport.",
                    )
                )
            if not self.is_remote_sandbox and not self.config.sidecar.docker_host:
                if Path("/dev/kvm").exists():
                    checks.append(
                        ok(
                            task,
                            "harness_kvm",
                            "/dev/kvm is available for local Gondolin microVMs.",
                            "/dev/kvm",
                        )
                    )
                else:
                    checks.append(
                        warn(
                            task,
                            "harness_kvm",
                            "/dev/kvm was not detected; local Gondolin microVMs require KVM on Linux.",
                            "/dev/kvm",
                        )
                    )

        if self.is_remote_sandbox or self.config.policy_executor.backend == "sandbox":
            provider_cfg = self.config.sandbox.providers[self.config.sandbox.provider]
            provider_type = provider_cfg.get("type")
            if provider_type == "delta_cli":
                cli_bin = str(provider_cfg.get("cli_bin", "delta-cli"))
                resolved_cli = _resolve_which(cli_bin, effective_env)
                if resolved_cli:
                    checks.append(
                        ok(task, "sandbox_delta_cli", "Delta CLI is available.", resolved_cli)
                    )
                else:
                    checks.append(
                        fail(
                            task,
                            "sandbox_delta_cli",
                            f"Delta CLI executable not found: {cli_bin}.",
                        )
                    )
            elif provider_type == "docker":
                checked_docker = True
                docker_bin_name = str(provider_cfg.get("docker_bin", "docker"))
                resolved_docker = _resolve_which(docker_bin_name, effective_env)
                if resolved_docker:
                    checks.append(
                        ok(
                            task,
                            "sandbox_docker",
                            "Docker CLI is available for sandbox provider.",
                            resolved_docker,
                        )
                    )
                else:
                    checks.append(
                        fail(
                            task,
                            "sandbox_docker",
                            f"Docker CLI executable not found: {docker_bin_name}.",
                        )
                    )

        if self.config.policy_executor.backend == "docker" and not checked_docker:
            docker_bin = _resolve_which("docker", effective_env)
            if docker_bin:
                checks.append(
                    ok(
                        task,
                        "policy_docker",
                        "Docker CLI is available for policy execution.",
                        docker_bin,
                    )
                )
            else:
                checks.append(
                    fail(
                        task,
                        "policy_docker",
                        "Docker CLI is required when policy_executor.backend is 'docker'.",
                    )
                )

        return checks

    def _check_process_sidecar_dependencies(
        self,
        task: str,
        effective_env: Mapping[str, str],
    ) -> list[DependencyCheck]:
        checks: list[DependencyCheck] = []
        node_bin = (
            self.transport.node
            if isinstance(self.transport, ProcessSidecarTransport)
            else os.path.expanduser(self.config.sidecar.node)
        )
        resolved_node = _resolve_which(node_bin, effective_env)
        if not resolved_node:
            checks.append(
                fail(
                    task,
                    "harness_node",
                    f"Node.js >= 22.15 is required for process sidecar transport (not found: {node_bin}).",
                )
            )
        else:
            subproc_env = (
                dict(effective_env)
                if "PATH" in effective_env
                else {**os.environ, **effective_env}
            )
            try:
                proc = subprocess.run(
                    [resolved_node, "--version"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                    env=subproc_env,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                checks.append(
                    fail(
                        task,
                        "harness_node",
                        f"Failed to query Node.js version: {exc}",
                        resolved_node,
                    )
                )
            else:
                version = _parse_node_version(proc.stdout) if proc.returncode == 0 else None
                if version is None:
                    checks.append(
                        fail(
                            task,
                            "harness_node",
                            "Could not parse Node.js version output.",
                            resolved_node,
                        )
                    )
                elif version < _MIN_NODE_VERSION:
                    checks.append(
                        fail(
                            task,
                            "harness_node",
                            (
                                "Node.js >= 22.15 is required for process sidecar transport; "
                                f"found v{version[0]}.{version[1]}.{version[2]}."
                            ),
                            resolved_node,
                        )
                    )
                else:
                    checks.append(
                        ok(
                            task,
                            "harness_node",
                            f"Node.js v{version[0]}.{version[1]}.{version[2]} is available.",
                            resolved_node,
                        )
                    )

        harness_dir = (
            self.transport.harness_dir
            if isinstance(self.transport, ProcessSidecarTransport)
            else _expand_harness_dir(self.config.sidecar.harness_dir)
        )
        main_js = harness_dir / "dist" / "main.js"
        if main_js.is_file():
            checks.append(
                ok(
                    task,
                    "harness_sidecar_bundle",
                    "Pi sidecar bundle is built.",
                    str(main_js),
                )
            )
        else:
            checks.append(
                fail(
                    task,
                    "harness_sidecar_bundle",
                    "Pi sidecar dist/main.js is missing; run: npm --prefix harnesses/pi ci && npm --prefix harnesses/pi run build",
                    str(main_js),
                )
            )
        return checks


__all__ = [
    "RUNTIME_CONFIG_ENV",
    "YAML_SANDBOX_ENV",
    "DockerSidecarTransport",
    "HarnessRuntime",
    "ProcessSidecarTransport",
    "SidecarTransport",
    "add_runtime_cli_args",
]
