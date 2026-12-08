"""Pi-specific provider, tools, guest runtime, and policy MCP configuration."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

from ldm_tts.harness.pi_guest import PiGuestRuntime, load_pi_guest_runtime
from ldm_tts.harness.protocol import (
    HarnessMcpServer,
    HarnessMcpValue,
    HarnessNetworkPolicy,
    HarnessPoolConfig,
    HarnessToolExtension,
    canonical_sha256,
)

DEFAULT_NETWORK_TOOL_BUDGETS = (
    "web_search=8",
    "web_fetch=16",
    "resolve-library-id=4",
    "query-docs=8",
)


@dataclass(frozen=True)
class PiForkSource:
    """Immutable session/workspace snapshot with a measured-history cursor."""

    session_sha256: str
    workspace_sha256: str
    history_cursor: int

    def __post_init__(self) -> None:
        if any(re.fullmatch(r"[0-9a-f]{64}", value) is None for value in (
            self.session_sha256, self.workspace_sha256,
        )) or type(self.history_cursor) is not int or self.history_cursor < 0:
            raise ValueError("fork source requires SHA-256 digests and a non-negative cursor")

    def to_dict(self) -> dict[str, Any]:
        return {"sessionSha256": self.session_sha256,
                "workspaceSha256": self.workspace_sha256,
                "historyCursor": self.history_cursor}


@dataclass(frozen=True)
class PiHarnessConfig(HarnessPoolConfig):
    base_url: str
    model: str
    guest_runtime: PiGuestRuntime | None = None
    tool_extensions: tuple[HarnessToolExtension, ...] = ()
    mcp_servers: tuple[HarnessMcpServer, ...] = ()
    api: str = "openai-responses"
    pi_model: dict[str, Any] | None = None
    thinking: str = "off"
    network_policy: HarnessNetworkPolicy = field(default_factory=HarnessNetworkPolicy)
    context7_enabled: bool = True
    provider_request_body: dict[str, Any] = field(default_factory=dict)
    force_first_tool_call: bool = True
    sol_pi: dict[str, Any] | None = None
    fork_sources: dict[str, PiForkSource] = field(default_factory=dict)
    alignment: dict[str, Any] | None = None
    tool_backend: str = "gondolin"
    remote_environment: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.api.strip():
            raise ValueError("harness api is required")
        if self.provider_request_body and self.api != "openai-responses":
            raise ValueError("provider_request_body requires openai-responses")
        if not self.base_url.strip() or not self.model.strip():
            raise ValueError("harness base_url and model are required")
        if self.tool_backend not in {"gondolin", "remote"}:
            raise ValueError(f"unsupported harness tool_backend: {self.tool_backend!r}")
        if self.tool_backend == "gondolin":
            if self.guest_runtime is None:
                raise ValueError("guest_runtime is required when tool_backend is 'gondolin'")
            if self.remote_environment is not None:
                raise ValueError("remote_environment is only supported when tool_backend is 'remote'")
        else:
            if self.guest_runtime is not None:
                raise ValueError("guest_runtime must be None when tool_backend is 'remote'")
            if self.sol_pi is not None:
                raise ValueError("remote tool_backend does not support sol_pi")
            if self.remote_environment is not None and not isinstance(self.remote_environment, dict):
                raise ValueError("remote_environment must be a dict")
        super().__post_init__()
        if self.fork_sources:
            if self.sol_pi is not None:
                raise ValueError("forks cannot combine with SoL-Pi external state")
            if set(self.fork_sources) != {p.profile_id for p in self.profiles}:
                raise ValueError("fork_sources must specify exactly the pool profiles")
        tool_names = [name for extension in self.tool_extensions for name in extension.tool_names]
        if len(set(tool_names)) != len(tool_names):
            raise ValueError("harness tool names must be unique across extensions")
        server_ids = [server.server_id for server in self.mcp_servers]
        if len(set(server_ids)) != len(server_ids):
            raise ValueError("harness MCP server IDs must be unique")
        mcp_tool_names = [
            f"mcp__{server.server_id}__{name}"
            for server in self.mcp_servers
            for name in server.tools
        ]
        if len(set(mcp_tool_names)) != len(mcp_tool_names):
            raise ValueError("harness MCP tool names must be unique")
        if set(tool_names) & set(mcp_tool_names):
            raise ValueError("harness task and MCP tool names must not conflict")
        builtin_tools = (self.alignment or {}).get("builtinTools") or ()
        ordinary_tools = {
            "read", "write", "bash", "web_search", "web_fetch",
            *(["edit"] if "edit" in builtin_tools else []),
            *tool_names, *mcp_tool_names,
        }
        if self.context7_enabled:
            ordinary_tools.update(("resolve-library-id", "query-docs"))
        if self.sol_pi is not None:
            if self.sol_pi.get("actionFusion"):
                ordinary_tools.add("edit")
            if self.sol_pi.get("observationPack"):
                ordinary_tools.add("obs_recall")
            if self.sol_pi.get("onlineContextCompact"):
                ordinary_tools.add("update_plan")
        if self.submission_contract.tool_name in ordinary_tools:
            raise ValueError("harness terminal tool conflicts with another available tool")
        unknown_budgets = set(self.limits.tool_call_budgets) - ordinary_tools
        if unknown_budgets:
            raise ValueError(
                "harness tool budgets reference unavailable tools: "
                + ", ".join(sorted(unknown_budgets))
            )
        if self.thinking not in {"off", "minimal", "low", "medium", "high", "xhigh", "max"}:
            raise ValueError("unsupported harness thinking level")
        if type(self.force_first_tool_call) is not bool:
            raise ValueError("force_first_tool_call must be boolean")

    def bootstrap_secrets(self) -> dict[str, str]:
        if self.alignment is not None and "builtinTools" in self.alignment:
            return {}
        if all(self.limits.tool_call_budgets.get(name) == 0
               for name in ("web_search", "web_fetch")):
            return {}
        key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not key:
            raise ValueError("DEEPSEEK_API_KEY is required for Pi Search and Fetch")
        return {"DEEPSEEK_API_KEY": key}

    def initialize_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            **super().initialize_payload(),
            "baseUrl": self.base_url,
            "api": self.api,
            **({"wireApi": "responses"} if self.api == "openai-responses" else {}),
            **({"piModel": self.pi_model} if self.pi_model is not None else {}),
            "model": self.model,
            "thinking": self.thinking,
        }
        if self.tool_backend == "gondolin":
            assert self.guest_runtime is not None
            payload["guestRuntime"] = self.guest_runtime.to_dict()
        else:
            payload["toolBackend"] = "remote"
            if self.remote_environment is not None:
                payload["remoteEnvironment"] = dict(self.remote_environment)
        payload.update({
            "toolExtensions": [extension.to_dict() for extension in self.tool_extensions],
            "mcpServers": [server.to_dict() for server in self.mcp_servers],
            "networkPolicy": self.network_policy.to_dict(),
            "context7Enabled": self.context7_enabled,
            **({"providerRequestBody": self.provider_request_body} if self.provider_request_body else {}),
            **({"forceFirstToolCall": False} if not self.force_first_tool_call else {}),
            **({"solPi": self.sol_pi} if self.sol_pi is not None else {}),
            **({"forkSources": {k: v.to_dict() for k, v in self.fork_sources.items()}} if self.fork_sources else {}),
            **({"alignment": self.alignment} if self.alignment is not None else {}),
        })
        return payload


def policy_mcp_server(
    artifact_root: str = "/artifacts",
    profile_id: str = "policy_architect",
    *,
    diagnostics_path: str | None = None,
    diagnostics_sha256: str | None = None,
    draft_execution_enabled: bool = True,
    script_path: str = "/app/dist/policy-mcp.js",
    extra_env: Mapping[str, str] | None = None,
    node_bin: str = "node",
    extra_args: Sequence[str] = (),
) -> HarnessMcpServer:
    root = PurePosixPath(artifact_root)
    if not root.is_absolute():
        raise ValueError("built-in policy MCP artifact root must be absolute")
    if not node_bin or not node_bin.strip():
        raise ValueError("built-in policy MCP node_bin must not be empty")
    if not script_path or not PurePosixPath(script_path).is_absolute():
        raise ValueError("built-in policy MCP script_path must be absolute")
    workspace = root / "sessions" / profile_id / "workspace"
    fields: dict[str, Any] = {
        "server_id": "ldm_policy",
        "transport": "stdio",
        "tools": ["inspect_policy_contract", "validate_policy_draft",
                  *(["evaluate_policy_draft"] if draft_execution_enabled else [])],
        "command": node_bin,
        "args": [*extra_args, script_path, "stdio"],
        "env": {
            "LDM_POLICY_ROOT": str(root),
            "LDM_POLICY_WORKSPACE": str(workspace),
        },
    }
    if (diagnostics_path is None) != (diagnostics_sha256 is None):
        raise ValueError("task diagnostics require a path and SHA-256 digest")
    if diagnostics_path is not None:
        assert diagnostics_sha256 is not None
        if not PurePosixPath(diagnostics_path).is_absolute() or (
            len(diagnostics_sha256) != 64
            or any(char not in "0123456789abcdef" for char in diagnostics_sha256)
        ):
            raise ValueError("task diagnostics require an absolute path and SHA-256 digest")
        fields["env"]["LDM_POLICY_DIAGNOSTICS"] = diagnostics_path
        fields["env"]["LDM_POLICY_DIAGNOSTICS_SHA256"] = diagnostics_sha256
    if extra_env is not None:
        for name, value in extra_env.items():
            if not isinstance(name, str) or not name or not isinstance(value, str):
                raise ValueError("built-in policy MCP extra_env requires non-empty string keys and string values")
            fields["env"][name] = value
    return HarnessMcpServer(
        server_id=fields["server_id"],
        transport=fields["transport"],
        tools=tuple(fields["tools"]),
        config_sha256=canonical_sha256(fields),
        command=fields["command"],
        args=tuple(fields["args"]),
        env=tuple(
            (name, HarnessMcpValue(value=value))
            for name, value in sorted(fields["env"].items())
        ),
    )


__all__ = [
    "DEFAULT_NETWORK_TOOL_BUDGETS",
    "PiForkSource",
    "PiGuestRuntime",
    "PiHarnessConfig",
    "load_pi_guest_runtime",
    "policy_mcp_server",
]
