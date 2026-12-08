"""Generic sandbox execution primitives for local Docker and cloud providers."""

from __future__ import annotations

from .base import (
    ExecResult,
    SandboxCreateError,
    SandboxError,
    SandboxGone,
    SandboxProvider,
    SandboxSpec,
    SandboxTransferError,
    SandboxUnknownState,
    cleanup,
    install_cleanup,
    register,
    reset_cleanup,
    unregister,
)
from .config import (
    HarnessRuntimeConfig,
    PolicyExecutorConfig,
    SandboxConfig,
    SidecarConfig,
    build_provider,
    default_layout_for_provider,
    default_local_runtime_config,
    load_runtime_config,
    resolve_image,
    resolve_profile,
)
from .delta import DeltaCliSandbox
from .docker import DockerSandbox
from .fake import FakeSandboxProvider
from .layout import TaskLayout, agent_command, apply, capture_env, put_resource
from .ledger import LedgerProvider, append, reap
from .transfer import get_tree, platform_exclude_dirs, put_tree

__all__ = [
    "DeltaCliSandbox",
    "DockerSandbox",
    "ExecResult",
    "FakeSandboxProvider",
    "HarnessRuntimeConfig",
    "LedgerProvider",
    "PolicyExecutorConfig",
    "SandboxConfig",
    "SandboxCreateError",
    "SandboxError",
    "SandboxGone",
    "SandboxProvider",
    "SandboxSpec",
    "SandboxTransferError",
    "SandboxUnknownState",
    "SidecarConfig",
    "TaskLayout",
    "agent_command",
    "append",
    "apply",
    "build_provider",
    "capture_env",
    "cleanup",
    "default_layout_for_provider",
    "default_local_runtime_config",
    "get_tree",
    "install_cleanup",
    "load_runtime_config",
    "platform_exclude_dirs",
    "put_resource",
    "put_tree",
    "reap",
    "register",
    "reset_cleanup",
    "resolve_image",
    "resolve_profile",
    "unregister",
]
