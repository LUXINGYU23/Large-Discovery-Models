"""Runtime and sandbox configuration schema, validation, and factories."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .base import SandboxProvider
from .delta import DeltaCliSandbox
from .docker import DockerSandbox
from .ledger import LedgerProvider

_TOP_LEVEL_KEYS = frozenset({"mode", "sidecar", "sandbox", "policy_executor"})
_SIDECAR_KEYS = frozenset({"transport", "harness_dir", "node", "image", "docker_host", "container_user"})
_POLICY_EXECUTOR_KEYS = frozenset({"backend", "timeout_seconds"})
_SANDBOX_KEYS = frozenset(
    {"provider", "profile", "policy_profile", "ledger", "providers", "profiles", "images", "layout"}
)
_DELTA_PROVIDER_KEYS = frozenset({"type", "cli_bin", "bypass_proxy", "no_proxy"})
_DOCKER_PROVIDER_KEYS = frozenset({"type", "docker_bin", "docker_host", "caps"})
_PROFILE_KEYS = frozenset(
    {"cpu", "memory", "gpu", "gpu_mem", "gpu_type", "max_life_min", "ready_timeout_sec", "shared_workspace"}
)
_LAYOUT_KEYS = frozenset({"user", "readonly", "egress", "hide_platform_dirs"})


def _freeze_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_value(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(v) for v in value)
    return value


def _check_keys(data: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    unknown = sorted(str(k) for k in data if k not in allowed)
    if unknown:
        raise ValueError(f"unknown key(s) in {context}: {', '.join(unknown)}")


def _require_pos_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _require_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")  # noqa: TRY004
    return value


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")  # noqa: TRY004
    return value


def _require_nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _as_str_tuple(value: Any, name: str, *, allow_single_str: bool = False) -> tuple[str, ...]:
    if value is None:
        return ()
    if allow_single_str and isinstance(value, str):
        return (value,) if value else ()
    if isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value):
        return tuple(value)
    raise ValueError(f"{name} must be a list of strings")


@dataclass(frozen=True)
class SidecarConfig:
    transport: str = "docker"
    harness_dir: str | None = None
    node: str = "node"
    image: str = "ldm-pi-harness:latest"
    docker_host: str = ""
    container_user: str | None = None


@dataclass(frozen=True)
class PolicyExecutorConfig:
    backend: str = "docker"
    timeout_seconds: int = 10


@dataclass(frozen=True)
class SandboxConfig:
    provider: str = ""
    profile: str = ""
    policy_profile: str | None = None
    ledger: str | None = None
    providers: Mapping[str, Mapping[str, Any]] = field(default_factory=lambda: MappingProxyType({}))
    profiles: Mapping[str, Mapping[str, Any]] = field(default_factory=lambda: MappingProxyType({}))
    images: Mapping[str, Mapping[str, str]] = field(default_factory=lambda: MappingProxyType({}))
    layout: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class HarnessRuntimeConfig:
    mode: str = "local_gondolin"
    sidecar: SidecarConfig = field(default_factory=SidecarConfig)
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    policy_executor: PolicyExecutorConfig = field(default_factory=PolicyExecutorConfig)


def default_local_runtime_config() -> HarnessRuntimeConfig:
    return HarnessRuntimeConfig(
        mode="local_gondolin",
        sidecar=SidecarConfig(transport="docker"),
        sandbox=SandboxConfig(),
        policy_executor=PolicyExecutorConfig(backend="docker", timeout_seconds=10),
    )


def default_layout_for_provider(provider_cfg: Mapping[str, Any]) -> dict[str, Any]:
    cfg = _require_mapping(provider_cfg, "provider_cfg")
    kind = cfg.get("type")
    if kind == "delta_cli":
        return {
            "user": "ldmagent",
            "readonly": "permissions",
            "egress": "open",
            "hide_platform_dirs": False,
        }
    if kind == "docker":
        caps = set(_as_str_tuple(cfg.get("caps"), "provider.caps"))
        return {
            "user": "ldmagent",
            "readonly": "bind_mount" if "SYS_ADMIN" in caps else "permissions",
            "egress": "open",
            "hide_platform_dirs": False,
        }
    raise ValueError(f"unknown sandbox provider type: {kind!r}")


def _load_raw_config(path_or_mapping: Path | str | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(path_or_mapping, Mapping):
        return path_or_mapping
    cfg_path = Path(path_or_mapping).expanduser()
    if not cfg_path.is_file():
        raise ValueError(f"runtime config file not found: {cfg_path}")
    suffix = cfg_path.suffix.lower()
    text = cfg_path.read_text(encoding="utf-8")
    if suffix == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON in runtime config {cfg_path}: {exc}") from exc
    elif suffix in {".yaml", ".yml"}:
        import yaml

        try:
            data = yaml.safe_load(text)
        except Exception as exc:
            raise ValueError(f"invalid YAML in runtime config {cfg_path}: {exc}") from exc
    else:
        raise ValueError(
            f"unsupported runtime config extension {suffix!r} for {cfg_path}; use .yaml, .yml, or .json"
        )
    return _require_mapping(data, f"runtime config {cfg_path}")


def _parse_sidecar(raw: Any, mode: str) -> SidecarConfig:
    mapping = _require_mapping({} if raw is None else raw, "sidecar")
    _check_keys(mapping, _SIDECAR_KEYS, "sidecar")
    default_transport = "process" if mode == "remote_sandbox" else "docker"
    transport = mapping.get("transport", default_transport)
    if transport not in {"docker", "process"}:
        raise ValueError(f"sidecar.transport must be 'docker' or 'process', got {transport!r}")
    harness_dir = mapping.get("harness_dir")
    if harness_dir is not None:
        harness_dir = _require_nonempty_str(harness_dir, "sidecar.harness_dir")
    node = _require_nonempty_str(mapping.get("node", "node"), "sidecar.node")
    image = _require_nonempty_str(mapping.get("image", "ldm-pi-harness:latest"), "sidecar.image")
    raw_docker_host = mapping.get("docker_host", "")
    if raw_docker_host is None:
        docker_host = ""
    elif isinstance(raw_docker_host, str):
        docker_host = raw_docker_host
    else:
        raise ValueError("sidecar.docker_host must be a string")
    container_user = mapping.get("container_user")
    if container_user is not None and not isinstance(container_user, str):
        raise ValueError("sidecar.container_user must be a string or null")
    return SidecarConfig(
        transport=transport,
        harness_dir=harness_dir,
        node=node,
        image=image,
        docker_host=docker_host,
        container_user=container_user,
    )


def _parse_policy_executor(raw: Any, mode: str) -> PolicyExecutorConfig:
    mapping = _require_mapping({} if raw is None else raw, "policy_executor")
    _check_keys(mapping, _POLICY_EXECUTOR_KEYS, "policy_executor")
    default_backend = "sandbox" if mode == "remote_sandbox" else "docker"
    backend = mapping.get("backend", default_backend)
    if backend not in {"docker", "sandbox"}:
        raise ValueError(f"policy_executor.backend must be 'docker' or 'sandbox', got {backend!r}")
    default_timeout = 30 if backend == "sandbox" else 10
    timeout_seconds = _require_pos_int(
        mapping.get("timeout_seconds", default_timeout),
        "policy_executor.timeout_seconds",
    )
    return PolicyExecutorConfig(backend=backend, timeout_seconds=timeout_seconds)


def _parse_providers(raw: Any) -> dict[str, dict[str, Any]]:
    if raw is None:
        return {}
    mapping = _require_mapping(raw, "sandbox.providers")
    parsed: dict[str, dict[str, Any]] = {}
    for name, raw_cfg in mapping.items():
        pname = _require_nonempty_str(name, "sandbox.providers key")
        cfg = _require_mapping(raw_cfg, f"sandbox.providers.{pname}")
        kind = cfg.get("type")
        if kind == "delta_cli":
            _check_keys(cfg, _DELTA_PROVIDER_KEYS, f"sandbox.providers.{pname}")
            bypass = _require_bool(cfg.get("bypass_proxy", False), f"sandbox.providers.{pname}.bypass_proxy")
            parsed[pname] = {
                "type": "delta_cli",
                "cli_bin": _require_nonempty_str(
                    cfg.get("cli_bin", "delta-cli"),
                    f"sandbox.providers.{pname}.cli_bin",
                ),
                "bypass_proxy": bypass,
                "no_proxy": _as_str_tuple(
                    cfg.get("no_proxy"),
                    f"sandbox.providers.{pname}.no_proxy",
                    allow_single_str=True,
                ),
            }
        elif kind == "docker":
            _check_keys(cfg, _DOCKER_PROVIDER_KEYS, f"sandbox.providers.{pname}")
            raw_host = cfg.get("docker_host", "")
            if raw_host is None:
                docker_host = ""
            elif isinstance(raw_host, str):
                docker_host = raw_host
            else:
                raise ValueError(f"sandbox.providers.{pname}.docker_host must be a string")
            parsed[pname] = {
                "type": "docker",
                "docker_bin": _require_nonempty_str(
                    cfg.get("docker_bin", "docker"),
                    f"sandbox.providers.{pname}.docker_bin",
                ),
                "docker_host": docker_host,
                "caps": _as_str_tuple(cfg.get("caps"), f"sandbox.providers.{pname}.caps"),
            }
        else:
            raise ValueError(f"unknown sandbox provider type for {pname!r}: {kind!r}")
    return parsed


def _parse_profiles(raw: Any) -> dict[str, dict[str, Any]]:
    if raw is None:
        return {}
    mapping = _require_mapping(raw, "sandbox.profiles")
    parsed: dict[str, dict[str, Any]] = {}
    for name, raw_cfg in mapping.items():
        pname = _require_nonempty_str(name, "sandbox.profiles key")
        cfg = _require_mapping(raw_cfg, f"sandbox.profiles.{pname}")
        _check_keys(cfg, _PROFILE_KEYS, f"sandbox.profiles.{pname}")
        if "cpu" not in cfg or "memory" not in cfg:
            raise ValueError(f"sandbox.profiles.{pname} requires 'cpu' and 'memory'")
        gpu_mem = cfg.get("gpu_mem")
        if gpu_mem is not None:
            gpu_mem = _require_pos_int(gpu_mem, f"sandbox.profiles.{pname}.gpu_mem")
        gpu_type = cfg.get("gpu_type")
        if gpu_type is not None:
            gpu_type = _require_nonempty_str(gpu_type, f"sandbox.profiles.{pname}.gpu_type")
        shared_workspace = _require_bool(
            cfg.get("shared_workspace", False),
            f"sandbox.profiles.{pname}.shared_workspace",
        )
        parsed[pname] = {
            "cpu": _require_pos_int(cfg["cpu"], f"sandbox.profiles.{pname}.cpu"),
            "memory": _require_nonempty_str(cfg["memory"], f"sandbox.profiles.{pname}.memory"),
            "gpu": _require_nonneg_int(cfg.get("gpu", 0), f"sandbox.profiles.{pname}.gpu"),
            "gpu_mem": gpu_mem,
            "gpu_type": gpu_type,
            "max_life_min": _require_pos_int(
                cfg.get("max_life_min", 60),
                f"sandbox.profiles.{pname}.max_life_min",
            ),
            "ready_timeout_sec": _require_pos_int(
                cfg.get("ready_timeout_sec", 600),
                f"sandbox.profiles.{pname}.ready_timeout_sec",
            ),
            "shared_workspace": shared_workspace,
        }
    return parsed


def _parse_images(raw: Any) -> dict[str, dict[str, str]]:
    if raw is None:
        return {}
    outer = _require_mapping(raw, "sandbox.images")
    parsed: dict[str, dict[str, str]] = {}
    for provider_name, raw_mapping in outer.items():
        pname = _require_nonempty_str(provider_name, "sandbox.images provider key")
        mapping = _require_mapping(raw_mapping, f"sandbox.images.{pname}")
        entries: dict[str, str] = {}
        for logical, image in mapping.items():
            key = _require_nonempty_str(logical, f"sandbox.images.{pname} key")
            entries[key] = _require_nonempty_str(image, f"sandbox.images.{pname}.{key}")
        parsed[pname] = entries
    return parsed


def _parse_layout(raw: Any, provider_cfg: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if raw is None:
        return default_layout_for_provider(provider_cfg) if provider_cfg is not None else None
    mapping = _require_mapping(raw, "sandbox.layout")
    _check_keys(mapping, _LAYOUT_KEYS, "sandbox.layout")
    base = (
        default_layout_for_provider(provider_cfg)
        if provider_cfg is not None
        else {"user": "ldmagent", "readonly": "permissions", "egress": "open", "hide_platform_dirs": False}
    )
    merged = {**base, **mapping}
    user = _require_nonempty_str(merged["user"], "sandbox.layout.user").strip()
    if user == "root":
        raise ValueError("sandbox.layout.user must be a non-root user")
    readonly = merged["readonly"]
    if readonly not in {"permissions", "bind_mount"}:
        raise ValueError(f"sandbox.layout.readonly must be 'permissions' or 'bind_mount', got {readonly!r}")
    egress = merged["egress"]
    if egress != "open":
        raise ValueError(f"sandbox.layout.egress must be 'open', got {egress!r}")
    hide_platform_dirs = merged["hide_platform_dirs"]
    if hide_platform_dirs is not False:
        raise ValueError("sandbox.layout.hide_platform_dirs must be false")
    return {
        "user": user,
        "readonly": readonly,
        "egress": egress,
        "hide_platform_dirs": False,
    }


def _parse_sandbox(raw: Any, *, require_sandbox: bool) -> SandboxConfig:
    mapping = _require_mapping({} if raw is None else raw, "sandbox")
    _check_keys(mapping, _SANDBOX_KEYS, "sandbox")
    providers = _parse_providers(mapping.get("providers"))
    profiles = _parse_profiles(mapping.get("profiles"))
    images = _parse_images(mapping.get("images"))

    raw_provider = mapping.get("provider", "")
    provider = "" if raw_provider is None else str(raw_provider)
    if raw_provider is not None and not isinstance(raw_provider, str):
        raise ValueError("sandbox.provider must be a string")
    raw_profile = mapping.get("profile", "")
    profile = "" if raw_profile is None else str(raw_profile)
    if raw_profile is not None and not isinstance(raw_profile, str):
        raise ValueError("sandbox.profile must be a string")

    raw_policy_profile = mapping.get("policy_profile")
    policy_profile: str | None
    if raw_policy_profile is None or raw_policy_profile == "":
        policy_profile = None
    else:
        policy_profile = _require_nonempty_str(raw_policy_profile, "sandbox.policy_profile")

    raw_ledger = mapping.get("ledger")
    ledger: str | None
    if raw_ledger is None:
        ledger = None
    elif raw_ledger is False or raw_ledger == "":
        ledger = ""
    elif isinstance(raw_ledger, str):
        ledger = raw_ledger
    else:
        raise ValueError("sandbox.ledger must be a path string, empty/false, or null")

    if require_sandbox:
        if not provider:
            raise ValueError("sandbox.provider is required when remote sandbox mode or sandbox policy backend is active")
        if provider not in providers:
            raise ValueError(f"sandbox.provider {provider!r} is not defined in sandbox.providers")
        if not profile:
            raise ValueError("sandbox.profile is required when remote sandbox mode or sandbox policy backend is active")
        if profile not in profiles:
            raise ValueError(f"sandbox.profile {profile!r} is not defined in sandbox.profiles")
    else:
        if provider and provider not in providers:
            raise ValueError(f"sandbox.provider {provider!r} is not defined in sandbox.providers")
        if profile and profile not in profiles:
            raise ValueError(f"sandbox.profile {profile!r} is not defined in sandbox.profiles")

    if policy_profile is not None and policy_profile not in profiles:
        raise ValueError(f"sandbox.policy_profile {policy_profile!r} is not defined in sandbox.profiles")

    provider_cfg = providers.get(provider) if provider else None
    layout = _parse_layout(mapping.get("layout"), provider_cfg)

    return SandboxConfig(
        provider=provider,
        profile=profile,
        policy_profile=policy_profile,
        ledger=ledger,
        providers=_freeze_value(providers),
        profiles=_freeze_value(profiles),
        images=_freeze_value(images),
        layout=_freeze_value(layout) if layout is not None else None,
    )


def load_runtime_config(path_or_mapping: Path | str | Mapping[str, Any] | HarnessRuntimeConfig) -> HarnessRuntimeConfig:
    if isinstance(path_or_mapping, HarnessRuntimeConfig):
        return path_or_mapping
    raw = _load_raw_config(path_or_mapping)
    _check_keys(raw, _TOP_LEVEL_KEYS, "runtime config")
    mode = raw.get("mode", "local_gondolin")
    if mode not in {"local_gondolin", "remote_sandbox"}:
        raise ValueError(f"mode must be 'local_gondolin' or 'remote_sandbox', got {mode!r}")
    sidecar = _parse_sidecar(raw.get("sidecar"), mode)
    policy_executor = _parse_policy_executor(raw.get("policy_executor"), mode)
    sandbox = _parse_sandbox(
        raw.get("sandbox"),
        require_sandbox=(mode == "remote_sandbox" or policy_executor.backend == "sandbox"),
    )
    return HarnessRuntimeConfig(
        mode=mode,
        sidecar=sidecar,
        sandbox=sandbox,
        policy_executor=policy_executor,
    )


def _build_raw_provider(name: str, cfg: HarnessRuntimeConfig) -> SandboxProvider:
    if name not in cfg.sandbox.providers:
        raise ValueError(f"unknown sandbox provider: {name!r}")
    provider_cfg = cfg.sandbox.providers[name]
    kind = provider_cfg["type"]
    if kind == "delta_cli":
        return DeltaCliSandbox(
            cli_bin=provider_cfg.get("cli_bin", "delta-cli"),
            bypass_proxy=bool(provider_cfg.get("bypass_proxy", False)),
            no_proxy=provider_cfg.get("no_proxy") or None,
        )
    if kind == "docker":
        caps: Sequence[str] = provider_cfg.get("caps") or ()
        return DockerSandbox(
            docker_bin=provider_cfg.get("docker_bin", "docker"),
            docker_host=str(provider_cfg.get("docker_host") or ""),
            caps=caps,
        )
    raise ValueError(f"unknown sandbox provider type: {kind!r}")


def build_provider(
    name: str,
    cfg: HarnessRuntimeConfig,
    *,
    ledger_path: Path | None = None,
    owner: str = "",
) -> SandboxProvider:
    provider = _build_raw_provider(name, cfg)
    if ledger_path is not None:
        return LedgerProvider(provider, name, ledger_path, owner=owner)
    if cfg.sandbox.ledger:
        if "{" in cfg.sandbox.ledger or "}" in cfg.sandbox.ledger:
            raise ValueError(
                f"sandbox.ledger {cfg.sandbox.ledger!r} contains unexpanded placeholders; "
                "pass ledger_path explicitly"
            )
        return LedgerProvider(provider, name, Path(cfg.sandbox.ledger), owner=owner)
    return provider


def resolve_profile(name: str, cfg: HarnessRuntimeConfig) -> dict[str, Any]:
    if name not in cfg.sandbox.profiles:
        raise ValueError(f"unknown sandbox profile: {name!r}")
    return dict(cfg.sandbox.profiles[name])


def resolve_image(
    task_or_logical: str,
    cfg: HarnessRuntimeConfig,
    *,
    provider_name: str | None = None,
) -> str:
    provider = provider_name or cfg.sandbox.provider
    if not provider:
        raise ValueError("sandbox provider name is required to resolve an image")
    provider_images = cfg.sandbox.images.get(provider)
    if provider_images:
        resolved = provider_images.get(task_or_logical) or provider_images.get("default")
        if resolved:
            return resolved
    raise ValueError(
        f"no sandbox image configured for {task_or_logical!r} under provider {provider!r} "
        "(and no 'default' fallback)"
    )


__all__ = [
    "HarnessRuntimeConfig",
    "PolicyExecutorConfig",
    "SandboxConfig",
    "SidecarConfig",
    "build_provider",
    "default_layout_for_provider",
    "default_local_runtime_config",
    "load_runtime_config",
    "resolve_image",
    "resolve_profile",
]
