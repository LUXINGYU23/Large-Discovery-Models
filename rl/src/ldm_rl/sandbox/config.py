"""Sandbox deployment configuration."""

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .delta import DeltaCliSandbox
from .docker import DockerSandbox

_DELTA_DEFAULT_LAYOUT: dict[str, Any] = {
    "user": "ldmagent",
    "readonly": "permissions",
    "egress": "open",
    "hide_platform_dirs": False,
}

_DOCKER_DEFAULT_LAYOUT: dict[str, Any] = {
    "user": "root",
    "readonly": "bind_mount",
    "egress": "open",
    "hide_platform_dirs": False,
}


@dataclass(frozen=True)
class Execution:
    episode: str = "harbor"
    scorer: str = "local_docker"
    tts_sidecar: str | None = None
    tts_tools: str | None = None
    profile: str | None = None


def load_sandbox_config(deploy):
    return deploy.get("sandbox", {}) if deploy else {}


def build_provider(name, deploy):
    config = load_sandbox_config(deploy)["providers"][name]
    kind = config["type"]
    if kind == "delta_cli":
        provider = DeltaCliSandbox(
            cli_bin=config.get("cli_bin", "delta-cli"),
            bypass_proxy=config.get("bypass_proxy", False),
            no_proxy=config.get("no_proxy"),
        )
    elif kind == "docker":
        provider = DockerSandbox(
            docker_bin=config.get("docker_bin", "docker"),
            caps=config.get("caps", ()),
        )
    else:
        raise ValueError(f"unknown sandbox provider type: {kind}")
    ledger = load_sandbox_config(deploy).get("ledger")
    if ledger is None and deploy.get("data_root"):
        ledger = str(Path(deploy["data_root"]) / "sandbox/ledger.jsonl")
    if ledger:
        from .ledger import LedgerProvider

        provider = LedgerProvider(provider, name, ledger)
    return provider


def resolve_profile(profile_name, deploy):
    return dict(load_sandbox_config(deploy)["profiles"][profile_name])


def map_image(logical_image, provider_name, deploy):
    return load_sandbox_config(deploy).get("images", {}).get(provider_name, {}).get(logical_image, logical_image)


def _is_delta_provider(
    sandbox_cfg: Mapping[str, Any],
    provider_name: str | None,
    provider: Any,
) -> bool:
    if provider_name:
        provider_cfg = (sandbox_cfg.get("providers") or {}).get(provider_name) or {}
        if provider_cfg.get("type") == "delta_cli":
            return True
    if provider is not None:
        inner = getattr(provider, "provider", provider)
        delta_cls = getattr(sys.modules.get("ldm_tts.sandbox.delta"), "DeltaCliSandbox", DeltaCliSandbox)
        if isinstance(inner, (DeltaCliSandbox, delta_cls)):
            return True
    return False


def resolve_layout(
    deploy: Mapping[str, Any],
    provider_name: str | None = None,
    *,
    profile_name: str | None = None,
    profile_layout: Mapping[str, Any] | None = None,
    provider: Any = None,
) -> dict[str, Any]:
    """Resolve and normalize the effective sandbox layout for RL callers.

    Preserves RL default semantics (`delta_cli` -> `ldmagent`/`permissions`,
    `docker`/default -> `root`/`bind_mount`) and fills all normalized keys so
    initial probe, cached `sandbox_env.json` resume, Episode, Scorer, and TTS
    always pass the exact same layout object to the shared sandbox layer.
    """
    sandbox_cfg = load_sandbox_config(deploy)
    effective_provider = provider_name
    effective_profile_layout = profile_layout
    if profile_name is not None:
        profile_cfg = (sandbox_cfg.get("profiles") or {}).get(profile_name) or {}
        if effective_provider is None:
            effective_provider = profile_cfg.get("provider")
        if effective_profile_layout is None:
            effective_profile_layout = profile_cfg.get("layout")

    base = (
        dict(_DELTA_DEFAULT_LAYOUT)
        if _is_delta_provider(sandbox_cfg, effective_provider, provider)
        else dict(_DOCKER_DEFAULT_LAYOUT)
    )
    merged: dict[str, Any] = {
        **base,
        **dict(sandbox_cfg.get("layout") or {}),
        **dict(effective_profile_layout or {}),
    }

    egress = merged.get("egress", "open")
    if egress != "open":
        raise ValueError(f"unsupported egress mode: {egress!r} (only 'open' is supported)")
    hide_platform_dirs = merged.get("hide_platform_dirs", False)
    if hide_platform_dirs is not False:
        raise ValueError("hide_platform_dirs must be False")
    readonly = merged.get("readonly", base["readonly"])
    if readonly not in {"permissions", "bind_mount"}:
        raise ValueError(f"unknown readonly mode: {readonly!r}")
    raw_user = merged.get("user", base["user"])
    if not isinstance(raw_user, str) or not raw_user.strip():
        raise ValueError(f"invalid layout user: {raw_user!r}")
    user = raw_user.strip()
    if readonly == "permissions" and user == "root":
        raise ValueError("permissions mode requires a non-root user")

    merged["user"] = user
    merged["readonly"] = readonly
    merged["egress"] = egress
    merged["hide_platform_dirs"] = False
    return merged
