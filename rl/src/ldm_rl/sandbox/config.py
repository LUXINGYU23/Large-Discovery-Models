"""Sandbox deployment configuration."""

from dataclasses import dataclass

from .delta import DeltaCliSandbox
from .docker import DockerSandbox


@dataclass(frozen=True)
class Execution:
    episode: str = "harbor"
    scorer: str = "local_docker"
    tts_sidecar: str | None = None
    tts_tools: str | None = None
    profile: str | None = None


def load_sandbox_config(deploy):
    return deploy.get("sandbox", {})


def build_provider(name, deploy):
    config = load_sandbox_config(deploy)["providers"][name]
    kind = config["type"]
    if kind == "delta_cli":
        return DeltaCliSandbox(cli_bin=config.get("cli_bin", "delta-cli"),
                               bypass_proxy=config.get("bypass_proxy", False), no_proxy=config.get("no_proxy"))
    if kind == "docker":
        return DockerSandbox(docker_bin=config.get("docker_bin", "docker"), caps=config.get("caps", ()))
    raise ValueError(f"unknown sandbox provider type: {kind}")


def resolve_profile(profile_name, deploy):
    return dict(load_sandbox_config(deploy)["profiles"][profile_name])


def map_image(logical_image, provider_name, deploy):
    return load_sandbox_config(deploy).get("images", {}).get(provider_name, {}).get(logical_image, logical_image)
