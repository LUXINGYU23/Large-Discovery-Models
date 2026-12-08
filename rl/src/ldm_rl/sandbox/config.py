"""Sandbox deployment configuration."""

from dataclasses import dataclass
from pathlib import Path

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
        provider = DeltaCliSandbox(cli_bin=config.get("cli_bin", "delta-cli"),
                                   bypass_proxy=config.get("bypass_proxy", False), no_proxy=config.get("no_proxy"))
    elif kind == "docker":
        provider = DockerSandbox(docker_bin=config.get("docker_bin", "docker"), caps=config.get("caps", ()))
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
