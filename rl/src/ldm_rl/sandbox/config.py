"""Sandbox deployment configuration."""

from dataclasses import make_dataclass
from pathlib import Path

from .delta import DeltaCliSandbox
from .docker import DockerSandbox
from .ledger import LedgerProvider

Execution = make_dataclass("Execution", [("episode", str, "harbor"), ("scorer", str, "local_docker"), ("tts_sidecar", str | None, None), ("tts_tools", str | None, None), ("profile", str | None, None)], frozen=True, namespace={"__module__": __name__})
load_sandbox_config = lambda deploy: deploy.get("sandbox", {})
resolve_profile = lambda profile_name, deploy: dict(load_sandbox_config(deploy)["profiles"][profile_name])
map_image = lambda logical_image, provider_name, deploy: load_sandbox_config(deploy).get("images", {}).get(provider_name, {}).get(logical_image, logical_image)
def build_provider(name, deploy):
    sb, cfg = (s := load_sandbox_config(deploy)), s["providers"][name]
    if (kind := cfg["type"]) not in ("delta_cli", "docker"):
        raise ValueError(f"unknown sandbox provider type: {kind}")
    p = DeltaCliSandbox(cli_bin=cfg.get("cli_bin", "delta-cli"), bypass_proxy=cfg.get("bypass_proxy", False), no_proxy=cfg.get("no_proxy")) if kind == "delta_cli" else DockerSandbox(docker_bin=cfg.get("docker_bin", "docker"), caps=cfg.get("caps", ()))
    ledger = sb.get("ledger") if sb.get("ledger") is not None else (str(Path(deploy["data_root"]) / "sandbox/ledger.jsonl") if deploy.get("data_root") else None)
    return LedgerProvider(p, name, ledger) if ledger else p
