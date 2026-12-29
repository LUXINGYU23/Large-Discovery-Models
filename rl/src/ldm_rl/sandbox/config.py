"""Sandbox deployment configuration."""

from dataclasses import make_dataclass
from pathlib import Path

from .delta import DeltaCliSandbox
from .docker import DockerSandbox
from .ledger import LedgerProvider

Execution = make_dataclass("Execution", [("episode", str, "harbor"), ("scorer", str, "local_docker"), ("tts_sidecar", str | None, None), ("tts_tools", str | None, None), ("profile", str | None, None)], frozen=True, namespace={"__module__": __name__})
load_sandbox_config = lambda deploy: (deploy or {}).get("sandbox", {})
resolve_profile = lambda profile_name, deploy: dict(load_sandbox_config(deploy)["profiles"][profile_name])
map_image = lambda logical_image, provider_name, deploy: load_sandbox_config(deploy).get("images", {}).get(provider_name, {}).get(logical_image, logical_image)


def load_scorer_pool_config(deploy: dict | None) -> dict:
    raw = dict(load_sandbox_config(deploy).get("scorer_pool") or {})
    mode = str(raw.get("mode", "warm_http"))
    if mode not in ("ephemeral", "warm_http"):
        raise ValueError(f"unknown sandbox.scorer_pool.mode: {mode!r}")
    sched_slots = ((deploy or {}).get("scheduler") or {}).get("slots") or {}
    default_max = int(sched_slots.get("scorer", 4)) if "scorer" in sched_slots else 4
    return {
        "mode": mode,
        "max_total_sandboxes": max(1, int(raw.get("max_total_sandboxes", default_max))),
        "idle_ttl_sec": max(1.0, float(raw.get("idle_ttl_sec", 180.0))),
        "max_jobs_per_sandbox": max(1, int(raw.get("max_jobs_per_sandbox", 300))),
        "life_margin_sec": max(0.0, float(raw.get("life_margin_sec", 180.0))),
        "ephemeral_memory_threshold_gb": max(1.0, float(raw.get("ephemeral_memory_threshold_gb", 20.0))),
        "daemon_port": int(raw.get("daemon_port", 18080)),
        "max_body_bytes": max(1024, int(raw.get("max_body_bytes", 16 * 1024 * 1024))),
        "bootstrap_timeout_sec": max(1.0, float(raw.get("bootstrap_timeout_sec", 30.0))),
        "fallback_ephemeral_max_timeout_sec": max(0.0, float(raw.get("fallback_ephemeral_max_timeout_sec", 120.0))),
        "poll_wait_sec": max(0.1, min(15.0, float(raw.get("poll_wait_sec", 15.0)))),
        "reaper_interval_sec": max(0.05, float(raw.get("reaper_interval_sec", 5.0))),
    }


def load_standby_pool_config(deploy: dict | None) -> dict:
    raw = dict(load_sandbox_config(deploy).get("standby_pool") or {})
    max_total = raw.get("max_total_standby")
    return {
        "enabled": bool(raw.get("enabled", True)),
        "target_standby": max(0, int(raw.get("target_standby", 2))),
        "standby_ttl_sec": max(0.0, float(raw.get("standby_ttl_sec", 120.0))),
        "life_margin_min": max(0, int(raw.get("life_margin_min", 5))),
        "reaper_interval_sec": max(0.05, float(raw.get("reaper_interval_sec", 5.0))),
        "default_prefetch": max(0, int(raw.get("default_prefetch", 0))),
        "max_total_standby": None if max_total is None else max(0, int(max_total)),
    }


def _load_docker_env(cfg: dict) -> tuple[dict[str, str], frozenset[str]]:
    merged: dict[str, str] = {}
    secret_keys: set[str] = set()
    raw_env = cfg.get("env")
    if raw_env is not None:
        if not isinstance(raw_env, dict):
            raise ValueError("sandbox provider 'env' must be a mapping")
        for k, v in raw_env.items():
            if not isinstance(k, str) or not k or "=" in k or "\x00" in k:
                raise ValueError(f"invalid env key in sandbox provider config: {k!r}")
            if not isinstance(v, str) or "\x00" in v:
                raise ValueError(f"invalid env value for {k!r} in sandbox provider config")
            merged[k] = v
    raw_files = cfg.get("env_from_file")
    if raw_files is not None:
        if not isinstance(raw_files, dict):
            raise ValueError("sandbox provider 'env_from_file' must be a mapping")
        for k, fpath in raw_files.items():
            if not isinstance(k, str) or not k or "=" in k or "\x00" in k:
                raise ValueError(f"invalid env_from_file key in sandbox provider config: {k!r}")
            if not isinstance(fpath, str) or not fpath.strip():
                raise ValueError(f"invalid env_from_file path for {k!r}")
            p = Path(fpath).expanduser()
            if not p.is_file():
                raise FileNotFoundError(f"env_from_file for {k!r} not found: {p}")
            val = p.read_text(encoding="utf-8").strip()
            if not val or "\x00" in val:
                raise ValueError(f"env_from_file for {k!r} is empty or contains NUL: {p}")
            merged[k] = val
            secret_keys.add(k)
    return merged, frozenset(secret_keys)


def build_provider(name, deploy):
    sb, cfg = (s := load_sandbox_config(deploy)), s["providers"][name]
    if (kind := cfg["type"]) not in ("delta_cli", "docker"):
        raise ValueError(f"unknown sandbox provider type: {kind}")
    if kind == "delta_cli":
        p = DeltaCliSandbox(cli_bin=cfg.get("cli_bin", "delta-cli"), bypass_proxy=cfg.get("bypass_proxy", False), no_proxy=cfg.get("no_proxy"))
    else:
        env, secret_keys = _load_docker_env(cfg)
        network = cfg.get("network", "none") if "network" in cfg else "none"
        if not isinstance(network, str) or not network:
            raise ValueError(f"sandbox provider 'network' must be a non-empty string, got {network!r}")
        p = DockerSandbox(
            docker_bin=cfg.get("docker_bin", "docker"),
            caps=cfg.get("caps", ()),
            env=env,
            network=network,
            secret_env_keys=secret_keys,
        )
    ledger = sb.get("ledger") if sb.get("ledger") is not None else (str(Path(deploy["data_root"]) / "sandbox/ledger.jsonl") if deploy.get("data_root") else None)
    return LedgerProvider(p, name, ledger) if ledger else p
