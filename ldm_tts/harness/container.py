"""Host-side Docker launch configuration for Pi Harness workloads."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from urllib.parse import urlsplit


def provider_network_options(profile: Mapping) -> dict:
    """Administrator-controlled sidecar transport; never passed to the guest VM."""
    network = profile.get("sidecar_network", "bridge")
    if network not in {"bridge", "host"}:
        raise ValueError("sidecar_network must be bridge or host")
    proxy = profile.get("provider_proxy_url")
    environment = {}
    if proxy:
        parsed = urlsplit(proxy)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                or parsed.username or parsed.password or parsed.query or parsed.fragment
                or parsed.path not in {"", "/"}):
            raise ValueError("provider_proxy_url must be a credential-free HTTP(S) proxy address")
        environment = {"NODE_USE_ENV_PROXY": "1", "HTTP_PROXY": proxy, "HTTPS_PROXY": proxy,
                       "NO_PROXY": "127.0.0.1,localhost,::1"}
    return {"network": network, "provider_environment": environment}


def resolve_container_user(override: str | None, docker_host: str = "") -> str:
    if override:
        return override
    if docker_host:
        return ""
    getuid = getattr(os, "getuid", None)
    getgid = getattr(os, "getgid", None)
    if getuid is None or getgid is None:
        return ""
    return f"{getuid()}:{getgid()}"


def docker_identity_args(container_user: str, docker_host: str = "") -> tuple[str, ...]:
    if not container_user:
        return ()
    args = ["--user", container_user]
    if docker_host:
        return tuple(args)
    try:
        kvm_group = os.stat("/dev/kvm").st_gid
    except OSError:
        return tuple(args)
    args.extend(("--group-add", str(kvm_group)))
    return tuple(args)


def docker_cpu_args(docker_host: str = "") -> tuple[str, ...]:
    """Pin a local Docker container to this process's CPU affinity, when available."""
    affinity = getattr(os, "sched_getaffinity", None)
    if docker_host or affinity is None:
        return ()
    return ("--cpuset-cpus", ",".join(str(cpu) for cpu in sorted(affinity(0))))


def pi_sidecar_command(
    artifact_root: Path,
    image: str,
    *,
    cache_root: Path | None = None,
    docker_host: str = "",
    container_user: str | None = None,
    environment: Mapping[str, str] | None = None,
    network: str = "bridge",
    provider_environment: Mapping[str, str] | None = None,
    mounts: Sequence[tuple[Path, str, bool]] = (),
) -> list[str]:
    cache = (cache_root or Path.home() / ".cache" / "ldm-gondolin").expanduser().resolve()
    (cache / "runtime-overlays").mkdir(parents=True, exist_ok=True)
    command = ["docker"]
    if docker_host:
        command.extend(("--host", docker_host))
    command.extend(("run", "--rm", "-i"))
    if network not in {"bridge", "host"}:
        raise ValueError("unsupported sidecar network")
    if network != "bridge":
        command.extend(("--network", network))
    user = resolve_container_user(container_user, docker_host)
    command.extend(docker_identity_args(user, docker_host))
    command.extend(docker_cpu_args(docker_host))
    command.extend(("--device", "/dev/kvm"))
    runtime_environment = {
        "HOME": "/runtime-home",
        "XDG_CACHE_HOME": "/runtime-home/.cache",
        "GONDOLIN_IMAGE_STORE": "/runtime-home/.cache/gondolin/images",
        "GONDOLIN_SESSIONS_DIR": "/runtime-home/.cache/gondolin/sessions",
        "LDM_HARNESS_CACHE_ROOT": "/runtime-home/.cache/gondolin",
        "TMPDIR": "/runtime-home/.cache/gondolin/runtime-overlays",
        **(environment or {}),
        **(provider_environment or {}),
    }
    # Explicit operator authorization for exactly one timed-out turn. Pi keeps
    # its history and budgets and performs the existing audited repair path.
    # Do not forward arbitrary host environment or credentials into the sidecar.
    recover_turn = os.environ.get("LDM_PI_RECOVER_TIMEOUT_TURN")
    if recover_turn:
        runtime_environment["LDM_PI_RECOVER_TIMEOUT_TURN"] = recover_turn
    from .turn_timeout import TURN_TIMEOUT_ENV, turn_timeout_mode
    if TURN_TIMEOUT_ENV in os.environ:
        runtime_environment[TURN_TIMEOUT_ENV] = turn_timeout_mode()
        from ldm_tts.engine.run_store import atomic_json_write
        artifact_root.mkdir(parents=True, exist_ok=True)
        atomic_json_write(artifact_root / 'turn-timeout-policy.json', {
            'mode': runtime_environment[TURN_TIMEOUT_ENV],
            'scope': 'turn only; provider, tool, total time and call budgets unchanged',
        })
    recovery_image = os.environ.get("LDM_PI_RECOVERY_IMAGE")
    if recovery_image:
        if not recover_turn:
            raise ValueError("LDM_PI_RECOVERY_IMAGE requires an explicitly authorized recovery turn")
        from ldm_tts.engine.run_store import atomic_json_write
        atomic_json_write(artifact_root / "recovery-runtime.json", {
            "configured_image": image, "recovery_image": recovery_image,
            "authorized_turn": recover_turn,
            "prior_implementation_sha256": os.environ.get("LDM_PI_PRIOR_IMPLEMENTATION_SHA256"),
        })
        image = recovery_image
        prior_implementation = os.environ.get("LDM_PI_PRIOR_IMPLEMENTATION_SHA256")
        if prior_implementation:
            runtime_environment["LDM_PI_PRIOR_IMPLEMENTATION_SHA256"] = prior_implementation
    for name, value in sorted(runtime_environment.items()):
        command.extend(("--env", f"{name}={value}"))
    for source, destination, readonly in (
        (artifact_root, "/artifacts", False),
        (cache, "/runtime-home/.cache/gondolin", False),
        *mounts,
    ):
        suffix = ",readonly" if readonly else ""
        command.extend(("--mount", f"type=bind,src={source.resolve()},dst={destination}{suffix}"))
    command.append(image)
    return command


__all__ = ["docker_cpu_args", "docker_identity_args", "pi_sidecar_command", "resolve_container_user"]
