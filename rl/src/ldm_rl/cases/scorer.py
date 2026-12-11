"""Scoring execution via local Docker or a sandbox provider."""

import math
import os
import re
import shlex
import subprocess
import uuid
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

from ldm_rl.sandbox.base import (
    SandboxCreateError,
    SandboxError,
    SandboxProvider,
    SandboxSpec,
    SandboxTransferError,
    SandboxUnknownState,
)
from ldm_rl.sandbox.config import (
    Execution,
    build_provider,
    load_sandbox_config,
    map_image,
    resolve_profile,
)
from ldm_rl.sandbox.transfer import get_tree, put_tree

Mount = tuple[Path, str, bool]


class ScorerInfraError(RuntimeError):
    """Sandbox creation, transfer, or unknown execution state; not a verdict."""


class ScorerRunner(Protocol):
    name: str

    def run(self, image: str, mounts: list[Mount], command: list[str],
            seconds: float, env: dict[str, str]) -> int: ...
    def descriptor(self, image: str) -> dict[str, str]: ...


class LocalDockerScorer:
    name = "local_docker"
    supports_resources = True

    def descriptor(self, image: str) -> dict[str, str]:
        return {"runner": self.name, "image": image}

    def run(self, image: str, mounts: list[Mount], command: list[str],
            seconds: float, env: dict[str, str], *,
            resources: dict[str, Any] | None = None) -> int:
        name = "ldm-case-" + uuid.uuid4().hex
        if resources is None:
            cpus = 4
            memory_gb = 8
            pids_limit = 128
            tmpfs_mb = 512
            shm_mb = 0
            tmpfs_exec = False
        else:
            host_cpus = os.cpu_count() or 4
            cpus = max(1, min(int(resources.get("threads", 4)), host_cpus))
            memory_gb = int(resources.get("memory_gb", 8))
            pids_limit = int(resources.get("pids_limit", 512))
            tmpfs_mb = int(resources.get("tmpfs_mb", 2048))
            shm_mb = int(resources.get("shm_mb", 0))
            tmpfs_exec = bool(resources.get("tmpfs_exec", False))
        tmpfs_spec = f"/tmp:rw,exec,size={tmpfs_mb}m,mode=1777" if tmpfs_exec else f"/tmp:rw,size={tmpfs_mb}m,mode=1777"
        args = [
            "docker", "run", "--rm", "--pull=never", "--name", name,
            "--network=none", f"--cpus={cpus}", f"--memory={memory_gb}g",
            f"--pids-limit={pids_limit}",
            "--cap-drop=ALL", "--security-opt=no-new-privileges", "--read-only",
            "--tmpfs", tmpfs_spec,
            "--tmpfs", "/workspace:rw,size=128m,mode=1777",
            "--user", "65534:65534" if resources is not None else f"{os.getuid()}:{os.getgid()}",
        ]
        if shm_mb > 0:
            args.append(f"--shm-size={shm_mb}m")
        for key, value in env.items():
            args.extend(["--env", f"{key}={value}"])
        for source, target, readonly in mounts:
            args.extend(["-v", f"{source}:{target}:" + ("ro" if readonly else "rw")])
        proc = subprocess.Popen([*args, image, *command], stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        try:
            return proc.wait(timeout=seconds)
        except subprocess.TimeoutExpired as exc:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)
            proc.wait()
            raise TimeoutError("scorer timed out") from exc


_MEM_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(ki|k|mi|m|gi|g|ti|t)?\s*$", re.I)
_MEM_MIB = {"ki": 1 / 1024, "k": 1 / 1024, "mi": 1.0, "m": 1.0, "gi": 1024.0, "g": 1024.0, "ti": 1024.0 * 1024.0, "t": 1024.0 * 1024.0}


def _max_memory(profile_memory: Any, required_gb: Any) -> str:
    raw = str(profile_memory)
    if not required_gb:
        return raw
    req_gb = math.ceil(float(required_gb))
    if req_gb <= 0:
        return raw
    match = _MEM_RE.match(raw)
    if not match:
        return f"{req_gb}Gi"
    current_mib = float(match.group(1)) * _MEM_MIB[(match.group(2) or "gi").lower()]
    return f"{req_gb}Gi" if req_gb * 1024 > current_mib else raw


class SandboxScorerRunner:
    name = "sandbox"
    supports_resources = True

    def __init__(self, provider: SandboxProvider, profile: dict, provider_name: str,
                 deploy: dict, *, max_retries: int = 2):
        self.provider = provider
        self.profile = profile
        self.provider_name = provider_name
        self.deploy = deploy
        self.max_retries = max_retries

    def descriptor(self, image: str) -> dict[str, str]:
        return {"runner": self.name, "image": map_image(image, self.provider_name, self.deploy)}

    def run(self, image: str, mounts: list[Mount], command: list[str],
            seconds: float, env: dict[str, str], *,
            resources: dict[str, Any] | None = None) -> int:
        profile = self.profile
        cpu = max(int(profile["cpu"]), int(resources["threads"])) if resources and resources.get("threads") else profile["cpu"]
        memory = _max_memory(profile["memory"], resources.get("memory_gb") if resources else None)
        spec = SandboxSpec(
            image=map_image(image, self.provider_name, self.deploy),
            cpu=cpu, memory=memory, gpu=profile.get("gpu", 0),
            gpu_mem=profile.get("gpu_mem"), gpu_type=profile.get("gpu_type"),
            max_life_min=max(int(profile.get("max_life_min", 60)), math.ceil((seconds + 300) / 60)),
            ready_timeout_sec=int(profile.get("ready_timeout_sec", 600)),
            shared_workspace=False, key=f"scorer-{uuid.uuid4().hex[:16]}",
        )
        sid = None
        for attempt in range(self.max_retries + 1):
            if sid is not None:
                spec = replace(spec, key=f"scorer-{uuid.uuid4().hex[:16]}")
            sid = None
            try:
                sid = self.provider.create(spec)
                try:
                    dirs: list[str] = []
                    for local_path, remote_path, readonly in mounts:
                        lp = Path(local_path)
                        if readonly and not lp.is_dir():
                            parent = str(PurePosixPath(remote_path).parent)
                            if parent not in dirs:
                                dirs.append(parent)
                        elif not readonly and remote_path not in dirs:
                            dirs.append(remote_path)
                    if dirs:
                        self._mkdir(sid, *dirs)
                    for local_path, remote_path, readonly in mounts:
                        local_path = Path(local_path)
                        if readonly and local_path.is_dir():
                            put_tree(self.provider, sid, local_path, remote_path)
                        elif readonly:
                            self.provider.write(sid, remote_path, local_path)
                        elif local_path.is_dir() and any(local_path.iterdir()):
                            put_tree(self.provider, sid, local_path, remote_path)
                except OSError as exc:
                    raise SandboxTransferError(str(exc)) from exc
                assignments = " ".join(shlex.quote(f"{key}={value}") for key, value in env.items())
                base_cmd = " ".join(part for part in ("env", assignments, shlex.join(command)) if part)
                if resources is not None:
                    prep: list[str] = []
                    ro_parents = list(dict.fromkeys(
                        parent
                        for lp, remote, ro in mounts
                        if ro and not Path(lp).is_dir() and (parent := str(PurePosixPath(remote).parent)) != "/"
                    ))
                    if ro_parents:
                        prep.append("chmod a+rx " + " ".join(shlex.quote(p) for p in ro_parents))
                    if ro_paths := [remote for _, remote, ro in mounts if ro]:
                        prep.append("chmod -R a+rX " + " ".join(shlex.quote(p) for p in ro_paths))
                    if rw_paths := [remote for _, remote, ro in mounts if not ro]:
                        prep.append("chmod 0777 " + " ".join(shlex.quote(p) for p in rw_paths))
                    prep_cmd = (" && ".join(prep) + " && ") if prep else ""
                    drop_env = " ".join(part for part in ("env HOME=/tmp", assignments, shlex.join(command)) if part)
                    cmd = (
                        'if [ "$(id -u)" = 0 ]; then '
                        f"{prep_cmd}"
                        f"if command -v setpriv >/dev/null 2>&1; then exec setpriv --reuid=65534 --regid=65534 --clear-groups {drop_env}; "
                        f'else exec python3 -c "import os,sys; os.setgroups([]); os.setgid(65534); os.setuid(65534); os.execvp(sys.argv[1], sys.argv[1:])" {drop_env}; fi; '
                        f"else exec {base_cmd}; fi"
                    )
                else:
                    cmd = base_cmd
                result = self.provider.exec(sid, cmd, timeout_sec=seconds)
                if result.timed_out:
                    raise TimeoutError("scorer timed out")
                if result.exit_code is None:
                    raise SandboxUnknownState("scorer execution returned no exit code")
                try:
                    for local_path, remote_path, readonly in mounts:
                        if not readonly:
                            get_tree(self.provider, sid, remote_path, Path(local_path))
                except OSError as exc:
                    raise SandboxTransferError(str(exc)) from exc
                return result.exit_code
            except SandboxError as exc:
                if (isinstance(exc, SandboxCreateError) and not exc.retryable
                        or attempt == self.max_retries):
                    raise ScorerInfraError(str(exc)) from exc
            finally:
                if sid is not None:
                    try:
                        self.provider.kill(sid)
                    except Exception:
                        pass
        raise AssertionError("unreachable")

    def _mkdir(self, sid: str, *paths: str) -> None:
        quoted = " ".join(shlex.quote(path) for path in paths)
        result = self.provider.exec(sid, f"mkdir -p {quoted}", timeout_sec=60)
        if result.exit_code != 0:
            raise SandboxTransferError(result.stderr.decode(errors="replace"))


def build_scorer_runner(execution: Execution | None, deploy: dict) -> ScorerRunner:
    if execution is None or execution.scorer == "local_docker":
        return LocalDockerScorer()
    if execution.scorer == "sandbox":
        profile_name = load_sandbox_config(deploy).get("scorer_profile") or execution.profile
        if not profile_name:
            raise ValueError("sandbox scorer profile is required")
        profile = resolve_profile(profile_name, deploy)
        provider_name = profile["provider"]
        return SandboxScorerRunner(build_provider(provider_name, deploy), profile, provider_name, deploy)
    raise ValueError(f"unknown scorer runner: {execution.scorer}")
