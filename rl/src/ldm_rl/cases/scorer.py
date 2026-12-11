"""Scoring execution via local Docker or a sandbox provider."""

import logging
import math
import os
import shlex
import subprocess
import uuid
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Protocol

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
_log = logging.getLogger(__name__)


class ScorerInfraError(RuntimeError):
    """Sandbox creation, transfer, or unknown execution state; not a verdict."""


class ScorerRunner(Protocol):
    name: str

    def run(self, image: str, mounts: list[Mount], command: list[str],
            seconds: float, env: dict[str, str]) -> int: ...
    def descriptor(self, image: str) -> dict[str, str]: ...


class LocalDockerScorer:
    name = "local_docker"

    def descriptor(self, image: str) -> dict[str, str]:
        return {"runner": self.name, "image": image}

    def run(self, image: str, mounts: list[Mount], command: list[str],
            seconds: float, env: dict[str, str]) -> int:
        name = "ldm-case-" + uuid.uuid4().hex
        args = [
            "docker", "run", "--rm", "--pull=never", "--name", name,
            "--network=none", "--cpus=4", "--memory=8g", "--pids-limit=128",
            "--cap-drop=ALL", "--security-opt=no-new-privileges", "--read-only",
            "--tmpfs", "/tmp:rw,size=512m,mode=1777",
            "--tmpfs", "/workspace:rw,size=128m,mode=1777",
            "--user", f"{os.getuid()}:{os.getgid()}",
        ]
        for key, value in env.items():
            args.extend(["--env", f"{key}={value}"])
        for source, target, readonly in mounts:
            args.extend(["-v", f"{source}:{target}:" + ("ro" if readonly else "rw")])
        try:
            proc = subprocess.Popen([*args, image, *command], stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL)
        except OSError as exc:
            raise ScorerInfraError(f"failed to start docker scorer: {exc}") from exc
        try:
            rc = proc.wait(timeout=seconds)
        except subprocess.TimeoutExpired as exc:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)
            proc.wait()
            raise TimeoutError("scorer timed out") from exc
        if rc == 125:
            raise ScorerInfraError(f"docker scorer failed to start (exit 125) for image {image}")
        return rc


class SandboxScorerRunner:
    name = "sandbox"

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
            seconds: float, env: dict[str, str]) -> int:
        profile = self.profile
        spec = SandboxSpec(
            image=map_image(image, self.provider_name, self.deploy),
            cpu=profile["cpu"], memory=profile["memory"], gpu=profile.get("gpu", 0),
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
                    needs_transfer_dir = False
                    for local_path, remote_path, readonly in mounts:
                        lp = Path(local_path)
                        if readonly and lp.is_dir():
                            needs_transfer_dir = True
                        elif readonly:
                            parent = str(PurePosixPath(remote_path).parent)
                            if parent not in dirs:
                                dirs.append(parent)
                        else:
                            if remote_path not in dirs:
                                dirs.append(remote_path)
                            if lp.is_dir() and any(lp.iterdir()):
                                needs_transfer_dir = True
                    if needs_transfer_dir and "/ldm/transfer" not in dirs:
                        dirs.append("/ldm/transfer")
                    if dirs:
                        self._mkdir(sid, *dirs)
                    for local_path, remote_path, readonly in mounts:
                        local_path = Path(local_path)
                        if readonly and local_path.is_dir():
                            put_tree(self.provider, sid, local_path, remote_path,
                                     ensure_transfer_dir=False)
                        elif readonly:
                            self.provider.write(sid, remote_path, local_path)
                        elif local_path.is_dir() and any(local_path.iterdir()):
                            put_tree(self.provider, sid, local_path, remote_path,
                                     ensure_transfer_dir=False)
                except OSError as exc:
                    raise SandboxTransferError(str(exc)) from exc
                assignments = " ".join(shlex.quote(f"{key}={value}") for key, value in env.items())
                cmd = " ".join(part for part in ("env", assignments, shlex.join(command)) if part)
                result = self.provider.exec(sid, cmd, timeout_sec=seconds)
                if result.timed_out:
                    raise TimeoutError("scorer timed out")
                if result.exit_code is None:
                    raise SandboxUnknownState("scorer execution returned no exit code")
                try:
                    for local_path, remote_path, readonly in mounts:
                        if not readonly:
                            get_tree(self.provider, sid, remote_path, Path(local_path), cleanup=False)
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
                    except Exception as exc:  # noqa: BLE001 - preserve scorer outcome; rely on max_life_min/reap
                        _log.warning("failed to kill scorer sandbox %s: %s", sid, exc)
        raise AssertionError("unreachable")

    def _mkdir(self, sid: str, *paths: str) -> None:
        quoted = " ".join(shlex.quote(path) for path in paths)
        result = self.provider.exec(sid, f"mkdir -p {quoted}", timeout_sec=60)
        if result.timed_out or result.exit_code != 0:
            detail = result.stderr.decode(errors="replace")
            if result.timed_out and not detail:
                detail = "mkdir timed out"
            raise SandboxTransferError(detail)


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
