"""Scoring execution via local Docker or a sandbox provider."""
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
from ldm_rl.sandbox.config import Execution, build_provider, load_sandbox_config, map_image, resolve_profile
from ldm_rl.sandbox.transfer import get_tree, put_tree

Mount = tuple[Path, str, bool]


class ScorerInfraError(RuntimeError):
    """Sandbox creation, transfer, or unknown execution state; not a verdict."""

class ScorerRunner(Protocol):
    name: str
    def run(self, image: str, mounts: list[Mount], command: list[str], seconds: float, env: dict[str, str]) -> int: ...
    def descriptor(self, image: str) -> dict[str, str]: ...

class LocalDockerScorer:
    name = "local_docker"
    def descriptor(self, image: str) -> dict[str, str]:
        return {"runner": self.name, "image": image}
    def run(self, image: str, mounts: list[Mount], command: list[str], seconds: float, env: dict[str, str]) -> int:
        name = "ldm-case-" + uuid.uuid4().hex
        args = ["docker", "run", "--rm", "--pull=never", "--name", name, "--network=none", "--cpus=4", "--memory=8g",
                "--pids-limit=128", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--read-only",
                "--tmpfs", "/tmp:rw,size=512m,mode=1777", "--tmpfs", "/workspace:rw,size=128m,mode=1777",
                "--user", f"{os.getuid()}:{os.getgid()}", *(x for k, v in env.items() for x in ("--env", f"{k}={v}")),
                *(x for s, t, ro in mounts for x in ("-v", f"{s}:{t}:{'ro' if ro else 'rw'}")), image, *command]
        proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            return proc.wait(timeout=seconds)
        except subprocess.TimeoutExpired as exc:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)
            proc.wait()
            raise TimeoutError("scorer timed out") from exc

class SandboxScorerRunner:
    name = "sandbox"
    def __init__(self, provider: SandboxProvider, profile: dict, provider_name: str, deploy: dict, *, max_retries: int = 2):
        self.provider, self.profile, self.provider_name, self.deploy, self.max_retries = provider, profile, provider_name, deploy, max_retries
    def descriptor(self, image: str) -> dict[str, str]:
        return {"runner": self.name, "image": map_image(image, self.provider_name, self.deploy)}
    def run(self, image: str, mounts: list[Mount], command: list[str], seconds: float, env: dict[str, str]) -> int:
        spec = SandboxSpec.from_profile(self.profile, map_image(image, self.provider_name, self.deploy),
                                        min_life_min=math.ceil((seconds + 300) / 60), key=f"scorer-{uuid.uuid4().hex[:16]}")
        sid = None
        for attempt in range(self.max_retries + 1):
            if sid is not None:
                spec = replace(spec, key=f"scorer-{uuid.uuid4().hex[:16]}")
            sid = None
            try:
                sid = self.provider.create(spec)
                try:
                    dirs = list(dict.fromkeys(str(PurePosixPath(rp).parent) if ro and not Path(lp).is_dir() else rp
                                              for lp, rp, ro in mounts if not (ro and Path(lp).is_dir())))
                    if dirs and (res := self.provider.exec(sid, "mkdir -p " + " ".join(shlex.quote(d) for d in dirs), timeout_sec=60)).exit_code != 0:
                        raise SandboxTransferError(res.stderr.decode(errors="replace"))
                    for lp, rp, ro in mounts:
                        if (p := Path(lp)).is_dir() and (ro or any(p.iterdir())):
                            put_tree(self.provider, sid, p, rp)
                        elif ro:
                            self.provider.write(sid, rp, p)
                except OSError as exc:
                    raise SandboxTransferError(str(exc)) from exc
                assigns = " ".join(shlex.quote(f"{k}={v}") for k, v in env.items())
                result = self.provider.exec(sid, " ".join(p for p in ("env", assigns, shlex.join(command)) if p), timeout_sec=seconds)
                if result.timed_out:
                    raise TimeoutError("scorer timed out")
                if result.exit_code is None:
                    raise SandboxUnknownState("scorer execution returned no exit code")
                try:
                    for lp, rp, ro in mounts:
                        if not ro:
                            get_tree(self.provider, sid, rp, Path(lp))
                except OSError as exc:
                    raise SandboxTransferError(str(exc)) from exc
                return result.exit_code
            except SandboxError as exc:
                if (isinstance(exc, SandboxCreateError) and not exc.retryable) or attempt == self.max_retries:
                    raise ScorerInfraError(str(exc)) from exc
            finally:
                if sid is not None:
                    try:
                        self.provider.kill(sid)
                    except Exception:
                        pass
        raise AssertionError("unreachable")

def build_scorer_runner(execution: Execution | None, deploy: dict) -> ScorerRunner:
    if execution is None or execution.scorer == "local_docker":
        return LocalDockerScorer()
    if execution.scorer == "sandbox":
        if not (profile_name := load_sandbox_config(deploy).get("scorer_profile") or execution.profile):
            raise ValueError("sandbox scorer profile is required")
        profile = resolve_profile(profile_name, deploy)
        return SandboxScorerRunner(build_provider(profile["provider"], deploy), profile, profile["provider"], deploy)
    raise ValueError(f"unknown scorer runner: {execution.scorer}")
