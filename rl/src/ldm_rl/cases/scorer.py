"""Scoring execution via local Docker or a sandbox provider."""

import contextlib
import contextvars
import math
import os
import re
import shlex
import subprocess
import threading
import uuid
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

from ldm_rl.sandbox.base import (
    SandboxCreateError,
    SandboxError,
    SandboxGone,
    SandboxProvider,
    SandboxSpec,
    SandboxTransferError,
    SandboxUnknownState,
)
from ldm_rl.sandbox.config import (
    Execution,
    build_provider,
    load_sandbox_config,
    load_scorer_pool_config,
    map_image,
    resolve_profile,
)
from ldm_rl.sandbox.transfer import get_tree, put_tree

Mount = tuple[Path, str, bool]

_DISPATCH_HOOK: contextvars.ContextVar[Callable[[dict[str, Any]], None] | None] = contextvars.ContextVar(
    "ldm_rl_scorer_dispatch_hook",
    default=None,
)


@contextlib.contextmanager
def scorer_dispatch_hook(fn: Callable[[dict[str, Any]], None] | None):
    token = _DISPATCH_HOOK.set(fn)
    try:
        yield
    finally:
        _DISPATCH_HOOK.reset(token)


def notify_scorer_dispatch(info: dict[str, Any]) -> None:
    fn = _DISPATCH_HOOK.get()
    if callable(fn):
        try:
            fn(info)
        except ScorerInfraError:
            raise
        except Exception as exc:
            raise ScorerInfraError(
                f"failed to persist pre-dispatch marker: {exc}",
                ambiguous=False,
                sandbox_id=info.get("sandbox_id") if isinstance(info, dict) else None,
                job_id=info.get("job_id") if isinstance(info, dict) else None,
            ) from exc


class ScorerInfraError(RuntimeError):
    """Sandbox creation, transfer, or unknown execution state; not a verdict."""

    def __init__(
        self,
        message: str = "",
        *,
        ambiguous: bool = False,
        sandbox_id: str | None = None,
        job_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.ambiguous = bool(ambiguous)
        self.sandbox_id = sandbox_id
        self.job_id = job_id


class ScorerRunner(Protocol):
    name: str

    def run(self, image: str, mounts: list[Mount], command: list[str],
            seconds: float, env: dict[str, str]) -> int: ...
    def descriptor(self, image: str) -> dict[str, str]: ...


_GPU_DEVICE_LIST_RE = re.compile(r"^\d+(?:,\d+)*$")


def format_docker_gpu_arg(gpu: Any) -> str | None:
    """Format an optional GPU resource setting into a Docker ``--gpus`` argument."""
    if gpu is None or gpu is False:
        return None
    if gpu is True:
        return "all"
    if isinstance(gpu, int):
        if gpu < 0:
            raise ValueError(f"invalid gpu specification: {gpu!r}")
        if gpu == 0:
            return None
        return f"device={gpu}"
    if isinstance(gpu, str):
        val = gpu.strip()
        if not val or val.lower() in ("none", "false"):
            return None
        if val.lower() == "all":
            return "all"
        if val.startswith("device="):
            if not val[len("device="):].strip():
                raise ValueError(f"invalid gpu specification: {gpu!r}")
            return val
        if _GPU_DEVICE_LIST_RE.fullmatch(val):
            return f"device={val}"
        return val
    raise ValueError(f"unsupported gpu specification: {gpu!r}")


class LocalDockerScorer:
    name = "local_docker"
    supports_resources = True
    needs_world_accessible_mounts = True

    def __init__(self, *, slot_semaphore: threading.Semaphore | None = None) -> None:
        self._slot_semaphore = slot_semaphore

    def descriptor(self, image: str) -> dict[str, str]:
        return {"runner": self.name, "image": image}

    def run(self, image: str, mounts: list[Mount], command: list[str],
            seconds: float, env: dict[str, str], *,
            resources: dict[str, Any] | None = None) -> int:
        guard = self._slot_semaphore if self._slot_semaphore is not None else contextlib.nullcontext()
        with guard:
            return self._run_locked(image, mounts, command, seconds, env, resources=resources)

    def _run_locked(self, image: str, mounts: list[Mount], command: list[str],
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
        gpu_arg = format_docker_gpu_arg(resources.get("gpu")) if resources is not None else None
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
        if gpu_arg is not None:
            args.extend(["--gpus", gpu_arg])
        for key, value in env.items():
            args.extend(["--env", f"{key}={value}"])
        for source, target, readonly in mounts:
            args.extend(["-v", f"{source}:{target}:" + ("ro" if readonly else "rw")])
        notify_scorer_dispatch({"container": name})
        try:
            proc = subprocess.Popen([*args, image, *command], stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL)
        except OSError as exc:
            raise ScorerInfraError(
                f"failed to launch docker scorer: {type(exc).__name__}: {exc}",
                ambiguous=False,
            ) from exc
        try:
            return proc.wait(timeout=seconds)
        except subprocess.TimeoutExpired as exc:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)
            proc.wait()
            raise TimeoutError("scorer timed out") from exc
        except OSError as exc:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)
            raise ScorerInfraError(
                f"docker scorer wait failed: {type(exc).__name__}: {exc}",
                ambiguous=True,
            ) from exc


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


def _capability_preflight_cmd(resources: dict[str, Any] | None) -> str | None:
    if not resources:
        return None
    shm_mb = int(resources.get("shm_mb") or 0)
    tmpfs_exec = bool(resources.get("tmpfs_exec", False))
    checks: list[str] = []
    if shm_mb > 0:
        checks.append(
            f'shm=$(df -Pm /dev/shm 2>/dev/null | awk \'NR==2 {{print $2}}\'); '
            f'if [ -z "$shm" ] || [ "$shm" -lt {shm_mb} ]; then '
            f'echo "insufficient /dev/shm: ${{shm:-0}} MiB < {shm_mb} MiB" >&2; exit 42; fi'
        )
    if tmpfs_exec:
        checks.append(
            'p="/tmp/.ldm-exec-probe-$$"; '
            'printf \'#!/bin/sh\\nexit 0\\n\' > "$p" && chmod 700 "$p" && "$p"; '
            'rc=$?; rm -f "$p"; '
            'if [ "$rc" -ne 0 ]; then echo "/tmp is not executable" >&2; exit 43; fi'
        )
    return "; ".join(checks) if checks else None


class SandboxScorerRunner:
    name = "sandbox"
    supports_resources = True

    def __init__(self, provider: SandboxProvider, profile: dict, provider_name: str,
                 deploy: dict, *, max_retries: int = 2,
                 slot_semaphore: threading.Semaphore | None = None):
        self.provider = provider
        self.profile = profile
        self.provider_name = provider_name
        self.deploy = deploy
        self.max_retries = max_retries
        self._slot_semaphore = slot_semaphore

    def descriptor(self, image: str) -> dict[str, str]:
        return {"runner": self.name, "image": map_image(image, self.provider_name, self.deploy)}

    def run(self, image: str, mounts: list[Mount], command: list[str],
            seconds: float, env: dict[str, str], *,
            resources: dict[str, Any] | None = None) -> int:
        guard = self._slot_semaphore if self._slot_semaphore is not None else contextlib.nullcontext()
        with guard:
            return self._run_locked(image, mounts, command, seconds, env, resources=resources)

    def _run_locked(self, image: str, mounts: list[Mount], command: list[str],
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
            exec_started = False
            try:
                sid = self.provider.create(spec)
                self._preflight_capabilities(sid, resources)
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
                    grade_override = Path(__file__).resolve().parents[3] / "docker" / "db36" / "ldm_grade.py"
                    has_grade_override = "/opt/bench/ldm_grade.py" in command and grade_override.is_file()
                    if has_grade_override:
                        self.provider.write(sid, "/ldm/ldm_grade.py", grade_override)
                except OSError as exc:
                    raise SandboxTransferError(str(exc)) from exc
                assignments = " ".join(shlex.quote(f"{key}={value}") for key, value in env.items())
                base_cmd = " ".join(part for part in ("env", assignments, shlex.join(command)) if part)
                if resources is not None:
                    prep: list[str] = []
                    if has_grade_override:
                        prep.append("if [ -f /opt/bench/scorer_manifest.json ] && [ -f /ldm/ldm_grade.py ]; then cp /ldm/ldm_grade.py /opt/bench/ldm_grade.py && chmod 0755 /opt/bench/ldm_grade.py; fi")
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
                notify_scorer_dispatch({"sandbox_id": sid})
                exec_started = True
                try:
                    result = self.provider.exec(sid, cmd, timeout_sec=seconds)
                except (SandboxUnknownState, SandboxGone) as exc:
                    raise ScorerInfraError(str(exc), ambiguous=True, sandbox_id=sid) from exc
                if result.timed_out:
                    raise TimeoutError("scorer timed out")
                if result.exit_code is None:
                    err = SandboxUnknownState("scorer execution returned no exit code")
                    raise ScorerInfraError(str(err), ambiguous=True, sandbox_id=sid) from err
                try:
                    for local_path, remote_path, readonly in mounts:
                        if not readonly:
                            get_tree(self.provider, sid, remote_path, Path(local_path))
                except OSError as exc:
                    err = SandboxTransferError(str(exc))
                    err.__cause__ = exc
                    raise ScorerInfraError(str(err), ambiguous=True, sandbox_id=sid) from err
                except SandboxError as exc:
                    raise ScorerInfraError(str(exc), ambiguous=True, sandbox_id=sid) from exc
                return result.exit_code
            except SandboxError as exc:
                if exec_started:
                    raise ScorerInfraError(str(exc), ambiguous=True, sandbox_id=sid) from exc
                if (isinstance(exc, SandboxCreateError) and not exc.retryable
                        or attempt == self.max_retries):
                    raise ScorerInfraError(str(exc), ambiguous=False, sandbox_id=sid) from exc
            finally:
                if sid is not None:
                    try:
                        self.provider.kill(sid)
                    except Exception:
                        pass
        raise AssertionError("unreachable")

    def _preflight_capabilities(self, sid: str, resources: dict[str, Any] | None) -> None:
        preflight_cmd = _capability_preflight_cmd(resources)
        if preflight_cmd is None:
            return
        result = self.provider.exec(sid, preflight_cmd, timeout_sec=15)
        if result.timed_out or result.exit_code != 0:
            detail = (
                result.stderr.decode(errors="replace").strip()
                or f"exit={result.exit_code}, timed_out={result.timed_out}"
            )
            raise ScorerInfraError(
                f"sandbox failed capability preflight: {detail}",
                ambiguous=False,
                sandbox_id=sid,
            )

    def _mkdir(self, sid: str, *paths: str) -> None:
        quoted = " ".join(shlex.quote(path) for path in paths)
        result = self.provider.exec(sid, f"mkdir -p {quoted}", timeout_sec=60)
        if result.exit_code != 0:
            raise SandboxTransferError(result.stderr.decode(errors="replace"))


def build_scorer_runner(
    execution: Execution | None,
    deploy: dict,
    *,
    warm_pool: Any = None,
    resident_pool: Any = None,
    slot_semaphore: threading.Semaphore | None = None,
) -> ScorerRunner:
    if execution is None or execution.scorer == "local_docker":
        runner: ScorerRunner = LocalDockerScorer(slot_semaphore=slot_semaphore)
    elif execution.scorer == "sandbox":
        profile_name = load_sandbox_config(deploy).get("scorer_profile") or execution.profile
        if not profile_name:
            raise ValueError("sandbox scorer profile is required")
        profile = resolve_profile(profile_name, deploy)
        provider_name = profile["provider"]
        pool_cfg = load_scorer_pool_config(deploy)
        if pool_cfg["mode"] == "warm_http":
            from ldm_rl.cases.warm_scorer import WarmScorerPool, WarmServiceScorerRunner

            pool = warm_pool if warm_pool is not None else WarmScorerPool(deploy)
            runner = WarmServiceScorerRunner(pool, profile, provider_name, deploy)
        else:
            runner = SandboxScorerRunner(
                build_provider(provider_name, deploy, load_env=False),
                profile,
                provider_name,
                deploy,
                slot_semaphore=slot_semaphore,
            )
    else:
        raise ValueError(f"unknown scorer runner: {execution.scorer}")
    if resident_pool is not None:
        from ldm_rl.cases.resident_scorer import RoutingScorerRunner

        return RoutingScorerRunner(runner, resident_pool)
    return runner
