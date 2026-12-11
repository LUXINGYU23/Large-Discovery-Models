"""Episode execution backends (Harbor and SandboxProvider)."""

import json
import logging
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import yaml

from ldm_rl.providers.config import pi_models_entry
from ldm_rl.sandbox.base import SandboxError, SandboxSpec, SandboxUnknownState
from ldm_rl.sandbox.config import (
    build_provider,
    load_sandbox_config,
    map_image,
    resolve_layout,
    resolve_profile,
)
from ldm_rl.sandbox.layout import TaskLayout
from ldm_rl.sandbox.transfer import get_tree, put_tree

from .pi_command import custom_models_json, pi_print_command

logger = logging.getLogger(__name__)
_TASK_LOCK = threading.Lock()
_DEFAULT_SKILLS = ("experimental-design", "scientific-critical-thinking", "research-history")


@dataclass
class EpisodeExecution:
    runner: str
    exception_type: str | None
    finished: bool
    pi_version: str | None
    wall_sec: float
    exit_code: int | None = None
    failure_detail: dict | None = None
    environment: dict | None = None


class EpisodeRunner(Protocol):
    def run(
        self,
        *,
        out: Path,
        snapshot: Path,
        case,
        profile: Path,
        spec,
        provider,
        model,
        base_url: str,
        gateway_host: str,
        ctx,
    ) -> EpisodeExecution: ...


def _write_exec(out: Path, execution: EpisodeExecution) -> None:
    path = out / "raw/exec.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(execution), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _profile_skills(profile_cfg: Mapping) -> tuple[str, ...]:
    if "skills" not in profile_cfg or profile_cfg["skills"] is None:
        return _DEFAULT_SKILLS
    return tuple(profile_cfg["skills"])


class HarborEpisodeRunner:
    """Execute an episode through Harbor in local Docker."""

    def run(
        self,
        *,
        out: Path,
        snapshot: Path,
        case,
        profile: Path,
        spec,
        provider,
        model,
        base_url: str,
        gateway_host: str,
        ctx,
    ) -> EpisodeExecution:
        from ldm_rl.episode.make_task import make_task

        data_root = Path(ctx.data_root)
        with _TASK_LOCK:
            task = make_task(snapshot, case, profile, data_root / "tasks", allowed_hosts=[gateway_host])
        profile_cfg = yaml.safe_load((Path(profile) / "profile.yaml").read_text(encoding="utf-8")) or {}
        skills = _profile_skills(profile_cfg)
        jobs = out / "harbor"
        jobs.mkdir(exist_ok=True)
        before = set(jobs.iterdir())
        started = time.monotonic()
        env = {
            **os.environ,
            "LDM_MODEL_KEY": spec.endpoint.api_key,
            "LDM_PI_MODEL_ENTRY": json.dumps(pi_models_entry(model), ensure_ascii=False),
            "LDM_PI_SKILLS": json.dumps(list(skills), ensure_ascii=False),
        }
        harbor = subprocess.run(
            [
                "harbor", "run", "-p", str(task), "-a", "ldm_rl.episode.harbor_pi:LdmPi",
                "-m", f"harbor-endpoint/{model.id}", "--base-url", base_url,
                "--api-key-name", "LDM_MODEL_KEY", "--ak", f"model_api={provider.api}",
                "--ak", f"thinking={model.thinking}", "--jobs-dir", str(jobs),
                "--n-attempts", "1", "--max-retries", "0", "--n-concurrent", "1",
            ],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            check=False,
        )
        wall_sec = time.monotonic() - started
        new_jobs = [path for path in set(jobs.iterdir()) - before if path.is_dir()]
        trials = list(new_jobs[0].glob("*/result.json")) if len(new_jobs) == 1 else []
        failure_detail = None
        if harbor.returncode != 0 or len(trials) != 1:
            harbor_log = jobs / "harbor.log"
            stderr_tail = "\n".join(harbor.stderr.splitlines()[-50:])
            harbor_log.write_text(
                f"exit_code: {harbor.returncode}\nstderr (last 50 lines):\n{stderr_tail}\n",
                encoding="utf-8",
            )
            failure_detail = {
                "harbor_exit_code": harbor.returncode,
                "harbor_log": harbor_log.relative_to(data_root).as_posix(),
            }
        if len(trials) == 1:
            result = json.loads(trials[0].read_text(encoding="utf-8"))
            if (trials[0].parent / "agent").is_dir():
                shutil.copytree(trials[0].parent / "agent", out / "raw/agent", dirs_exist_ok=True)
            exception_type = (result.get("exception_info") or {}).get("exception_type") or None
            finished = bool((result.get("agent_execution") or {}).get("finished_at"))
            pi_version = (result.get("agent_info") or {}).get("version")
        else:
            exception_type = "MissingTrialError"
            finished = False
            pi_version = None
        execution = EpisodeExecution(
            runner="harbor",
            exception_type=exception_type,
            finished=finished,
            pi_version=pi_version,
            wall_sec=wall_sec,
            failure_detail=failure_detail,
            environment=None,
        )
        _write_exec(out, execution)
        return execution


class SandboxEpisodeRunner:
    """Execute an episode inside a SandboxProvider instance."""

    def run(
        self,
        *,
        out: Path,
        snapshot: Path,
        case,
        profile: Path,
        spec,
        provider,
        model,
        base_url: str,
        gateway_host: str,
        ctx,
    ) -> EpisodeExecution:
        from ldm_rl.episode.make_task import make_task

        data_root = Path(ctx.data_root)
        with _TASK_LOCK:
            task = make_task(snapshot, case, profile, data_root / "tasks", allowed_hosts=[gateway_host])

        sandbox_cfg = load_sandbox_config(ctx.deploy)
        profile_name = getattr(getattr(ctx, "execution", None), "profile", None) or sandbox_cfg.get(
            "default_profile"
        )
        if not profile_name:
            raise ValueError("sandbox profile is not configured")
        sb_profile = resolve_profile(profile_name, ctx.deploy)
        provider_name = sb_profile["provider"]
        sb_provider = build_provider(provider_name, ctx.deploy)
        logical_image = case["images"]["agent"] if isinstance(case, Mapping) else case.images["agent"]
        mapped_image = map_image(logical_image, provider_name, ctx.deploy)
        layout = resolve_layout(
            ctx.deploy,
            provider_name=provider_name,
            profile_name=profile_name,
            profile_layout=sb_profile.get("layout"),
            provider=sb_provider,
        )
        profile_cfg = yaml.safe_load((Path(profile) / "profile.yaml").read_text(encoding="utf-8")) or {}
        wall_limit = int((profile_cfg.get("limits") or {}).get("wall_time_sec", 1800))
        expected_pi = str(profile_cfg.get("pi_version", "0.85.1"))
        nudge_max = str((profile_cfg.get("nudge") or {}).get("max", 2))
        skills = _profile_skills(profile_cfg)

        pi_cfg = dict((sandbox_cfg.get("runtime") or {}).get("pi") or {"mode": "image"})
        pi_mode = pi_cfg.get("mode", "image")
        if pi_mode not in ("image", "bundle", "bootstrap"):
            raise ValueError(f"unknown pi runtime mode: {pi_mode!r}")
        if pi_mode == "bundle" and not (pi_cfg.get("archive") or pi_cfg.get("bundle")):
            raise ValueError("pi bundle mode requires 'archive'")
        if pi_mode == "bootstrap" and not pi_cfg.get("command"):
            raise ValueError("pi bootstrap mode requires 'command'")

        sb_spec = SandboxSpec(
            image=mapped_image,
            cpu=int(sb_profile.get("cpu", 4)),
            memory=str(sb_profile.get("memory", "8Gi")),
            gpu=int(sb_profile.get("gpu", 0)),
            gpu_mem=int(sb_profile["gpu_mem"]) if sb_profile.get("gpu_mem") is not None else None,
            gpu_type=sb_profile.get("gpu_type"),
            max_life_min=max(int(sb_profile.get("max_life_min", 60)), math.ceil((wall_limit + 600) / 60)),
            ready_timeout_sec=int(sb_profile.get("ready_timeout_sec", 600)),
            shared_workspace=False,
            key=f"ep-{uuid.uuid4().hex[:16]}",
        )

        started = time.monotonic()
        sid = None
        applied_layout = None
        exception_type = None
        finished = False
        pi_version = None
        exit_code = None
        failure_detail = None
        uncleaned_sandbox_id = None
        cleanup_error = None
        try:
            sid = sb_provider.create(sb_spec)
            with tempfile.TemporaryDirectory() as stage_root:
                stage = Path(stage_root)
                seed_dir = stage / "seed"
                seed_dir.mkdir()
                shutil.copyfile(task / "environment/AGENTS.md", seed_dir / "AGENTS.md")
                shutil.copytree(task / "environment/ldm-resources", seed_dir / ".ldm-resources")
                pi_agent_dir = stage / "pi-agent"
                pi_agent_dir.mkdir()
                models_payload = custom_models_json(base_url, provider.api, pi_models_entry(model))
                (pi_agent_dir / "models.json").write_text(
                    json.dumps(models_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
                shutil.copyfile(task / "environment/ldm-agent/settings.json", pi_agent_dir / "settings.json")
                applied_layout = TaskLayout.apply(
                    sb_provider,
                    sid,
                    layout=layout,
                    workspace_seed=seed_dir,
                    inputs=task / "environment/inputs",
                    extra={"/opt/ldm-agent": task / "environment/ldm-agent"},
                    writable=("/logs/agent", "/tmp/harbor-pi-agent"),
                )
                put_tree(
                    sb_provider,
                    sid,
                    pi_agent_dir,
                    "/tmp/harbor-pi-agent",
                    owner=applied_layout.get("user", "root"),
                    mode="u+rwX",
                    ensure_transfer_dir=False,
                )

            mk_res = sb_provider.exec(sid, "mkdir -p /ldm/run", timeout_sec=60)
            if mk_res.timed_out or mk_res.exit_code != 0:
                raise SandboxError(
                    f"failed to create /ldm/run (exit={mk_res.exit_code}, timed_out={mk_res.timed_out}): "
                    f"{mk_res.stderr.decode(errors='replace').strip()}"
                )
            sb_provider.write(sid, "/ldm/run/instruction", task / "instruction.md")

            bin_dir = None
            if pi_mode == "bundle":
                archive = Path(pi_cfg.get("archive") or pi_cfg["bundle"])
                sb_provider.write(sid, "/ldm/pi-bundle.tar.gz", archive)
                unpack_res = sb_provider.exec(
                    sid,
                    "mkdir -p /opt/ldm-pi && tar -xzf /ldm/pi-bundle.tar.gz -C /opt/ldm-pi "
                    "&& chmod -R a+rX /opt/ldm-pi && rm -f /ldm/pi-bundle.tar.gz",
                    timeout_sec=600,
                )
                if unpack_res.timed_out or unpack_res.exit_code != 0:
                    raise SandboxError(
                        f"failed to extract pi bundle (exit={unpack_res.exit_code}, "
                        f"timed_out={unpack_res.timed_out}): "
                        f"{unpack_res.stderr.decode(errors='replace').strip()}"
                    )
                bin_dir = str(pi_cfg.get("bin_dir", "/opt/ldm-pi/bin"))
            elif pi_mode == "bootstrap":
                boot_res = sb_provider.exec(
                    sid,
                    str(pi_cfg["command"]),
                    timeout_sec=int(pi_cfg.get("timeout_sec", 600)),
                )
                if boot_res.timed_out or boot_res.exit_code != 0:
                    raise SandboxError(
                        f"pi bootstrap failed (exit={boot_res.exit_code}, timed_out={boot_res.timed_out}): "
                        f"{boot_res.stderr.decode(errors='replace').strip()}"
                    )
                if pi_cfg.get("bin_dir"):
                    bin_dir = str(pi_cfg["bin_dir"])

            base_env = TaskLayout.capture_env(sb_provider, sid, applied_layout)
            if bin_dir:
                base_env["PATH"] = f"{bin_dir}:{base_env.get('PATH', '/usr/local/bin:/usr/bin:/bin')}"
            env = {
                **base_env,
                "LDM_MODEL_KEY": spec.endpoint.api_key,
                "LDM_NUDGE_MAX": nudge_max,
                "PI_CODING_AGENT_DIR": "/tmp/harbor-pi-agent",
            }

            ver_res = sb_provider.exec(
                sid,
                TaskLayout.agent_command(applied_layout, "pi --version", cwd="/workspace", env=env),
                timeout_sec=60,
            )
            actual_pi = ver_res.stdout.decode(errors="replace").strip()
            if ver_res.timed_out or ver_res.exit_code != 0 or actual_pi != expected_pi:
                raise SandboxError(
                    f"pi version mismatch: expected {expected_pi!r}, got {actual_pi!r} "
                    f"(exit={ver_res.exit_code}, timed_out={ver_res.timed_out}, "
                    f"stderr={ver_res.stderr.decode(errors='replace').strip()!r})"
                )
            pi_version = actual_pi

            pi_cmd = (
                "unset SHLVL && mkdir -p /logs/agent/pi/sessions && "
                + pi_print_command(
                    model.id, model.thinking, skills, "/logs/agent/pi/sessions", "/logs/agent/pi.txt"
                )
            )
            full_cmd = (
                f"{TaskLayout.agent_command(applied_layout, pi_cmd, cwd='/workspace', env=env)} "
                "< /ldm/run/instruction"
            )
            try:
                exec_result = sb_provider.exec(sid, full_cmd, timeout_sec=wall_limit)
                if not exec_result.timed_out and exec_result.exit_code is None:
                    raise SandboxUnknownState("sandbox execution returned exit_code=None without timeout")
            except SandboxUnknownState:
                try:
                    get_tree(sb_provider, sid, "/logs/agent", out / "raw/agent", cleanup=False)
                except Exception:
                    pass
                raise
            if exec_result.timed_out:
                get_tree(sb_provider, sid, "/logs/agent", out / "raw/agent", cleanup=False)
                exception_type = "AgentTimeoutError"
                finished = False
            else:
                get_tree(sb_provider, sid, "/logs/agent", out / "raw/agent", cleanup=False)
                exit_code = exec_result.exit_code
                exception_type = None
                finished = True
        except (SandboxError, FileNotFoundError, OSError) as exc:
            exception_type = "SandboxError"
            finished = False
            failure_detail = {"error": f"{type(exc).__name__}: {exc}"}
        finally:
            if sid is not None:
                try:
                    sb_provider.kill(sid)
                except (SandboxError, OSError) as exc:
                    uncleaned_sandbox_id = sid
                    cleanup_error = f"{type(exc).__name__}: {exc}"
                    logger.warning("failed to kill sandbox %s: %s", sid, exc)

        wall_sec = time.monotonic() - started
        environment = {
            "provider": provider_name,
            "image": mapped_image,
            "sandbox_id": sid,
            "layout": applied_layout,
        }
        if uncleaned_sandbox_id is not None:
            environment["uncleaned_sandbox_id"] = uncleaned_sandbox_id
            environment["cleanup_error"] = cleanup_error
        execution = EpisodeExecution(
            runner="sandbox",
            exception_type=exception_type,
            finished=finished,
            pi_version=pi_version,
            wall_sec=wall_sec,
            exit_code=exit_code,
            failure_detail=failure_detail,
            environment=environment,
        )
        _write_exec(out, execution)
        return execution


def build_episode_runner(kind: str) -> EpisodeRunner:
    if kind == "harbor":
        return HarborEpisodeRunner()
    if kind == "sandbox":
        return SandboxEpisodeRunner()
    raise ValueError(f"unknown episode runner: {kind!r}")
