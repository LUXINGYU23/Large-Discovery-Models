"""Episode execution backends (Harbor and SandboxProvider)."""
import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import asdict, make_dataclass
from pathlib import Path
from typing import Protocol

import yaml

from ldm_rl._util import read_json, write_json
from ldm_rl.providers.config import pi_models_entry
from ldm_rl.sandbox.base import SandboxError, SandboxSpec, SandboxUnknownState
from ldm_rl.sandbox.config import assert_provider_allows_case, build_provider, load_sandbox_config, map_image, resolve_profile
from ldm_rl.sandbox.docker import DockerSandbox, redact_secrets, redact_tree_files
from ldm_rl.sandbox.layout import TaskLayout
from ldm_rl.sandbox.transfer import get_tree, put_tree

from .pi_command import custom_models_json, pi_print_command

logger, _TASK_LOCK = logging.getLogger(__name__), threading.Lock()
_DEFAULT_SKILLS = ("experimental-design", "scientific-critical-thinking", "research-history")
EpisodeExecution = make_dataclass("EpisodeExecution", [
    ("runner", str), ("exception_type", str | None), ("finished", bool), ("pi_version", str | None),
    ("wall_sec", float), ("failure_detail", dict | None, None), ("environment", dict | None, None),
], namespace={"__module__": __name__})


class EpisodeRunner(Protocol):
    def run(self, *, out: Path, snapshot: Path, case, profile: Path, spec, provider, model, base_url: str, gateway_host: str, ctx) -> EpisodeExecution: ...

def _prep(snapshot: Path, case, profile: Path, gateway_host: str, data_root: Path):
    from ldm_rl.episode.make_task import make_task
    with _TASK_LOCK:
        task = make_task(snapshot, case, profile, data_root / "tasks", allowed_hosts=[gateway_host])
    cfg = yaml.safe_load((Path(profile) / "profile.yaml").read_text(encoding="utf-8")) or {}
    return task, cfg, _DEFAULT_SKILLS if cfg.get("skills") is None else tuple(cfg["skills"])

def _redact_for_provider(text: str, prov) -> str:
    if prov is None:
        return text
    fn = getattr(prov, "guest_secret_values", None)
    secrets = fn() if callable(fn) else ()
    return redact_secrets(text, secrets) if secrets else text


def _checked_exec(p, sid: str, cmd: str, label: str, *, timeout: int = 60):
    if (res := p.exec(sid, cmd, timeout_sec=timeout)).timed_out or res.exit_code != 0:
        detail = _redact_for_provider(res.stderr.decode(errors="replace").strip(), p)
        raise SandboxError(f"{label} (exit={res.exit_code}, timed_out={res.timed_out}): {detail}")
    return res

class HarborEpisodeRunner:
    def run(self, *, out: Path, snapshot: Path, case, profile: Path, spec, provider, model, base_url: str, gateway_host: str, ctx) -> EpisodeExecution:
        data_root = Path(ctx.data_root)
        task, _, skills = _prep(snapshot, case, profile, gateway_host, data_root)
        (jobs := out / "harbor").mkdir(exist_ok=True)
        before, t0 = set(jobs.iterdir()), time.monotonic()
        env = {**os.environ, "LDM_MODEL_KEY": spec.endpoint.api_key, "LDM_PI_MODEL_ENTRY": json.dumps(pi_models_entry(model), ensure_ascii=False),
               "LDM_PI_SKILLS": json.dumps(list(skills), ensure_ascii=False)}
        harbor = subprocess.run([
            "harbor", "run", "-p", str(task), "-a", "ldm_rl.episode.harbor_pi:LdmPi", "-m", f"harbor-endpoint/{model.id}",
            "--base-url", base_url, "--api-key-name", "LDM_MODEL_KEY", "--ak", f"model_api={provider.api}",
            "--ak", f"thinking={model.thinking}", "--jobs-dir", str(jobs), "--n-attempts", "1", "--max-retries", "0", "--n-concurrent", "1",
        ], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace", check=False)
        wall_sec = time.monotonic() - t0
        new_jobs = [p for p in set(jobs.iterdir()) - before if p.is_dir()]
        trials, failure_detail = (list(new_jobs[0].glob("*/result.json")) if len(new_jobs) == 1 else []), None
        if harbor.returncode != 0 or len(trials) != 1:
            (hlog := jobs / "harbor.log").write_text(f"exit_code: {harbor.returncode}\nstderr (last 50 lines):\n" + "\n".join(harbor.stderr.splitlines()[-50:]) + "\n", encoding="utf-8")
            failure_detail = {"harbor_exit_code": harbor.returncode, "harbor_log": hlog.relative_to(data_root).as_posix()}
        if len(trials) == 1:
            res = read_json(trials[0])
            if (trials[0].parent / "agent").is_dir():
                shutil.copytree(trials[0].parent / "agent", out / "raw/agent", dirs_exist_ok=True)
            exc_type, finished, pi_ver = (res.get("exception_info") or {}).get("exception_type") or None, bool((res.get("agent_execution") or {}).get("finished_at")), (res.get("agent_info") or {}).get("version")
        else:
            exc_type, finished, pi_ver = "MissingTrialError", False, None
        ex = EpisodeExecution("harbor", exc_type, finished, pi_ver, wall_sec, failure_detail, None)
        write_json(out / "raw/exec.json", asdict(ex))
        return ex

def _count_matching_pending_episodes(
    pending_rows,
    *,
    run_id: str,
    mapped_img: str,
    cur_case_id: str,
    cur_backend: str | None,
    prov_name: str,
    deploy,
) -> int:
    from ldm_rl.cases.config import CaseConfig
    from ldm_rl.scheduler.paths import resolve_path

    pfx_run = f"episode:{run_id}/"
    has_case_payloads = any(
        isinstance(r.get("payload"), Mapping) and r["payload"].get("case")
        for r in pending_rows
        if str(r.get("task_id") or "").startswith(pfx_run)
    )
    if has_case_payloads:
        image_cache: dict[str, str | None] = {}
        count = 0
        for r in pending_rows:
            tid = str(r.get("task_id") or "")
            if not tid.startswith(pfx_run):
                continue
            payload = r.get("payload")
            case_path = payload.get("case") if isinstance(payload, Mapping) else None
            if not case_path:
                continue
            key = str(case_path)
            if key not in image_cache:
                try:
                    loaded = CaseConfig.load(resolve_path(key), m=1)
                    raw_img = (loaded.images or {}).get("agent")
                    image_cache[key] = map_image(raw_img, prov_name, deploy) if raw_img else None
                except Exception:  # noqa: BLE001
                    image_cache[key] = None
            if image_cache[key] == mapped_img:
                count += 1
        return count
    if cur_backend == "discovery_bench":
        # DB36 tasks share one universal agent image; exclude non-DB36 cases (e.g. d609, dev_d085).
        return sum(
            1 for r in pending_rows
            if (tid := str(r.get("task_id") or "")).startswith(pfx_run)
            and (cid := tid[len(pfx_run):].split("/", 1)[0].lower())
            and cid not in ("d609", "dev_d085", "dev_d313")
            and cid.startswith("d") and cid[1:].isdigit()
        )
    if cur_case_id:
        pfx = f"{pfx_run}{cur_case_id}/"
        return sum(1 for r in pending_rows if str(r.get("task_id") or "").lower().startswith(pfx))
    return 0


class SandboxEpisodeRunner:
    def run(self, *, out: Path, snapshot: Path, case, profile: Path, spec, provider, model, base_url: str, gateway_host: str, ctx) -> EpisodeExecution:
        task, cfg, skills = _prep(snapshot, case, profile, gateway_host, Path(ctx.data_root))
        sb_cfg = load_sandbox_config(ctx.deploy)
        if not (pname := getattr(getattr(ctx, "execution", None), "profile", None) or sb_cfg.get("default_profile")):
            raise ValueError("sandbox profile is not configured")
        sb_prof = resolve_profile(pname, ctx.deploy)
        pool = getattr(ctx, "standby_pool", None)
        prov_name = sb_prof["provider"]
        sb_prov = None if pool is not None else build_provider(prov_name, ctx.deploy)
        prov_check = sb_prov if sb_prov is not None else build_provider(prov_name, ctx.deploy)
        assert_provider_allows_case(prov_check, case, provider_name=prov_name)
        inner_prov = getattr(prov_check, "provider", prov_check)
        mapped_img = map_image(case["images"]["agent"] if isinstance(case, Mapping) else case.images["agent"], prov_name, ctx.deploy)
        layout = {**dict(sb_cfg.get("layout") or {}), **dict(sb_prof.get("layout") or {})}
        wall_limit, expected_pi, nudge_max = int((cfg.get("limits") or {}).get("wall_time_sec", 1800)), str(cfg.get("pi_version", "0.85.1")), str((cfg.get("nudge") or {}).get("max", 2))
        pi_cfg = dict((sb_cfg.get("runtime") or {}).get("pi") or {"mode": "image"})
        if (pi_mode := pi_cfg.get("mode", "image")) not in ("image", "bundle", "bootstrap"):
            raise ValueError(f"unknown pi runtime mode: {pi_mode!r}")
        if (pi_mode == "bundle" and not (pi_cfg.get("archive") or pi_cfg.get("bundle"))) or (pi_mode == "bootstrap" and not pi_cfg.get("command")):
            raise ValueError(f"pi {pi_mode} mode is missing its required configuration")
        sb_spec = SandboxSpec.from_profile(sb_prof, mapped_img, min_life_min=(wall_limit + 600) / 60, key=f"ep-{uuid.uuid4().hex[:16]}")
        t0, sid, applied_layout, exc_type, pi_ver, failure_detail, finished = time.monotonic(), None, None, None, None, None, False
        def _prepare_sandbox(prov, s_id):
            with tempfile.TemporaryDirectory() as sroot:
                seed, pi_dir = Path(sroot) / "seed", Path(sroot) / "pi-agent"
                seed.mkdir()
                pi_dir.mkdir()
                shutil.copyfile(task / "environment/AGENTS.md", seed / "AGENTS.md")
                shutil.copytree(task / "environment/ldm-resources", seed / ".ldm-resources")
                write_json(pi_dir / "models.json", custom_models_json(base_url, provider.api, pi_models_entry(model)))
                shutil.copyfile(task / "environment/ldm-agent/settings.json", pi_dir / "settings.json")
                layout_out = TaskLayout.apply(prov, s_id, layout=layout, workspace_seed=seed, inputs=task / "environment/inputs",
                                              extra={"/opt/ldm-agent": task / "environment/ldm-agent"}, writable=("/logs/agent", "/tmp/harbor-pi-agent"))
                put_tree(prov, s_id, pi_dir, "/tmp/harbor-pi-agent", owner=layout_out.get("user", "root"), mode="u+rwX")
            _checked_exec(prov, s_id, "mkdir -p /ldm/run", "failed to create /ldm/run")
            prov.write(s_id, "/ldm/run/instruction", task / "instruction.md")
            bin_dir = None
            if pi_mode == "bundle":
                prov.write(s_id, "/ldm/pi-bundle.tar.gz", Path(pi_cfg.get("archive") or pi_cfg["bundle"]))
                _checked_exec(prov, s_id, "mkdir -p /opt/ldm-pi && tar -xzf /ldm/pi-bundle.tar.gz -C /opt/ldm-pi && chmod -R a+rX /opt/ldm-pi && rm -f /ldm/pi-bundle.tar.gz", "failed to extract pi bundle", timeout=600)
                bin_dir = str(pi_cfg.get("bin_dir", "/opt/ldm-pi/bin"))
            elif pi_mode == "bootstrap":
                _checked_exec(prov, s_id, str(pi_cfg["command"]), "pi bootstrap failed", timeout=int(pi_cfg.get("timeout_sec", 600)))
                bin_dir = str(pi_cfg["bin_dir"]) if pi_cfg.get("bin_dir") else None
            base_env = TaskLayout.capture_env(prov, s_id, layout_out)
            if bin_dir:
                base_env["PATH"] = f"{bin_dir}:{base_env.get('PATH', '/usr/local/bin:/usr/bin:/bin')}"
            env_out = {**base_env, "LDM_MODEL_KEY": spec.endpoint.api_key, "LDM_NUDGE_MAX": nudge_max, "PI_CODING_AGENT_DIR": "/tmp/harbor-pi-agent"}
            gf = getattr(prov, "guest_env_file", None)
            env_file = gf() if callable(gf) else None
            ver = prov.exec(s_id, TaskLayout.agent_command(layout_out, "pi --version", cwd="/workspace", env=env_out, env_file=env_file), timeout_sec=60)
            if ver.timed_out or ver.exit_code != 0 or (actual := ver.stdout.decode(errors="replace").strip()) != expected_pi:
                v_out = _redact_for_provider(ver.stdout.decode(errors="replace").strip(), prov)
                v_err = _redact_for_provider(ver.stderr.decode(errors="replace").strip(), prov)
                raise SandboxError(f"pi version mismatch: expected {expected_pi!r}, got {v_out!r} (exit={ver.exit_code}, timed_out={ver.timed_out}, stderr={v_err!r})")
            return layout_out, env_out, actual

        try:
            if isinstance(inner_prov, DockerSandbox) and inner_prov.network == "none":
                raise SandboxError(
                    "SandboxEpisodeRunner requires container-to-gateway connectivity, but DockerSandbox "
                    "network='none'; create an --internal Docker network (no public egress) and bind "
                    "gateway.listen/url to its gateway IP"
                )
            if pool is not None:
                rem_after = 0
                if getattr(ctx, "index", None) is not None and getattr(spec, "run_id", None):
                    try:
                        pending_rows = ctx.index.query("tasks", {"run_id": spec.run_id, "kind": "episode", "state": "pending"})
                        cur_case_id = (spec.snapshot.split("/", 1)[0] if getattr(spec, "snapshot", None) else "").lower()
                        cur_backend = case.get("backend") if isinstance(case, Mapping) else getattr(case, "backend", None)
                        rem_after = _count_matching_pending_episodes(
                            pending_rows,
                            run_id=spec.run_id,
                            mapped_img=mapped_img,
                            cur_case_id=cur_case_id,
                            cur_backend=cur_backend,
                            prov_name=prov_name,
                            deploy=ctx.deploy,
                        )
                    except Exception:
                        rem_after = 0
                sid, sb_prov = pool.claim(
                    prov_name,
                    lambda: build_provider(prov_name, ctx.deploy),
                    sb_spec,
                    remaining_after=rem_after,
                )
            else:
                sid = sb_prov.create(sb_spec)
            try:
                applied_layout, env, pi_ver = _prepare_sandbox(sb_prov, sid)
            except (SandboxError, OSError) as setup_exc:
                if pool is None:
                    raise
                logger.warning("standby episode sandbox %s failed pre-run setup (%s); retrying with fresh sandbox", sid, setup_exc)
                try:
                    sb_prov.kill(sid)
                except (SandboxError, OSError) as kill_exc:
                    logger.warning("failed to kill broken standby sandbox %s: %s", sid, kill_exc)
                sid = None
                sb_prov = build_provider(prov_name, ctx.deploy)
                fresh_spec = SandboxSpec.from_profile(sb_prof, mapped_img, min_life_min=(wall_limit + 600) / 60, key=f"ep-{uuid.uuid4().hex[:16]}")
                sid = sb_prov.create(fresh_spec)
                applied_layout, env, pi_ver = _prepare_sandbox(sb_prov, sid)
            pi_cmd = "unset SHLVL && mkdir -p /logs/agent/pi/sessions && " + pi_print_command(model.id, model.thinking, skills, "/logs/agent/pi/sessions", "/logs/agent/pi.txt")
            gf = getattr(sb_prov, "guest_env_file", None)
            env_file = gf() if callable(gf) else None
            def _fetch_and_redact_agent_logs() -> None:
                stage_dir = Path(tempfile.mkdtemp(prefix=".ldm-agent-stage-", dir=str(out.parent)))
                try:
                    get_tree(sb_prov, sid, "/logs/agent", stage_dir)
                    sfn = getattr(sb_prov, "guest_secret_values", None)
                    if callable(sfn) and (secs := sfn()):
                        redact_tree_files(stage_dir, secs)
                    dest = out / "raw/agent"
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if dest.exists():
                        shutil.rmtree(dest)
                    shutil.move(str(stage_dir), str(dest))
                finally:
                    if stage_dir.exists():
                        shutil.rmtree(stage_dir, ignore_errors=True)

            try:
                eres = sb_prov.exec(sid, f"{TaskLayout.agent_command(applied_layout, pi_cmd, cwd='/workspace', env=env, env_file=env_file)} < /ldm/run/instruction", timeout_sec=wall_limit)
                if not eres.timed_out and eres.exit_code is None:
                    raise SandboxUnknownState("sandbox execution returned exit_code=None without timeout")
            except SandboxUnknownState:
                try:
                    _fetch_and_redact_agent_logs()
                except Exception:
                    pass
                raise
            _fetch_and_redact_agent_logs()
            exc_type, finished = ("AgentTimeoutError", False) if eres.timed_out else (None, True)
        except (SandboxError, FileNotFoundError, OSError) as exc:
            err_text = _redact_for_provider(f"{type(exc).__name__}: {exc}", sb_prov or prov_check)
            exc_type, finished, failure_detail = "SandboxError", False, {"error": err_text}
        finally:
            if sid is not None and sb_prov is not None:
                try:
                    sb_prov.kill(sid)
                except (SandboxError, OSError) as exc:
                    logger.warning("failed to kill sandbox %s: %s", sid, exc)
        ex = EpisodeExecution("sandbox", exc_type, finished, pi_ver, time.monotonic() - t0, failure_detail,
                              {"provider": prov_name, "image": mapped_img, "sandbox_id": sid, "layout": applied_layout})
        write_json(out / "raw/exec.json", asdict(ex))
        return ex

def build_episode_runner(kind: str) -> EpisodeRunner:
    if kind in ("harbor", "sandbox"):
        return HarborEpisodeRunner() if kind == "harbor" else SandboxEpisodeRunner()
    raise ValueError(f"unknown episode runner: {kind!r}")
