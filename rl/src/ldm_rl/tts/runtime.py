"""Teacher Pi sidecar runtime supporting Gondolin and remote sandbox tool backends."""

import json
import math
import os
import tempfile
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import yaml
from ldm_tts.engine.run_store import atomic_json_write
from ldm_tts.harness import HarnessClient, HarnessLimits, HarnessProfile
from ldm_tts.harness.pi import PiHarnessConfig
from ldm_tts.harness.pi_guest import load_pi_guest_runtime
from ldm_tts.harness.protocol import directory_sha256, file_sha256

from ldm_rl.profile import PROFILE_DIR
from ldm_rl.providers.config import pi_models_entry
from ldm_rl.sandbox.base import SandboxProvider, SandboxSpec
from ldm_rl.sandbox.config import load_sandbox_config, map_image
from ldm_rl.sandbox.delta import DeltaCliSandbox
from ldm_rl.sandbox.layout import TaskLayout
from ldm_rl.tts.tool_host import RemoteToolHost
from ldm_rl.tts.transport import DockerTransport, SidecarTransport

_DELTA_DEFAULT_LAYOUT: dict[str, object] = {
    "user": "ldmagent",
    "readonly": "permissions",
    "egress": "open",
    "hide_platform_dirs": False,
}


def _abspath(path: Path | str) -> Path:
    return Path(os.path.abspath(os.fspath(path)))


def _is_delta_cli_provider(provider: SandboxProvider | None, provider_name: str | None, sandbox_cfg: dict) -> bool:
    if provider_name:
        providers_cfg = sandbox_cfg.get("providers") or {}
        if isinstance(providers_cfg, dict):
            entry = providers_cfg.get(provider_name)
            if isinstance(entry, dict) and entry.get("type") == "delta_cli":
                return True
    inner = getattr(provider, "provider", provider)
    return isinstance(inner, DeltaCliSandbox)


def _load_frozen_profile(resource_dir: Path, fallback: dict) -> dict:
    profile_path = resource_dir / "profile.yaml"
    if profile_path.is_file():
        return yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    return fallback


class _ManagedHarnessClient:
    """Wrap HarnessClient so RemoteToolHost is always closed after client shutdown."""

    def __init__(self, client: HarnessClient, tool_host: RemoteToolHost):
        self._client = client
        self._tool_host = tool_host

    def __getattr__(self, name: str):
        return getattr(self._client, name)

    def start(self) -> None:
        try:
            self._client.start()
        except BaseException:
            self._tool_host.close()
            raise

    def close(self) -> None:
        try:
            self._client.close()
        finally:
            self._tool_host.close()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class TeacherPi:
    """Construct sidecar clients using one read-only profile and tool backend."""

    def __init__(
        self,
        case,
        profile,
        endpoint,
        run_dir,
        *,
        provider,
        model,
        sidecar_image=None,
        guest_dir=None,
        guest_cache=None,
        task_id="discovery_suite",
        seed=0,
        cpus=4,
        guest_memory_mb=8192,
        sidecar_cpu_overhead=1,
        sidecar_memory_overhead_mb=1024,
        transport: SidecarTransport | None = None,
        tool_backend: str = "gondolin",
        sandbox_provider: SandboxProvider | None = None,
        sandbox_profile: dict | None = None,
        sandbox_provider_name: str | None = None,
        sandbox_profile_name: str | None = None,
        deploy: dict | None = None,
    ):
        if tool_backend not in {"gondolin", "remote"}:
            raise ValueError(f"unsupported tool_backend: {tool_backend!r}")
        self.case = case
        self.profile = profile
        self.endpoint = endpoint
        self.run_dir = (
            _abspath(run_dir)
            if (transport is not None and transport.kind == "process")
            else Path(run_dir).resolve()
        )
        self.provider, self.model = provider, model
        self.sidecar_image = sidecar_image
        self.guest_dir = Path(guest_dir).resolve() if guest_dir is not None else None
        self.guest_cache = Path(guest_cache).resolve() if guest_cache is not None else None
        self.seed = seed
        self.task_id = task_id
        self.tool_backend = tool_backend
        self.deploy = deploy or {}
        self.sidecar_resources = {
            "cpus": case.campaign["leaves"] * cpus + sidecar_cpu_overhead,
            "memory_mb": case.campaign["leaves"] * guest_memory_mb + sidecar_memory_overhead_mb,
            "cpu_overhead": sidecar_cpu_overhead,
            "memory_overhead_mb": sidecar_memory_overhead_mb,
        }
        self.url = urlsplit(endpoint.base_url)
        self.port = self.url.port or (443 if self.url.scheme == "https" else 80)

        if transport is not None:
            self.transport = transport
        else:
            if not sidecar_image:
                raise ValueError("sidecar_image is required when transport is not provided")
            self.transport = DockerTransport(
                sidecar_image,
                self.run_dir,
                sidecar_resources=self.sidecar_resources,
                tool_backend=tool_backend,
                guest_cache=self.guest_cache,
                profile_dir=lambda: PROFILE_DIR,
            )
        self.relay_url = self.transport.base_url(endpoint.base_url)

        resource_source = self._resource_source()
        if self.transport.kind == "process":
            self.profile = _load_frozen_profile(resource_source, fallback=profile)
        active_profile = self.profile
        if tool_backend == "gondolin":
            if self.guest_dir is None or self.guest_cache is None:
                raise ValueError("guest_dir and guest_cache are required when tool_backend is 'gondolin'")
            self.guest = load_pi_guest_runtime(self.task_id, self.guest_dir)
            self.sandbox_provider = None
            self.sandbox_profile = None
            self.sandbox_provider_name = None
            self.sandbox_profile_name = None
            self.sandbox_layout = None
            self.sandbox_image = None
            self.remote_environment = None
            self.alignment = {
                "builtinTools": ["read", "bash", "edit", "write"],
                "appendSystemPrompt": (resource_source / active_profile["runtime_md"]).read_text().rstrip("\n"),
                "agentsGuestPath": "/workspace/AGENTS.md",
                "promptCwd": "/workspace",
                "shell": ["/bin/bash", "-c"],
                "guestResources": {"cpus": cpus, "memoryMb": guest_memory_mb},
                "guestEnv": json.loads((self.guest_dir / "env.json").read_text()),
                "readOnlyMounts": {"/workspace/inputs": "/inputs"},
                "budgetMessage": False,
                "nativeHistory": True,
                "contextWindow": model.context_window,
                "gateway": True,
                "compaction": json.loads((resource_source / "settings.json").read_text())["compaction"],
                "maxContinuations": active_profile["nudge"]["max"],
                "continuationText": "No submission has been accepted. Address any validation errors, "
                "use the available tools as needed, and call submit_candidates with the complete result.",
            }
        else:
            if sandbox_provider is None:
                raise ValueError("sandbox_provider is required when tool_backend is 'remote'")
            if sandbox_profile is None:
                raise ValueError("sandbox_profile is required when tool_backend is 'remote'")
            self.guest = None
            self.sandbox_provider = sandbox_provider
            self.sandbox_profile = dict(sandbox_profile)
            self.sandbox_provider_name = sandbox_provider_name or self.sandbox_profile.get("provider")
            self.sandbox_profile_name = sandbox_profile_name
            sandbox_cfg = load_sandbox_config(self.deploy)
            base_layout = (
                dict(_DELTA_DEFAULT_LAYOUT)
                if _is_delta_cli_provider(sandbox_provider, self.sandbox_provider_name, sandbox_cfg)
                else {}
            )
            self.sandbox_layout = {
                **base_layout,
                **dict(sandbox_cfg.get("layout") or {}),
                **dict(self.sandbox_profile.get("layout") or {}),
            }
            logical_image = case.images["agent"]
            self.sandbox_image = (
                map_image(logical_image, self.sandbox_provider_name, self.deploy)
                if self.sandbox_provider_name
                else logical_image
            )
            self.remote_environment = {
                "provider": self.sandbox_provider_name,
                "profile": self.sandbox_profile_name,
                "image": self.sandbox_image,
                "layout": dict(self.sandbox_layout),
            }
            env_path = self.run_dir / "sandbox_env.json"
            guest_env = json.loads(env_path.read_text(encoding="utf-8")) if env_path.is_file() else {}
            self.alignment = {
                "builtinTools": ["read", "bash", "edit", "write"],
                "appendSystemPrompt": (resource_source / active_profile["runtime_md"]).read_text().rstrip("\n"),
                "agentsGuestPath": "/workspace/AGENTS.md",
                "promptCwd": "/workspace",
                "shell": ["/bin/bash", "-c"],
                "guestEnv": guest_env,
                "readOnlyMounts": {"/workspace/inputs": "/inputs"},
                "budgetMessage": False,
                "nativeHistory": True,
                "contextWindow": model.context_window,
                "gateway": True,
                "compaction": json.loads((resource_source / "settings.json").read_text())["compaction"],
                "maxContinuations": active_profile["nudge"]["max"],
                "continuationText": "No submission has been accepted. Address any validation errors, "
                "use the available tools as needed, and call submit_candidates with the complete result.",
            }

    def _resource_source(self) -> Path:
        if self.transport.kind == "process":
            return self.transport.resources()
        return PROFILE_DIR

    def _ensure_sandbox_env(self) -> dict[str, str]:
        assert self.sandbox_provider is not None and self.sandbox_profile is not None
        assert self.sandbox_layout is not None and self.sandbox_image is not None
        env_path = self.run_dir / "sandbox_env.json"
        if env_path.is_file():
            guest_env = json.loads(env_path.read_text(encoding="utf-8"))
        else:
            sb_profile = self.sandbox_profile
            spec = SandboxSpec(
                image=self.sandbox_image,
                cpu=int(sb_profile.get("cpu", 4)),
                memory=str(sb_profile.get("memory", "8Gi")),
                gpu=int(sb_profile.get("gpu", 0)),
                gpu_mem=int(sb_profile["gpu_mem"]) if sb_profile.get("gpu_mem") is not None else None,
                gpu_type=sb_profile.get("gpu_type"),
                max_life_min=max(int(sb_profile.get("max_life_min", 60)), 15),
                ready_timeout_sec=int(sb_profile.get("ready_timeout_sec", 600)),
                shared_workspace=False,
                key=f"tts-probe-{self.run_dir.name}-{uuid.uuid4().hex[:8]}",
            )
            sid = self.sandbox_provider.create(spec)
            try:
                with tempfile.TemporaryDirectory() as empty_inputs:
                    applied = TaskLayout.apply(
                        self.sandbox_provider,
                        sid,
                        layout=self.sandbox_layout,
                        workspace_seed=None,
                        inputs=Path(empty_inputs),
                    )
                guest_env = TaskLayout.capture_env(self.sandbox_provider, sid, applied)
                self.sandbox_layout = applied
                self.remote_environment = {
                    "provider": self.sandbox_provider_name,
                    "profile": self.sandbox_profile_name,
                    "image": self.sandbox_image,
                    "layout": dict(applied),
                }
            finally:
                self.sandbox_provider.kill(sid)
            atomic_json_write(env_path, guest_env)
        self.alignment["guestEnv"] = guest_env
        return guest_env

    def __enter__(self):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        starter = getattr(self.transport, "start", None)
        if callable(starter):
            starter(self.endpoint.base_url)
        try:
            if self.tool_backend == "remote":
                self._ensure_sandbox_env()
        except BaseException:
            if isinstance(self.transport, DockerTransport):
                self.transport.close(cleanup=False)
            else:
                self.transport.close()
            raise
        return self

    def __exit__(self, *exc):
        try:
            self.cleanup()
        finally:
            if isinstance(self.transport, DockerTransport):
                self.transport.close(cleanup=False)
            else:
                self.transport.close()
        return False

    def cleanup(self):
        if isinstance(self.transport, DockerTransport):
            self.transport.cleanup()

    def profiles(self, agents_file=None, *, ids=None):
        resource_source = self._resource_source()
        if agents_file:
            agents_host = _abspath(agents_file) if self.transport.kind == "process" else Path(agents_file).resolve()
        else:
            agents_host = resource_source / self.profile["agents_md"]
        sidecar_agents = self.transport.agents_path(agents_file, self.profile["agents_md"])
        sidecar_skills_root = self.transport.resources() / "skills"
        skills = self.profile["skills"]
        return tuple(
            HarnessProfile(
                profile_id=identity,
                agents_path=sidecar_agents,
                agents_sha256=file_sha256(agents_host),
                skill_dirs=tuple(sidecar_skills_root / name for name in skills),
                skill_dir_sha256=tuple(directory_sha256(resource_source / "skills" / name) for name in skills),
            )
            for identity in (ids or tuple(f"research_{i:02d}" for i in range(1, 5)))
        )

    def client(self, root, inputs, profiles, contract, *, fork_sources=None, agents_file=None):
        root = _abspath(root) if self.transport.kind == "process" else Path(root).resolve()
        inputs = Path(inputs).resolve()
        root.mkdir(parents=True, exist_ok=True)
        command = self.transport.command(root, inputs=inputs, agents_file=agents_file)
        wall = self.profile["limits"]["wall_time_sec"]
        alignment = {
            **self.alignment,
            "continuationText": self.alignment["continuationText"].replace(
                "submit_candidates", contract.tool_name
            ),
        }
        base_url = self.transport.base_url(self.endpoint.base_url)
        sidecar_root = self.transport.artifact_root(root)
        if self.tool_backend == "gondolin":
            config = PiHarnessConfig(
                artifact_root=sidecar_root,
                base_url=base_url,
                model=self.endpoint.model,
                campaign_id=self.run_dir.name,
                task_id=self.task_id,
                case_id=self.case.case_id,
                seed=self.seed,
                profiles=tuple(profiles),
                submission_contract=contract,
                guest_runtime=self.guest,
                tool_extensions=(),
                mcp_servers=(),
                context7_enabled=False,
                thinking=self.model.thinking,
                api=self.provider.api,
                pi_model=pi_models_entry(self.model),
                fork_sources=fork_sources or {},
                force_first_tool_call=False,
                limits=HarnessLimits(wall_time_seconds=wall, tool_call_budgets={}),
                alignment=alignment,
            )
            return HarnessClient(command, api_key="unused", config=config, response_timeout_seconds=wall + 300)

        assert self.sandbox_provider is not None and self.sandbox_profile is not None
        assert self.sandbox_layout is not None and self.sandbox_image is not None
        sb_profile = self.sandbox_profile
        pool_label = root.name

        def spec_for(profile_id: str) -> SandboxSpec:
            return SandboxSpec(
                image=self.sandbox_image,
                cpu=int(sb_profile.get("cpu", 4)),
                memory=str(sb_profile.get("memory", "8Gi")),
                gpu=int(sb_profile.get("gpu", 0)),
                gpu_mem=int(sb_profile["gpu_mem"]) if sb_profile.get("gpu_mem") is not None else None,
                gpu_type=sb_profile.get("gpu_type"),
                max_life_min=max(int(sb_profile.get("max_life_min", 60)), math.ceil((wall + 600) / 60)),
                ready_timeout_sec=int(sb_profile.get("ready_timeout_sec", 600)),
                shared_workspace=False,
                key=f"tts-{self.run_dir.name}-{pool_label}-{profile_id}-{uuid.uuid4().hex[:8]}",
            )

        tool_host = RemoteToolHost(
            self.sandbox_provider,
            spec_for,
            self.sandbox_layout,
            artifact_root=root,
            mounts={"/workspace/inputs": inputs},
            owner=f"tts:{self.run_dir.name}:{pool_label}",
            guest_env=self.alignment.get("guestEnv"),
            default_exec_timeout_sec=float(wall),
        )
        config = PiHarnessConfig(
            artifact_root=sidecar_root,
            base_url=base_url,
            model=self.endpoint.model,
            campaign_id=self.run_dir.name,
            task_id=self.task_id,
            case_id=self.case.case_id,
            seed=self.seed,
            profiles=tuple(profiles),
            submission_contract=contract,
            guest_runtime=None,
            tool_backend="remote",
            remote_environment=dict(self.remote_environment) if self.remote_environment is not None else None,
            tool_extensions=(),
            mcp_servers=(),
            context7_enabled=False,
            thinking=self.model.thinking,
            api=self.provider.api,
            pi_model=pi_models_entry(self.model),
            fork_sources=fork_sources or {},
            force_first_tool_call=False,
            limits=HarnessLimits(wall_time_seconds=wall, tool_call_budgets={}),
            alignment=alignment,
        )
        client = HarnessClient(
            command,
            api_key="unused",
            config=config,
            response_timeout_seconds=wall + 900,
            tool_handler=tool_host,
        )
        return _ManagedHarnessClient(client, tool_host)
