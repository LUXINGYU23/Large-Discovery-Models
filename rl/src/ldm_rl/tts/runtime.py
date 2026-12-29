"""Teacher Pi sidecar runtime supporting Gondolin and remote sandbox tool backends."""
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

from ldm_rl._util import read_json
from ldm_rl.profile import PROFILE_DIR
from ldm_rl.providers.config import pi_models_entry
from ldm_rl.sandbox.base import SandboxProvider, SandboxSpec
from ldm_rl.sandbox.config import build_provider, load_sandbox_config, map_image
from ldm_rl.sandbox.delta import DeltaCliSandbox
from ldm_rl.sandbox.layout import TaskLayout
from ldm_rl.tts.tool_host import RemoteToolHost
from ldm_rl.tts.transport import DockerTransport, SidecarTransport

_DELTA_LAYOUT = {"user": "ldmagent", "readonly": "permissions", "egress": "open", "hide_platform_dirs": False}
_CONT_TEXT = ("No submission has been accepted. Address any validation errors, "
              "use the available tools as needed, and call submit_candidates with the complete result.")
_SENSITIVE_ENV_EXACT = frozenset({
    "BIO_TOOL_GATEWAY_URL",
    "BIO_TOOL_GATEWAY_TOKEN",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "DEEPSEEK_API_KEY",
    "LDM_MODEL_KEY",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "OSS_ACCESS_KEY_SECRET",
    "OSS_SECURITY_TOKEN",
})
_SAFE_TOKEN_ENV_KEYS = frozenset({"EOS_TOKEN", "BOS_TOKEN", "PAD_TOKEN", "UNK_TOKEN", "SEP_TOKEN", "CLS_TOKEN", "MASK_TOKEN"})
_SENSITIVE_ENV_SUFFIXES = (
    "_TOKEN",
    "_API_KEY",
    "_ACCESS_KEY",
    "_SECRET_KEY",
    "_SECRET",
    "_PASSWORD",
    "_PASSWD",
    "_CREDENTIAL",
    "_CREDENTIALS",
    "_PRIVATE_KEY",
)
_abspath = lambda path: Path(os.path.abspath(os.fspath(path)))


def _is_sensitive_or_dynamic_key(key: str) -> bool:
    upper = key.upper()
    if upper in _SAFE_TOKEN_ENV_KEYS:
        return False
    return upper in _SENSITIVE_ENV_EXACT or upper.endswith(_SENSITIVE_ENV_SUFFIXES)


def _sanitize_base_env(raw: dict, stripped: set[str] | frozenset[str] = ()) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    return {
        str(k): str(v)
        for k, v in raw.items()
        if str(k) not in stripped and not _is_sensitive_or_dynamic_key(str(k))
    }


def sanitize_campaign_artifacts(run_dir: Path, *, stripped_keys: set[str] | frozenset[str] = ()) -> None:
    """Scrub sensitive/dynamic env entries from persisted campaign artifacts before upload.

    Fails closed if an existing sandbox_env.json or run.json cannot be parsed as a JSON object.
    """
    env_path = run_dir / "sandbox_env.json"
    if env_path.is_file():
        persisted = read_json(env_path)
        if not isinstance(persisted, dict):
            raise ValueError(f"invalid sandbox_env.json (expected object): {env_path}")
        clean = _sanitize_base_env(persisted, stripped_keys)
        if clean != persisted:
            atomic_json_write(env_path, clean)
    meta_path = run_dir / "run.json"
    if meta_path.is_file():
        meta = read_json(meta_path)
        if not isinstance(meta, dict):
            raise ValueError(f"invalid run.json (expected object): {meta_path}")
        alignment = meta.get("alignment")
        if isinstance(alignment, dict) and isinstance(alignment.get("guestEnv"), dict):
            raw_guest = alignment["guestEnv"]
            clean_guest = _sanitize_base_env(raw_guest, stripped_keys)
            if clean_guest != raw_guest:
                meta = {**meta, "alignment": {**alignment, "guestEnv": clean_guest}}
                atomic_json_write(meta_path, meta)


class _ManagedHarnessClient:
    def __init__(self, client: HarnessClient, tool_host: RemoteToolHost):
        self._client, self._tool_host = client, tool_host
    __getattr__ = lambda self, name: getattr(self._client, name)
    __exit__ = lambda self, *exc: self.close()
    def __enter__(self):
        self.start()
        return self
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

class TeacherPi:
    """Construct sidecar clients using one read-only profile and tool backend."""
    def __init__(self, case, profile, endpoint, run_dir, *, provider, model, sidecar_image=None, guest_dir=None, guest_cache=None,
                 task_id="discovery_suite", seed=0, cpus=4, guest_memory_mb=8192, sidecar_cpu_overhead=1, sidecar_memory_overhead_mb=1024,
                 transport: SidecarTransport | None = None, tool_backend: str = "gondolin", sandbox_provider: SandboxProvider | None = None,
                 sandbox_profile: dict | None = None, sandbox_provider_name: str | None = None, sandbox_profile_name: str | None = None,
                 deploy: dict | None = None, standby_pool=None):
        if tool_backend not in {"gondolin", "remote"}:
            raise ValueError(f"unsupported tool_backend: {tool_backend!r}")
        self.case, self.profile, self.endpoint, self.provider, self.model = case, profile, endpoint, provider, model
        self.sidecar_image, self.seed, self.task_id, self.tool_backend, self.deploy = sidecar_image, seed, task_id, tool_backend, deploy or {}
        self.standby_pool = standby_pool
        self.guest_dir = Path(guest_dir).resolve() if guest_dir is not None else None
        self.guest_cache = Path(guest_cache).resolve() if guest_cache is not None else None
        self.sidecar_resources = {"cpus": case.campaign["leaves"] * cpus + sidecar_cpu_overhead, "memory_mb": case.campaign["leaves"] * guest_memory_mb + sidecar_memory_overhead_mb,
                                  "cpu_overhead": sidecar_cpu_overhead, "memory_overhead_mb": sidecar_memory_overhead_mb}
        self.url = urlsplit(endpoint.base_url)
        self.port = self.url.port or (443 if self.url.scheme == "https" else 80)
        self.run_dir = _abspath(run_dir) if (transport is not None and transport.kind == "process") else Path(run_dir).resolve()
        if transport is None:
            if not sidecar_image:
                raise ValueError("sidecar_image is required when transport is not provided")
            transport = DockerTransport(sidecar_image, self.run_dir, sidecar_resources=self.sidecar_resources, tool_backend=tool_backend, guest_cache=self.guest_cache, profile_dir=lambda: PROFILE_DIR)
        self.transport, self.relay_url = transport, transport.base_url(endpoint.base_url)
        res_src = self._resource_source()
        if self.transport.kind == "process" and (frozen := res_src / "profile.yaml").is_file():
            self.profile = yaml.safe_load(frozen.read_text(encoding="utf-8"))
        self.guest = self.sandbox_provider = self.sandbox_profile = self.sandbox_provider_name = self.sandbox_profile_name = self.sandbox_layout = self.sandbox_image = self.remote_environment = None
        extra_align: dict = {}
        if tool_backend == "gondolin":
            if self.guest_dir is None or self.guest_cache is None:
                raise ValueError("guest_dir and guest_cache are required when tool_backend is 'gondolin'")
            self.guest, guest_env = load_pi_guest_runtime(self.task_id, self.guest_dir), read_json(self.guest_dir / "env.json")
            extra_align["guestResources"] = {"cpus": cpus, "memoryMb": guest_memory_mb}
        else:
            if sandbox_provider is None or sandbox_profile is None:
                raise ValueError("sandbox_provider and sandbox_profile are required when tool_backend is 'remote'")
            self.sandbox_provider, self.sandbox_profile = sandbox_provider, dict(sandbox_profile)
            self.sandbox_provider_name, self.sandbox_profile_name = sandbox_provider_name or self.sandbox_profile.get("provider"), sandbox_profile_name
            sb_cfg = load_sandbox_config(self.deploy)
            provs = sb_cfg.get("providers") or {}
            is_delta = ((bool(self.sandbox_provider_name) and isinstance(provs, dict) and isinstance(provs.get(self.sandbox_provider_name), dict) and provs[self.sandbox_provider_name].get("type") == "delta_cli")
                        or isinstance(getattr(sandbox_provider, "provider", sandbox_provider), DeltaCliSandbox))
            self.sandbox_layout = {**(dict(_DELTA_LAYOUT) if is_delta else {}), **dict(sb_cfg.get("layout") or {}), **dict(self.sandbox_profile.get("layout") or {})}
            self.sandbox_image = map_image(case.images["agent"], self.sandbox_provider_name, self.deploy) if self.sandbox_provider_name else case.images["agent"]
            self.remote_environment = {"provider": self.sandbox_provider_name, "profile": self.sandbox_profile_name, "image": self.sandbox_image, "layout": dict(self.sandbox_layout)}
            guest_env = _sanitize_base_env(read_json(ep)) if (ep := self.run_dir / "sandbox_env.json").is_file() else {}
        self.alignment = {
            "builtinTools": ["read", "bash", "edit", "write"], "agentsGuestPath": "/workspace/AGENTS.md",
            "appendSystemPrompt": (res_src / self.profile["runtime_md"]).read_text().rstrip("\n"), "promptCwd": "/workspace",
            "shell": ["/bin/bash", "-c"], **extra_align, "guestEnv": guest_env, "readOnlyMounts": {"/workspace/inputs": "/inputs"},
            "budgetMessage": False, "nativeHistory": True, "contextWindow": model.context_window, "gateway": True,
            "compaction": read_json(res_src / "settings.json")["compaction"], "maxContinuations": self.profile["nudge"]["max"], "continuationText": _CONT_TEXT}

    _norm = lambda self, p: _abspath(p) if self.transport.kind == "process" else Path(p).resolve()
    _resource_source = lambda self: self.transport.resources() if self.transport.kind == "process" else PROFILE_DIR
    _close_transport = lambda self: self.transport.close(cleanup=False) if isinstance(self.transport, DockerTransport) else self.transport.close()
    cleanup = lambda self: self.transport.cleanup() if isinstance(self.transport, DockerTransport) else None

    def _provider_env_info(self) -> tuple[dict[str, str], frozenset[str]]:
        overrides_fn = getattr(self.sandbox_provider, "guest_env_overrides", None)
        raw_env = overrides_fn() if callable(overrides_fn) else None
        prov_env = {str(k): str(v) for k, v in raw_env.items()} if isinstance(raw_env, dict) else {}
        secrets_fn = getattr(self.sandbox_provider, "guest_secret_env_keys", None)
        raw_secrets = secrets_fn() if callable(secrets_fn) else ()
        secret_keys = frozenset(str(k) for k in raw_secrets) if raw_secrets else frozenset()
        return prov_env, secret_keys

    def _ensure_sandbox_env(self) -> dict[str, str]:
        assert self.sandbox_provider is not None and self.sandbox_profile is not None and self.sandbox_layout is not None and self.sandbox_image is not None
        prov_env, secret_keys = self._provider_env_info()
        stripped_keys = set(prov_env) | set(secret_keys)
        if (env_path := self.run_dir / "sandbox_env.json").is_file():
            persisted_env = read_json(env_path)
            base_env = _sanitize_base_env(persisted_env, stripped_keys)
            if base_env != persisted_env:
                atomic_json_write(env_path, base_env)
        else:
            spec = SandboxSpec.from_profile(self.sandbox_profile, self.sandbox_image, min_life_min=15, key=f"tts-probe-{self.run_dir.name}-{uuid.uuid4().hex[:8]}")
            sid = self.sandbox_provider.create(spec)
            try:
                with tempfile.TemporaryDirectory() as empty_inputs:
                    applied = TaskLayout.apply(self.sandbox_provider, sid, layout=self.sandbox_layout, workspace_seed=None, inputs=Path(empty_inputs))
                raw_guest_env, self.sandbox_layout = TaskLayout.capture_env(self.sandbox_provider, sid, applied), applied
                self.remote_environment = {"provider": self.sandbox_provider_name, "profile": self.sandbox_profile_name, "image": self.sandbox_image, "layout": dict(applied)}
            finally:
                self.sandbox_provider.kill(sid)
            base_env = _sanitize_base_env(raw_guest_env, stripped_keys)
            atomic_json_write(env_path, base_env)
        # Keep dynamic gateway URLs/tokens out of alignment["guestEnv"] so Pi Harness
        # initializationSha256 remains stable across resume/port rotation.
        self.alignment["guestEnv"] = dict(base_env)
        return dict(base_env)

    def __enter__(self):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if callable(starter := getattr(self.transport, "start", None)):
            starter(self.endpoint.base_url)
        try:
            if self.tool_backend == "remote":
                self._ensure_sandbox_env()
        except BaseException:
            self._close_transport()
            raise
        return self

    def __exit__(self, *exc):
        try:
            self.cleanup()
        finally:
            self._close_transport()
        return False

    def profiles(self, agents_file=None, *, ids=None):
        res_src = self._resource_source()
        agents_host = self._norm(agents_file) if agents_file else res_src / self.profile["agents_md"]
        sidecar_agents, skills_root, skills = self.transport.agents_path(agents_file, self.profile["agents_md"]), self.transport.resources() / "skills", self.profile["skills"]
        return tuple(HarnessProfile(profile_id=ident, agents_path=sidecar_agents, agents_sha256=file_sha256(agents_host),
                                    skill_dirs=tuple(skills_root / n for n in skills), skill_dir_sha256=tuple(directory_sha256(res_src / "skills" / n) for n in skills))
                     for ident in (ids or tuple(f"research_{i:02d}" for i in range(1, 5))))

    def client(self, root, inputs, profiles, contract, *, fork_sources=None, agents_file=None):
        root, inputs = self._norm(root), Path(inputs).resolve()
        root.mkdir(parents=True, exist_ok=True)
        command, wall, is_remote = self.transport.command(root, inputs=inputs, agents_file=agents_file), self.profile["limits"]["wall_time_sec"], self.tool_backend == "remote"
        alignment = {**self.alignment, "continuationText": self.alignment["continuationText"].replace("submit_candidates", contract.tool_name)}
        config = PiHarnessConfig(
            artifact_root=self.transport.artifact_root(root), base_url=self.transport.base_url(self.endpoint.base_url),
            model=self.endpoint.model, campaign_id=self.run_dir.name, task_id=self.task_id, case_id=self.case.case_id,
            seed=self.seed, profiles=tuple(profiles), submission_contract=contract, guest_runtime=None if is_remote else self.guest,
            tool_backend=self.tool_backend, remote_environment=dict(self.remote_environment) if is_remote and self.remote_environment is not None else None,
            tool_extensions=(), mcp_servers=(), context7_enabled=False, thinking=self.model.thinking, api=self.provider.api,
            pi_model=pi_models_entry(self.model), fork_sources=fork_sources or {}, force_first_tool_call=False,
            limits=HarnessLimits(wall_time_seconds=wall, tool_call_budgets={}), alignment=alignment)
        api_key = getattr(self.endpoint, "api_key", None) or "unused"
        if not is_remote:
            return HarnessClient(command, api_key=api_key, config=config, response_timeout_seconds=wall + 300)
        assert self.sandbox_provider is not None and self.sandbox_profile is not None and self.sandbox_layout is not None and self.sandbox_image is not None
        spec_for = lambda pid: SandboxSpec.from_profile(self.sandbox_profile, self.sandbox_image, min_life_min=(wall + 600) / 60,
                                                        key=f"tts-{self.run_dir.name}-{root.name}-{pid}-{uuid.uuid4().hex[:8]}")
        provs = load_sandbox_config(self.deploy).get("providers") or {}
        if self.sandbox_provider_name and isinstance(provs, dict) and self.sandbox_provider_name in provs:
            pname, dep = self.sandbox_provider_name, self.deploy
            prov_factory = lambda: build_provider(pname, dep)
        else:
            sb_p = self.sandbox_provider
            prov_factory = lambda: sb_p
        tool_host = RemoteToolHost(self.sandbox_provider, spec_for, self.sandbox_layout, artifact_root=root, mounts={"/workspace/inputs": inputs},
                                   owner=f"tts:{self.run_dir.name}:{root.name}", guest_env=self.alignment.get("guestEnv"), default_exec_timeout_sec=float(wall),
                                   standby_pool=self.standby_pool, standby_provider_name=self.sandbox_provider_name, expected_opens=len(profiles),
                                   provider_factory=prov_factory)
        return _ManagedHarnessClient(HarnessClient(command, api_key=api_key, config=config, response_timeout_seconds=wall + 900, tool_handler=tool_host), tool_host)
