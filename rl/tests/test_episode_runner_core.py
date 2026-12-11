"""Unit tests for SandboxEpisodeRunner against FakeSandboxProvider."""

import json
import math
import os
import re
import subprocess
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from ldm_rl.episode import run_episode as run_module
from ldm_rl.episode.pi_command import custom_models_json
from ldm_rl.episode.runners import HarborEpisodeRunner, SandboxEpisodeRunner
from ldm_rl.episode.spec import EpisodeSpec, ModelEndpoint, episode_dir
from ldm_rl.episode.status import classify
from ldm_rl.profile import PROFILE_DIR
from ldm_rl.providers.config import ModelSpec, ProviderConfig, pi_models_entry
from ldm_rl.sandbox.base import (
    ExecResult,
    SandboxCreateError,
    SandboxGone,
    SandboxTransferError,
    SandboxUnknownState,
)
from ldm_rl.sandbox.config import Execution
from ldm_rl.sandbox.fake import FakeSandboxProvider


class EpisodeFakeSandbox(FakeSandboxProvider):
    """FakeSandboxProvider extended to map /opt, /logs and optional fake pi."""

    def __init__(self, tmp_path: Path | None = None, *, pi_script: str | None = None):
        super().__init__()
        _ = tmp_path
        self.exec_commands = []
        self.written_paths = []
        self.snapshots_before_kill = {}
        if pi_script is not None:
            pi = self._bin_dir / "pi"
            pi.write_text(pi_script, encoding="utf-8")
            pi.chmod(0o755)

    def _remap(self, sid: str, command: str) -> str:
        root = self._path(sid, "/")
        command = re.sub(
            r"(?<![\w])/(workspace|ldm|opt|logs)(?=/|[\s\'\";]|$)",
            lambda m: str(root / m.group(1)),
            command,
        )
        return re.sub(
            r"(?<![\w])/tmp/harbor-pi-agent(?=/|[\s\'\";]|$)",
            str(root / "tmp/harbor-pi-agent"),
            command,
        )

    def write(self, sandbox_id, path, source):
        self.written_paths.append(path)
        super().write(sandbox_id, path, source)

    def exec(self, sandbox_id, command, *, timeout_sec, cancel=None):
        self.exec_commands.append((command, timeout_sec))
        if self.on_exec is not None:
            override = self.on_exec(sandbox_id, command, timeout_sec)
            if override is not None:
                return override
        root = self._path(sandbox_id, "/")
        remapped = self._remap(sandbox_id, command)
        start = time.monotonic()
        env = {**os.environ, "PATH": f"{self._bin_dir}:{os.environ.get('PATH', '')}"}
        try:
            proc = subprocess.run(
                remapped, shell=True, cwd=root, capture_output=True, timeout=timeout_sec, env=env
            )
            return ExecResult(proc.returncode, proc.stdout, proc.stderr, False, time.monotonic() - start)
        except subprocess.TimeoutExpired as exc:
            return ExecResult(None, exc.stdout or b"", exc.stderr or b"", True, time.monotonic() - start)

    def kill(self, sandbox_id):
        path = self.sandboxes.get(sandbox_id)
        if path is not None and path.exists():
            subprocess.run(["chmod", "-R", "u+rwX", str(path)], check=False)
            files = [
                (Path(dirpath) / filename).relative_to(path).as_posix()
                for dirpath, _, filenames in os.walk(path, followlinks=True)
                for filename in filenames
            ]
            self.snapshots_before_kill[sandbox_id] = sorted(files)
        super().kill(sandbox_id)


def _make_snapshot(root: Path) -> Path:
    snap = root / "snapshots/dev_d085/smoke/r0"
    (snap / "visible").mkdir(parents=True)
    (snap / "private").mkdir(parents=True)
    (snap / "meta.json").write_text(json.dumps({"case_id": "dev_d085", "source_run": "smoke", "round": 0}))
    (snap / "visible/task.md").write_text("Propose a candidate JSON.\n")
    (snap / "visible/state.json").write_text(json.dumps({
        "round": 0, "rounds_total": 5, "remaining_evaluations": 10,
        "direction": "minimize", "metric": "objective",
    }))
    (snap / "visible/history.json").write_text('{"observations": []}')
    (snap / "private/secret_ref.json").write_text('{"secret": "DO_NOT_LEAK"}')
    return snap


def _make_model_and_provider():
    model = ModelSpec(
        "fake-model", 262144, 32768, "high", "plaintext", {}, {"reasoning": True, "input": ["text"]}
    )
    provider = ProviderConfig(
        "test", "openai-responses", "http://upstream/v1", "none", None, {}, {}, "max_output_tokens",
        {"fake-model": model},
    )
    return provider, model


def _make_case():
    return SimpleNamespace(
        case_id="dev_d085",
        version="1",
        images={"agent": "logical-agent:v1", "scorer": "logical-scorer:v1"},
        candidate={"submit_max": 4, "suffixes": [".json"], "max_bytes": 8192},
    )


def _default_pi_script(version="0.85.1", exit_code=0, write_submission=True):
    sub_block = ""
    if write_submission:
        sub_block = (
            'mkdir -p "$LOG_DIR/submission/files"\n'
            'printf \'{"x":1}\' > "$LOG_DIR/submission/files/0.json"\n'
            'printf \'[{"ordinal":0,"relative_path":"c.json","file":"files/0.json","size_bytes":7}]\' '
            '> "$LOG_DIR/submission/submission.json"\n'
        )
    return (
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then\n'
        f'  printf "{version}\\n"\n'
        "  exit 0\n"
        "fi\n"
        'SESSION_DIR=""\n'
        'while [ "$#" -gt 0 ]; do\n'
        '  if [ "$1" = "--session-dir" ]; then\n'
        '    SESSION_DIR="$2"\n'
        "    shift 2\n"
        "  else\n"
        "    shift\n"
        "  fi\n"
        "done\n"
        'LOG_DIR=$(dirname "$(dirname "$SESSION_DIR")")\n'
        'cat > "$LOG_DIR/received_instruction.txt"\n'
        'printf "%s|%s|%s" "$LDM_MODEL_KEY" "$LDM_NUDGE_MAX" "$PI_CODING_AGENT_DIR" > "$LOG_DIR/env_seen.txt"\n'
        'printf "%s" "${SHLVL-unset}" > "$LOG_DIR/shlvl_seen.txt"\n'
        "bash -c 'printf \"%s\" \"$SHLVL\"' > \"$LOG_DIR/bash_shlvl.txt\"\n"
        'mkdir -p "$SESSION_DIR"\n'
        'printf \'{"type":"session"}\\n\' > "$SESSION_DIR/s1.jsonl"\n'
        f"{sub_block}"
        'printf \'{"type":"done"}\\n\'\n'
        f"exit {exit_code}\n"
    )


def _make_ctx(
    tmp_path: Path, provider, *, layout=None, pi_runtime=None, profile_layout=None, provider_type="docker"
):
    sandbox_cfg = {
        "providers": {"fake": {"type": provider_type}},
        "profiles": {
            "task-cpu": {
                "provider": "fake",
                "cpu": 4,
                "memory": "8Gi",
                "gpu": 0,
                "max_life_min": 30,
                **({"layout": profile_layout} if profile_layout is not None else {}),
            }
        },
        "images": {"fake": {"logical-agent:v1": "platform-agent:v1"}},
        "default_profile": "task-cpu",
    }
    if layout is not None:
        sandbox_cfg["layout"] = layout
    if pi_runtime is not None:
        sandbox_cfg["runtime"] = {"pi": pi_runtime}
    return SimpleNamespace(
        data_root=tmp_path,
        providers={"test": provider},
        gateway_url="http://gw:8900",
        deploy={"sandbox": sandbox_cfg},
        execution=Execution(episode="sandbox", profile="task-cpu"),
        storage=SimpleNamespace(put_tree=lambda *a, **kw: None),
        index=SimpleNamespace(upsert=lambda *a: None),
    )


@pytest.mark.parametrize("layout", [
    {"user": "ldmagent", "readonly": "permissions", "egress": "open", "hide_platform_dirs": False},
    {"user": "root", "readonly": "bind_mount", "egress": "open", "hide_platform_dirs": False},
])
def test_sandbox_runner_uploads_files_and_redirects_stdin_outside_agent_command(tmp_path, monkeypatch, layout):
    fake = EpisodeFakeSandbox(tmp_path, pi_script=_default_pi_script())
    monkeypatch.setattr("ldm_rl.episode.runners.build_provider", lambda name, deploy: fake)

    snapshot = _make_snapshot(tmp_path)
    provider, model = _make_model_and_provider()
    case = _make_case()
    ctx = _make_ctx(tmp_path, provider, layout=layout)
    spec = EpisodeSpec("run1", "dev_d085/smoke/r0", ModelEndpoint("test", "fake-model", "http://gw:8900", "tok-key"), 1, "g", 0)
    out = episode_dir(tmp_path, spec)
    out.mkdir(parents=True)

    execution = SandboxEpisodeRunner().run(
        out=out, snapshot=snapshot, case=case, profile=PROFILE_DIR, spec=spec,
        provider=provider, model=model, base_url="http://gw:8900/r/ep1", gateway_host="gw", ctx=ctx,
    )

    assert execution.runner == "sandbox"
    assert execution.exception_type is None
    assert execution.finished is True
    assert execution.pi_version == "0.85.1"
    assert execution.failure_detail is None
    assert execution.environment["provider"] == "fake"
    assert execution.environment["image"] == "platform-agent:v1"
    assert execution.environment["layout"] == layout

    # SandboxSpec invariants: shared_workspace=False, mapped image, max_life_min >= ceil((1800+600)/60)=40
    assert len(fake.created_specs) == 1
    sb_spec = fake.created_specs[0]
    assert sb_spec.shared_workspace is False
    assert sb_spec.image == "platform-agent:v1"
    assert sb_spec.max_life_min == math.ceil((1800 + 600) / 60)
    assert sb_spec.key.startswith("ep-")
    assert fake.killed == [execution.environment["sandbox_id"]]

    # Uploaded files mirror templates/Dockerfile and exclude private/
    files = set(fake.snapshots_before_kill[execution.environment["sandbox_id"]])
    assert "workspace/AGENTS.md" in files
    assert "workspace/inputs/task.md" in files
    assert "workspace/inputs/state.json" in files
    assert "workspace/inputs/history.json" in files
    assert any(f.startswith("workspace/.ldm-resources/skills/0/experimental-design/") for f in files)
    assert "opt/ldm-agent/runtime.md" in files
    assert "opt/ldm-agent/contract.json" in files
    assert "opt/ldm-agent/submit_candidates.ts" in files
    assert "opt/ldm-agent/settings.json" in files
    assert "tmp/harbor-pi-agent/models.json" in files
    assert "tmp/harbor-pi-agent/settings.json" in files
    assert "ldm/run/instruction" in files
    assert not any("secret_ref" in f or "private" in f for f in files)
    # /tmp/harbor-pi-agent must stay writable (Pi writes settings.json.lock and auth.json there)
    subcmds = [part.strip() for cmd, _ in fake.exec_commands for part in cmd.split("&&")]
    assert not any("remount,bind,ro /tmp/harbor-pi-agent" in sub for sub in subcmds)
    assert not any("chmod -R a+rX,a-w" in sub and "/tmp/harbor-pi-agent" in sub for sub in subcmds)

    # Instruction stdin redirection is OUTSIDE TaskLayout.agent_command
    pi_cmds = [cmd for cmd, _ in fake.exec_commands if "pi --print --mode json" in cmd]
    assert len(pi_cmds) == 1
    assert pi_cmds[0].endswith(" < /ldm/run/instruction")
    if layout["user"] != "root":
        assert pi_cmds[0].startswith("uid=$(id -u ldmagent) && gid=$(id -g ldmagent) && { exec setpriv ")
        assert "--init-groups --inh-caps=-all -- " in pi_cmds[0]
        # Redirection appears outside the setpriv compound block, not inside bash -c '...'
        before_redir = pi_cmds[0].removesuffix(" < /ldm/run/instruction")
        assert before_redir.endswith("; }")
        assert "< /ldm/run/instruction" not in before_redir

    # Pulled artifacts preserve stdin instruction, env, session, submission, pi.txt, and exec.json
    assert "PI_CODING_AGENT_DIR=/tmp/harbor-pi-agent" in pi_cmds[0]
    task_instruction = next((tmp_path / "tasks").rglob("instruction.md")).read_text()
    assert (out / "raw/agent/received_instruction.txt").read_text() == task_instruction
    env_seen = (out / "raw/agent/env_seen.txt").read_text()
    assert env_seen.startswith("tok-key|2|") and env_seen.endswith("/tmp/harbor-pi-agent")
    assert (out / "raw/agent/shlvl_seen.txt").read_text() == "unset"
    assert (out / "raw/agent/bash_shlvl.txt").read_text() == "1"
    assert (out / "raw/agent/pi/sessions/s1.jsonl").is_file()
    assert (out / "raw/agent/pi.txt").is_file()
    assert (out / "raw/agent/submission/submission.json").is_file()
    assert json.loads((out / "raw/exec.json").read_text())["runner"] == "sandbox"


def test_sandbox_runner_models_json_matches_helper(tmp_path, monkeypatch):
    captured_models = {}
    fake = EpisodeFakeSandbox(tmp_path, pi_script=_default_pi_script())
    orig_kill = fake.kill

    def capture_before_kill(sid):
        p = fake.sandboxes[sid] / "tmp/harbor-pi-agent/models.json"
        if p.is_file():
            captured_models["data"] = json.loads(p.read_text())
        orig_kill(sid)

    monkeypatch.setattr(fake, "kill", capture_before_kill)
    monkeypatch.setattr("ldm_rl.episode.runners.build_provider", lambda name, deploy: fake)

    snapshot = _make_snapshot(tmp_path)
    provider, model = _make_model_and_provider()
    ctx = _make_ctx(tmp_path, provider, layout={"user": "root", "readonly": "bind_mount", "egress": "open"})
    spec = EpisodeSpec("run1", "dev_d085/smoke/r0", ModelEndpoint("test", "fake-model", "http://gw:8900"), 1, "g", 0)
    out = episode_dir(tmp_path, spec)
    out.mkdir(parents=True)

    SandboxEpisodeRunner().run(
        out=out, snapshot=snapshot, case=_make_case(), profile=PROFILE_DIR, spec=spec,
        provider=provider, model=model, base_url="http://gw:8900/k/tok/r/ep1", gateway_host="gw", ctx=ctx,
    )
    assert captured_models["data"] == custom_models_json(
        "http://gw:8900/k/tok/r/ep1", provider.api, pi_models_entry(model)
    )


def test_sandbox_runner_pi_version_mismatch_maps_to_env_error_and_kills(tmp_path, monkeypatch):
    fake = EpisodeFakeSandbox(tmp_path, pi_script=_default_pi_script(version="0.84.0"))
    monkeypatch.setattr("ldm_rl.episode.runners.build_provider", lambda name, deploy: fake)

    snapshot = _make_snapshot(tmp_path)
    provider, model = _make_model_and_provider()
    ctx = _make_ctx(tmp_path, provider, layout={"user": "root", "readonly": "bind_mount", "egress": "open"})
    spec = EpisodeSpec("run1", "dev_d085/smoke/r0", ModelEndpoint("test", "fake-model", "http://gw:8900"), 1, "g", 0)
    out = episode_dir(tmp_path, spec)
    out.mkdir(parents=True)

    execution = SandboxEpisodeRunner().run(
        out=out, snapshot=snapshot, case=_make_case(), profile=PROFILE_DIR, spec=spec,
        provider=provider, model=model, base_url="http://gw:8900/r/ep1", gateway_host="gw", ctx=ctx,
    )
    assert execution.exception_type == "SandboxError"
    assert execution.finished is False
    assert execution.pi_version is None
    assert "pi version mismatch" in execution.failure_detail["error"]
    assert fake.killed == [execution.environment["sandbox_id"]]
    assert classify(out) == ("infra_failure", "env_error")


def test_sandbox_runner_timeout_pulls_partial_artifacts_and_kills(tmp_path, monkeypatch):
    fake = EpisodeFakeSandbox(tmp_path, pi_script=_default_pi_script())

    def on_exec(sid, command, timeout_sec):
        if "pi --print --mode json" in command:
            sessions = fake.sandboxes[sid] / "logs/agent/pi/sessions"
            sessions.mkdir(parents=True, exist_ok=True)
            (sessions / "partial.jsonl").write_text('{"type":"partial"}\n')
            return ExecResult(None, b"", b"", True, 1.5)
        return None

    fake.on_exec = on_exec
    monkeypatch.setattr("ldm_rl.episode.runners.build_provider", lambda name, deploy: fake)

    snapshot = _make_snapshot(tmp_path)
    provider, model = _make_model_and_provider()
    ctx = _make_ctx(tmp_path, provider, layout={"user": "root", "readonly": "bind_mount", "egress": "open"})
    spec = EpisodeSpec("run1", "dev_d085/smoke/r0", ModelEndpoint("test", "fake-model", "http://gw:8900"), 1, "g", 0)
    out = episode_dir(tmp_path, spec)
    out.mkdir(parents=True)

    execution = SandboxEpisodeRunner().run(
        out=out, snapshot=snapshot, case=_make_case(), profile=PROFILE_DIR, spec=spec,
        provider=provider, model=model, base_url="http://gw:8900/r/ep1", gateway_host="gw", ctx=ctx,
    )
    assert execution.exception_type == "AgentTimeoutError"
    assert execution.finished is False
    assert (out / "raw/agent/pi/sessions/partial.jsonl").is_file()
    assert fake.killed == [execution.environment["sandbox_id"]]


def test_sandbox_runner_exit_code_none_without_timeout_maps_to_sandbox_error(tmp_path, monkeypatch):
    fake = EpisodeFakeSandbox(tmp_path, pi_script=_default_pi_script())
    fake.on_exec = lambda sid, cmd, t: ExecResult(None, b"", b"", False, 0.2) if "pi --print" in cmd else None
    monkeypatch.setattr("ldm_rl.episode.runners.build_provider", lambda name, deploy: fake)

    snapshot = _make_snapshot(tmp_path)
    provider, model = _make_model_and_provider()
    ctx = _make_ctx(tmp_path, provider, layout={"user": "root", "readonly": "bind_mount", "egress": "open"})
    spec = EpisodeSpec("run1", "dev_d085/smoke/r0", ModelEndpoint("test", "fake-model", "http://gw:8900"), 1, "g", 0)
    out = episode_dir(tmp_path, spec)
    out.mkdir(parents=True)

    execution = SandboxEpisodeRunner().run(
        out=out, snapshot=snapshot, case=_make_case(), profile=PROFILE_DIR, spec=spec,
        provider=provider, model=model, base_url="http://gw:8900/r/ep1", gateway_host="gw", ctx=ctx,
    )
    assert execution.exception_type == "SandboxError"
    assert execution.finished is False
    assert "SandboxUnknownState" in execution.failure_detail["error"]
    assert fake.killed == [execution.environment["sandbox_id"]]
    assert classify(out) == ("infra_failure", "env_error")


def test_sandbox_runner_nonzero_pi_exit_counts_as_finished(tmp_path, monkeypatch):
    fake = EpisodeFakeSandbox(tmp_path, pi_script=_default_pi_script(exit_code=1, write_submission=False))
    monkeypatch.setattr("ldm_rl.episode.runners.build_provider", lambda name, deploy: fake)

    snapshot = _make_snapshot(tmp_path)
    provider, model = _make_model_and_provider()
    ctx = _make_ctx(tmp_path, provider, layout={"user": "root", "readonly": "bind_mount", "egress": "open"})
    spec = EpisodeSpec("run1", "dev_d085/smoke/r0", ModelEndpoint("test", "fake-model", "http://gw:8900"), 1, "g", 0)
    out = episode_dir(tmp_path, spec)
    out.mkdir(parents=True)

    execution = SandboxEpisodeRunner().run(
        out=out, snapshot=snapshot, case=_make_case(), profile=PROFILE_DIR, spec=spec,
        provider=provider, model=model, base_url="http://gw:8900/r/ep1", gateway_host="gw", ctx=ctx,
    )
    assert execution.exception_type is None
    assert execution.finished is True
    assert execution.exit_code == 1
    assert fake.killed == [execution.environment["sandbox_id"]]

    proxy = out / "raw/proxy"
    proxy.mkdir(parents=True)
    (proxy / "1.response.bin").write_text('{"status": "completed", "output": []}')
    (proxy / "index.jsonl").write_text(json.dumps({"seq": 1, "status": 200, "error": None}) + "\n")
    assert classify(out) == ("infra_failure", "env_error")


@pytest.mark.parametrize("exc_cls", [SandboxCreateError, SandboxGone, SandboxTransferError])
def test_sandbox_runner_error_mapping_and_cleanup(tmp_path, monkeypatch, exc_cls):
    fake = EpisodeFakeSandbox(tmp_path, pi_script=_default_pi_script())
    if exc_cls is SandboxCreateError:
        def fail_create(spec):
            raise SandboxCreateError("quota denied", retryable=False)
        fake.on_create = fail_create
    else:
        def fail_exec(sid, cmd, timeout_sec):
            if "pi --print" in cmd:
                raise exc_cls("injected failure")
            return None
        fake.on_exec = fail_exec
    monkeypatch.setattr("ldm_rl.episode.runners.build_provider", lambda name, deploy: fake)

    snapshot = _make_snapshot(tmp_path)
    provider, model = _make_model_and_provider()
    ctx = _make_ctx(tmp_path, provider, layout={"user": "root", "readonly": "bind_mount", "egress": "open"})
    spec = EpisodeSpec("run1", "dev_d085/smoke/r0", ModelEndpoint("test", "fake-model", "http://gw:8900"), 1, "g", 0)
    out = episode_dir(tmp_path, spec)
    out.mkdir(parents=True)

    execution = SandboxEpisodeRunner().run(
        out=out, snapshot=snapshot, case=_make_case(), profile=PROFILE_DIR, spec=spec,
        provider=provider, model=model, base_url="http://gw:8900/r/ep1", gateway_host="gw", ctx=ctx,
    )
    assert execution.exception_type == "SandboxError"
    assert execution.finished is False
    assert exc_cls.__name__ in execution.failure_detail["error"]
    if exc_cls is SandboxCreateError:
        assert execution.environment["sandbox_id"] is None
        assert fake.killed == []
    else:
        assert fake.killed == [execution.environment["sandbox_id"]]
    assert classify(out) == ("infra_failure", "env_error")


def test_sandbox_runner_bundle_mode(tmp_path, monkeypatch):
    # Create a real .tar.gz bundle containing bin/pi; fake has NO pi in PATH.
    bundle_src = tmp_path / "bundle_src"
    (bundle_src / "bin").mkdir(parents=True)
    pi_bin = bundle_src / "bin/pi"
    pi_bin.write_text(_default_pi_script(), encoding="utf-8")
    pi_bin.chmod(0o755)
    archive = tmp_path / "pi-bundle.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(bundle_src, arcname=".")

    fake = EpisodeFakeSandbox(tmp_path, pi_script=None)
    monkeypatch.setattr("ldm_rl.episode.runners.build_provider", lambda name, deploy: fake)

    snapshot = _make_snapshot(tmp_path)
    provider, model = _make_model_and_provider()
    ctx = _make_ctx(
        tmp_path,
        provider,
        layout={"user": "ldmagent", "readonly": "permissions", "egress": "open"},
        pi_runtime={"mode": "bundle", "archive": str(archive)},
    )
    spec = EpisodeSpec("run1", "dev_d085/smoke/r0", ModelEndpoint("test", "fake-model", "http://gw:8900"), 1, "g", 0)
    out = episode_dir(tmp_path, spec)
    out.mkdir(parents=True)

    execution = SandboxEpisodeRunner().run(
        out=out, snapshot=snapshot, case=_make_case(), profile=PROFILE_DIR, spec=spec,
        provider=provider, model=model, base_url="http://gw:8900/r/ep1", gateway_host="gw", ctx=ctx,
    )
    assert execution.exception_type is None
    assert execution.finished is True
    assert execution.pi_version == "0.85.1"
    assert "/ldm/pi-bundle.tar.gz" in fake.written_paths
    assert any("tar -xzf /ldm/pi-bundle.tar.gz -C /opt/ldm-pi" in cmd for cmd, _ in fake.exec_commands)
    assert any("PATH=/opt/ldm-pi/bin:" in cmd for cmd, _ in fake.exec_commands if "pi --version" in cmd)
    assert (out / "raw/agent/submission/submission.json").is_file()
    assert fake.killed == [execution.environment["sandbox_id"]]


def test_sandbox_runner_bootstrap_mode_success_and_failure(tmp_path, monkeypatch):
    fake = EpisodeFakeSandbox(tmp_path, pi_script=None)
    monkeypatch.setattr("ldm_rl.episode.runners.build_provider", lambda name, deploy: fake)

    snapshot = _make_snapshot(tmp_path)
    provider, model = _make_model_and_provider()
    spec = EpisodeSpec("run1", "dev_d085/smoke/r0", ModelEndpoint("test", "fake-model", "http://gw:8900"), 1, "g", 0)

    # Failure when bootstrap command exits non-zero.
    ctx_fail = _make_ctx(
        tmp_path, provider,
        layout={"user": "root", "readonly": "bind_mount", "egress": "open"},
        pi_runtime={"mode": "bootstrap", "command": "echo boom >&2; exit 7"},
    )
    out_fail = tmp_path / "ep_fail"
    out_fail.mkdir()
    exec_fail = SandboxEpisodeRunner().run(
        out=out_fail, snapshot=snapshot, case=_make_case(), profile=PROFILE_DIR, spec=spec,
        provider=provider, model=model, base_url="http://gw:8900/r/ep1", gateway_host="gw", ctx=ctx_fail,
    )
    assert exec_fail.exception_type == "SandboxError"
    assert "pi bootstrap failed" in exec_fail.failure_detail["error"]
    assert exec_fail.environment["sandbox_id"] in fake.killed

    # Success when bootstrap installs pi into /opt/ldm-pi/bin and bin_dir is set.
    pi_file = tmp_path / "boot_pi.sh"
    pi_file.write_text(_default_pi_script(), encoding="utf-8")
    pi_file.chmod(0o755)
    ctx_ok = _make_ctx(
        tmp_path, provider,
        layout={"user": "root", "readonly": "bind_mount", "egress": "open"},
        pi_runtime={
            "mode": "bootstrap",
            "command": f"mkdir -p /opt/ldm-pi/bin && cp {pi_file} /opt/ldm-pi/bin/pi && chmod +x /opt/ldm-pi/bin/pi",
            "bin_dir": "/opt/ldm-pi/bin",
        },
    )
    out_ok = tmp_path / "ep_ok"
    out_ok.mkdir()
    exec_ok = SandboxEpisodeRunner().run(
        out=out_ok, snapshot=snapshot, case=_make_case(), profile=PROFILE_DIR, spec=spec,
        provider=provider, model=model, base_url="http://gw:8900/r/ep1", gateway_host="gw", ctx=ctx_ok,
    )
    assert exec_ok.exception_type is None
    assert exec_ok.finished is True
    assert exec_ok.pi_version == "0.85.1"


def test_sandbox_runner_invalid_pi_mode_raises_value_error(tmp_path, monkeypatch):
    fake = EpisodeFakeSandbox(tmp_path, pi_script=_default_pi_script())
    monkeypatch.setattr("ldm_rl.episode.runners.build_provider", lambda name, deploy: fake)

    snapshot = _make_snapshot(tmp_path)
    provider, model = _make_model_and_provider()
    ctx = _make_ctx(tmp_path, provider, pi_runtime={"mode": "invalid_mode"})
    spec = EpisodeSpec("run1", "dev_d085/smoke/r0", ModelEndpoint("test", "fake-model", "http://gw:8900"), 1, "g", 0)
    out = episode_dir(tmp_path, spec)
    out.mkdir(parents=True)

    with pytest.raises(ValueError, match="unknown pi runtime mode"):
        SandboxEpisodeRunner().run(
            out=out, snapshot=snapshot, case=_make_case(), profile=PROFILE_DIR, spec=spec,
            provider=provider, model=model, base_url="http://gw:8900/r/ep1", gateway_host="gw", ctx=ctx,
        )
    assert fake.created_specs == []


def test_run_episode_with_sandbox_runner_end_to_end_and_resume(tmp_path, monkeypatch):
    from ldm_rl.cases.adapter import CaseAdapter

    fake = EpisodeFakeSandbox(tmp_path, pi_script=_default_pi_script())
    monkeypatch.setattr("ldm_rl.episode.runners.build_provider", lambda name, deploy: fake)
    monkeypatch.setattr(run_module, "_register", lambda *args: ("route1", "http://gw:8900/r/route1", "gw"))
    closed = []
    monkeypatch.setattr(run_module, "_close", lambda *args: closed.append(args))
    monkeypatch.setattr(run_module, "_code_commit", lambda: "abc123")
    monkeypatch.setattr(CaseAdapter, "__init__", lambda self, case: None)
    monkeypatch.setattr(CaseAdapter, "admit", lambda *args: [{"canonical_id": "c0"}])
    monkeypatch.setattr(run_module, "normalize_responses", lambda items: {})

    _make_snapshot(tmp_path)
    provider, _ = _make_model_and_provider()
    ctx = _make_ctx(
        tmp_path, provider,
        layout={"user": "ldmagent", "readonly": "permissions", "egress": "open"},
    )
    spec = EpisodeSpec("run1", "dev_d085/smoke/r0", ModelEndpoint("test", "fake-model", "http://stale:1"), 7, "g", 0)
    record = run_module.run_episode(spec, _make_case(), PROFILE_DIR, ctx)

    assert record.status == "ok"
    assert record.failure is None
    assert record.versions["pi_version"] == "0.85.1"
    assert record.execution["runner"] == "sandbox"
    assert record.execution["environment"]["provider"] == "fake"
    assert record.execution["environment"]["image"] == "platform-agent:v1"
    assert len(closed) == 1 and closed[0][2] == "http://gw:8900"

    # Reload from record.json preserves execution identically.
    reloaded = run_module.run_episode(spec, _make_case(), PROFILE_DIR, ctx)
    assert reloaded == record
    assert reloaded.execution == record.execution
    assert len(closed) == 1


@pytest.mark.parametrize("stage,exc", [
    ("download", FileNotFoundError("/ldm/transfer/missing.tar")),
    ("upload", OSError("broken pipe during transfer")),
])
def test_sandbox_runner_transfer_os_errors_write_exec_and_record(tmp_path, monkeypatch, stage, exc):
    fake = EpisodeFakeSandbox(tmp_path, pi_script=_default_pi_script())
    if stage == "download":
        def fail_read(sid, path, target):
            raise exc
        monkeypatch.setattr(fake, "read", fail_read)
    else:
        orig_write = fake.write

        def fail_write(sid, path, source):
            if path == "/ldm/run/instruction":
                raise exc
            return orig_write(sid, path, source)

        monkeypatch.setattr(fake, "write", fail_write)

    monkeypatch.setattr("ldm_rl.episode.runners.build_provider", lambda name, deploy: fake)
    monkeypatch.setattr(run_module, "_register", lambda *args: ("route1", "http://gw:8900/r/route1", "gw"))
    monkeypatch.setattr(run_module, "_close", lambda *args: None)
    monkeypatch.setattr(run_module, "_code_commit", lambda: "abc123")
    monkeypatch.setattr(run_module, "normalize_responses", lambda items: {})

    _make_snapshot(tmp_path)
    provider, _ = _make_model_and_provider()
    ctx = _make_ctx(tmp_path, provider, layout={"user": "root", "readonly": "bind_mount", "egress": "open"})
    spec = EpisodeSpec("run1", "dev_d085/smoke/r0", ModelEndpoint("test", "fake-model", "http://gw:8900"), 1, "g", 0)
    record = run_module.run_episode(spec, _make_case(), PROFILE_DIR, ctx)

    out = episode_dir(tmp_path, spec)
    assert (out / "raw/exec.json").is_file()
    assert (out / "record.json").is_file()
    exec_data = json.loads((out / "raw/exec.json").read_text())
    rec_data = json.loads((out / "record.json").read_text())
    assert exec_data["exception_type"] == "SandboxError"
    assert exec_data["finished"] is False
    assert type(exc).__name__ in exec_data["failure_detail"]["error"]
    assert (record.status, record.failure) == ("infra_failure", "env_error")
    assert rec_data["failure_detail"] == exec_data["failure_detail"]
    assert fake.killed == [exec_data["environment"]["sandbox_id"]]


@pytest.mark.parametrize("mode", ["raise", "none_exit", "best_effort_pull_fails"])
def test_sandbox_runner_unknown_state_preserves_artifacts_before_kill(tmp_path, monkeypatch, mode):
    fake = EpisodeFakeSandbox(tmp_path, pi_script=_default_pi_script())

    def on_exec(sid, command, timeout_sec):
        if "pi --print --mode json" in command:
            sessions = fake.sandboxes[sid] / "logs/agent/pi/sessions"
            sessions.mkdir(parents=True, exist_ok=True)
            (sessions / "s1.jsonl").write_text('{"type":"preserved"}\n')
            (fake.sandboxes[sid] / "logs/agent/pi.txt").write_text("partial log\n")
            if mode == "none_exit":
                return ExecResult(None, b"", b"", False, 0.3)
            raise SandboxUnknownState("CLI stream disconnected")
        return None

    fake.on_exec = on_exec
    if mode == "best_effort_pull_fails":
        monkeypatch.setattr(fake, "read", lambda sid, path, target: (_ for _ in ()).throw(SandboxGone("gone")))

    monkeypatch.setattr("ldm_rl.episode.runners.build_provider", lambda name, deploy: fake)

    snapshot = _make_snapshot(tmp_path)
    provider, model = _make_model_and_provider()
    ctx = _make_ctx(tmp_path, provider, layout={"user": "root", "readonly": "bind_mount", "egress": "open"})
    spec = EpisodeSpec("run1", "dev_d085/smoke/r0", ModelEndpoint("test", "fake-model", "http://gw:8900"), 1, "g", 0)
    out = episode_dir(tmp_path, spec)
    out.mkdir(parents=True)

    execution = SandboxEpisodeRunner().run(
        out=out, snapshot=snapshot, case=_make_case(), profile=PROFILE_DIR, spec=spec,
        provider=provider, model=model, base_url="http://gw:8900/r/ep1", gateway_host="gw", ctx=ctx,
    )
    exec_data = json.loads((out / "raw/exec.json").read_text())
    assert execution.exception_type == "SandboxError"
    assert execution.finished is False
    assert "SandboxUnknownState" in execution.failure_detail["error"]
    assert exec_data["exception_type"] == "SandboxError"
    assert "SandboxUnknownState" in exec_data["failure_detail"]["error"]
    assert fake.killed == [execution.environment["sandbox_id"]]
    if mode != "best_effort_pull_fails":
        assert (out / "raw/agent/pi/sessions/s1.jsonl").read_text() == '{"type":"preserved"}\n'
        assert (out / "raw/agent/pi.txt").read_text() == "partial log\n"


def test_custom_profile_fourth_skill_matches_between_harbor_and_sandbox(tmp_path, monkeypatch):
    import asyncio
    import shutil
    from pathlib import PurePosixPath
    from unittest.mock import AsyncMock

    import yaml

    from ldm_rl.episode.harbor_pi import LdmPi

    custom_profile = tmp_path / "custom_profile"
    shutil.copytree(PROFILE_DIR, custom_profile)
    (custom_profile / "skills/domain-priors").mkdir(parents=True)
    (custom_profile / "skills/domain-priors/SKILL.md").write_text("# Domain priors\n")
    cfg = yaml.safe_load((custom_profile / "profile.yaml").read_text())
    cfg["skills"] = [*cfg["skills"], "domain-priors"]
    (custom_profile / "profile.yaml").write_text(yaml.safe_dump(cfg))

    snapshot = _make_snapshot(tmp_path)
    provider, model = _make_model_and_provider()
    case = _make_case()

    # 1. HarborEpisodeRunner -> LdmPi.run
    captured_env = {}

    def fake_harbor_run(cmd, **kwargs):
        captured_env.update(kwargs["env"])
        jobs = Path(cmd[cmd.index("--jobs-dir") + 1])
        res = jobs / "job/trial/result.json"
        res.parent.mkdir(parents=True)
        res.write_text('{"agent_execution":{"finished_at":"2026-01-01T00:00:00Z"},"agent_info":{"version":"0.85.1"}}')
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_harbor_run)
    harbor_out = tmp_path / "harbor_ep"
    harbor_out.mkdir()
    ctx = _make_ctx(tmp_path, provider, layout={"user": "root", "readonly": "bind_mount", "egress": "open"})
    spec = EpisodeSpec("run1", "dev_d085/smoke/r0", ModelEndpoint("test", "fake-model", "http://gw:8900"), 1, "g", 0)
    HarborEpisodeRunner().run(
        out=harbor_out, snapshot=snapshot, case=case, profile=custom_profile, spec=spec,
        provider=provider, model=model, base_url="http://gw:8900/r/ep1", gateway_host="gw", ctx=ctx,
    )
    assert json.loads(captured_env["LDM_PI_SKILLS"]) == cfg["skills"]

    monkeypatch.setenv("LDM_PI_MODEL_ENTRY", captured_env["LDM_PI_MODEL_ENTRY"])
    monkeypatch.setenv("LDM_PI_SKILLS", captured_env["LDM_PI_SKILLS"])
    obj = object.__new__(LdmPi)
    obj.options = SimpleNamespace(model_api=provider.api, reasoning_effort=model.thinking)
    obj.model_name = f"harbor-endpoint/{model.id}"
    obj.environment_logs_dir = PurePosixPath("/logs/agent")
    obj._prompt_template_path = None
    obj._model_connection = None
    access = SimpleNamespace(execution_base_url="http://gw:8900/r/ep1", env={"LDM_MODEL_KEY": "unused"})
    monkeypatch.setattr(LdmPi, "model_connection", property(lambda self: access))
    obj._write_custom_models_json = AsyncMock()
    obj.exec_as_agent = AsyncMock()
    asyncio.run(obj.run("instruction", object(), object()))
    harbor_cmd = obj.exec_as_agent.await_args_list[-1].args[1]

    # 2. SandboxEpisodeRunner
    monkeypatch.undo()
    fake = EpisodeFakeSandbox(tmp_path, pi_script=_default_pi_script())
    monkeypatch.setattr("ldm_rl.episode.runners.build_provider", lambda name, deploy: fake)
    sb_out = tmp_path / "sandbox_ep"
    sb_out.mkdir()
    SandboxEpisodeRunner().run(
        out=sb_out, snapshot=snapshot, case=case, profile=custom_profile, spec=spec,
        provider=provider, model=model, base_url="http://gw:8900/r/ep1", gateway_host="gw", ctx=ctx,
    )
    sandbox_cmd = next(cmd for cmd, _ in fake.exec_commands if "pi --print --mode json" in cmd)

    harbor_skills = re.findall(r"--skill \S+", harbor_cmd)
    sandbox_skills = re.findall(r"--skill \S+", sandbox_cmd)
    assert harbor_skills == sandbox_skills == [
        "--skill /workspace/.ldm-resources/skills/0/experimental-design",
        "--skill /workspace/.ldm-resources/skills/1/scientific-critical-thinking",
        "--skill /workspace/.ldm-resources/skills/2/research-history",
        "--skill /workspace/.ldm-resources/skills/3/domain-priors",
    ]


@pytest.mark.parametrize("primary,legacy,expected", [
    ("snapshot", "legacy", "snapshot"), (None, "legacy", "legacy"), (None, None, None),
])
def test_episode_commit_without_git(monkeypatch, primary, legacy, expected):
    for name, value in (("LDM_RL_COMMIT", primary), ("LDMRL_CODE_COMMIT", legacy)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)

    def missing(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(run_module.subprocess, "run", missing)
    assert run_module._code_commit() == expected


def test_episode_commit_from_git(monkeypatch):
    monkeypatch.delenv("LDM_RL_COMMIT", raising=False)
    monkeypatch.delenv("LDMRL_CODE_COMMIT", raising=False)
    monkeypatch.setattr(run_module.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="revision\n"))
    assert run_module._code_commit() == "revision"


@pytest.mark.parametrize(
    ("provider_type", "expected_layout"),
    [
        (
            "delta_cli",
            {"user": "ldmagent", "readonly": "permissions", "egress": "open", "hide_platform_dirs": False},
        ),
        (
            "docker",
            {"user": "root", "readonly": "bind_mount", "egress": "open", "hide_platform_dirs": False},
        ),
    ],
)
def test_sandbox_runner_default_layout_follows_provider_type(
    tmp_path, monkeypatch, provider_type, expected_layout
):
    fake = EpisodeFakeSandbox(tmp_path, pi_script=_default_pi_script())
    monkeypatch.setattr("ldm_rl.episode.runners.build_provider", lambda name, deploy: fake)

    snapshot = _make_snapshot(tmp_path)
    provider, model = _make_model_and_provider()
    ctx = _make_ctx(tmp_path, provider, provider_type=provider_type)
    spec = EpisodeSpec("run1", "dev_d085/smoke/r0", ModelEndpoint("test", "fake-model", "http://gw:8900"), 1, "g", 0)
    out = episode_dir(tmp_path, spec)
    out.mkdir(parents=True)

    execution = SandboxEpisodeRunner().run(
        out=out, snapshot=snapshot, case=_make_case(), profile=PROFILE_DIR, spec=spec,
        provider=provider, model=model, base_url="http://gw:8900/r/ep1", gateway_host="gw", ctx=ctx,
    )
    assert execution.exception_type is None
    assert execution.finished is True
    assert execution.environment["layout"] == expected_layout
    pi_cmd = next(cmd for cmd, _ in fake.exec_commands if "pi --print --mode json" in cmd)
    assert ("setpriv " in pi_cmd) is (provider_type == "delta_cli")


def test_sandbox_runner_profile_layout_override_and_validation(tmp_path, monkeypatch):
    fake = EpisodeFakeSandbox(tmp_path, pi_script=_default_pi_script())
    monkeypatch.setattr("ldm_rl.episode.runners.build_provider", lambda name, deploy: fake)

    snapshot = _make_snapshot(tmp_path)
    provider, model = _make_model_and_provider()
    spec = EpisodeSpec("run1", "dev_d085/smoke/r0", ModelEndpoint("test", "fake-model", "http://gw:8900"), 1, "g", 0)

    # Profile layout overrides sandbox.layout while preserving normalized defaults.
    ctx = _make_ctx(
        tmp_path,
        provider,
        provider_type="delta_cli",
        layout={"user": "ldmagent", "readonly": "permissions"},
        profile_layout={"user": "worker"},
    )
    out = episode_dir(tmp_path, spec)
    out.mkdir(parents=True)
    execution = SandboxEpisodeRunner().run(
        out=out, snapshot=snapshot, case=_make_case(), profile=PROFILE_DIR, spec=spec,
        provider=provider, model=model, base_url="http://gw:8900/r/ep1", gateway_host="gw", ctx=ctx,
    )
    assert execution.exception_type is None
    assert execution.environment["layout"] == {
        "user": "worker",
        "readonly": "permissions",
        "egress": "open",
        "hide_platform_dirs": False,
    }

    # Invalid layout is rejected before creating a sandbox.
    fake_bad = EpisodeFakeSandbox(tmp_path, pi_script=_default_pi_script())
    monkeypatch.setattr("ldm_rl.episode.runners.build_provider", lambda name, deploy: fake_bad)
    ctx_bad = _make_ctx(tmp_path, provider, layout={"user": "root", "readonly": "permissions"})
    with pytest.raises(ValueError, match="non-root"):
        SandboxEpisodeRunner().run(
            out=out, snapshot=snapshot, case=_make_case(), profile=PROFILE_DIR, spec=spec,
            provider=provider, model=model, base_url="http://gw:8900/r/ep1", gateway_host="gw", ctx=ctx_bad,
        )
    assert fake_bad.created_specs == []


def test_sandbox_runner_sigkill_and_empty_zero_exit_classification(tmp_path, monkeypatch):
    # 1. Pi killed by SIGKILL with a completed gateway call -> exit_code=137 -> infra_failure/env_error.
    sigkill_pi = (
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then printf "0.85.1\\n"; exit 0; fi\n'
        'printf \'{"type":"start"}\\n\'\n'
        "kill -9 $$\n"
    )
    fake = EpisodeFakeSandbox(tmp_path, pi_script=sigkill_pi)
    monkeypatch.setattr("ldm_rl.episode.runners.build_provider", lambda name, deploy: fake)
    snapshot = _make_snapshot(tmp_path)
    provider, model = _make_model_and_provider()
    ctx = _make_ctx(tmp_path, provider, layout={"user": "root", "readonly": "bind_mount", "egress": "open"})
    spec = EpisodeSpec("run1", "dev_d085/smoke/r0", ModelEndpoint("test", "fake-model", "http://gw:8900"), 1, "g", 0)
    out = episode_dir(tmp_path, spec)
    out.mkdir(parents=True)

    execution = SandboxEpisodeRunner().run(
        out=out, snapshot=snapshot, case=_make_case(), profile=PROFILE_DIR, spec=spec,
        provider=provider, model=model, base_url="http://gw:8900/r/ep1", gateway_host="gw", ctx=ctx,
    )
    assert execution.exit_code == 137
    assert json.loads((out / "raw/exec.json").read_text())["exit_code"] == 137
    proxy = out / "raw/proxy"
    proxy.mkdir(parents=True)
    (proxy / "1.response.bin").write_text('{"status": "completed", "output": []}')
    (proxy / "index.jsonl").write_text(json.dumps({"seq": 1, "status": 200, "error": None}) + "\n")
    assert classify(out) == ("infra_failure", "env_error")

    # 2. Pi exits 0 with only filtered message_update lines -> exit_code=0 -> policy_failure/no_submission.
    quiet_pi = (
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then printf "0.85.1\\n"; exit 0; fi\n'
        'printf \'{"type":"message_update"}\\n\'\n'
        "exit 0\n"
    )
    fake_ok = EpisodeFakeSandbox(tmp_path, pi_script=quiet_pi)
    monkeypatch.setattr("ldm_rl.episode.runners.build_provider", lambda name, deploy: fake_ok)
    out_ok = tmp_path / "quiet_ep"
    out_ok.mkdir()
    exec_ok = SandboxEpisodeRunner().run(
        out=out_ok, snapshot=snapshot, case=_make_case(), profile=PROFILE_DIR, spec=spec,
        provider=provider, model=model, base_url="http://gw:8900/r/ep1", gateway_host="gw", ctx=ctx,
    )
    assert exec_ok.exit_code == 0
    proxy_ok = out_ok / "raw/proxy"
    proxy_ok.mkdir(parents=True)
    (proxy_ok / "1.response.bin").write_text('{"status": "completed", "output": []}')
    (proxy_ok / "index.jsonl").write_text(json.dumps({"seq": 1, "status": 200, "error": None}) + "\n")
    assert classify(out_ok) == ("policy_failure", "no_submission")


def test_sandbox_runner_final_log_pull_skips_remote_cleanup(tmp_path, monkeypatch):
    fake = EpisodeFakeSandbox(tmp_path, pi_script=_default_pi_script())

    def fail_cleanup_rm(sid, command, timeout_sec):
        if command.strip().startswith("rm -f /ldm/transfer/"):
            raise SandboxUnknownState("disconnected while cleaning remote archive")
        return None

    fake.on_exec = fail_cleanup_rm
    monkeypatch.setattr("ldm_rl.episode.runners.build_provider", lambda name, deploy: fake)

    snapshot = _make_snapshot(tmp_path)
    provider, model = _make_model_and_provider()
    ctx = _make_ctx(tmp_path, provider, layout={"user": "root", "readonly": "bind_mount", "egress": "open"})
    spec = EpisodeSpec("run1", "dev_d085/smoke/r0", ModelEndpoint("test", "fake-model", "http://gw:8900"), 1, "g", 0)
    out = episode_dir(tmp_path, spec)
    out.mkdir(parents=True)

    execution = SandboxEpisodeRunner().run(
        out=out, snapshot=snapshot, case=_make_case(), profile=PROFILE_DIR, spec=spec,
        provider=provider, model=model, base_url="http://gw:8900/r/ep1", gateway_host="gw", ctx=ctx,
    )
    assert execution.exception_type is None
    assert execution.finished is True
    assert execution.exit_code == 0
    assert (out / "raw/agent/submission/submission.json").is_file()
    assert not any(cmd.strip().startswith("rm -f /ldm/transfer/") for cmd, _ in fake.exec_commands)


def test_sandbox_runner_empty_skills_profile_succeeds(tmp_path, monkeypatch):
    import shutil

    import yaml

    empty_profile = tmp_path / "empty_skills_profile"
    shutil.copytree(PROFILE_DIR, empty_profile)
    cfg = yaml.safe_load((empty_profile / "profile.yaml").read_text())
    cfg["skills"] = []
    (empty_profile / "profile.yaml").write_text(yaml.safe_dump(cfg))

    fake = EpisodeFakeSandbox(tmp_path, pi_script=_default_pi_script())
    monkeypatch.setattr("ldm_rl.episode.runners.build_provider", lambda name, deploy: fake)
    snapshot = _make_snapshot(tmp_path)
    provider, model = _make_model_and_provider()
    ctx = _make_ctx(tmp_path, provider, layout={"user": "root", "readonly": "bind_mount", "egress": "open"})
    spec = EpisodeSpec("run1", "dev_d085/smoke/r0", ModelEndpoint("test", "fake-model", "http://gw:8900"), 1, "g", 0)
    out = episode_dir(tmp_path, spec)
    out.mkdir(parents=True)

    execution = SandboxEpisodeRunner().run(
        out=out, snapshot=snapshot, case=_make_case(), profile=empty_profile, spec=spec,
        provider=provider, model=model, base_url="http://gw:8900/r/ep1", gateway_host="gw", ctx=ctx,
    )
    assert execution.exception_type is None
    assert execution.finished is True
    pi_cmd = next(cmd for cmd, _ in fake.exec_commands if "pi --print --mode json" in cmd)
    assert "--no-skills --no-prompt-templates" in pi_cmd
    assert "--skill " not in pi_cmd


def test_sandbox_runner_kill_failure_records_uncleaned_sandbox_and_keeps_submission(
    tmp_path, monkeypatch, caplog
):
    from ldm_rl.cases.adapter import CaseAdapter
    from ldm_rl.sandbox.base import SandboxError

    fake = EpisodeFakeSandbox(tmp_path, pi_script=_default_pi_script())
    orig_kill = fake.kill

    def fail_kill(sid):
        raise SandboxError("kill endpoint unreachable")

    monkeypatch.setattr(fake, "kill", fail_kill)
    monkeypatch.setattr("ldm_rl.episode.runners.build_provider", lambda name, deploy: fake)
    monkeypatch.setattr(run_module, "_register", lambda *args: ("route1", "http://gw:8900/r/route1", "gw"))
    monkeypatch.setattr(run_module, "_close", lambda *args: None)
    monkeypatch.setattr(run_module, "_code_commit", lambda: "abc123")
    monkeypatch.setattr(CaseAdapter, "__init__", lambda self, case: None)
    monkeypatch.setattr(CaseAdapter, "admit", lambda *args: [{"canonical_id": "c0"}])
    monkeypatch.setattr(run_module, "normalize_responses", lambda items: {})

    _make_snapshot(tmp_path)
    provider, _ = _make_model_and_provider()
    ctx = _make_ctx(tmp_path, provider, layout={"user": "root", "readonly": "bind_mount", "egress": "open"})
    spec = EpisodeSpec("run1", "dev_d085/smoke/r0", ModelEndpoint("test", "fake-model", "http://gw:8900"), 1, "g", 0)
    try:
        with caplog.at_level("WARNING", logger="ldm_rl.episode.runners"):
            record = run_module.run_episode(spec, _make_case(), PROFILE_DIR, ctx)
        assert record.status == "ok"
        assert record.submission == ["c.json"]
        env_meta = record.execution["environment"]
        sid = env_meta["sandbox_id"]
        assert sid is not None
        assert env_meta["uncleaned_sandbox_id"] == sid
        assert "SandboxError: kill endpoint unreachable" in env_meta["cleanup_error"]
        exec_data = json.loads((episode_dir(tmp_path, spec) / "raw/exec.json").read_text())
        assert exec_data["environment"]["uncleaned_sandbox_id"] == sid
        assert "kill endpoint unreachable" in exec_data["environment"]["cleanup_error"]
        assert any("failed to kill sandbox" in msg for msg in caplog.messages)
    finally:
        for sid in list(fake.sandboxes):
            orig_kill(sid)
