from __future__ import annotations

import builtins
import importlib.util
import io
import json
import os
import signal
import subprocess
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "remote_run.py"

_SPEC = importlib.util.spec_from_file_location("remote_run", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
remote_run = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(remote_run)


def _proc(returncode: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


def _json_proc(payload: dict, returncode: int = 0, stderr: str = "") -> subprocess.CompletedProcess:
    return _proc(returncode=returncode, stdout=json.dumps(payload), stderr=stderr)


def _make_args(**overrides) -> SimpleNamespace:
    defaults = {
        "slot": "dc-0",
        "project": ".",
        "workdir": None,
        "extras": [],
        "threads": 4,
        "timeout": 180,
        "no_venv": False,
        "detach": False,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_missing_config_raises_clear_error_without_hardcoded_default(tmp_path):
    missing = tmp_path / "does-not-exist.yaml"
    with pytest.raises(ValueError, match="--remote-config.*LDM_REMOTE_CONFIG"):
        remote_run.resolve_target(remote=None, config_path=None, env={}, default_config_path=missing)

    with pytest.raises(ValueError, match="config/remote.example.yaml"):
        remote_run.resolve_target(
            remote="ssh-host",
            config_path=None,
            env={},
            default_config_path=missing,
        )


def test_default_config_path_fallback_and_precedence(tmp_path):
    fallback_cfg = tmp_path / "default.yaml"
    fallback_cfg.write_text(
        "default: fallback-ssh\n"
        "targets:\n"
        "  fallback-ssh:\n"
        "    driver: ssh\n"
        "    host: user@fallback.example.com\n"
        "    work_root: /work/fallback\n"
        "  fallback-delta:\n"
        "    driver: delta_sandbox\n"
        "    image_name: fallback-img\n",
        encoding="utf-8",
    )
    yaml_cfg = tmp_path / "remote.yaml"
    yaml_cfg.write_text(
        "default: delta-cpu\n"
        "targets:\n"
        "  ssh-host:\n"
        "    driver: ssh\n"
        "    host: user@ssh.example.com\n"
        "    work_root: /work/ssh\n"
        "  delta-cpu:\n"
        "    driver: delta_sandbox\n"
        "    image_name: test-cpu-image\n",
        encoding="utf-8",
    )
    json_cfg = tmp_path / "remote.json"
    json_cfg.write_text(
        json.dumps(
            {
                "default": "ssh-gpu",
                "targets": {
                    "ssh-gpu": {
                        "driver": "ssh",
                        "host": "user@gpu.example.com",
                        "work_root": "/work/gpu",
                    },
                    "delta-gpu": {
                        "driver": "delta_sandbox",
                        "image_name": "test-gpu-image",
                        "gpu": 1,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    # Falls back to default_config_path when present and no explicit/env config is given.
    name, target = remote_run.resolve_target(env={}, default_config_path=fallback_cfg)
    assert name == "fallback-ssh"
    assert target["host"] == "user@fallback.example.com"

    # LDM_REMOTE overrides config default on fallback config.
    name, target = remote_run.resolve_target(
        env={"LDM_REMOTE": "fallback-delta"},
        default_config_path=fallback_cfg,
    )
    assert name == "fallback-delta"
    assert target["driver"] == "delta_sandbox"

    # LDM_REMOTE_CONFIG overrides default_config_path.
    name, target = remote_run.resolve_target(
        env={"LDM_REMOTE_CONFIG": str(yaml_cfg)},
        default_config_path=fallback_cfg,
    )
    assert name == "delta-cpu"
    assert target["image_name"] == "test-cpu-image"

    # LDM_REMOTE overrides config default.
    name, target = remote_run.resolve_target(
        env={"LDM_REMOTE_CONFIG": str(yaml_cfg), "LDM_REMOTE": "ssh-host"},
        default_config_path=fallback_cfg,
    )
    assert name == "ssh-host"
    assert target["host"] == "user@ssh.example.com"

    # CLI flags override environment variables and fallback config.
    name, target = remote_run.resolve_target(
        remote="delta-gpu",
        config_path=str(json_cfg),
        env={"LDM_REMOTE_CONFIG": str(yaml_cfg), "LDM_REMOTE": "ssh-host"},
        default_config_path=fallback_cfg,
    )
    assert name == "delta-gpu"
    assert target["gpu"] == 1


def test_example_config_parses_all_targets_and_uses_placeholders():
    example_path = REPO_ROOT / "config" / "remote.example.yaml"
    for target_name, expected_driver in [
        ("ssh-host", "ssh"),
        ("delta-cpu", "delta_sandbox"),
        ("delta-gpu", "delta_sandbox"),
    ]:
        resolved_name, resolved = remote_run.resolve_target(
            remote=target_name,
            config_path=example_path,
            env={},
        )
        assert resolved_name == target_name
        assert resolved["driver"] == expected_driver
        if expected_driver == "ssh":
            assert resolved["host"].endswith(".example.com")
            assert resolved["work_root"].startswith("/path/to/")
        else:
            assert resolved["image_name"].startswith("replace-with-")
            assert resolved["workdir_subdir"] == "."


def test_missing_pyyaml_and_bad_config_errors(tmp_path, monkeypatch):
    yaml_cfg = tmp_path / "remote.yml"
    yaml_cfg.write_text("targets: {}\n", encoding="utf-8")
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "yaml":
            raise ImportError("No module named 'yaml'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ValueError, match="PyYAML"):
        remote_run.load_config_file(yaml_cfg)

    bad_ext = tmp_path / "remote.toml"
    bad_ext.write_text("default = 'x'\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported remote config extension"):
        remote_run.load_config_file(bad_ext)


def test_missing_target_or_invalid_driver_errors(tmp_path):
    cfg = tmp_path / "bad.json"
    cfg.write_text(
        json.dumps(
            {
                "targets": {
                    "no-driver": {"host": "user@box", "work_root": "/work"},
                    "bad-driver": {"driver": "kubernetes", "work_root": "/work"},
                    "not-a-dict": "oops",
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="no remote target specified"):
        remote_run.resolve_target(remote=None, config_path=cfg, env={})

    with pytest.raises(ValueError, match='missing required field "driver"'):
        remote_run.resolve_target(remote="no-driver", config_path=cfg, env={})

    with pytest.raises(ValueError, match="unknown driver 'kubernetes'"):
        remote_run.resolve_target(remote="bad-driver", config_path=cfg, env={})

    with pytest.raises(ValueError, match="must be a mapping"):
        remote_run.resolve_target(remote="not-a-dict", config_path=cfg, env={})

    with pytest.raises(ValueError, match="not found"):
        remote_run.resolve_target(remote="missing", config_path=cfg, env={})


def test_project_and_venv_name_validation():
    assert remote_run.normalize_project_path(None) == "."
    assert remote_run.normalize_project_path(".") == "."
    assert remote_run.normalize_project_path("./") == "."
    assert remote_run.normalize_project_path("tasks/reasyn/") == "tasks/reasyn"
    assert remote_run.normalize_project_path("./tasks/reasyn") == "tasks/reasyn"

    for bad_project in ("/etc/passwd", "..", "../outside", "tasks/../outside", "tasks\\reasyn"):
        with pytest.raises(ValueError, match="--project"):
            remote_run.normalize_project_path(bad_project)

    assert remote_run.validate_venv_name("venv-py311") == "venv-py311"
    assert remote_run.validate_venv_name("venv-dc-py3.11") == "venv-dc-py3.11"
    for bad_venv in ("", ".", "..", "a/b", "../venv", "a..b", "venv with space"):
        with pytest.raises(ValueError, match="venv_name"):
            remote_run.validate_venv_name(bad_venv)


def test_ssh_driver_connection_and_script_construction(tmp_path):
    conn_file = tmp_path / "conn.json"
    conn_file.write_text(
        json.dumps({"relays": ["relay1", "relay2"], "inner": ["ssh", "inner-node"]}),
        encoding="utf-8",
    )

    relays, inner = remote_run.resolve_ssh_connection({"conn_file": str(conn_file)})
    assert relays == ["relay1", "relay2"]
    assert inner == ["ssh", "inner-node"]

    relay_argv = remote_run.build_ssh_argv("relay1", ["ssh", "inner-node"], "echo ok")
    assert relay_argv[0] == "ssh"
    assert relay_argv[-2] == "relay1"
    assert relay_argv[-1].startswith("ssh inner-node ")
    assert "bash -c" in relay_argv[-1]

    direct_relays, direct_inner = remote_run.resolve_ssh_connection({"host": "user@gpu-box"})
    assert direct_relays == ["user@gpu-box"]
    assert direct_inner == []
    direct_argv = remote_run.build_ssh_argv("user@gpu-box", [], "echo ok")
    assert direct_argv[-2:] == ["user@gpu-box", "bash -c 'echo ok'"]

    # Root project uses $work_root/cache/$venv_name and syncs "$snapshot".
    script_root = remote_run.build_ssh_script(
        target={
            "work_root": "/work/ldm",
            "uv_bin": "/opt/uv",
            "python": "3.11",
            "venv_name": "venv-dc-py311",
        },
        sha="0123456789abcdef",
        slot="dc-0",
        threads=4,
        timeout=600,
        no_venv=False,
        command=["python", "-m", "pytest", "-q"],
        project=".",
    )
    assert "export UV_PROJECT_ENVIRONMENT=/work/ldm/cache/venv-dc-py311" in script_root
    assert ") 8>/work/ldm/cache/venv-dc-py311.lock" in script_root
    assert (
        '/opt/uv sync --inexact --project "$snapshot" --python 3.11 '
        "--group dev --no-install-project"
    ) in script_root
    assert 'export PYTHONPATH="$snapshot"' in script_root
    assert "export LDM_PILOT_EVALUATION_COMMIT=0123456789abcdef" in script_root
    assert "export LDM_RL_COMMIT=0123456789abcdef" in script_root
    assert 'cd "$snapshot"' in script_root
    assert "CUDA_VISIBLE_DEVICES=''" in script_root
    assert "timeout 600 nice -n 10 python -m pytest -q" in script_root
    assert "echo HEAD=0123456789abcdef" in script_root
    assert script_root.index("echo HEAD=0123456789abcdef") < script_root.index("snapshot=$(mktemp -d")
    assert script_root.index("echo HEAD=0123456789abcdef") < script_root.index("tar -xf -")
    assert "echo REMOTE_RC=$rc" in script_root
    assert "$snapshot/rl" not in script_root
    assert "venv-py312" not in script_root

    # Subproject isolates venv under ${venv_name}--<slug> while keeping cd "$snapshot".
    script_sub = remote_run.build_ssh_script(
        target={
            "work_root": "/work/ldm",
            "uv_bin": "uv",
            "python": "3.11",
            "venv_name": "venv-dc-py311",
            "uv_groups": ["dev", "test"],
        },
        sha="0123456789abcdef",
        slot="dc-0-reasyn",
        threads=2,
        timeout=300,
        no_venv=False,
        command=["python", "-c", "print(1)"],
        project="tasks/reasyn",
    )
    assert "export UV_PROJECT_ENVIRONMENT=/work/ldm/cache/venv-dc-py311--tasks-reasyn" in script_sub
    assert ") 8>/work/ldm/cache/venv-dc-py311--tasks-reasyn.lock" in script_sub
    assert (
        'uv sync --inexact --project "$snapshot"/tasks/reasyn --python 3.11 '
        "--group dev --group test --no-install-project"
    ) in script_sub
    assert 'cd "$snapshot"' in script_sub

    # GPU SSH target with cuda_visible_devices=null, nice=None, and --no-venv.
    script_gpu = remote_run.build_ssh_script(
        target={
            "work_root": "/work/gpu",
            "cuda_visible_devices": None,
            "nice": None,
        },
        sha="fedcba9876543210",
        slot="gpu",
        threads=8,
        timeout=1200,
        no_venv=True,
        command=["python", "run.py"],
        project=".",
    )
    assert "CUDA_VISIBLE_DEVICES" not in script_gpu
    assert "uv sync" not in script_gpu
    assert "timeout 1200 python run.py" in script_gpu
    assert "nice -n" not in script_gpu

    # Reject escaping --project and invalid uv_groups in build_ssh_script.
    with pytest.raises(ValueError, match="--project"):
        remote_run.build_ssh_script(
            target={"work_root": "/work/ldm"},
            sha="0123456789abcdef",
            slot="dc-0",
            threads=2,
            timeout=60,
            no_venv=True,
            command=["true"],
            project="../escape",
        )
    with pytest.raises(ValueError, match="uv_groups"):
        remote_run.build_ssh_script(
            target={"work_root": "/work/ldm", "uv_groups": "dev"},
            sha="0123456789abcdef",
            slot="dc-0",
            threads=2,
            timeout=60,
            no_venv=False,
            command=["true"],
        )

    # Empty uv_groups omits --group flags.
    script_no_groups = remote_run.build_ssh_script(
        target={"work_root": "/work/ldm", "uv_groups": []},
        sha="0123456789abcdef",
        slot="dc-0",
        threads=2,
        timeout=60,
        no_venv=False,
        command=["true"],
    )
    assert "uv sync --inexact --project \"$snapshot\" --python 3.11 --no-install-project" in script_no_groups


def test_run_ssh_target_relay_fallback_and_project_forwarding(monkeypatch, tmp_path):
    probe_calls = []
    exec_scripts = []

    def fake_run_ssh(relay, inner, command, **kwargs):
        if command == "true":
            probe_calls.append(relay)
            return _proc(returncode=1 if relay == "relay-down" else 0)
        exec_scripts.append((relay, inner, command))
        return _proc(returncode=0)

    class FakeArchive:
        def __init__(self, cmd, **kwargs):
            self.cmd = cmd
            self.stdout = io.BytesIO(b"tar-stream")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def wait(self):
            return 0

    monkeypatch.setattr(remote_run, "run_ssh", fake_run_ssh)
    monkeypatch.setattr(subprocess, "Popen", FakeArchive)

    rc = remote_run.run_ssh_target(
        target_name="ssh-host",
        target={
            "driver": "ssh",
            "relays": ["relay-down", "relay-up"],
            "inner": ["ssh", "compute"],
            "work_root": "/work/ldm",
            "venv_name": "venv-dc-py311",
        },
        worktree=tmp_path,
        sha="0123456789abcdef",
        args=_make_args(project="tasks/reasyn"),
        command=["python", "-c", "print('ok')"],
    )
    assert rc == 0
    assert probe_calls == ["relay-down", "relay-up"]
    assert len(exec_scripts) == 1
    relay, inner, script = exec_scripts[0]
    assert relay == "relay-up"
    assert inner == ["ssh", "compute"]
    assert "venv-dc-py311--tasks-reasyn" in script
    assert '--project "$snapshot"/tasks/reasyn' in script


def test_ssh_snapshot_cleanup_safe_with_spaces_in_work_root(tmp_path):
    work_root = tmp_path / "run archive"
    wt_dir = work_root / "wt"
    wt_dir.mkdir(parents=True)
    # Sibling directory matching the prefix before the space must never be touched.
    victim = tmp_path / "run"
    victim.mkdir()
    sentinel = victim / "keep.txt"
    sentinel.write_text("important", encoding="utf-8")

    old_snaps = [
        ("dc0-00000001-aaaaaa", 1000),
        ("dc0-00000002-bbbbbb", 2000),
        ("dc0-00000003-cccccc", 3000),
    ]
    for name, mtime in old_snaps:
        snap = wt_dir / name
        snap.mkdir()
        os.utime(snap, (mtime, mtime))

    script = remote_run.build_ssh_script(
        target={"work_root": str(work_root)},
        sha="1122334455667788",
        slot="dc0",
        threads=2,
        timeout=30,
        no_venv=True,
        command=["test", "-f", "marker.txt"],
        project=".",
    )
    assert "for old in $(" not in script

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        info = tarfile.TarInfo("marker.txt")
        data = b"ok\n"
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))

    proc = subprocess.run(
        ["bash", "-c", script],
        input=buf.getvalue(),
        capture_output=True,
        check=False,
    )
    stdout = proc.stdout.decode("utf-8", errors="replace")
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    assert "HEAD=1122334455667788\n" in stdout
    assert "REMOTE_RC=0\n" in stdout
    assert victim.is_dir() and sentinel.read_text(encoding="utf-8") == "important"
    assert not (wt_dir / "dc0-00000001-aaaaaa").exists()
    assert (wt_dir / "dc0-00000002-bbbbbb").is_dir()
    assert (wt_dir / "dc0-00000003-cccccc").is_dir()
    assert len(list(wt_dir.iterdir())) == 3


def test_delta_create_argv_and_remote_script():
    argv = remote_run.build_delta_create_argv(
        {
            "cli_bin": "/usr/local/bin/delta-cli",
            "image_name": "gpu-img:v1",
            "cpu": 4,
            "memory": "16Gi",
            "gpu": 1,
            "gpu_mem": 16000,
            "gpu_type": "H100",
            "max_life": 90,
            "ready_timeout": 300,
            "shared_workspace": True,
        },
        idempotency_key="ldm-abc12345-0011223344556677",
    )
    assert argv == [
        "/usr/local/bin/delta-cli",
        "sandbox",
        "create",
        "--image-name",
        "gpu-img:v1",
        "--cpu",
        "4",
        "--memory",
        "16Gi",
        "--gpu",
        "1",
        "--gpu-mem",
        "16000",
        "--gpu-type",
        "H100",
        "--max-life",
        "90",
        "--ready-timeout",
        "300",
        "--shared-workspace=true",
        "--idempotency-key",
        "ldm-abc12345-0011223344556677",
    ]

    with pytest.raises(ValueError, match="image_name"):
        remote_run.build_delta_create_argv({"driver": "delta_sandbox"})

    # Default workdir_subdir is "." (repo root), PYTHONPATH is repo_dir, commit var is LDM_PILOT_EVALUATION_COMMIT.
    script_default = remote_run.build_delta_remote_script(
        wd="/workspace/u1/sb1",
        sha="abc12345",
        threads=2,
        no_venv=False,
        command=["python3", "-m", "pytest", "-q"],
        target={"setup_cmd": "uv sync --group dev", "env": {"FOO": "bar", "UNSET_ME": None}},
    )
    assert "tar -xf /workspace/u1/sb1/snapshot.tar -C /workspace/u1/sb1/repo" in script_default
    assert "export LDM_PILOT_EVALUATION_COMMIT=abc12345" in script_default
    assert "export LDM_RL_COMMIT=abc12345" in script_default
    assert "export PYTHONPATH=/workspace/u1/sb1/repo" in script_default
    assert "OMP_NUM_THREADS=2" in script_default
    assert "export FOO=bar" in script_default
    assert "unset UNSET_ME" in script_default
    assert "uv sync --group dev" in script_default
    assert "cd /workspace/u1/sb1/repo\npython3 -m pytest -q" in script_default

    script_subdir = remote_run.build_delta_remote_script(
        wd="/workspace/u1/sb1",
        sha="abc12345",
        threads=2,
        no_venv=True,
        command=["echo", "hi"],
        target={"workdir_subdir": "tasks/reasyn", "setup_cmd": "should-not-run"},
    )
    assert "should-not-run" not in script_subdir
    assert "cd /workspace/u1/sb1/repo/tasks/reasyn\necho hi" in script_subdir

    # Invalid env names and escaping workdir_subdir are rejected.
    for bad_key in ("1BAD", "BAD-KEY", "BAD\nKEY"):
        with pytest.raises(ValueError, match="invalid environment variable name"):
            remote_run.build_delta_remote_script(
                "/work", "abc", 1, True, ["true"], {"env": {bad_key: "1"}}
            )
    with pytest.raises(ValueError, match="--project"):
        remote_run.build_delta_remote_script(
            "/work", "abc", 1, True, ["true"], {"workdir_subdir": "../escape"}
        )


def test_delta_proxy_env_handling():
    base = {
        "PATH": "/usr/bin",
        "http_proxy": "http://proxy:8080",
        "HTTPS_PROXY": "http://proxy:8080",
        "no_proxy": "localhost",
    }
    assert remote_run._build_delta_cli_env({}, base_env=base) is None
    env = remote_run._build_delta_cli_env(
        {"bypass_proxy": True, "no_proxy": ["internal.local", "10.0.0.0/8"]},
        base_env=base,
    )
    assert env is not None
    assert "http_proxy" not in env and "HTTPS_PROXY" not in env
    assert env["no_proxy"] == "localhost,internal.local,10.0.0.0/8"
    assert env["NO_PROXY"] == "localhost,internal.local,10.0.0.0/8"

    with pytest.raises(ValueError, match="no_proxy"):
        remote_run._build_delta_cli_env({"no_proxy": 123}, base_env=base)


def test_resolve_delta_exit_code_never_treats_unknown_as_zero():
    assert (
        remote_run.resolve_delta_exit_code({"ok": True, "data": {"finished": True, "exit_code": 0}}, 0)
        == 0
    )
    assert (
        remote_run.resolve_delta_exit_code(
            {"ok": False, "error": {"type": "command_failed"}, "data": {"finished": True, "exit_code": 5}},
            8,
        )
        == 5
    )
    assert (
        remote_run.resolve_delta_exit_code(
            {"ok": False, "error": {"type": "command_failed"}, "data": {"finished": True, "exit_code": 0}},
            8,
        )
        == 8
    )
    assert (
        remote_run.resolve_delta_exit_code(
            {"ok": False, "error": {"type": "command_failed"}, "data": {}},
            8,
        )
        == 8
    )
    assert (
        remote_run.resolve_delta_exit_code(
            {"ok": False, "error": {"type": "timeout"}, "data": {"finished": False}},
            11,
        )
        == 124
    )
    assert (
        remote_run.resolve_delta_exit_code(
            {"ok": False, "error": {"type": "unknown_execution_state"}, "data": {}},
            13,
        )
        == 13
    )
    assert (
        remote_run.resolve_delta_exit_code({"ok": True, "data": {"finished": False, "exit_code": 0}}, 0)
        == 13
    )
    assert remote_run.resolve_delta_exit_code({"ok": True, "data": {"finished": True}}, 0) == 13
    assert (
        remote_run.resolve_delta_exit_code(
            {"ok": True, "data": {"finished": True, "exit_code": False}}, 0
        )
        == 13
    )
    assert remote_run.resolve_delta_exit_code({"ok": False, "error": {"type": "api"}}, 7) == 7
    assert remote_run.resolve_delta_exit_code(None, 0) == 1


def _install_fake_delta_subprocess(
    monkeypatch,
    run_bg_response,
    read_response=None,
    fail_on=None,
    kill_response=None,
    create_response=None,
):
    calls = []
    uploaded_tar = {}

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[0] == "git":
            out = kwargs.get("stdout")
            if out is not None:
                out.write(b"fake-tar-bytes")
            return _proc(returncode=0)
        sub = cmd[2]
        if fail_on == sub:
            raise RuntimeError(f"injected failure during {sub}")
        if sub == "create":
            if create_response is not None:
                return create_response(cmd) if callable(create_response) else create_response
            return _json_proc({"ok": True, "data": {"sandbox_id": "sb-123"}})
        if sub == "working-directory":
            return _json_proc({"ok": True, "data": {"path": "/workspace/u1/sb-123"}})
        if sub == "write":
            src_idx = cmd.index("--source") + 1
            uploaded_tar["path"] = Path(cmd[src_idx])
            assert uploaded_tar["path"].is_file()
            return _json_proc({"ok": True, "data": {"size": 14}})
        if sub == "run-bg":
            return run_bg_response() if callable(run_bg_response) else run_bg_response
        if sub == "read":
            if read_response is not None:
                return read_response() if callable(read_response) else read_response
            return _json_proc({"ok": False, "error": {"type": "not_found"}}, returncode=5)
        if sub == "kill":
            if kill_response is not None:
                return kill_response() if callable(kill_response) else kill_response
            return _json_proc({"ok": True, "data": {"sandbox_id": "sb-123"}})
        raise AssertionError(f"unexpected command: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls, uploaded_tar


def test_delta_sandbox_success_and_truncated_log_read(monkeypatch, capsys, tmp_path):
    log_payload = json.dumps({"stdout": "full-line-1\nfull-line-2\n", "stderr": "", "exit_code": 0})
    calls, uploaded_tar = _install_fake_delta_subprocess(
        monkeypatch,
        run_bg_response=_json_proc(
            {
                "ok": True,
                "data": {
                    "finished": True,
                    "exit_code": 0,
                    "stdout_tail": "full-line-2\n",
                    "stdout_size": 24,
                    "stderr_tail": "",
                    "stderr_size": 0,
                    "log_file": "/workspace/u1/sandbox_logs/run.json",
                },
            }
        ),
        read_response=_json_proc({"ok": True, "data": {"content": log_payload}}),
    )

    rc = remote_run.run_delta_sandbox_target(
        target={"driver": "delta_sandbox", "image_name": "cpu-img", "cpu": 2, "memory": "4Gi", "gpu": 0},
        worktree=tmp_path,
        sha="1122334455667788",
        args=_make_args(no_venv=True),
        command=["python3", "-c", "print('ok')"],
    )
    captured = capsys.readouterr()
    assert rc == 0
    assert "HEAD=1122334455667788\n" in captured.out
    assert "full-line-1\nfull-line-2\n" in captured.out
    assert captured.out.endswith("REMOTE_RC=0\n")
    assert any(c[1:3] == ["sandbox", "read"] for c in calls)
    assert any(c[1:4] == ["sandbox", "kill", "sb-123"] for c in calls)
    assert not uploaded_tar["path"].exists()


@pytest.mark.parametrize(
    "read_response,expected_err",
    [
        (
            _json_proc({"ok": False, "error": {"type": "network", "message": "read timed out"}}, returncode=6),
            "read timed out",
        ),
        (
            _json_proc({"ok": True, "data": {}}),
            "empty or missing log content",
        ),
        (
            lambda: (_ for _ in ()).throw(RuntimeError("cli crash")),
            "cli crash",
        ),
    ],
)
def test_delta_sandbox_truncated_log_read_failure_returns_nonzero(
    monkeypatch, capsys, tmp_path, read_response, expected_err
):
    calls, uploaded_tar = _install_fake_delta_subprocess(
        monkeypatch,
        run_bg_response=_json_proc(
            {
                "ok": True,
                "data": {
                    "finished": True,
                    "exit_code": 0,
                    "stdout_tail": "tail-only\n",
                    "stdout_size": 100,
                    "stderr_tail": "",
                    "stderr_size": 0,
                    "log_file": "/workspace/u1/sandbox_logs/run.json",
                },
            }
        ),
        read_response=read_response,
    )

    rc = remote_run.run_delta_sandbox_target(
        target={"driver": "delta_sandbox", "image_name": "cpu-img"},
        worktree=tmp_path,
        sha="1122334455667788",
        args=_make_args(no_venv=True),
        command=["python3", "-c", "print('ok')"],
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert "HEAD=1122334455667788\n" in captured.out
    assert "tail-only\n" in captured.out
    assert "REMOTE_RC=0" not in captured.out
    assert captured.out.endswith("REMOTE_RC=1\n")
    assert "truncated" in captured.err
    assert expected_err in captured.err
    assert any(c[1:3] == ["sandbox", "read"] for c in calls)
    assert any(c[1:4] == ["sandbox", "kill", "sb-123"] for c in calls)
    assert not uploaded_tar["path"].exists()


def test_delta_sandbox_command_failed_returns_real_exit_code_and_kills(monkeypatch, capsys, tmp_path):
    calls, uploaded_tar = _install_fake_delta_subprocess(
        monkeypatch,
        run_bg_response=_json_proc(
            {
                "ok": False,
                "error": {"type": "command_failed", "message": "failed"},
                "data": {
                    "finished": True,
                    "exit_code": 3,
                    "stdout_tail": "partial stdout\n",
                    "stderr_tail": "boom error\n",
                    "stdout_size": 15,
                    "stderr_size": 11,
                    "log_file": "/workspace/u1/sandbox_logs/fail.json",
                },
            },
            returncode=8,
        ),
        read_response=_json_proc({"ok": False, "error": {"type": "not_found"}}, returncode=5),
    )

    rc = remote_run.run_delta_sandbox_target(
        target={"driver": "delta_sandbox", "image_name": "cpu-img"},
        worktree=tmp_path,
        sha="deadbeef00001111",
        args=_make_args(no_venv=True),
        command=["python3", "-c", "raise SystemExit(3)"],
    )
    captured = capsys.readouterr()
    assert rc == 3
    assert "HEAD=deadbeef00001111\n" in captured.out
    assert "partial stdout\n" in captured.out
    assert "REMOTE_RC=3\n" in captured.out
    assert "boom error\n" in captured.err
    assert any(c[1:4] == ["sandbox", "kill", "sb-123"] for c in calls)
    assert not uploaded_tar["path"].exists()


def test_delta_sandbox_timeout_and_unknown_state_kill_sandbox(monkeypatch, capsys, tmp_path):
    calls, uploaded_tar = _install_fake_delta_subprocess(
        monkeypatch,
        run_bg_response=_json_proc(
            {
                "ok": False,
                "error": {"type": "timeout", "message": "wait deadline exceeded"},
                "data": {"finished": False},
            },
            returncode=11,
        ),
    )
    rc = remote_run.run_delta_sandbox_target(
        target={"driver": "delta_sandbox", "image_name": "cpu-img"},
        worktree=tmp_path,
        sha="aaaa1111bbbb2222",
        args=_make_args(no_venv=True, timeout=10),
        command=["sleep", "60"],
    )
    captured = capsys.readouterr()
    assert rc == 124
    assert "HEAD=aaaa1111bbbb2222\n" in captured.out
    assert "REMOTE_RC=124\n" in captured.out
    assert "timeout" in captured.err
    assert any(c[1:4] == ["sandbox", "kill", "sb-123"] for c in calls)
    assert not uploaded_tar["path"].exists()

    calls2, uploaded_tar2 = _install_fake_delta_subprocess(
        monkeypatch,
        run_bg_response=_json_proc(
            {
                "ok": False,
                "error": {"type": "unknown_execution_state", "message": "stream ended early"},
                "data": {},
            },
            returncode=13,
        ),
    )
    rc2 = remote_run.run_delta_sandbox_target(
        target={"driver": "delta_sandbox", "image_name": "cpu-img"},
        worktree=tmp_path,
        sha="bbbb2222cccc3333",
        args=_make_args(no_venv=True),
        command=["python3", "-c", "pass"],
    )
    captured2 = capsys.readouterr()
    assert rc2 == 13
    assert "REMOTE_RC=13\n" in captured2.out
    assert "unknown_execution_state" in captured2.err
    assert any(c[1:4] == ["sandbox", "kill", "sb-123"] for c in calls2)
    assert not uploaded_tar2["path"].exists()


def test_delta_sandbox_exception_and_interrupt_always_kill_sandbox(monkeypatch, capsys, tmp_path):
    calls, _ = _install_fake_delta_subprocess(
        monkeypatch,
        run_bg_response=_json_proc({"ok": True, "data": {"finished": True, "exit_code": 0}}),
        fail_on="write",
        kill_response=_json_proc(
            {"ok": True, "data": {"already_gone": True, "error_code": "sandbox_already_gone"}}
        ),
    )
    with pytest.raises(RuntimeError, match="injected failure during write"):
        remote_run.run_delta_sandbox_target(
            target={"driver": "delta_sandbox", "image_name": "cpu-img"},
            worktree=tmp_path,
            sha="cccc3333dddd4444",
            args=_make_args(no_venv=True),
            command=["echo", "never"],
        )
    assert any(c[1:4] == ["sandbox", "kill", "sb-123"] for c in calls)
    err = capsys.readouterr().err
    assert "WARNING:" not in err and "ERROR:" not in err

    def raise_sigterm():
        raise remote_run._Interrupted(signal.SIGTERM)

    calls2, uploaded_tar2 = _install_fake_delta_subprocess(
        monkeypatch,
        run_bg_response=raise_sigterm,
    )
    rc = remote_run.run_delta_sandbox_target(
        target={"driver": "delta_sandbox", "image_name": "cpu-img"},
        worktree=tmp_path,
        sha="dddd4444eeee5555",
        args=_make_args(no_venv=True),
        command=["sleep", "60"],
    )
    assert rc == 128 + signal.SIGTERM
    assert any(c[1:4] == ["sandbox", "kill", "sb-123"] for c in calls2)
    assert not uploaded_tar2["path"].exists()


def test_delta_sandbox_signal_during_create_waits_for_id_and_kills(monkeypatch, tmp_path):
    # Case 1: SIGTERM during sandbox create -> defers interrupt until sandbox_id is returned.
    create_keys = []

    def create_with_sigterm(cmd):
        assert "--idempotency-key" in cmd
        create_keys.append(cmd[cmd.index("--idempotency-key") + 1])
        os.kill(os.getpid(), signal.SIGTERM)
        return _json_proc({"ok": True, "data": {"sandbox_id": "sb-create-term"}})

    calls, _ = _install_fake_delta_subprocess(
        monkeypatch,
        run_bg_response=_json_proc({"ok": True, "data": {"finished": True, "exit_code": 0}}),
        create_response=create_with_sigterm,
    )
    rc = remote_run.run_delta_sandbox_target(
        target={"driver": "delta_sandbox", "image_name": "cpu-img"},
        worktree=tmp_path,
        sha="eeee5555ffff6666",
        args=_make_args(no_venv=True),
        command=["echo", "should-not-run"],
    )
    assert rc == 128 + signal.SIGTERM
    assert len(create_keys) == 1 and create_keys[0].startswith("ldm-eeee5555-")
    assert any(c[1:4] == ["sandbox", "kill", "sb-create-term"] for c in calls)
    assert not any(c[1:3] == ["sandbox", "working-directory"] for c in calls)
    assert not any(c[1:3] == ["sandbox", "write"] for c in calls)
    assert not any(c[1:3] == ["sandbox", "run-bg"] for c in calls)

    # Case 2: SIGINT kills child CLI before JSON output -> replays once with same idempotency key.
    replay_keys = []

    def create_interrupted_then_replayed(cmd):
        replay_keys.append(cmd[cmd.index("--idempotency-key") + 1])
        if len(replay_keys) == 1:
            os.kill(os.getpid(), signal.SIGINT)
            return _proc(returncode=130, stdout="", stderr="interrupted")
        return _json_proc({"ok": True, "data": {"sandbox_id": "sb-create-int"}})

    calls2, _ = _install_fake_delta_subprocess(
        monkeypatch,
        run_bg_response=_json_proc({"ok": True, "data": {"finished": True, "exit_code": 0}}),
        create_response=create_interrupted_then_replayed,
    )
    rc2 = remote_run.run_delta_sandbox_target(
        target={"driver": "delta_sandbox", "image_name": "cpu-img"},
        worktree=tmp_path,
        sha="ffff666600001111",
        args=_make_args(no_venv=True),
        command=["echo", "should-not-run"],
    )
    assert rc2 == 128 + signal.SIGINT
    assert len(replay_keys) == 2 and replay_keys[0] == replay_keys[1]
    assert replay_keys[0].startswith("ldm-ffff6666-")
    assert any(c[1:4] == ["sandbox", "kill", "sb-create-int"] for c in calls2)


def test_delta_sandbox_kill_failure_reports_nonzero_and_sandbox_id(monkeypatch, capsys, tmp_path):
    kill_fail = _json_proc(
        {"ok": False, "error": {"type": "network", "message": "connection refused"}},
        returncode=6,
    )
    calls, uploaded_tar = _install_fake_delta_subprocess(
        monkeypatch,
        run_bg_response=_json_proc(
            {
                "ok": True,
                "data": {
                    "finished": True,
                    "exit_code": 0,
                    "stdout_tail": "ok-output\n",
                    "stdout_size": 10,
                    "stderr_tail": "",
                    "stderr_size": 0,
                },
            }
        ),
        kill_response=kill_fail,
    )
    rc = remote_run.run_delta_sandbox_target(
        target={"driver": "delta_sandbox", "image_name": "cpu-img"},
        worktree=tmp_path,
        sha="1234567890abcdef",
        args=_make_args(no_venv=True),
        command=["echo", "ok-output"],
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert "REMOTE_RC=0" not in captured.out
    assert captured.out.endswith("REMOTE_RC=1\n")
    assert "sb-123" in captured.err
    assert "delta-cli sandbox kill sb-123" in captured.err
    assert sum(1 for c in calls if c[1:3] == ["sandbox", "kill"]) == 1
    assert not uploaded_tar["path"].exists()

    # Non-zero command exit code is preserved when kill also fails.
    calls2, _ = _install_fake_delta_subprocess(
        monkeypatch,
        run_bg_response=_json_proc(
            {
                "ok": False,
                "error": {"type": "command_failed", "message": "failed"},
                "data": {"finished": True, "exit_code": 4, "stdout_tail": "", "stderr_tail": "err\n"},
            },
            returncode=8,
        ),
        kill_response=kill_fail,
    )
    rc2 = remote_run.run_delta_sandbox_target(
        target={"driver": "delta_sandbox", "image_name": "cpu-img"},
        worktree=tmp_path,
        sha="abcdef1234567890",
        args=_make_args(no_venv=True),
        command=["python3", "-c", "raise SystemExit(4)"],
    )
    captured2 = capsys.readouterr()
    assert rc2 == 4
    assert captured2.out.endswith("REMOTE_RC=4\n")
    assert "sb-123" in captured2.err
    assert "delta-cli sandbox kill sb-123" in captured2.err
    assert sum(1 for c in calls2 if c[1:3] == ["sandbox", "kill"]) == 1


def test_delta_sandbox_id_environment():
    def build(target, sandbox_id="sb with 'quote"):
        return remote_run.build_delta_remote_script("/work", "abc", 1, True, ["true"], target, sandbox_id)

    script = build({"env": {"OPENSANDBOX_ID": "override"}})
    assert "export OPENSANDBOX_ID='sb with '\"'\"'quote'" in script
    assert script.index("export OPENSANDBOX_ID='sb") < script.index("export OPENSANDBOX_ID=override")
    assert "export CUSTOM_ID=sb" in build({"sandbox_id_env": "CUSTOM_ID"}, "sb")
    for disabled in (None, ""):
        assert "OPENSANDBOX_ID" not in build({"sandbox_id_env": disabled})
    assert "OPENSANDBOX_ID" not in build({}, None)
    for bad in ("NOT-VALID", "BAD\nNAME", 42):
        with pytest.raises(ValueError, match="sandbox_id_env"):
            build({"sandbox_id_env": bad})


def test_detach_success_and_failure_cleanup(monkeypatch, capsys, tmp_path):
    calls, uploaded = _install_fake_delta_subprocess(
        monkeypatch, _json_proc({"ok": True, "data": {"execution_id": "ex-123"}})
    )
    rc = remote_run.run_delta_sandbox_target(
        {"image_name": "image"}, tmp_path, "abc123", _make_args(detach=True), ["echo", "ok"]
    )
    assert rc == 0
    assert capsys.readouterr().out == "HEAD=abc123\nSANDBOX_ID=sb-123\nEXEC_ID=ex-123\n"
    cmd = next(c for c in calls if c[1:3] == ["sandbox", "run-bg"])
    assert "--wait" not in cmd and "--cancel-on-timeout" not in cmd
    assert "export OPENSANDBOX_ID=sb-123" in cmd[cmd.index("--command") + 1]
    assert not any(c[1:3] == ["sandbox", "kill"] for c in calls)
    assert not uploaded["path"].exists()

    calls, uploaded = _install_fake_delta_subprocess(
        monkeypatch, _json_proc({"ok": False, "error": {"type": "failed"}}, returncode=7)
    )
    assert (
        remote_run.run_delta_sandbox_target(
            {"image_name": "image"}, tmp_path, "abc123", _make_args(detach=True), ["true"]
        )
        == 7
    )
    assert any(c[1:4] == ["sandbox", "kill", "sb-123"] for c in calls)
    assert not uploaded["path"].exists()


@pytest.mark.parametrize(
    "event,stream_rc,expected",
    [
        ({"type": "complete", "finished": True, "exit_code": 0}, 0, 0),
        ({"type": "complete", "finished": True, "exit_code": 7}, 0, 7),
        ({"type": "complete", "finished": False, "exit_code": 0}, 0, 13),
        (None, 0, 13),
        ({"type": "complete", "finished": True, "exit_code": 0}, 6, 6),
    ],
)
def test_attach_stream(monkeypatch, capsys, event, stream_rc, expected):
    calls = []
    lines = [
        'data: {"type":"stdout","text":"hello\\n"}\n',
        'data: {"type":"stderr","text":"warning\\n"}\n',
    ]
    if event:
        lines.append("data: " + json.dumps(event) + "\n")

    class FakeProcess:
        def __init__(self, cmd, **kwargs):
            calls.append(cmd)
            self.stdout = iter(lines)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def wait(self):
            return stream_rc

    monkeypatch.setattr(subprocess, "Popen", FakeProcess)
    assert remote_run.attach_delta("delta", "sb", "ex") == expected
    assert calls == [["delta", "sandbox", "logs", "sb", "--execution-id", "ex", "--stream"]]
    output = capsys.readouterr()
    assert output.out == f"hello\nREMOTE_RC={expected}\n"
    assert output.err == "warning\n"


def test_control_cli_validation_and_dispatch(monkeypatch, capsys):
    target = {"driver": "delta_sandbox", "image_name": "image", "max_life": 5}
    monkeypatch.setattr(remote_run, "resolve_target", lambda **kwargs: ("test", dict(target)))
    calls = []
    monkeypatch.setattr(remote_run, "attach_delta", lambda *args, **kwargs: calls.append((args, kwargs)) or 0)
    monkeypatch.setattr(remote_run, "kill_sandbox", lambda *args, **kwargs: calls.append((args, kwargs)) or True)

    assert remote_run.main(["--attach", "sb:ex", "--kill-on-finish"]) == 0
    assert calls.pop() == (("delta-cli", "sb", "ex", True), {"env": None})

    assert remote_run.main(["--attach", "sb", "--exec-id", "ex"]) == 0
    assert calls.pop() == (("delta-cli", "sb", "ex", False), {"env": None})

    assert remote_run.main(["--stop", "sb"]) == 0
    assert calls.pop() == (("delta-cli", "sb"), {"env": None})
    assert "STOPPED=sb" in capsys.readouterr().out

    with pytest.raises(SystemExit) as exc:
        remote_run.main(["--attach", "sb"])
    assert exc.value.code == 2
    assert "--attach requires an execution ID" in capsys.readouterr().err
    assert not calls

    for bad_args in (
        ["--max-life", "0"],
        ["--detach", "--stop", "sb"],
        ["--attach", "sb:ex", "--exec-id", "ex"],
        ["--exec-id", "ex"],
        ["--kill-on-finish"],
        ["--project", "../outside"],
        ["--project", "/abs/path"],
        ["--workdir", "../outside"],
        ["--workdir", "/abs/path"],
        ["--extra", "--bad"],
        ["--extra", "bad space"],
    ):
        with pytest.raises(SystemExit):
            remote_run.main(bad_args)

    monkeypatch.setattr(remote_run, "resolve_target", lambda **kwargs: ("ssh", {"driver": "ssh"}))
    for bad_args in (["--detach"], ["--attach", "sb:ex"], ["--stop", "sb"], ["--max-life", "1"]):
        with pytest.raises(SystemExit):
            remote_run.main(bad_args)


def test_max_life_override(monkeypatch, tmp_path):
    monkeypatch.setattr(
        remote_run,
        "resolve_target",
        lambda **kwargs: ("test", {"driver": "delta_sandbox", "image_name": "image", "max_life": 5}),
    )
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda *args, **kwargs: str(tmp_path) if kwargs.get("text") else b"",
    )
    targets = []
    monkeypatch.setattr(
        remote_run,
        "run_delta_sandbox_target",
        lambda target, *args: targets.append(target) or 0,
    )
    assert remote_run.main(["--max-life", "42", "--", "true"]) == 0
    assert targets[0]["max_life"] == 42
    argv = remote_run.build_delta_create_argv(targets[0])
    assert argv[argv.index("--max-life") + 1] == "42"


def test_auto_slot_sanitizes_spaces_in_worktree_name(monkeypatch, tmp_path):
    wt = tmp_path / "run archive.v1"
    wt.mkdir()
    monkeypatch.setattr(
        remote_run,
        "resolve_target",
        lambda **kwargs: ("ssh", {"driver": "ssh", "host": "user@box", "work_root": "/work"}),
    )

    def fake_check_output(cmd, **kwargs):
        if "rev-parse" in cmd and "--show-toplevel" in cmd:
            return str(wt)
        if "rev-parse" in cmd and "HEAD" in cmd:
            return "0123456789abcdef"
        return b""

    monkeypatch.setattr(subprocess, "check_output", fake_check_output)
    seen_slots = []
    monkeypatch.setattr(
        remote_run,
        "run_ssh_target",
        lambda target_name, target, worktree, sha, args, command: seen_slots.append(args.slot) or 0,
    )
    assert remote_run.main(["--worktree", str(wt), "--", "true"]) == 0
    assert seen_slots == ["run-archive-v1"]

    with pytest.raises(SystemExit):
        remote_run.main(["--worktree", str(wt), "--slot", "bad slot", "--", "true"])


def test_stop_already_gone(monkeypatch):
    monkeypatch.setattr(
        remote_run,
        "_run_delta_cli",
        lambda cmd, env=None: (
            _json_proc({"ok": False, "error": {"code": "already_gone"}}, returncode=5),
            {"ok": False, "error": {"code": "already_gone"}},
        ),
    )
    assert remote_run.kill_sandbox("delta", "sb")
    assert remote_run._is_sandbox_already_gone({"error": {"type": "already_gone"}})
    assert remote_run._is_sandbox_already_gone({"data": {"error_code": "sandbox_already_gone"}})


def test_attach_kill_on_finish_and_output_without_newline(monkeypatch, capsys):
    class FakeProcess:
        stdout = iter([
            'data: {"type":"stdout","text":"partial"}\n',
            'data: {"type":"complete","finished":true,"exit_code":0}\n',
        ])

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def wait(self):
            return 0

    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: FakeProcess())
    calls = []
    monkeypatch.setattr(remote_run, "kill_sandbox", lambda *args, **kwargs: calls.append(args) or False)
    assert remote_run.attach_delta("delta", "sb", "ex", kill_on_finish=True) == 1
    assert calls == [("delta", "sb")]
    assert capsys.readouterr().out == "partial\nREMOTE_RC=1\n"


@pytest.mark.parametrize(
    "event,stream_rc,expected,should_kill",
    [
        (None, 0, 13, False),
        (None, 13, 13, False),
        ({"type": "complete", "finished": False, "exit_code": 0}, 0, 13, False),
        ({"type": "complete", "finished": True}, 0, 13, False),
        ({"type": "complete", "finished": True, "exit_code": False}, 0, 13, False),
        ({"type": "complete", "finished": True, "exit_code": 0}, 13, 13, False),
        ({"type": "complete", "finished": True, "exit_code": 0}, 0, 0, True),
        ({"type": "complete", "finished": True, "exit_code": 7}, 0, 7, True),
        ({"type": "complete", "finished": True, "exit_code": 13}, 0, 13, True),
    ],
)
def test_attach_kills_only_confirmed_finished(monkeypatch, event, stream_rc, expected, should_kill):
    class FakeProcess:
        stdout = iter(["data: " + json.dumps(event) + "\n"] if event else [])

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def wait(self):
            return stream_rc

    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: FakeProcess())
    calls = []
    monkeypatch.setattr(remote_run, "kill_sandbox", lambda *args, **kwargs: calls.append(args) or True)
    assert remote_run.attach_delta("delta", "sb", "ex", kill_on_finish=True) == expected
    assert calls == ([("delta", "sb")] if should_kill else [])


def test_attach_interrupt_never_kills(monkeypatch):
    class FakeProcess:
        stdout = iter(['data: {"type":"complete","finished":true,"exit_code":0}\n'])

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def wait(self):
            raise KeyboardInterrupt

    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: FakeProcess())
    calls = []
    monkeypatch.setattr(remote_run, "kill_sandbox", lambda *args, **kwargs: calls.append(args) or True)
    with pytest.raises(KeyboardInterrupt):
        remote_run.attach_delta("delta", "sb", "ex", kill_on_finish=True)
    assert not calls


def test_ssh_workdir_extras_src_pythonpath_and_extra_pythonpath(tmp_path):
    script = remote_run.build_ssh_script(
        target={
            "work_root": "/work/ldm",
            "uv_bin": "uv",
            "python": "3.12",
            "venv_name": "venv-dc-py312",
            "extra_pythonpath": ["/opt/ds/cache", "/opt/extra"],
        },
        sha="abcdef0123456789",
        slot="dc-12-rl",
        threads=4,
        timeout=600,
        no_venv=False,
        command=["python", "-m", "pytest", "-q", "tests/"],
        project="rl",
        workdir="rl",
        extras=["s3", "postgres", "s3"],
    )
    assert "export UV_PROJECT_ENVIRONMENT=/work/ldm/cache/venv-dc-py312--rl" in script
    assert (
        'uv sync --inexact --project "$snapshot"/rl --python 3.12 '
        "--group dev --extra s3 --extra postgres --no-install-project"
    ) in script
    assert 'export PYTHONPATH="$snapshot":/opt/ds/cache:/opt/extra' in script
    assert 'if [ -d "$snapshot"/rl/src ]; then export PYTHONPATH="$snapshot"/rl/src:"$PYTHONPATH"; fi' in script
    assert "export LDM_PILOT_EVALUATION_COMMIT=abcdef0123456789" in script
    assert "export LDM_RL_COMMIT=abcdef0123456789" in script
    assert 'cd "$snapshot"/rl' in script

    # String extra_pythonpath (including colon-separated paths) is supported.
    script_str = remote_run.build_ssh_script(
        target={"work_root": "/work/ldm", "extra_pythonpath": "/opt/a:/opt/b"},
        sha="0123456789abcdef",
        slot="dc-12",
        threads=2,
        timeout=60,
        no_venv=True,
        command=["true"],
    )
    assert 'export PYTHONPATH="$snapshot":/opt/a:/opt/b' in script_str

    # Validate error paths.
    with pytest.raises(ValueError, match="--workdir"):
        remote_run.build_ssh_script(
            target={"work_root": "/work/ldm"},
            sha="0123456789abcdef",
            slot="dc-12",
            threads=2,
            timeout=60,
            no_venv=True,
            command=["true"],
            workdir="../escape",
        )
    with pytest.raises(ValueError, match="--extra"):
        remote_run.build_ssh_script(
            target={"work_root": "/work/ldm"},
            sha="0123456789abcdef",
            slot="dc-12",
            threads=2,
            timeout=60,
            no_venv=True,
            command=["true"],
            extras=["bad/extra"],
        )
    for bad_pp in (123, [""], ["ok", "bad\nline"]):
        with pytest.raises(ValueError, match="extra_pythonpath"):
            remote_run.build_ssh_script(
                target={"work_root": "/work/ldm", "extra_pythonpath": bad_pp},
                sha="0123456789abcdef",
                slot="dc-12",
                threads=2,
                timeout=60,
                no_venv=True,
                command=["true"],
            )

    # Execute generated SSH script locally against an in-memory tar with rl/src to verify runtime env & cwd.
    work_root = tmp_path / "work"
    run_script = remote_run.build_ssh_script(
        target={"work_root": str(work_root), "extra_pythonpath": ["/opt/ds"]},
        sha="1122334455667788",
        slot="dc12",
        threads=2,
        timeout=30,
        no_venv=True,
        command=["bash", "-c", 'printf "PWD=%s\\nPP=%s\\nRL=%s\\n" "$PWD" "$PYTHONPATH" "$LDM_RL_COMMIT"'],
        project="rl",
        workdir="rl",
    )
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        info = tarfile.TarInfo("rl/src/placeholder.py")
        data = b"x = 1\n"
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    proc = subprocess.run(["bash", "-c", run_script], input=buf.getvalue(), capture_output=True, check=False)
    out = proc.stdout.decode("utf-8", errors="replace")
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    lines = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
    assert lines["RL"] == "1122334455667788"
    assert lines["PWD"].endswith("/rl")
    snap_root = lines["PWD"][:-3]
    assert lines["PP"] == f"{snap_root}/rl/src:{snap_root}:/opt/ds"


def test_delta_workdir_override_project_src_and_extra_pythonpath(monkeypatch, tmp_path):
    script = remote_run.build_delta_remote_script(
        wd="/workspace/u1/sb1",
        sha="fedcba9876543210",
        threads=2,
        no_venv=True,
        command=["python3", "-m", "pytest", "-q"],
        target={
            "workdir_subdir": ".",
            "extra_pythonpath": ["/opt/ds/a", "/opt/ds/b"],
        },
        project="rl",
        workdir="rl",
    )
    assert "export LDM_PILOT_EVALUATION_COMMIT=fedcba9876543210" in script
    assert "export LDM_RL_COMMIT=fedcba9876543210" in script
    assert "export PYTHONPATH=/workspace/u1/sb1/repo:/opt/ds/a:/opt/ds/b" in script
    assert (
        'if [ -d /workspace/u1/sb1/repo/rl/src ]; then '
        'export PYTHONPATH=/workspace/u1/sb1/repo/rl/src:"$PYTHONPATH"; fi'
    ) in script
    assert "cd /workspace/u1/sb1/repo/rl\npython3 -m pytest -q" in script

    # Invalid explicit --workdir rejects with --workdir error before remote calls.
    with pytest.raises(ValueError, match="--workdir"):
        remote_run.build_delta_remote_script(
            "/work", "abc", 1, True, ["true"], {"workdir_subdir": "."}, workdir="../bad"
        )

    # run_delta_sandbox_target forwards args.project, args.workdir, and args.extras into run-bg script.
    calls, _ = _install_fake_delta_subprocess(
        monkeypatch,
        run_bg_response=_json_proc(
            {"ok": True, "data": {"finished": True, "exit_code": 0, "stdout_tail": "", "stderr_tail": ""}}
        ),
    )
    rc = remote_run.run_delta_sandbox_target(
        target={
            "driver": "delta_sandbox",
            "image_name": "cpu-img",
            "extra_pythonpath": "/opt/ds",
            "setup_cmd": "uv sync --project rl --group dev --no-install-project",
        },
        worktree=tmp_path,
        sha="1122334455667788",
        args=_make_args(no_venv=False, project="rl", workdir="rl", extras=["s3"]),
        command=["python3", "-c", "pass"],
    )
    assert rc == 0
    run_bg_cmd = next(c for c in calls if c[1:3] == ["sandbox", "run-bg"])
    remote_cmd = run_bg_cmd[run_bg_cmd.index("--command") + 1]
    assert "export LDM_RL_COMMIT=1122334455667788" in remote_cmd
    assert "export LDM_REMOTE_EXTRAS=s3" in remote_cmd
    assert "uv sync --project rl --group dev --no-install-project --extra s3" in remote_cmd
    assert "export PYTHONPATH=/workspace/u1/sb-123/repo:/opt/ds" in remote_cmd
    assert "/workspace/u1/sb-123/repo/rl/src" in remote_cmd
    assert "cd /workspace/u1/sb-123/repo/rl\n" in remote_cmd

    # Already-present extra is not duplicated, chained commands stay valid, and uv pip install -e appends extras.
    chained = remote_run.build_delta_remote_script(
        "/workspace/u1/sb1",
        "11223344",
        2,
        False,
        ["true"],
        {"setup_cmd": "export X=1 && uv sync --project rl --extra s3 --no-install-project && echo ok"},
        project="rl",
        workdir="rl",
        extras=["s3", "postgres"],
    )
    assert "export LDM_REMOTE_EXTRAS=s3,postgres" in chained
    assert (
        "export X=1 && uv sync --project rl --extra s3 --no-install-project --extra postgres && echo ok"
        in chained
    )

    pip_script = remote_run.build_delta_remote_script(
        "/workspace/u1/sb1",
        "11223344",
        2,
        False,
        ["true"],
        {"setup_cmd": "uv pip install -e . -e ./rl"},
        project="rl",
        workdir="rl",
        extras=["s3"],
    )
    assert "uv pip install -e . -e './rl[s3]'" in pip_script

    # End-to-end main(["--remote", "delta-cpu", "--extra", "s3", ...]) forwards extras into run_delta_sandbox_target.
    cfg_path = tmp_path / "remote.yaml"
    cfg_path.write_text(
        "targets:\n"
        "  delta-cpu:\n"
        "    driver: delta_sandbox\n"
        "    image_name: cpu-img\n"
        "    workdir_subdir: rl\n"
        "    setup_cmd: uv sync --project rl --group dev --no-install-project\n",
        encoding="utf-8",
    )
    calls2, _ = _install_fake_delta_subprocess(
        monkeypatch,
        run_bg_response=_json_proc(
            {"ok": True, "data": {"finished": True, "exit_code": 0, "stdout_tail": "", "stderr_tail": ""}}
        ),
    )
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda cmd, **kwargs: str(tmp_path)
        if "--show-toplevel" in cmd
        else ("deadbeef12345678" if "HEAD" in cmd else b""),
    )
    rc2 = remote_run.main(
        [
            "--remote-config",
            str(cfg_path),
            "--remote",
            "delta-cpu",
            "--project",
            "rl",
            "--extra",
            "s3",
            "--",
            "python3",
            "-c",
            "import zstandard",
        ]
    )
    assert rc2 == 0
    run_bg_cmd2 = next(c for c in calls2 if c[1:3] == ["sandbox", "run-bg"])
    remote_cmd2 = run_bg_cmd2[run_bg_cmd2.index("--command") + 1]
    assert "uv sync --project rl --group dev --no-install-project --extra s3" in remote_cmd2
    assert "export LDM_REMOTE_EXTRAS=s3" in remote_cmd2


def test_rl_remote_run_sh_thin_delegation(tmp_path):
    wrapper_src = REPO_ROOT / "rl" / "scripts" / "remote_run.sh"
    assert wrapper_src.is_file()

    # Stage a mirror with a fake root scripts/remote_run.sh that echoes its argv as JSON.
    fake_repo = tmp_path / "repo"
    (fake_repo / "scripts").mkdir(parents=True)
    (fake_repo / "rl" / "scripts").mkdir(parents=True)
    fake_root = fake_repo / "scripts" / "remote_run.sh"
    fake_root.write_text(
        "#!/usr/bin/env python3\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    fake_root.chmod(0o755)
    wrapper = fake_repo / "rl" / "scripts" / "remote_run.sh"
    wrapper.write_text(wrapper_src.read_text(encoding="utf-8"), encoding="utf-8")
    wrapper.chmod(0o755)

    clean_env = {k: v for k, v in os.environ.items() if k != "LDM_REMOTE"}

    # Defaults fill --remote h20-rl --project rl --workdir rl and forward --extra and command.
    proc = subprocess.run(
        [str(wrapper), "--slot", "dc-12", "--extra", "s3", "--", "pytest", "--remote", "ignored"],
        capture_output=True,
        text=True,
        env=clean_env,
        check=True,
    )
    assert json.loads(proc.stdout) == [
        "--remote",
        "h20-rl",
        "--project",
        "rl",
        "--workdir",
        "rl",
        "--slot",
        "dc-12",
        "--extra",
        "s3",
        "--",
        "pytest",
        "--remote",
        "ignored",
    ]

    # Explicit --remote/--project/--workdir are not duplicated.
    proc2 = subprocess.run(
        [str(wrapper), "--remote=delta-cpu", "--project", "rl", "--workdir=.", "--", "true"],
        capture_output=True,
        text=True,
        env=clean_env,
        check=True,
    )
    assert json.loads(proc2.stdout) == [
        "--remote=delta-cpu",
        "--project",
        "rl",
        "--workdir=.",
        "--",
        "true",
    ]

    # LDM_REMOTE env var suppresses implicit --remote h20-rl while still defaulting --project/--workdir.
    proc3 = subprocess.run(
        [str(wrapper), "--", "true"],
        capture_output=True,
        text=True,
        env={**clean_env, "LDM_REMOTE": "delta-cpu"},
        check=True,
    )
    assert json.loads(proc3.stdout) == ["--project", "rl", "--workdir", "rl", "--", "true"]
