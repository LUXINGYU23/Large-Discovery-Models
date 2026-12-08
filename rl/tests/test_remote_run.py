import builtins
import importlib.util
import json
import signal
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

RL_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = RL_ROOT / "scripts" / "remote_run.py"

_SPEC = importlib.util.spec_from_file_location("remote_run", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
remote_run = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(remote_run)


def _proc(returncode=0, stdout="", stderr=""):
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


def _json_proc(payload, returncode=0, stderr=""):
    return _proc(returncode=returncode, stdout=json.dumps(payload), stderr=stderr)


def _make_args(**overrides):
    defaults = {
        "slot": "drun",
        "threads": 4,
        "timeout": 180,
        "no_venv": False,
        "ds_path": None,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_default_h20_resolution_without_config():
    name, target = remote_run.resolve_target(remote=None, config_path=None, env={})
    assert name == "h20"
    assert target == {
        "driver": "ssh",
        "conn_file": "~/.config/swarm-ldm/h20_conn.json",
        "work_root": "/Aidata/shared/xingyulu/ldm-rl",
        "uv_bin": "/home/zsgpu/.local/bin/uv",
        "python": "/usr/bin/python3.12",
        "cuda_visible_devices": "",
    }


def test_unknown_target_without_config_reports_clear_error():
    with pytest.raises(ValueError, match="--remote-config.*LDMRL_REMOTE_CONFIG"):
        remote_run.resolve_target(remote="delta-cpu", config_path=None, env={})

    with pytest.raises(ValueError, match="--remote-config.*LDMRL_REMOTE_CONFIG"):
        remote_run.resolve_target(remote=None, config_path=None, env={"LDMRL_REMOTE": "h100"})


def test_yaml_and_json_config_loading_and_precedence(tmp_path):
    yaml_cfg = tmp_path / "remote.yaml"
    yaml_cfg.write_text(
        "default: delta-cpu\n"
        "targets:\n"
        "  h20:\n"
        "    driver: ssh\n"
        "    host: user@h20\n"
        "    work_root: /work/h20\n"
        "  delta-cpu:\n"
        "    driver: delta_sandbox\n"
        "    image_name: test-cpu-image\n",
        encoding="utf-8",
    )
    json_cfg = tmp_path / "remote.json"
    json_cfg.write_text(
        json.dumps(
            {
                "default": "h100",
                "targets": {
                    "h100": {"driver": "ssh", "host": "user@h100", "work_root": "/work/h100"},
                    "delta-gpu": {"driver": "delta_sandbox", "image_name": "test-gpu-image", "gpu": 1},
                },
            }
        ),
        encoding="utf-8",
    )

    # Uses config default when neither --remote nor LDMRL_REMOTE is set.
    name, target = remote_run.resolve_target(config_path=str(yaml_cfg), env={})
    assert name == "delta-cpu"
    assert target["driver"] == "delta_sandbox"

    # LDMRL_REMOTE overrides config default.
    name, target = remote_run.resolve_target(
        env={"LDMRL_REMOTE_CONFIG": str(yaml_cfg), "LDMRL_REMOTE": "h20"}
    )
    assert name == "h20"
    assert target["host"] == "user@h20"

    # CLI flags override environment variables.
    name, target = remote_run.resolve_target(
        remote="delta-gpu",
        config_path=str(json_cfg),
        env={"LDMRL_REMOTE_CONFIG": str(yaml_cfg), "LDMRL_REMOTE": "h20"},
    )
    assert name == "delta-gpu"
    assert target["gpu"] == 1

    # Checked-in example YAML parses and resolves all example targets.
    example_path = RL_ROOT / "config" / "remote.example.yaml"
    for target_name, expected_driver in [
        ("h20", "ssh"),
        ("gpu-host", "ssh"),
        ("delta-cpu", "delta_sandbox"),
        ("delta-gpu", "delta_sandbox"),
    ]:
        resolved_name, resolved = remote_run.resolve_target(
            remote=target_name, config_path=str(example_path), env={}
        )
        assert resolved_name == target_name
        assert resolved["driver"] == expected_driver


def test_missing_pyyaml_reports_clear_error(tmp_path, monkeypatch):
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


def test_missing_or_unknown_driver_errors(tmp_path):
    cfg = tmp_path / "bad.json"
    cfg.write_text(
        json.dumps(
            {
                "targets": {
                    "no-driver": {"host": "user@box", "work_root": "/work"},
                    "bad-driver": {"driver": "kubernetes", "work_root": "/work"},
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match='missing required field "driver"'):
        remote_run.resolve_target(remote="no-driver", config_path=str(cfg), env={})

    with pytest.raises(ValueError, match="unknown driver 'kubernetes'"):
        remote_run.resolve_target(remote="bad-driver", config_path=str(cfg), env={})

    with pytest.raises(ValueError, match="not found"):
        remote_run.resolve_target(remote="missing", config_path=str(cfg), env={})


def test_ssh_driver_connection_and_command_construction(tmp_path):
    conn_file = tmp_path / "conn.json"
    conn_file.write_text(json.dumps({"relays": ["relay1", "relay2"], "inner": ["ssh", "inner-node"]}))

    relays, inner = remote_run.resolve_ssh_connection({"conn_file": str(conn_file)})
    assert relays == ["relay1", "relay2"]
    assert inner == ["ssh", "inner-node"]

    relay_argv = remote_run.build_ssh_argv("relay1", ["ssh", "inner-node"], "echo ok")
    assert relay_argv[0] == "ssh"
    assert relay_argv[-2] == "relay1"
    assert relay_argv[-1].startswith("ssh inner-node ")
    assert "bash -c" in relay_argv[-1]

    # Direct host without inner must invoke bash -c directly, not shell-joined as a single binary name.
    direct_relays, direct_inner = remote_run.resolve_ssh_connection({"host": "user@gpu-box"})
    assert direct_relays == ["user@gpu-box"]
    assert direct_inner == []
    direct_argv = remote_run.build_ssh_argv("user@gpu-box", [], "echo ok")
    assert direct_argv[-2:] == ["user@gpu-box", "bash -c 'echo ok'"]

    # Default H20-style SSH script hides GPUs and uses nice -n 10 + uv sync.
    script_default = remote_run.build_ssh_script(
        target={
            "work_root": "/work/ldm",
            "uv_bin": "/opt/uv",
            "python": "/usr/bin/python3.12",
        },
        sha="0123456789abcdef",
        slot="drun",
        threads=4,
        timeout=600,
        no_venv=False,
        command=["python", "-m", "pytest", "-q"],
        ds_path_remote="/work/ldm/cache/ds/tag1",
    )
    assert "CUDA_VISIBLE_DEVICES=''" in script_default
    assert "/opt/uv sync --inexact --project \"$snapshot/rl\" --python /usr/bin/python3.12" in script_default
    assert "timeout 600 nice -n 10 python -m pytest -q" in script_default
    assert "echo HEAD=0123456789abcdef" in script_default
    assert "echo REMOTE_RC=$rc" in script_default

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
        command=["python", "train.py"],
        ds_path_remote="/custom/ds/tag1",
    )
    assert "CUDA_VISIBLE_DEVICES" not in script_gpu
    assert "uv sync" not in script_gpu
    assert "timeout 1200 python train.py" in script_gpu
    assert "/custom/ds/tag1" in script_gpu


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
        }
    )
    assert argv == [
        "/usr/local/bin/delta-cli", "sandbox", "create",
        "--image-name", "gpu-img:v1",
        "--cpu", "4",
        "--memory", "16Gi",
        "--gpu", "1",
        "--gpu-mem", "16000",
        "--gpu-type", "H100",
        "--max-life", "90",
        "--ready-timeout", "300",
        "--shared-workspace=true",
    ]

    with pytest.raises(ValueError, match="image_name"):
        remote_run.build_delta_create_argv({"driver": "delta_sandbox"})

    script_with_setup = remote_run.build_delta_remote_script(
        wd="/workspace/u1/sb1",
        sha="abc12345",
        threads=2,
        no_venv=False,
        command=["python3", "-m", "pytest", "-q"],
        target={"workdir_subdir": "rl", "setup_cmd": "pip install -e rl", "env": {"FOO": "bar"}},
    )
    assert "tar -xf /workspace/u1/sb1/snapshot.tar -C /workspace/u1/sb1/repo" in script_with_setup
    assert "export LDM_RL_COMMIT=abc12345" in script_with_setup
    assert "export PYTHONPATH=/workspace/u1/sb1/repo/rl/src:/workspace/u1/sb1/repo" in script_with_setup
    assert "OMP_NUM_THREADS=2" in script_with_setup
    assert "export FOO=bar" in script_with_setup
    assert "pip install -e rl" in script_with_setup
    assert "cd /workspace/u1/sb1/repo/rl\npython3 -m pytest -q" in script_with_setup

    script_no_venv = remote_run.build_delta_remote_script(
        wd="/workspace/u1/sb1",
        sha="abc12345",
        threads=2,
        no_venv=True,
        command=["echo", "hi"],
        target={"workdir_subdir": ".", "setup_cmd": "should-not-run"},
    )
    assert "should-not-run" not in script_no_venv
    assert "cd /workspace/u1/sb1/repo\necho hi" in script_no_venv


def test_resolve_delta_exit_code_never_treats_unknown_as_zero():
    assert remote_run.resolve_delta_exit_code(
        {"ok": True, "data": {"finished": True, "exit_code": 0}}, 0
    ) == 0
    assert remote_run.resolve_delta_exit_code(
        {"ok": False, "error": {"type": "command_failed"}, "data": {"finished": True, "exit_code": 5}}, 8
    ) == 5
    assert remote_run.resolve_delta_exit_code(
        {"ok": False, "error": {"type": "command_failed"}, "data": {"finished": True, "exit_code": 0}}, 8
    ) == 8
    assert remote_run.resolve_delta_exit_code(
        {"ok": False, "error": {"type": "command_failed"}, "data": {}}, 8
    ) == 8
    assert remote_run.resolve_delta_exit_code(
        {"ok": False, "error": {"type": "timeout"}, "data": {"finished": False}}, 11
    ) == 124
    assert remote_run.resolve_delta_exit_code(
        {"ok": False, "error": {"type": "unknown_execution_state"}, "data": {}}, 13
    ) == 13
    # Guard against ok=True without finished=True and integer exit_code=0.
    assert remote_run.resolve_delta_exit_code(
        {"ok": True, "data": {"finished": False, "exit_code": 0}}, 0
    ) == 13
    assert remote_run.resolve_delta_exit_code(
        {"ok": True, "data": {"finished": True}}, 0
    ) == 13
    assert remote_run.resolve_delta_exit_code(
        {"ok": True, "data": {"finished": True, "exit_code": False}}, 0
    ) == 13
    assert remote_run.resolve_delta_exit_code(
        {"ok": False, "error": {"type": "api"}}, 7
    ) == 7
    assert remote_run.resolve_delta_exit_code(None, 0) == 1


def _install_fake_delta_subprocess(monkeypatch, run_bg_response, read_response=None, fail_on=None, kill_response=None):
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
                return kill_response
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
        # Simulate sandbox read failure -> must fall back to tails.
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


def test_delta_sandbox_timeout_returns_124_and_kills(monkeypatch, capsys, tmp_path):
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


def test_delta_sandbox_unknown_execution_state_returns_13_and_kills(monkeypatch, capsys, tmp_path):
    calls, uploaded_tar = _install_fake_delta_subprocess(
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

    rc = remote_run.run_delta_sandbox_target(
        target={"driver": "delta_sandbox", "image_name": "cpu-img"},
        worktree=tmp_path,
        sha="bbbb2222cccc3333",
        args=_make_args(no_venv=True),
        command=["python3", "-c", "pass"],
    )
    captured = capsys.readouterr()
    assert rc == 13
    assert "HEAD=bbbb2222cccc3333\n" in captured.out
    assert "REMOTE_RC=13\n" in captured.out
    assert "unknown_execution_state" in captured.err
    assert any(c[1:4] == ["sandbox", "kill", "sb-123"] for c in calls)
    assert not uploaded_tar["path"].exists()


def test_delta_sandbox_exception_and_interrupt_always_kill_sandbox(monkeypatch, capsys, tmp_path):
    # Exception during write still kills sandbox and removes temp archive.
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
    assert "WARNING:" not in capsys.readouterr().err

    # Simulated SIGTERM during run-bg returns 143 and still kills sandbox.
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
