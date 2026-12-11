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
    assert "ln -s /opt/ldm-rl/rl/tools/pi_normalize/node_modules /workspace/u1/sb1/repo/rl/tools/pi_normalize/node_modules" in script_with_setup
    assert "ln -s /opt/ldm-rl/harnesses/pi/dist /workspace/u1/sb1/repo/harnesses/pi/dist" in script_with_setup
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
    err = capsys.readouterr().err
    assert "WARNING:" not in err and "ERROR:" not in err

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
        ("drun-00000001-aaaaaa", 1000),
        ("drun-00000002-bbbbbb", 2000),
        ("drun-00000003-cccccc", 3000),
    ]
    for name, mtime in old_snaps:
        snap = wt_dir / name
        snap.mkdir()
        os.utime(snap, (mtime, mtime))

    script = remote_run.build_ssh_script(
        target={"work_root": str(work_root)},
        sha="1122334455667788",
        slot="drun",
        threads=2,
        timeout=30,
        no_venv=True,
        command=["true"],
        ds_path_remote=str(tmp_path / "ds"),
    )
    assert "for old in $(" not in script

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        info = tarfile.TarInfo("rl/marker.txt")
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
    assert not (wt_dir / "drun-00000001-aaaaaa").exists()
    assert (wt_dir / "drun-00000002-bbbbbb").is_dir()
    assert (wt_dir / "drun-00000003-cccccc").is_dir()
    assert len(list(wt_dir.iterdir())) == 3


def test_delta_sandbox_signal_during_create_waits_for_id_and_kills(monkeypatch, tmp_path):
    # Case 1: SIGTERM arrives during sandbox create -> defers interrupt until create
    # returns sandbox_id, skips subsequent stages, kills sandbox, exits 143.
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
    assert len(create_keys) == 1 and create_keys[0].startswith("ldmrl-eeee5555-")
    assert any(c[1:4] == ["sandbox", "kill", "sb-create-term"] for c in calls)
    assert not any(c[1:3] == ["sandbox", "working-directory"] for c in calls)
    assert not any(c[1:3] == ["sandbox", "write"] for c in calls)
    assert not any(c[1:3] == ["sandbox", "run-bg"] for c in calls)

    # Case 2: SIGINT kills child CLI before JSON output -> replays once with the same
    # idempotency key to retrieve sandbox_id, then kills it and exits 130.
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
    assert any(c[1:4] == ["sandbox", "kill", "sb-create-int"] for c in calls2)


def test_delta_sandbox_kill_failure_reports_nonzero_and_sandbox_id(monkeypatch, capsys, tmp_path):
    # Command succeeds (exit_code=0), but kill fails (rc=6 network error) ->
    # must NOT print REMOTE_RC=0 or exit 0, must report sandbox_id + manual reclaim command.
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

    # Command already failed (exit_code=4) AND kill fails -> preserves rc=4 and reports sandbox_id.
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
    for bad in ("NOT-VALID", 42):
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
    assert remote_run.run_delta_sandbox_target(
        {"image_name": "image"}, tmp_path, "abc123", _make_args(detach=True), ["true"]
    ) == 7
    assert any(c[1:4] == ["sandbox", "kill", "sb-123"] for c in calls)
    assert not uploaded["path"].exists()


@pytest.mark.parametrize("event,stream_rc,expected", [
    ({"type": "complete", "finished": True, "exit_code": 0}, 0, 0),
    ({"type": "complete", "finished": True, "exit_code": 7}, 0, 7),
    ({"type": "complete", "finished": False, "exit_code": 0}, 0, 13),
    (None, 0, 13),
    ({"type": "complete", "finished": True, "exit_code": 0}, 6, 6),
])
def test_attach_stream(monkeypatch, capsys, event, stream_rc, expected):
    calls = []
    lines = ['data: {"type":"stdout","text":"hello\\n"}\n',
             'data: {"type":"stderr","text":"warning\\n"}\n']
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


def test_control_cli_validation_and_dispatch(monkeypatch, capsys, tmp_path):
    target = {"driver": "delta_sandbox", "image_name": "image", "max_life": 5}
    monkeypatch.setattr(remote_run, "resolve_target", lambda **kwargs: ("test", dict(target)))
    calls = []
    monkeypatch.setattr(remote_run, "attach_delta", lambda *args: calls.append(args) or 0)
    monkeypatch.setattr(remote_run, "kill_sandbox", lambda *args: calls.append(args) or True)
    assert remote_run.main(["--attach", "sb:ex", "--kill-on-finish"]) == 0
    assert calls.pop() == ("delta-cli", "sb", "ex", True)
    assert remote_run.main(["--attach", "sb", "--exec-id", "ex"]) == 0
    assert calls.pop() == ("delta-cli", "sb", "ex", False)
    assert remote_run.main(["--stop", "sb"]) == 0
    assert calls.pop() == ("delta-cli", "sb")
    assert "STOPPED=sb" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        remote_run.main(["--attach", "sb"])
    assert exc.value.code == 2
    assert "--attach requires an execution ID" in capsys.readouterr().err
    assert not calls
    for args in (["--max-life", "0"], ["--detach", "--stop", "sb"],
                 ["--attach", "sb:ex", "--exec-id", "ex"], ["--exec-id", "ex"]):
        with pytest.raises(SystemExit):
            remote_run.main(args)
    monkeypatch.setattr(remote_run, "resolve_target", lambda **kwargs: ("ssh", {"driver": "ssh"}))
    for args in (["--detach"], ["--attach", "sb"], ["--stop", "sb"], ["--max-life", "1"]):
        with pytest.raises(SystemExit):
            remote_run.main(args)


def test_max_life_override(monkeypatch, tmp_path):
    monkeypatch.setattr(remote_run, "resolve_target", lambda **kwargs: (
        "test", {"driver": "delta_sandbox", "image_name": "image", "max_life": 5}
    ))
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: str(tmp_path) if kwargs.get("text") else b"")
    targets = []
    monkeypatch.setattr(remote_run, "run_delta_sandbox_target", lambda target, *args: targets.append(target) or 0)
    assert remote_run.main(["--max-life", "42", "--", "true"]) == 0
    assert targets[0]["max_life"] == 42
    argv = remote_run.build_delta_create_argv(targets[0])
    assert argv[argv.index("--max-life") + 1] == "42"


def test_stop_already_gone(monkeypatch):
    monkeypatch.setattr(remote_run, "_run_delta_cli", lambda cmd: (
        _json_proc({"ok": False, "error": {"code": "already_gone"}}, returncode=5),
        {"ok": False, "error": {"code": "already_gone"}},
    ))
    assert remote_run.kill_sandbox("delta", "sb")
    assert remote_run._is_sandbox_already_gone({"error": {"type": "already_gone"}})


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
    monkeypatch.setattr(remote_run, "kill_sandbox", lambda *args: calls.append(args) or False)
    assert remote_run.attach_delta("delta", "sb", "ex", kill_on_finish=True) == 1
    assert calls == [("delta", "sb")]
    assert capsys.readouterr().out == "partial\nREMOTE_RC=1\n"


@pytest.mark.parametrize("event,stream_rc,expected,should_kill", [
    (None, 0, 13, False),
    (None, 13, 13, False),
    ({"type": "complete", "finished": False, "exit_code": 0}, 0, 13, False),
    ({"type": "complete", "finished": True}, 0, 13, False),
    ({"type": "complete", "finished": True, "exit_code": False}, 0, 13, False),
    ({"type": "complete", "finished": True, "exit_code": 0}, 13, 13, False),
    ({"type": "complete", "finished": True, "exit_code": 0}, 0, 0, True),
    ({"type": "complete", "finished": True, "exit_code": 7}, 0, 7, True),
    ({"type": "complete", "finished": True, "exit_code": 13}, 0, 13, True),
])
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
    monkeypatch.setattr(remote_run, "kill_sandbox", lambda *args: calls.append(args) or True)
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
    monkeypatch.setattr(remote_run, "kill_sandbox", lambda *args: calls.append(args) or True)
    with pytest.raises(KeyboardInterrupt):
        remote_run.attach_delta("delta", "sb", "ex", kill_on_finish=True)
    assert not calls


def test_ssh_rl_only_uses_gzip_scoped_archive(monkeypatch, tmp_path):
    script = remote_run.build_ssh_script(
        target={"work_root": "/work/ldm"},
        sha="0123456789abcdef",
        slot="drun",
        threads=4,
        timeout=600,
        no_venv=True,
        command=["true"],
        ds_path_remote="/work/ldm/cache/ds/tag1",
        compressed=True,
    )
    assert 'tar -xzf - -C "$snapshot"' in script
    assert 'npm ci' not in script
    full_script = remote_run.build_ssh_script(
        target={"work_root": "/work/ldm"},
        sha="0123456789abcdef",
        slot="drun",
        threads=4,
        timeout=600,
        no_venv=False,
        command=["true"],
        ds_path_remote="/work/ldm/cache/ds/tag1",
        compressed=True,
    )
    assert 'npm ci --prefix "$snapshot/rl/tools/pi_normalize"' in full_script
    popens = []

    class FakeArchive:
        def __init__(self, cmd, **kwargs):
            popens.append(cmd)
            self.stdout = io.BytesIO(b"")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def wait(self):
            return 0

    monkeypatch.setattr(remote_run, "resolve_ssh_connection", lambda target: (["relay1"], []))
    monkeypatch.setattr(remote_run, "run_ssh", lambda *args, **kwargs: _proc(returncode=0))
    monkeypatch.setattr(subprocess, "Popen", FakeArchive)
    rc = remote_run.run_ssh_target(
        "h20",
        {"driver": "ssh", "work_root": "/work/ldm"},
        tmp_path,
        "0123456789abcdef",
        _make_args(no_venv=True, rl_only=True),
        ["true"],
    )
    assert rc == 0
    assert popens == [[
        "git", "-C", str(tmp_path), "archive", "--format=tar.gz", "0123456789abcdef",
        "--", *remote_run.RL_ONLY_ARCHIVE_PATHS,
    ]]

