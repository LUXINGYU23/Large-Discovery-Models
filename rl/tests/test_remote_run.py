"""Tests for the thin rl/scripts/remote_run.sh delegation wrapper."""

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

RL_ROOT = Path(__file__).resolve().parents[1]
RL_WRAPPER = RL_ROOT / "scripts" / "remote_run.sh"
REMOVED_PYTHON_RUNNER = RL_ROOT / "scripts" / "remote_run.py"
ROOT_RUNNER = RL_ROOT.parent / "scripts" / "remote_run.sh"


def _run_wrapper(tmp_path: Path, args: list[str], *, env_overrides: dict[str, str] | None = None) -> list[str]:
    repo = tmp_path / "repo"
    stub_root_runner = repo / "scripts" / "remote_run.sh"
    stub_root_runner.parent.mkdir(parents=True, exist_ok=True)
    stub_root_runner.write_text(
        f"#!/usr/bin/env bash\nexec {shlex.quote(sys.executable)} -c "
        "'import json, sys; print(json.dumps(sys.argv[1:]))' \"$@\"\n",
        encoding="utf-8",
    )
    stub_root_runner.chmod(0o755)

    copied_wrapper = repo / "rl" / "scripts" / "remote_run.sh"
    copied_wrapper.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(RL_WRAPPER, copied_wrapper)
    copied_wrapper.chmod(0o755)

    env = dict(os.environ)
    env.pop("LDM_REMOTE", None)
    if env_overrides:
        env.update(env_overrides)

    result = subprocess.run(
        ["bash", str(copied_wrapper), *args],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_wrapper_exists_and_duplicate_python_runner_removed():
    assert RL_WRAPPER.is_file()
    assert os.access(RL_WRAPPER, os.X_OK)
    assert ROOT_RUNNER.is_file()
    assert not REMOVED_PYTHON_RUNNER.exists()


def test_default_forwarding_appends_h20_rl_project_and_workdir(tmp_path):
    forwarded = _run_wrapper(tmp_path, ["--", "pytest", "-q"])
    assert forwarded == ["--remote", "h20-rl", "--project", "rl", "--workdir", "rl", "--", "pytest", "-q"]


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (
            ["--remote", "h20", "--project", ".", "--workdir", ".", "--", "true"],
            ["--remote", "h20", "--project", ".", "--workdir", ".", "--", "true"],
        ),
        (
            ["--remote=delta", "--project=sub", "--workdir=sub", "--", "true"],
            ["--remote=delta", "--project=sub", "--workdir=sub", "--", "true"],
        ),
        (
            ["--remote", "custom", "--", "true"],
            ["--project", "rl", "--workdir", "rl", "--remote", "custom", "--", "true"],
        ),
        (
            ["--project=rl", "--", "true"],
            ["--remote", "h20-rl", "--workdir", "rl", "--project=rl", "--", "true"],
        ),
        (
            ["--workdir", "rl", "--", "true"],
            ["--remote", "h20-rl", "--project", "rl", "--workdir", "rl", "--", "true"],
        ),
    ],
)
def test_explicit_flags_are_not_duplicated(tmp_path, args, expected):
    assert _run_wrapper(tmp_path, args) == expected


def test_ldm_remote_env_suppresses_default_remote(tmp_path):
    forwarded = _run_wrapper(tmp_path, ["--", "true"], env_overrides={"LDM_REMOTE": "custom-remote"})
    assert forwarded == ["--project", "rl", "--workdir", "rl", "--", "true"]


def test_passthrough_extra_and_command_arguments(tmp_path):
    args = ["--worktree", ".", "--slot", "dc-17-rl", "--extra", "s3", "--", "python", "-m", "pytest", "-q"]
    forwarded = _run_wrapper(tmp_path, args)
    assert forwarded == ["--remote", "h20-rl", "--project", "rl", "--workdir", "rl", *args]


@pytest.mark.parametrize(
    "args",
    [
        ["--", "echo", "--remote", "foo", "--project", "bar", "--workdir", "baz"],
        ["pytest", "--remote", "foo", "--project", "bar"],
        ["--slot", "--remote", "--", "true"],
    ],
)
def test_non_runner_flag_positions_still_inject_defaults(tmp_path, args):
    forwarded = _run_wrapper(tmp_path, args)
    assert forwarded == ["--remote", "h20-rl", "--project", "rl", "--workdir", "rl", *args]
