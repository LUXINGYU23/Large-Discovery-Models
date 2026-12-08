from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ldm_tts.harness.policy_execution import (
    DockerPolicyExecutor,
    PolicyExecutionError,
    PolicyInfraError,
    SandboxPolicyExecutor,
)
from ldm_tts.harness.protocol import HarnessError
from ldm_tts.sandbox.base import (
    ExecResult,
    SandboxCreateError,
    SandboxError,
    SandboxGone,
    SandboxSpec,
    SandboxTransferError,
    SandboxUnknownState,
)
from ldm_tts.sandbox.docker import DockerSandbox
from ldm_tts.sandbox.fake import FakeSandboxProvider

VALID_POLICY_SOURCE = """POLICY_API_VERSION = 1
CAPABILITIES = {"prior_mean": 1, "ldm_weights": 1}

import numpy as np


def compute_prior_mean(history_features, history_utilities, query_features, context):
    base = np.sum(query_features, axis=1) * 0.25
    if history_utilities.ndim == 2:
        cols = [base + float(idx) * 0.5 for idx in range(history_utilities.shape[1])]
        return np.stack(cols, axis=1)
    return base


def choose_ldm_weights(context):
    return {"stage": "explore", "alpha": 0.75, "eta": 1.25}
"""


def _inputs(
    tmp_path: Path,
    objective_shape: tuple[int, ...] = (),
    source: str = "# generated policy\n",
) -> tuple[Path, Path, Path]:
    artifact = tmp_path / "optimization_policy.py"
    artifact.write_text(source, encoding="utf-8")
    round_input = tmp_path / "round"
    round_input.mkdir(exist_ok=True)
    contract = {
        "task_id": "fixture",
        "api_version": 1,
        "enabled_capabilities": ["prior_mean@1", "ldm_weights@1"],
        "mean_clip": 5.0,
        "default_alpha": 1.0,
        "default_eta": 2.0,
    }
    (round_input / "contract.json").write_text(json.dumps(contract), encoding="utf-8")
    (round_input / "input.json").write_text(
        json.dumps({
            "round_index": 1,
            "execution_context": {"mean_context": {"round": 1}, "weight_context": {"round": 1}},
        }),
        encoding="utf-8",
    )
    history_features = np.arange(6, dtype=float).reshape(2, 3)
    query_features = np.arange(12, dtype=float).reshape(4, 3) * 0.1
    history_utilities = np.zeros((2, *objective_shape), dtype=float)
    np.savez_compressed(
        round_input / "arrays.npz",
        history_features=history_features,
        history_utilities=history_utilities,
        query_features=query_features,
    )
    return artifact, round_input, tmp_path / "output"


def _default_layout() -> dict[str, Any]:
    return {
        "user": "ldmagent",
        "readonly": "permissions",
        "egress": "open",
        "hide_platform_dirs": False,
    }


def _default_spec() -> SandboxSpec:
    return SandboxSpec(image="fake:policy", cpu=2, memory="2Gi", max_life_min=15)


@pytest.mark.parametrize("objective_shape", [(), (2,)])
def test_docker_policy_executor_uses_hardened_container(monkeypatch, tmp_path: Path, objective_shape) -> None:
    artifact, round_input, output = _inputs(tmp_path, objective_shape)
    captured: dict[str, object] = {}

    def run(command, **kwargs):
        if "rm" in command:
            captured["cleanup"] = command
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
        captured["command"] = command
        captured["kwargs"] = kwargs
        output.mkdir(exist_ok=True)
        np.savez_compressed(
            output / "arrays.npz",
            history_prior_mean=np.full((2, *objective_shape), 0.1),
            query_prior_mean=np.full((4, *objective_shape), 0.3),
        )
        (output / "result.json").write_text(
            json.dumps({
                "status": "ok",
                "stage": "explore",
                "alpha": 0.7,
                "eta": 1.3,
                "prior_clip_count": 2,
            }),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(command, 0, stdout="{}\n", stderr="")

    monkeypatch.setattr(subprocess, "run", run)

    result = DockerPolicyExecutor("ldm-pi:test", timeout_seconds=10).execute(
        artifact,
        round_input,
        output,
    )

    command = captured["command"]
    assert isinstance(command, list)
    assert ["--network", "none"] == command[command.index("--network"):command.index("--network") + 2]
    for expected in ("--read-only", "--cap-drop", "--pids-limit", "--memory", "--cpus"):
        assert expected in command
    assert "no-new-privileges=true" in command
    assert "OPENBLAS_NUM_THREADS=1" in command
    assert captured["cleanup"] == ["docker", "rm", "--force", command[command.index("--name") + 1]]
    assert captured["kwargs"]["timeout"] == 10
    assert result.stage == "explore"
    assert result.query_prior_mean.shape == (4, *objective_shape)
    assert result.prior_clip_count == 2


def test_docker_policy_executor_positional_signature_and_golden_args(monkeypatch, tmp_path: Path) -> None:
    artifact, round_input, output = _inputs(tmp_path)
    captured: list[list[str]] = []

    def run(command, **_kwargs):
        captured.append(list(command))
        if "run" in command:
            output.mkdir(exist_ok=True)
            np.savez_compressed(
                output / "arrays.npz",
                history_prior_mean=np.zeros((2,)),
                query_prior_mean=np.zeros((4,)),
            )
            (output / "result.json").write_text(
                json.dumps({"status": "ok", "stage": "s", "alpha": 1.0, "eta": 2.0, "prior_clip_count": 0}),
                encoding="utf-8",
            )
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    executor = DockerPolicyExecutor("ldm-pi:golden", "unix:///var/run/custom.sock", "1000:1000")
    assert executor.timeout_seconds == 10
    executor.execute(artifact, round_input, output)

    cmd = captured[0]
    container_name = cmd[cmd.index("--name") + 1]
    assert container_name.startswith("ldm-policy-")
    assert cmd == [
        "docker", "--host", "unix:///var/run/custom.sock",
        "run", "--name", container_name, "--rm", "--network", "none", "--read-only",
        "--user", "1000:1000",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges=true",
        "--pids-limit", "64",
        "--memory", "1g",
        "--cpus", "1",
        "--env", "PYTHONHASHSEED=0",
        "--env", "OMP_NUM_THREADS=1",
        "--env", "OPENBLAS_NUM_THREADS=1",
        "--env", "MKL_NUM_THREADS=1",
        "--env", "NUMEXPR_NUM_THREADS=1",
        "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
        "--mount", f"type=bind,src={artifact.resolve().parent},dst=/policy,readonly",
        "--mount", f"type=bind,src={round_input.resolve()},dst=/input,readonly",
        "--mount", f"type=bind,src={output.resolve()},dst=/output",
        "--entrypoint", "python3",
        "ldm-pi:golden",
        "/app/policy_runner.py", "execute",
        "--artifact", f"/policy/{artifact.name}",
        "--input", "/input",
        "--output", "/output",
    ]
    assert captured[1] == ["docker", "--host", "unix:///var/run/custom.sock", "rm", "--force", container_name]


def test_docker_policy_executor_validation_and_error_paths(monkeypatch, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty"):
        PolicyExecutionError(())
    with pytest.raises(ValueError, match="image"):
        DockerPolicyExecutor("   ")
    with pytest.raises(ValueError, match="timeout"):
        DockerPolicyExecutor("img", timeout_seconds=0)

    artifact, round_input, output = _inputs(tmp_path)
    with pytest.raises(PolicyExecutionError) as missing_art:
        DockerPolicyExecutor("img").execute(tmp_path / "missing.py", round_input, output)
    assert missing_art.value.errors[0].code == "artifact_not_found"

    (round_input / "contract.json").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        DockerPolicyExecutor("img").execute(artifact, round_input, output)

    artifact, round_input, output = _inputs(tmp_path)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(
            cmd,
            1 if "rm" in cmd else 0,
            stdout="",
            stderr="daemon denied" if "rm" in cmd else "",
        ),
    )
    with pytest.raises(RuntimeError, match="could not remove policy container"):
        DockerPolicyExecutor("img").execute(artifact, round_input, output)


@pytest.mark.parametrize(
    "metadata,arrays_override",
    [
        (None, None),
        (["not-a-dict"], None),
        ({"status": "error", "stage": "s", "alpha": 1.0, "eta": 1.0, "prior_clip_count": 0}, None),
        ({"status": "ok", "stage": 123, "alpha": 1.0, "eta": 1.0, "prior_clip_count": 0}, None),
        ({"status": "ok", "stage": "s", "alpha": 1.0, "eta": 1.0, "prior_clip_count": True}, None),
        ({"status": "ok", "stage": "   ", "alpha": 1.0, "eta": 1.0, "prior_clip_count": 0}, None),
        ({"status": "ok", "stage": "s", "alpha": -1.0, "eta": 1.0, "prior_clip_count": 0}, None),
        ({"status": "ok", "stage": "s", "alpha": 1.0, "eta": 1.0, "prior_clip_count": -1}, None),
        (
            {"status": "ok", "stage": "s", "alpha": 1.0, "eta": 1.0, "prior_clip_count": 0},
            {"history_prior_mean": np.zeros((2,)), "query_prior_mean": np.array([1.0, np.nan, 0.0, 0.0])},
        ),
        (
            {"status": "ok", "stage": "s", "alpha": 1.0, "eta": 1.0, "prior_clip_count": 0},
            {"history_prior_mean": np.zeros((3,)), "query_prior_mean": np.zeros((4,))},
        ),
    ],
)
def test_shared_output_validation_rejects_bad_outputs(
    monkeypatch,
    tmp_path: Path,
    metadata: Any,
    arrays_override: dict[str, np.ndarray] | None,
) -> None:
    artifact, round_input, output = _inputs(tmp_path)

    def run(command, **_kwargs):
        if "run" in command:
            output.mkdir(exist_ok=True)
            arrays = arrays_override or {
                "history_prior_mean": np.zeros((2,)),
                "query_prior_mean": np.zeros((4,)),
            }
            np.savez_compressed(output / "arrays.npz", **arrays)
            if metadata is not None:
                (output / "result.json").write_text(json.dumps(metadata), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(PolicyExecutionError) as caught:
        DockerPolicyExecutor("img").execute(artifact, round_input, output)
    assert caught.value.errors[0].code == "invalid_runner_output"


def test_docker_policy_executor_returns_runner_errors(monkeypatch, tmp_path: Path) -> None:
    artifact, round_input, output = _inputs(tmp_path)

    def run(command, **_kwargs):
        if "rm" in command:
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
        payload = {
            "status": "error",
            "errors": [{
                "path": "/exports/compute_prior_mean",
                "code": "non_finite_output",
                "message": "prior contains NaN",
                "hint": "check normalization",
            }],
        }
        return subprocess.CompletedProcess(
            command,
            2,
            stdout=json.dumps(payload) + "\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", run)

    with pytest.raises(PolicyExecutionError) as caught:
        DockerPolicyExecutor("ldm-pi:test").execute(artifact, round_input, output)

    assert caught.value.errors[0].code == "non_finite_output"
    assert caught.value.errors[0].path == "/exports/compute_prior_mean"


def test_parse_errors_falls_back_when_stdout_has_no_structured_errors(monkeypatch, tmp_path: Path) -> None:
    artifact, round_input, output = _inputs(tmp_path)

    def run(command, **_kwargs):
        if "rm" in command:
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
        stdout = "not-json\n" + json.dumps({"errors": ["bad", {"path": "/a"}]}) + "\n" + json.dumps({"other": 1}) + "\n"
        return subprocess.CompletedProcess(command, 1, stdout=stdout, stderr="boom stderr")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(PolicyExecutionError) as caught:
        DockerPolicyExecutor("ldm-pi:test").execute(artifact, round_input, output)
    assert caught.value.errors[0].code == "runner_failed"
    assert "boom stderr" in caught.value.errors[0].message


def test_docker_timeout_removes_container_on_the_configured_daemon(monkeypatch, tmp_path):
    artifact, round_input, output = _inputs(tmp_path)
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if "run" in command:
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(PolicyExecutionError) as caught:
        DockerPolicyExecutor("fixture", docker_host="unix:///fixture.sock").execute(
            artifact, round_input, output,
        )
    assert caught.value.errors[0].code == "runner_timeout"
    name = commands[0][commands[0].index("--name") + 1]
    assert commands[1] == ["docker", "--host", "unix:///fixture.sock", "rm", "--force", name]


def test_docker_launch_failure_preserves_the_structured_error(monkeypatch, tmp_path):
    artifact, round_input, output = _inputs(tmp_path)
    calls = []

    def unavailable(command, **kwargs):
        calls.append(command)
        raise FileNotFoundError("docker")

    monkeypatch.setattr(subprocess, "run", unavailable)
    with pytest.raises(PolicyExecutionError) as caught:
        DockerPolicyExecutor("fixture").execute(artifact, round_input, output)
    assert caught.value.errors[0].code == "runner_unavailable"
    assert len(calls) == 1


def test_policy_infra_error_hierarchy() -> None:
    assert issubclass(PolicyInfraError, RuntimeError)
    assert not issubclass(PolicyInfraError, (PolicyExecutionError, HarnessError, OSError, ValueError))


def test_sandbox_policy_executor_validates_config_and_prechecks(tmp_path: Path) -> None:
    provider = FakeSandboxProvider()
    try:
        with pytest.raises(ValueError, match="timeout"):
            SandboxPolicyExecutor(provider, _default_spec(), _default_layout(), timeout_seconds=0)
        with pytest.raises(ValueError, match="timeout"):
            SandboxPolicyExecutor(provider, _default_spec(), _default_layout(), timeout_seconds=True)
        with pytest.raises(ValueError, match="max_infra_retries"):
            SandboxPolicyExecutor(provider, _default_spec(), _default_layout(), max_infra_retries=-1)
        with pytest.raises(ValueError, match="max_infra_retries"):
            SandboxPolicyExecutor(provider, _default_spec(), _default_layout(), max_infra_retries=False)

        artifact, round_input, output = _inputs(tmp_path, source=VALID_POLICY_SOURCE)
        executor = SandboxPolicyExecutor(provider, _default_spec(), _default_layout())
        with pytest.raises(PolicyExecutionError) as missing_art:
            executor.execute(tmp_path / "missing.py", round_input, output)
        assert missing_art.value.errors[0].code == "artifact_not_found"

        (round_input / "arrays.npz").unlink()
        with pytest.raises(ValueError, match="incomplete"):
            executor.execute(artifact, round_input, output)

        artifact, round_input, output = _inputs(tmp_path, source=VALID_POLICY_SOURCE)
        missing_runner = SandboxPolicyExecutor(
            provider,
            _default_spec(),
            _default_layout(),
            runner_script=tmp_path / "no_runner.py",
        )
        with pytest.raises(PolicyInfraError, match="runner script"):
            missing_runner.execute(artifact, round_input, output)
        assert provider.created_specs == []
    finally:
        provider.close()


@pytest.mark.parametrize("objective_shape", [(), (2,)])
def test_sandbox_policy_executor_executes_real_runner_and_matches_docker(
    monkeypatch,
    tmp_path: Path,
    objective_shape: tuple[int, ...],
) -> None:
    artifact, round_input, sandbox_out = _inputs(tmp_path, objective_shape, source=VALID_POLICY_SOURCE)
    docker_out = tmp_path / "docker_output"
    runner_path = Path(__file__).resolve().parents[1] / "harnesses" / "pi" / "policy_runner.py"
    seen_commands: list[str] = []
    provider = FakeSandboxProvider()
    orig_exec = provider.exec

    def recording_exec(sid: str, cmd: str, *, timeout_sec: float, cancel=None) -> ExecResult:
        seen_commands.append(cmd)
        return orig_exec(sid, cmd, timeout_sec=timeout_sec, cancel=cancel)

    provider.exec = recording_exec  # type: ignore[method-assign]
    try:
        executor = SandboxPolicyExecutor(provider, _default_spec(), _default_layout())
        sb_result = executor.execute(artifact, round_input, sandbox_out)
        assert len(provider.created_specs) == 1
        assert provider.created_specs[0].key.startswith("policy-")
        assert provider.sandboxes == {}
        assert len(provider.killed) == 1
        runner_cmds = [cmd for cmd in seen_commands if "policy_runner.py execute" in cmd]
        assert len(runner_cmds) == 1
        assert "/workspace/runner/policy_runner.py" in runner_cmds[0]
        assert "/ldm/policy_runner.py" not in runner_cmds[0]
        assert "setpriv" in runner_cmds[0]
        for env_pair in (
            "PYTHONHASHSEED=0",
            "OMP_NUM_THREADS=1",
            "OPENBLAS_NUM_THREADS=1",
            "MKL_NUM_THREADS=1",
            "NUMEXPR_NUM_THREADS=1",
        ):
            assert env_pair in runner_cmds[0]
    finally:
        provider.close()

    real_run = subprocess.run

    def fake_docker_run(command, **kwargs):
        if "rm" in command:
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
        return real_run(
            [
                sys.executable,
                str(runner_path),
                "execute",
                "--artifact",
                str(artifact),
                "--input",
                str(round_input),
                "--output",
                str(docker_out),
            ],
            check=False,
            capture_output=True,
            text=True,
        )

    monkeypatch.setattr(subprocess, "run", fake_docker_run)
    dk_result = DockerPolicyExecutor("ldm-pi:test").execute(artifact, round_input, docker_out)

    assert sb_result.stage == dk_result.stage == "explore"
    assert sb_result.alpha == dk_result.alpha == 0.75
    assert sb_result.eta == dk_result.eta == 1.25
    assert sb_result.prior_clip_count == dk_result.prior_clip_count
    np.testing.assert_array_equal(sb_result.history_prior_mean, dk_result.history_prior_mean)
    np.testing.assert_array_equal(sb_result.query_prior_mean, dk_result.query_prior_mean)


@pytest.mark.parametrize(
    "bad_source,expected_code",
    [
        ("def broken(:\n", "syntax_error"),
        (
            "POLICY_API_VERSION = 1\n"
            "CAPABILITIES = {'prior_mean': 1, 'ldm_weights': 1}\n"
            "import numpy as np\n"
            "def compute_prior_mean(h, u, q, c):\n"
            "    return np.full((len(q),), np.nan)\n"
            "def choose_ldm_weights(c):\n"
            "    return {'stage': 's', 'alpha': 1.0, 'eta': 1.0}\n",
            "non_finite_output",
        ),
        (
            "POLICY_API_VERSION = 1\n"
            "CAPABILITIES = {'prior_mean': 1, 'ldm_weights': 1}\n"
            "import os\n"
            "def compute_prior_mean(h, u, q, c): return h[:, 0]\n"
            "def choose_ldm_weights(c): return {'stage': 's', 'alpha': 1.0, 'eta': 1.0}\n",
            "forbidden_import",
        ),
        (
            "POLICY_API_VERSION = 1\n"
            "CAPABILITIES = {'prior_mean': 1, 'ldm_weights': 1}\n"
            "def compute_prior_mean(h, u, q, c):\n"
            "    raise SystemExit(0)\n"
            "def choose_ldm_weights(c):\n"
            "    return {'stage': 's', 'alpha': 1.0, 'eta': 1.0}\n",
            "invalid_runner_output",
        ),
    ],
)
def test_sandbox_policy_executor_policy_errors_do_not_retry_and_do_not_leak(
    tmp_path: Path,
    bad_source: str,
    expected_code: str,
) -> None:
    artifact, round_input, output = _inputs(tmp_path, source=bad_source)
    provider = FakeSandboxProvider()
    try:
        executor = SandboxPolicyExecutor(provider, _default_spec(), _default_layout(), max_infra_retries=2)
        with pytest.raises(PolicyExecutionError) as caught:
            executor.execute(artifact, round_input, output)
        assert caught.value.errors[0].code == expected_code
        assert len(provider.created_specs) == 1
        assert provider.sandboxes == {}
        assert len(provider.killed) == 1
    finally:
        provider.close()


def test_sandbox_policy_executor_timeout_raises_policy_execution_error_without_retry(tmp_path: Path) -> None:
    artifact, round_input, output = _inputs(tmp_path, source=VALID_POLICY_SOURCE)
    provider = FakeSandboxProvider(
        on_exec=lambda sid, cmd, timeout_sec, cancel: (
            ExecResult(None, b"", b"", True, float(timeout_sec))
            if "policy_runner.py execute" in cmd
            else None
        ),
    )
    try:
        executor = SandboxPolicyExecutor(
            provider,
            _default_spec(),
            _default_layout(),
            timeout_seconds=7,
            max_infra_retries=2,
        )
        with pytest.raises(PolicyExecutionError) as caught:
            executor.execute(artifact, round_input, output)
        assert caught.value.errors[0].code == "runner_timeout"
        assert "7-second" in caught.value.errors[0].message
        assert len(provider.created_specs) == 1
        assert provider.sandboxes == {}
        assert len(provider.killed) == 1
    finally:
        provider.close()


def test_sandbox_policy_executor_retries_create_error_with_fresh_keys_and_recovers(tmp_path: Path) -> None:
    artifact, round_input, output = _inputs(tmp_path, source=VALID_POLICY_SOURCE)
    attempts = 0

    def flaky_create(_spec: SandboxSpec) -> None:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise SandboxCreateError("image not cached", retryable=True)
        return None

    provider = FakeSandboxProvider(on_create=flaky_create)
    try:
        executor = SandboxPolicyExecutor(provider, _default_spec(), _default_layout(), max_infra_retries=2)
        result = executor.execute(artifact, round_input, output)
        assert result.stage == "explore"
        assert len(provider.created_specs) == 3
        keys = [spec.key for spec in provider.created_specs]
        assert len(set(keys)) == 3
        assert all(key.startswith("policy-") for key in keys)
        assert provider.sandboxes == {}
        assert len(provider.killed) == 1
    finally:
        provider.close()


def test_sandbox_policy_executor_non_retryable_create_error_fails_fast(tmp_path: Path) -> None:
    artifact, round_input, output = _inputs(tmp_path, source=VALID_POLICY_SOURCE)
    provider = FakeSandboxProvider(create_error=SandboxCreateError("TIER_CPU_TOTAL_EXCEEDED", retryable=False))
    try:
        executor = SandboxPolicyExecutor(provider, _default_spec(), _default_layout(), max_infra_retries=2)
        with pytest.raises(PolicyInfraError, match="TIER_CPU_TOTAL_EXCEEDED"):
            executor.execute(artifact, round_input, output)
        assert len(provider.created_specs) == 1
        assert provider.sandboxes == {}
    finally:
        provider.close()


@pytest.mark.parametrize(
    "failure_kind",
    ["create_retryable", "create_timeout", "exec_gone", "exec_none_rc", "read_transfer", "read_oserror"],
)
def test_sandbox_policy_executor_exhausts_infra_retries_with_fresh_keys_and_zero_leaks(
    tmp_path: Path,
    failure_kind: str,
) -> None:
    artifact, round_input, output = _inputs(tmp_path, source=VALID_POLICY_SOURCE)
    provider = FakeSandboxProvider()
    if failure_kind == "create_retryable":
        provider.create_error = SandboxCreateError("transient outage", retryable=True)
    elif failure_kind == "create_timeout":
        provider.create_error = subprocess.TimeoutExpired(["docker", "run"], 30)
    elif failure_kind == "exec_gone":
        provider.on_exec = lambda sid, cmd, t, c: (
            (_ for _ in ()).throw(SandboxGone("evicted")) if "policy_runner.py execute" in cmd else None
        )
    elif failure_kind == "exec_none_rc":
        provider.on_exec = lambda sid, cmd, t, c: (
            ExecResult(None, b"", b"", False, 0.1) if "policy_runner.py execute" in cmd else None
        )
    elif failure_kind == "read_transfer":
        provider.read_error = SandboxTransferError("checksum mismatch")
    elif failure_kind == "read_oserror":
        provider.read_error = OSError("local transfer io error")

    try:
        executor = SandboxPolicyExecutor(provider, _default_spec(), _default_layout(), max_infra_retries=2)
        with pytest.raises(PolicyInfraError):
            executor.execute(artifact, round_input, output)
        assert len(provider.created_specs) == 3
        keys = [spec.key for spec in provider.created_specs]
        assert len(set(keys)) == 3
        assert provider.sandboxes == {}
        if failure_kind not in ("create_retryable", "create_timeout"):
            assert len(provider.killed) == 3
        assert not (output / "result.json").exists()
        assert not (output / "arrays.npz").exists()
    finally:
        provider.close()


def test_sandbox_policy_executor_retries_docker_create_timeout_with_fresh_keys(
    monkeypatch,
    tmp_path: Path,
) -> None:
    artifact, round_input, output = _inputs(tmp_path, source=VALID_POLICY_SOURCE)
    provider = DockerSandbox()
    run_calls: list[tuple[object, ...]] = []
    rm_calls: list[tuple[object, ...]] = []

    def fake_run(*args: object, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        if args and args[0] == "run":
            run_calls.append(args)
            raise subprocess.TimeoutExpired(["docker", *(str(a) for a in args)], kwargs.get("timeout", 1))
        rm_calls.append(args)
        return subprocess.CompletedProcess(["docker", *(str(a) for a in args)], 0, b"", b"")

    monkeypatch.setattr(provider, "_run", fake_run)
    # Direct DockerSandbox.create timeout translates to retryable SandboxCreateError after container cleanup.
    with pytest.raises(SandboxCreateError, match="timed out") as create_exc:
        provider.create(SandboxSpec("fake:policy", 1, "1Gi", ready_timeout_sec=12))
    assert create_exc.value.retryable is True
    assert len(run_calls) == 1 and len(rm_calls) == 1
    assert rm_calls[0][2] == run_calls[0][run_calls[0].index("--name") + 1]
    run_calls.clear()
    rm_calls.clear()

    seen_keys: list[str] = []
    orig_create = provider.create

    def spy_create(spec: SandboxSpec) -> str:
        seen_keys.append(spec.key)
        return orig_create(spec)

    monkeypatch.setattr(provider, "create", spy_create)
    executor = SandboxPolicyExecutor(provider, _default_spec(), _default_layout(), max_infra_retries=2)
    with pytest.raises(PolicyInfraError, match="timed out") as infra_exc:
        executor.execute(artifact, round_input, output)
    assert isinstance(infra_exc.value.__cause__, SandboxCreateError)
    assert infra_exc.value.__cause__.retryable is True
    assert len(seen_keys) == 3 and len(set(seen_keys)) == 3
    assert all(key.startswith("policy-") for key in seen_keys)
    assert len(run_calls) == 3
    assert len(rm_calls) == 3
    names = [call[call.index("--name") + 1] for call in run_calls]
    assert len(set(names)) == 3
    assert [call[2] for call in rm_calls] == names

    # Also verify transient create timeout recovers cleanly on retry with fresh idempotency keys.
    fake_provider = FakeSandboxProvider()
    attempts = 0

    def flaky_timeout(_spec: SandboxSpec) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise subprocess.TimeoutExpired(["docker", "run"], 10)
        return None

    fake_provider.on_create = flaky_timeout
    try:
        recovering = SandboxPolicyExecutor(fake_provider, _default_spec(), _default_layout(), max_infra_retries=2)
        res = recovering.execute(artifact, round_input, output)
        assert res.stage == "explore"
        assert len(fake_provider.created_specs) == 2
        assert len({spec.key for spec in fake_provider.created_specs}) == 2
        assert fake_provider.sandboxes == {}
        assert len(fake_provider.killed) == 1
    finally:
        fake_provider.close()


def test_sandbox_policy_executor_retries_transfer_error_and_recovers(tmp_path: Path) -> None:
    artifact, round_input, output = _inputs(tmp_path, source=VALID_POLICY_SOURCE)
    provider = FakeSandboxProvider()
    orig_read = provider.read
    read_calls = 0

    def flaky_read(sid: str, path: str, target: Path) -> None:
        nonlocal read_calls
        read_calls += 1
        if read_calls == 2:
            raise SandboxTransferError("transient read drop")
        orig_read(sid, path, target)

    provider.read = flaky_read  # type: ignore[method-assign]
    try:
        executor = SandboxPolicyExecutor(provider, _default_spec(), _default_layout(), max_infra_retries=2)
        result = executor.execute(artifact, round_input, output)
        assert result.stage == "explore"
        assert len(provider.created_specs) == 2
        assert len({spec.key for spec in provider.created_specs}) == 2
        assert provider.sandboxes == {}
        assert len(provider.killed) == 2
    finally:
        provider.close()


def test_sandbox_policy_executor_kill_failure_logs_warning_without_masking(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    artifact, round_input, output = _inputs(tmp_path, source=VALID_POLICY_SOURCE)
    provider = FakeSandboxProvider(
        on_exec=lambda sid, cmd, t, c: (
            (_ for _ in ()).throw(SandboxUnknownState("lost contact"))
            if "policy_runner.py execute" in cmd
            else None
        ),
        kill_error=SandboxError("kill rpc failed"),
    )
    try:
        executor = SandboxPolicyExecutor(provider, _default_spec(), _default_layout(), max_infra_retries=0)
        with caplog.at_level(logging.WARNING), pytest.raises(PolicyInfraError, match="lost contact"):
            executor.execute(artifact, round_input, output)
        assert any("Failed to kill policy sandbox" in rec.message for rec in caplog.records)
    finally:
        provider.kill_error = None
        provider.close()
