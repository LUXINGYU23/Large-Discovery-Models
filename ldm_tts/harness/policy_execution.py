"""Hardened container and sandbox execution for generated optimization-policy artifacts."""

from __future__ import annotations

import json
import logging
import os
import shlex
import subprocess
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ldm_tts.harness.protocol import HarnessSubmissionError
from ldm_tts.sandbox.base import (
    SandboxCreateError,
    SandboxError,
    SandboxProvider,
    SandboxSpec,
    SandboxTransferError,
    SandboxUnknownState,
)
from ldm_tts.sandbox.layout import TaskLayout

logger = logging.getLogger(__name__)

_DETERMINISTIC_ENV: dict[str, str] = {
    "PYTHONHASHSEED": "0",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}
_REMOTE_RUNNER_PATH = "/workspace/runner/policy_runner.py"
_REMOTE_INPUT_DIR = "/workspace/inputs"
_REMOTE_OUTPUT_DIR = "/workspace/output"
_OUTPUT_FILES = ("result.json", "arrays.npz")


@dataclass(frozen=True)
class PolicyExecutionResult:
    history_prior_mean: np.ndarray
    query_prior_mean: np.ndarray
    stage: str
    alpha: float
    eta: float
    prior_clip_count: int


class PolicyExecutionError(RuntimeError):
    def __init__(self, errors: tuple[HarnessSubmissionError, ...]) -> None:
        if not errors:
            raise ValueError("policy execution errors must not be empty")
        self.errors = errors
        super().__init__("; ".join(error.message for error in errors))


class PolicyInfraError(RuntimeError):
    """Sandbox creation, transfer, or executor infrastructure failure."""


class PolicyExecutor(Protocol):
    def execute(
        self,
        artifact_path: Path,
        input_directory: Path,
        output_directory: Path,
    ) -> PolicyExecutionResult: ...


def _default_runner_script() -> Path:
    return Path(__file__).resolve().parents[2] / "harnesses" / "pi" / "policy_runner.py"


def _clean_output_files(output: Path) -> None:
    for name in _OUTPUT_FILES:
        (output / name).unlink(missing_ok=True)


def _validate_execution_inputs(
    artifact_path: Path,
    input_directory: Path,
    output_directory: Path,
) -> tuple[Path, Path, Path]:
    artifact = Path(artifact_path).resolve()
    round_input = Path(input_directory).resolve()
    output = Path(output_directory).resolve()
    if not artifact.is_file():
        raise PolicyExecutionError((_error(
            "/artifact_path",
            "artifact_not_found",
            f"Policy artifact does not exist: {artifact.name}",
            "Write optimization_policy.py and submit it again.",
        ),))
    if not (round_input / "contract.json").is_file() or not (
        round_input / "arrays.npz"
    ).is_file():
        raise ValueError("policy round input is incomplete")
    return artifact, round_input, output


def _load_and_validate_result(round_input: Path, output: Path) -> PolicyExecutionResult:
    try:
        metadata = json.loads((output / "result.json").read_text(encoding="utf-8"))
        with np.load(output / "arrays.npz", allow_pickle=False) as arrays:
            history_prior = np.asarray(arrays["history_prior_mean"], dtype=float).copy()
            query_prior = np.asarray(arrays["query_prior_mean"], dtype=float).copy()
        with np.load(round_input / "arrays.npz", allow_pickle=False) as arrays:
            history_size = len(arrays["history_features"])
            query_size = len(arrays["query_features"])
            objective_shape = arrays["history_utilities"].shape[1:]
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        raise PolicyExecutionError((_error(
            "/artifact_path",
            "invalid_runner_output",
            f"Policy runner output is incomplete or invalid: {exc}",
            "Run draft validation and repair the artifact before resubmitting.",
        ),)) from exc
    if (
        history_prior.shape != (history_size, *objective_shape)
        or query_prior.shape != (query_size, *objective_shape)
        or not np.isfinite(history_prior).all()
        or not np.isfinite(query_prior).all()
    ):
        raise PolicyExecutionError((_error(
            "/outputs/prior_mean",
            "invalid_runner_output",
            "Policy runner returned invalid prior-mean arrays.",
            "Preserve the history objective dimensions for every requested feature row.",
        ),))
    try:
        if not isinstance(metadata, dict) or metadata.get("status") != "ok":
            raise ValueError("runner status is not ok")
        stage = metadata["stage"]
        if not isinstance(stage, str):
            raise TypeError("runner stage is not a string")
        alpha = float(metadata["alpha"])
        eta = float(metadata["eta"])
        raw_clip_count = metadata["prior_clip_count"]
        if isinstance(raw_clip_count, bool) or not isinstance(raw_clip_count, int):
            raise TypeError("runner prior_clip_count is not an integer")
        clip_count = raw_clip_count
    except (KeyError, TypeError, ValueError) as exc:
        raise PolicyExecutionError((_error(
            "/outputs",
            "invalid_runner_output",
            "Policy runner returned invalid policy metadata.",
            "Return a valid stage, alpha, eta, and prior mean.",
        ),)) from exc
    if (
        not stage.strip()
        or len(stage) > 64
        or not np.isfinite(alpha)
        or not np.isfinite(eta)
        or alpha < 0
        or eta < 0
        or clip_count < 0
    ):
        raise PolicyExecutionError((_error(
            "/outputs",
            "invalid_runner_output",
            "Policy runner returned non-finite or out-of-range policy metadata.",
            "Return a non-empty stage and finite non-negative alpha and eta.",
        ),))
    return PolicyExecutionResult(
        history_prior_mean=history_prior,
        query_prior_mean=query_prior,
        stage=stage,
        alpha=alpha,
        eta=eta,
        prior_clip_count=clip_count,
    )


@dataclass(frozen=True)
class DockerPolicyExecutor:
    image: str
    docker_host: str = ""
    container_user: str = ""
    timeout_seconds: int = 10

    def __post_init__(self) -> None:
        if not self.image.strip():
            raise ValueError("policy runner image must not be empty")
        if self.timeout_seconds < 1:
            raise ValueError("policy runner timeout must be positive")

    def execute(
        self,
        artifact_path: Path,
        input_directory: Path,
        output_directory: Path,
    ) -> PolicyExecutionResult:
        artifact, round_input, output = _validate_execution_inputs(
            artifact_path,
            input_directory,
            output_directory,
        )
        output.mkdir(parents=True, exist_ok=True)
        _clean_output_files(output)
        docker = ["docker"]
        if self.docker_host:
            docker.extend(("--host", self.docker_host))
        container_name = f"ldm-policy-{uuid.uuid4().hex}"
        command = [*docker, "run", "--name", container_name, "--rm", "--network", "none", "--read-only"]
        if self.container_user:
            command.extend(("--user", self.container_user))
        command.extend((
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
            "--mount", f"type=bind,src={artifact.parent},dst=/policy,readonly",
            "--mount", f"type=bind,src={round_input},dst=/input,readonly",
            "--mount", f"type=bind,src={output},dst=/output",
            "--entrypoint", "python3",
            self.image,
            "/app/policy_runner.py", "execute",
            "--artifact", f"/policy/{artifact.name}",
            "--input", "/input",
            "--output", "/output",
        ))
        os.chmod(output, 0o777)
        client_started = True
        try:
            try:
                completed = subprocess.run(
                    command,
                    check=False,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout_seconds,
                )
            except subprocess.TimeoutExpired as exc:
                raise PolicyExecutionError((_error(
                    "/artifact_path",
                    "runner_timeout",
                    f"Policy execution exceeded the {self.timeout_seconds}-second limit.",
                    "Simplify the policy and remove expensive loops or matrix operations.",
                ),)) from exc
            except OSError as exc:
                client_started = False
                raise PolicyExecutionError((_error(
                    "/artifact_path",
                    "runner_unavailable",
                    f"Policy runner could not start: {exc}",
                    "Verify Docker and the configured policy runner image before retrying.",
                ),)) from exc
        finally:
            try:
                if client_started:
                    # Killing the Docker client does not stop a daemon-owned container.
                    cleanup = subprocess.run(
                        [*docker, "rm", "--force", container_name],
                        check=False, capture_output=True, text=True, timeout=15,
                    )
                    if cleanup.returncode and "No such container" not in cleanup.stderr:
                        raise RuntimeError(f"could not remove policy container {container_name}: {cleanup.stderr.strip()}")
            finally:
                os.chmod(output, 0o755)
        if completed.returncode != 0:
            raise PolicyExecutionError(_parse_errors(completed.stdout, completed.stderr))
        return _load_and_validate_result(round_input, output)


@dataclass(frozen=True)
class SandboxPolicyExecutor:
    provider: SandboxProvider
    spec: SandboxSpec
    layout: Mapping[str, Any]
    runner_script: Path | None = None
    timeout_seconds: int = 30
    max_infra_retries: int = 2

    def __post_init__(self) -> None:
        if isinstance(self.timeout_seconds, bool) or self.timeout_seconds < 1:
            raise ValueError("policy runner timeout must be positive")
        if isinstance(self.max_infra_retries, bool) or self.max_infra_retries < 0:
            raise ValueError("policy runner max_infra_retries must be non-negative")

    def execute(
        self,
        artifact_path: Path,
        input_directory: Path,
        output_directory: Path,
    ) -> PolicyExecutionResult:
        artifact, round_input, output = _validate_execution_inputs(
            artifact_path,
            input_directory,
            output_directory,
        )
        runner = (
            Path(self.runner_script).resolve()
            if self.runner_script is not None
            else _default_runner_script().resolve()
        )
        if not runner.is_file():
            raise PolicyInfraError(f"Policy runner script does not exist: {runner}")
        output.mkdir(parents=True, exist_ok=True)
        _clean_output_files(output)

        remote_artifact = f"/workspace/policy/{artifact.name}"
        runner_argv = [
            "env",
            *(f"{key}={value}" for key, value in _DETERMINISTIC_ENV.items()),
            "python3",
            _REMOTE_RUNNER_PATH,
            "execute",
            "--artifact",
            remote_artifact,
            "--input",
            _REMOTE_INPUT_DIR,
            "--output",
            _REMOTE_OUTPUT_DIR,
        ]
        runner_script_cmd = shlex.join(runner_argv)

        for attempt in range(self.max_infra_retries + 1):
            attempt_spec = replace(self.spec, key=f"policy-{uuid.uuid4().hex[:16]}")
            try:
                self._run_attempt(
                    attempt_spec,
                    runner,
                    artifact,
                    round_input,
                    output,
                    remote_artifact,
                    runner_script_cmd,
                )
            except (SandboxError, OSError, subprocess.TimeoutExpired) as exc:
                _clean_output_files(output)
                if (
                    (isinstance(exc, SandboxCreateError) and not exc.retryable)
                    or attempt == self.max_infra_retries
                ):
                    raise PolicyInfraError(str(exc)) from exc
            else:
                return _load_and_validate_result(round_input, output)
        raise PolicyInfraError("policy sandbox execution failed")  # pragma: no cover

    def _run_attempt(
        self,
        attempt_spec: SandboxSpec,
        runner: Path,
        artifact: Path,
        round_input: Path,
        output: Path,
        remote_artifact: str,
        runner_script_cmd: str,
    ) -> None:
        sid: str | None = None
        try:
            _clean_output_files(output)
            sid = self.provider.create(attempt_spec)
            applied_layout = TaskLayout.apply(
                self.provider,
                sid,
                layout=self.layout,
                workspace_seed=None,
                inputs=round_input,
                extra={
                    _REMOTE_RUNNER_PATH: runner,
                    remote_artifact: artifact,
                },
                writable=(_REMOTE_OUTPUT_DIR,),
                read_only_dirs=(),
            )
            command = TaskLayout.agent_command(
                applied_layout,
                runner_script_cmd,
                cwd="/workspace",
                env=None,
            )
            result = self.provider.exec(sid, command, timeout_sec=self.timeout_seconds)
            if result.timed_out:
                raise PolicyExecutionError((_error(
                    "/artifact_path",
                    "runner_timeout",
                    f"Policy execution exceeded the {self.timeout_seconds}-second limit.",
                    "Simplify the policy and remove expensive loops or matrix operations.",
                ),))
            if result.exit_code is None:
                raise SandboxUnknownState("policy runner execution returned no exit code")
            if result.exit_code != 0:
                raise PolicyExecutionError(_parse_errors(
                    result.stdout.decode("utf-8", errors="replace"),
                    result.stderr.decode("utf-8", errors="replace"),
                ))
            self._fetch_outputs(sid, output)
        finally:
            if sid is not None:
                try:
                    self.provider.kill(sid)
                except Exception as kill_exc:  # noqa: BLE001
                    logger.warning("Failed to kill policy sandbox %s: %s", sid, kill_exc)

    def _fetch_outputs(self, sid: str, output: Path) -> None:
        try:
            for name in _OUTPUT_FILES:
                self.provider.read(sid, f"{_REMOTE_OUTPUT_DIR}/{name}", output / name)
        except (SandboxTransferError, OSError) as exc:
            check = self.provider.exec(
                sid,
                f"test -f {_REMOTE_OUTPUT_DIR}/result.json && test -f {_REMOTE_OUTPUT_DIR}/arrays.npz",
                timeout_sec=30,
            )
            if not check.timed_out and check.exit_code == 1:
                _clean_output_files(output)
                raise PolicyExecutionError((_error(
                    "/artifact_path",
                    "invalid_runner_output",
                    "Policy runner output is incomplete or invalid: missing result.json or arrays.npz",
                    "Run draft validation and repair the artifact before resubmitting.",
                ),)) from exc
            if isinstance(exc, SandboxTransferError):
                raise
            raise SandboxTransferError(f"failed to read policy runner output: {exc}") from exc


def _parse_errors(stdout: str, stderr: str) -> tuple[HarnessSubmissionError, ...]:
    for line in reversed(stdout.splitlines()):
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        raw_errors = payload.get("errors") if isinstance(payload, dict) else None
        if not isinstance(raw_errors, list):
            continue
        parsed: list[HarnessSubmissionError] = []
        for value in raw_errors:
            if not isinstance(value, dict):
                continue
            try:
                parsed.append(HarnessSubmissionError(
                    path=str(value["path"]),
                    code=str(value["code"]),
                    message=str(value["message"]),
                    hint=str(value.get("hint", "")),
                ))
            except (KeyError, ValueError):
                continue
        if parsed:
            return tuple(parsed)
    detail = stderr.strip() or stdout.strip() or "unknown runner failure"
    return (_error(
        "/artifact_path",
        "runner_failed",
        f"Policy runner failed: {detail[-1000:]}",
        "Inspect the artifact with the policy validation tool and retry.",
    ),)


def _error(path: str, code: str, message: str, hint: str) -> HarnessSubmissionError:
    return HarnessSubmissionError(path=path, code=code, message=message, hint=hint)


__all__ = [
    "DockerPolicyExecutor",
    "PolicyExecutionError",
    "PolicyExecutionResult",
    "PolicyExecutor",
    "PolicyInfraError",
    "SandboxPolicyExecutor",
]
