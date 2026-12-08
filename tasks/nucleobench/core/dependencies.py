"""Dependency checks for the currently registered NucleoBench contract."""

from __future__ import annotations

from collections.abc import Mapping
from importlib import metadata
import json
from pathlib import Path
from typing import Any

from ldm_tts.harness import HarnessRuntime
from ldm_tts.harness.runtime import RUNTIME_CONFIG_ENV
from ldm_tts.registration.dependencies import (
    DependencyCheck,
    arg_value,
    fail,
    ok,
    plan_check_context,
    resolve_task_path,
)
from ldm_tts.registration.experiment import (
    ExperimentContractError,
    load_experiment_contract,
)
from tasks.nucleobench.core.cases import CaseCatalogError, load_case_catalog
from tasks.nucleobench.core.constants import (
    PERSISTENT_HARNESS_METHODS,
    TASK_ID,
    UPSTREAM_PACKAGE_VERSION,
)

TASK_ROOT = Path(__file__).resolve().parents[1]


def check_task_dependencies(
    plan: dict[str, Any], *, include_optional: bool = True
) -> list[DependencyCheck]:
    """Verify the tracked contract and the pinned runtime required by real runs."""

    del include_optional
    task, args, env, cwd, mode = plan_check_context(plan)
    task = task or TASK_ID
    try:
        load_case_catalog()
        load_experiment_contract(TASK_ROOT / "experiment.json")
    except (CaseCatalogError, ExperimentContractError, OSError) as exc:
        return [fail(task, "tracked contract", str(exc))]
    checks = [ok(task, "tracked contract", "Pinned registration resources are valid.")]
    if mode == "mock":
        return checks
    try:
        installed = metadata.version("nucleobench")
    except metadata.PackageNotFoundError:
        checks.append(
            fail(
                task,
                "official runtime",
                "Install the task's 'official' extra before a real campaign.",
            )
        )
    else:
        checks.append(
            ok(task, "official runtime", f"nucleobench=={installed} is installed.")
            if installed == UPSTREAM_PACKAGE_VERSION
            else fail(
                task,
                "official runtime",
                "Installed NucleoBench does not match the pinned source.",
                f"expected={UPSTREAM_PACKAGE_VERSION} actual={installed}",
            )
        )
    checks.extend(_harness_runtime_checks(task, args, env, cwd))
    return checks


def _resolve_runtime_source(raw: str | None, cwd: Path) -> str | None:
    if raw is None:
        return None
    stripped = str(raw).strip()
    if not stripped:
        return None
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            if isinstance(json.loads(stripped), dict):
                return stripped
        except json.JSONDecodeError:
            pass
    resolved = resolve_task_path(stripped, cwd)
    return str(resolved) if resolved is not None else None


def _harness_runtime_checks(
    task: str,
    args: Mapping[str, Any],
    env: Mapping[str, str],
    cwd: Path,
) -> list[DependencyCheck]:
    resolved_args = dict(args)
    search_method = arg_value(resolved_args, "search-method", default="ldm_harness_compiled")
    if search_method not in PERSISTENT_HARNESS_METHODS:
        return []
    raw_cli_cfg = arg_value(resolved_args, "harness-runtime-config", "harness_runtime_config")
    if raw_cli_cfg:
        resolved_cli = resolve_task_path(raw_cli_cfg, cwd)
        if resolved_cli is not None:
            resolved_args["harness-runtime-config"] = str(resolved_cli)
            if "harness_runtime_config" in resolved_args:
                resolved_args["harness_runtime_config"] = str(resolved_cli)
    resolved_env = dict(env)
    resolved_env_cfg = _resolve_runtime_source(resolved_env.get(RUNTIME_CONFIG_ENV), cwd)
    if resolved_env_cfg is not None:
        resolved_env[RUNTIME_CONFIG_ENV] = resolved_env_cfg
    try:
        runtime = HarnessRuntime.from_args(resolved_args, env=resolved_env)
    except ValueError as exc:
        return [fail(task, "harness runtime config", str(exc))]
    if (
        not runtime.is_remote_sandbox
        and runtime.config.sidecar.transport == "docker"
        and runtime.config.policy_executor.backend == "docker"
    ):
        return []
    return runtime.check_dependencies(task)


__all__ = ["check_task_dependencies"]
