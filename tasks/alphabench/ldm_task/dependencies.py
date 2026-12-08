import json

from ldm_tts.harness.runtime import RUNTIME_CONFIG_ENV, YAML_SANDBOX_ENV, HarnessRuntime
from ldm_tts.registration.dependencies import arg_value, fail, ok, plan_check_context, resolve_task_path

HARNESS_METHODS = {"harness", "ldm_harness", "ldm_harness_compiled"}


def _resolve_runtime_inputs(args, env, cwd):
    runtime_args = dict(args)
    raw_cli_cfg = arg_value(args, "harness-runtime-config")
    if raw_cli_cfg:
        resolved_cli = resolve_task_path(raw_cli_cfg, cwd)
        if resolved_cli is not None:
            runtime_args["harness-runtime-config"] = str(resolved_cli)
    runtime_env = dict(env)
    for key in (YAML_SANDBOX_ENV, RUNTIME_CONFIG_ENV):
        raw = (runtime_env.get(key) or "").strip()
        if not raw:
            continue
        if raw.startswith("{") and raw.endswith("}"):
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict):
                continue
        resolved = resolve_task_path(raw, cwd)
        if resolved is not None:
            runtime_env[key] = str(resolved)
    return runtime_args, runtime_env


def _selected_method(args, cwd) -> str:
    method = arg_value(args, "method")
    if method:
        return method
    protocol_path = resolve_task_path(arg_value(args, "protocol-file"), cwd)
    if protocol_path and protocol_path.is_file():
        try:
            payload = json.loads(protocol_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return "ldm_harness_compiled"
        if isinstance(payload, dict) and isinstance(payload.get("method"), str):
            return payload["method"]
    return "ldm_harness_compiled"


def check_dependencies(plan, *, include_optional=True):
    task, args, env, cwd, mode = plan_check_context(plan)
    checks = [ok(task, "adapter", "AlphaBench T3 adapter imports", str(cwd))]
    required = [] if mode == "mock" else ["data-manifest", "upstream-root", "protocol-file"]
    if (arg_value(args, "method") or "").startswith("alphabench_"):
        required.extend(name for name in ("upstream-root", "protocol-file") if name not in required)
    for name in required:
        path = resolve_task_path(arg_value(args, name), cwd)
        checks.append(ok(task, name, "Available", str(path)) if path and path.exists()
                      else fail(task, name, f"A verified {name} is required"))
    if _selected_method(args, cwd) in HARNESS_METHODS:
        runtime_args, runtime_env = _resolve_runtime_inputs(args, env, cwd)
        try:
            runtime = HarnessRuntime.from_args(runtime_args, env=runtime_env)
        except ValueError as exc:
            checks.append(fail(task, "harness_runtime_config", str(exc)))
        else:
            if (
                runtime.is_remote_sandbox
                or runtime.config.sidecar.transport != "docker"
                or runtime.config.policy_executor.backend != "docker"
            ):
                checks.extend(runtime.check_dependencies(task))
    return checks
