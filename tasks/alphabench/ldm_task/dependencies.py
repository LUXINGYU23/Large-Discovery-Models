import json

from ldm_tts.harness.runtime import HarnessRuntime
from ldm_tts.registration.dependencies import arg_value, fail, ok, plan_check_context, resolve_task_path

HARNESS_METHODS = {"harness", "ldm_harness", "ldm_harness_compiled"}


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
        runtime_args = dict(args)
        raw_runtime_config = arg_value(args, "harness-runtime-config")
        if raw_runtime_config:
            resolved_cfg = resolve_task_path(raw_runtime_config, cwd)
            if resolved_cfg is not None:
                runtime_args["harness-runtime-config"] = str(resolved_cfg)
        try:
            runtime = HarnessRuntime.from_args(runtime_args, env=env)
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
