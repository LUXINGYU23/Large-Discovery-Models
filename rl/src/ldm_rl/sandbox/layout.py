"""Prepare a shared task layout and construct agent commands."""

import json
import shlex
from pathlib import PurePosixPath

from .base import SandboxError
from .transfer import platform_exclude_dirs, put_tree


def _run(p, sid, command):
    result = p.exec(sid, command, timeout_sec=600)
    if result.exit_code != 0:
        raise SandboxError(result.stderr.decode(errors="replace"))
    return result


def apply(p, sid, *, layout, workspace_seed, inputs, extra=None, writable=(), gateway=None):
    layout = dict(layout)
    user = layout.get("user", "root")
    readonly = layout.get("readonly", "bind_mount")
    if readonly not in {"bind_mount", "permissions"}:
        raise ValueError(f"unknown readonly mode: {readonly}")
    if readonly == "permissions" and user == "root":
        raise ValueError("permissions mode requires a non-root user")
    if layout.get("egress", "open") != "open":
        raise ValueError("gateway_only egress is not supported by this layout")
    if layout.get("hide_platform_dirs", False):
        raise ValueError("hide_platform_dirs is not supported by this layout")
    _run(p, sid, "mkdir -p /ldm /workspace /workspace/inputs /workspace/.ldm-resources")
    if workspace_seed is not None:
        put_tree(p, sid, workspace_seed, "/workspace")
    put_tree(p, sid, inputs, "/workspace/inputs")
    for target, source in (extra or {}).items():
        if source.is_dir():
            put_tree(p, sid, source, target)
        else:
            _run(p, sid, f"mkdir -p {shlex.quote(str(PurePosixPath(target).parent))}")
            p.write(sid, target, source)
    if user != "root":
        u = shlex.quote(user)
        _run(p, sid, f"id -u {u} >/dev/null 2>&1 || useradd -m -s /bin/bash {u}")
    if readonly == "permissions":
        paths = ["/workspace/inputs", "/workspace/.ldm-resources", *(extra or {}).keys()]
        quoted = " ".join(shlex.quote(path) for path in paths)
        _run(p, sid, f"chown -R {shlex.quote(user)} /workspace && chmod -R u+rwX /workspace "
                     f"&& chown root:root /workspace && chmod 1777 /workspace "
                     f"&& chown -R root:root {quoted} "
                     f"&& chmod -R a+rX,a-w {quoted} && chown root:root /ldm && chmod 0700 /ldm")
        platform = platform_exclude_dirs(p.working_dir(sid))
        for path in platform:
            full = "/workspace/" + path[2:]
            q = shlex.quote(full)
            _run(p, sid, f"if [ -e {q} ]; then chown -R root:root {q} && chmod 0700 {q}; fi")
    else:
        for path in ("/workspace/inputs", "/workspace/.ldm-resources", *(extra or {}).keys()):
            q = shlex.quote(path)
            _run(p, sid, f"mount --bind {q} {q} && mount -o remount,bind,ro {q}")
    for path in writable:
        q = shlex.quote(path)
        _run(p, sid, f"mkdir -p {q} && chown -R {shlex.quote(user)} {q}")
    return layout


def agent_command(layout, script, *, cwd, env):
    command = f"cd {shlex.quote(cwd)} && {{ {script}\n}}"
    if env is not None:
        assignments = " ".join(f"{key}={shlex.quote(value)}" for key, value in env.items())
        command = f"env -i {assignments} bash -c {shlex.quote(command)}"
    else:
        command = f"bash -c {shlex.quote(command)}"
    user = layout.get("user", "root")
    if user != "root":
        command = f"su -s /bin/bash {shlex.quote(user)} -c {shlex.quote(command)}"
    return command


def capture_env(p, sid, layout):
    script = "python3 -c 'import os,json; print(json.dumps(dict(os.environ)))'"
    result = _run(p, sid, agent_command(layout, script, cwd="/workspace", env=None))
    env = json.loads(result.stdout)
    for name in ("SHLVL", "PWD", "OLDPWD", "_"):
        env.pop(name, None)
    return env


class TaskLayout:
    apply = staticmethod(apply)
    agent_command = staticmethod(agent_command)
    capture_env = staticmethod(capture_env)
