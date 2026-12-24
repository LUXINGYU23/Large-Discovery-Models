"""Prepare a shared task layout and construct agent commands."""

import json
import shlex
from pathlib import PurePosixPath

from .base import SandboxError
from .transfer import platform_exclude_dirs, put_tree


SANDBOX_ID_FILE = "/ldm/.sandbox_id"
SANDBOX_MISMATCH_EXIT = 89


def _run(p, sid, cmd):
    if (res := p.exec(sid, cmd, timeout_sec=60)).exit_code != 0:
        raise SandboxError(res.stderr.decode(errors="replace"))
    return res
def guard_command(sid: str, script: str) -> str:
    qsid, qf = shlex.quote(str(sid)), shlex.quote(SANDBOX_ID_FILE)
    return (
        f'_ldm_sid=$(cat {qf} 2>/dev/null || true); '
        f'if [ "$_ldm_sid" != {qsid} ]; then '
        f'printf "sandbox identity mismatch: expected %s got %s\\n" {qsid} "${{_ldm_sid:-<missing>}}" >&2; '
        f'exit {SANDBOX_MISMATCH_EXIT}; fi; {script}'
    )
def apply(p, sid, *, layout, workspace_seed, inputs, extra=None, writable=(), gateway=None):
    layout, extra, user, ro = dict(layout), extra or {}, layout.get("user", "root"), layout.get("readonly", "bind_mount")
    if ro not in {"bind_mount", "permissions"} or (ro == "permissions" and user == "root") or layout.get("egress", "open") != "open" or layout.get("hide_platform_dirs", False):
        raise ValueError(f"unsupported layout: {layout}")
    dirs = dict.fromkeys(["/ldm", "/ldm/transfer", "/workspace", "/workspace/inputs", "/workspace/.ldm-resources", *(str(PurePosixPath(t).parent) for t, s in extra.items() if not s.is_dir())])
    qsid, qf = shlex.quote(str(sid)), shlex.quote(SANDBOX_ID_FILE)
    _run(p, sid, f"mkdir -p {' '.join(map(shlex.quote, dirs))} && printf %s {qsid} > {qf} && chmod 0600 {qf}")
    [put_tree(p, sid, s, d, ensure_transfer_dir=False) for s, d in (((workspace_seed, "/workspace"), (inputs, "/workspace/inputs")) if workspace_seed is not None else ((inputs, "/workspace/inputs"),))]
    [put_tree(p, sid, s, t, ensure_transfer_dir=False) if s.is_dir() else p.write(sid, t, s) for t, s in extra.items()]
    ro_paths, u = ["/workspace/inputs", "/workspace/.ldm-resources", *extra], shlex.quote(user)
    steps = [f"{{ id -u {u} >/dev/null 2>&1 || useradd -m -s /bin/bash {u}; }}"] if user != "root" else []
    q = " ".join(map(shlex.quote, ro_paths))
    steps += ([f"chown -R {u} /workspace && chmod -R u+rwX /workspace && chown root:root /workspace && chmod 1777 /workspace && chown -R root:root {q} && chmod -R a+rX,a-w {q} && chown root:root /ldm && chmod 0700 /ldm",
               *(f"if [ -e {qp} ]; then chown -R root:root {qp} && chmod 0700 {qp}; fi" for r in platform_exclude_dirs(p.working_dir(sid)) for qp in (shlex.quote("/workspace/" + r[2:]),))]
              if ro == "permissions" else [f"mount --bind {qx} {qx} && mount -o remount,bind,ro {qx}" for x in ro_paths for qx in (shlex.quote(x),)])
    steps and _run(p, sid, " && ".join(steps))
    writable and _run(p, sid, " && ".join(f"mkdir -p {qx} && chown -R {u} {qx}" for x in writable for qx in (shlex.quote(x),)))
    return layout
agent_command = lambda layout, script, *, cwd, env: (lambda cmd: f"su -s /bin/bash {shlex.quote(u)} -c {shlex.quote(cmd)}" if (u := layout.get("user", "root")) != "root" else cmd)((f"env -i {' '.join(f'{k}={shlex.quote(v)}' for k, v in env.items())} " if env is not None else "") + f"bash -c {shlex.quote('cd ' + shlex.quote(cwd) + ' && { ' + script + chr(10) + '}')}")
capture_env = lambda p, sid, layout: {k: v for k, v in json.loads(_run(p, sid, agent_command(layout, "python3 -c 'import os,json; print(json.dumps(dict(os.environ)))'", cwd="/workspace", env=None)).stdout).items() if k not in {"SHLVL", "PWD", "OLDPWD", "_"}}
TaskLayout = type("TaskLayout", (), {"apply": staticmethod(apply), "agent_command": staticmethod(agent_command), "guard_command": staticmethod(guard_command), "capture_env": staticmethod(capture_env)})
