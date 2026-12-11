"""Prepare task sandbox layouts, manage read-only resources, and build agent commands."""

from __future__ import annotations

import json
import re
import shlex
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from .base import ExecResult, SandboxError, SandboxProvider
from .transfer import platform_exclude_dirs, put_tree

ResourceRoot = Literal[".ldm-resources", ".web-evidence"]
_ALLOWED_RESOURCE_ROOTS = frozenset({".ldm-resources", ".web-evidence"})
_DEFAULT_READ_ONLY_DIRS: tuple[str, ...] = (
    "/workspace/.ldm-resources",
    "/workspace/.web-evidence",
)


def _run(p: SandboxProvider, sid: str, command: str, *, timeout_sec: float = 60) -> ExecResult:
    result = p.exec(sid, command, timeout_sec=timeout_sec)
    if result.timed_out or result.exit_code != 0:
        detail = result.stderr.decode(errors="replace").strip()
        if result.timed_out:
            detail = detail or "layout command timed out"
        raise SandboxError(detail or f"layout command failed (exit={result.exit_code})")
    return result


def _ro_slug(guest_dir: str) -> str:
    posix = PurePosixPath(guest_dir)
    if posix.parent == PurePosixPath("/workspace"):
        raw = posix.name.lstrip(".")
    else:
        raw = "__".join(part.lstrip(".") for part in posix.parts if part not in {"", "/"})
    slug = re.sub(r"[^A-Za-z0-9._-]", "_", raw).strip("._-")
    if not slug:
        raise ValueError(f"cannot derive backing slug for read-only directory: {guest_dir!r}")
    return slug


def _clean_relative_path(relative_path: str) -> str:
    if not isinstance(relative_path, str) or not relative_path or not relative_path.strip():
        raise ValueError("relative_path must be a non-empty POSIX relative path")
    if "\x00" in relative_path or "\\" in relative_path:
        raise ValueError(f"invalid relative_path: {relative_path!r}")
    if relative_path.startswith("/") or relative_path.endswith("/"):
        raise ValueError(f"relative_path must not start or end with '/': {relative_path!r}")
    raw_segments = relative_path.split("/")
    if any(seg == ".." for seg in raw_segments):
        raise ValueError(f"relative_path must not contain '..': {relative_path!r}")
    parts = [seg for seg in raw_segments if seg and seg != "."]
    if not parts:
        raise ValueError(f"relative_path resolves to empty path: {relative_path!r}")
    return "/".join(parts)


def _ancestor_dirs(root_dir: str, leaf_dir: str) -> list[str]:
    root = PurePosixPath(root_dir)
    leaf = PurePosixPath(leaf_dir)
    rel = leaf.relative_to(root)
    dirs = [str(root)]
    cur = root
    for part in rel.parts:
        cur = cur / part
        dirs.append(str(cur))
    return dirs


def apply(
    p: SandboxProvider,
    sid: str,
    *,
    layout: Mapping[str, Any],
    workspace_seed: Path | None,
    inputs: Path | None = None,
    extra: Mapping[str, Path] | None = None,
    writable: Sequence[str] = (),
    read_only_dirs: Sequence[str] = _DEFAULT_READ_ONLY_DIRS,
    gateway: Any = None,
) -> dict[str, Any]:
    _ = gateway
    normalized = dict(layout)
    egress = normalized.get("egress", "open")
    if egress != "open":
        raise ValueError(f"unsupported egress mode: {egress!r} (only 'open' is supported)")
    hide_platform_dirs = normalized.get("hide_platform_dirs", False)
    if hide_platform_dirs is not False:
        raise ValueError("hide_platform_dirs must be False")
    readonly = normalized.get("readonly", "permissions")
    if readonly not in {"permissions", "bind_mount"}:
        raise ValueError(f"unknown readonly mode: {readonly!r}")
    raw_user = normalized.get("user", "ldmagent")
    if not isinstance(raw_user, str) or not raw_user.strip():
        raise ValueError(f"invalid layout user: {raw_user!r}")
    user = raw_user.strip()
    ro_dirs = tuple(dict.fromkeys(str(d) for d in read_only_dirs))

    if readonly == "permissions" and user == "root":
        raise ValueError("permissions mode requires a non-root user")

    ro_backing_pairs: list[tuple[str, str]] = []
    if readonly == "bind_mount" and user != "root":
        seen_slugs: set[str] = set()
        for ro_dir in ro_dirs:
            slug = _ro_slug(ro_dir)
            if slug in seen_slugs:
                raise ValueError(f"duplicate backing slug {slug!r} for read-only directory {ro_dir!r}")
            seen_slugs.add(slug)
            ro_backing_pairs.append((f"/ldm/ro/{slug}", ro_dir))

    normalized["user"] = user
    normalized["readonly"] = readonly
    normalized["egress"] = egress
    normalized["hide_platform_dirs"] = False

    extra_items = {str(target): Path(source) for target, source in (extra or {}).items()}
    init_dirs = ["/ldm", "/ldm/tmp", "/ldm/transfer", "/workspace", *ro_dirs]
    if inputs is not None:
        init_dirs.append("/workspace/inputs")
    for target, source_path in extra_items.items():
        if not source_path.is_dir():
            init_dirs.append(str(PurePosixPath(target).parent))
    _run(p, sid, "mkdir -p " + " ".join(shlex.quote(d) for d in dict.fromkeys(init_dirs)))

    if workspace_seed is not None:
        put_tree(p, sid, Path(workspace_seed), "/workspace", ensure_transfer_dir=False)
    if inputs is not None:
        put_tree(p, sid, Path(inputs), "/workspace/inputs", ensure_transfer_dir=False)
    for target, source_path in extra_items.items():
        if source_path.is_dir():
            put_tree(p, sid, source_path, target, ensure_transfer_dir=False)
        else:
            p.write(sid, target, source_path)

    steps: list[str] = []
    if user != "root":
        q_user = shlex.quote(user)
        steps.append(f"{{ id -u {q_user} >/dev/null 2>&1 || useradd -m -s /bin/bash {q_user}; }}")

    # Apply writable directories BEFORE read-only lock-down so read-only subtrees always take precedence.
    for path in writable:
        q_path = shlex.quote(str(path))
        if user != "root":
            steps.append(
                f"mkdir -p {q_path} && chown -R {shlex.quote(user)} {q_path} && chmod -R u+rwX {q_path}"
            )
        else:
            steps.append(f"mkdir -p {q_path}")

    if readonly == "permissions":
        ro_paths: list[str] = list(ro_dirs)
        if inputs is not None:
            ro_paths.append("/workspace/inputs")
        ro_paths.extend(extra_items.keys())
        ro_paths = list(dict.fromkeys(ro_paths))
        q_user = shlex.quote(user)
        cmd = (
            f"chown -R {q_user} /workspace && chmod -R u+rwX /workspace "
            f"&& chown root:root /workspace && chmod 1777 /workspace"
        )
        if ro_paths:
            quoted_ro = " ".join(shlex.quote(path) for path in ro_paths)
            cmd += f" && chown -R root:root {quoted_ro} && chmod -R a+rX,a-w {quoted_ro}"
        cmd += " && chown -R root:root /ldm && chmod 0700 /ldm"
        steps.append(cmd)
        for rel in platform_exclude_dirs(p.working_dir(sid)):
            full = "/workspace/" + rel[2:]
            q_full = shlex.quote(full)
            steps.append(f"if [ -e {q_full} ]; then chown -R root:root {q_full} && chmod 0700 {q_full}; fi")
    elif user == "root":
        covered_ro = [PurePosixPath(d) for d in ro_dirs]
        ro_paths_root: list[str] = list(ro_dirs)
        if inputs is not None:
            ro_paths_root.append("/workspace/inputs")
            covered_ro.append(PurePosixPath("/workspace/inputs"))
        for path in extra_items:
            cand = PurePosixPath(path)
            if any(cand == base or base in cand.parents for base in covered_ro):
                continue
            ro_paths_root.append(path)
        for path in dict.fromkeys(ro_paths_root):
            q_path = shlex.quote(path)
            steps.append(f"mount --bind {q_path} {q_path} && mount -o remount,bind,ro {q_path}")
    else:
        steps.append("mkdir -p /ldm/ro && chown -R root:root /ldm && chmod 0700 /ldm")
        for backing, ro_dir in ro_backing_pairs:
            q_dir = shlex.quote(ro_dir)
            q_back = shlex.quote(backing)
            steps.append(
                f"rm -rf {q_back} && mv {q_dir} {q_back} && mkdir -p {q_dir} "
                f"&& chown -R root:root {q_back} && chmod -R u+rwX,go+rX,go-w {q_back}"
            )
        q_user = shlex.quote(user)
        steps.append(
            f"chown -R {q_user} /workspace && chmod -R u+rwX /workspace "
            f"&& chown root:root /workspace && chmod 1777 /workspace"
        )
        steps.append("chown root:root /ldm /ldm/ro && chmod 0700 /ldm /ldm/ro")
        for backing, ro_dir in ro_backing_pairs:
            q_back = shlex.quote(backing)
            q_dir = shlex.quote(ro_dir)
            steps.append(
                f"chown root:root {q_dir} && chmod 0755 {q_dir} "
                f"&& mount --bind {q_back} {q_dir} && mount -o remount,bind,ro {q_dir}"
            )
        covered_ro = [PurePosixPath(d) for d in ro_dirs]
        other_ro: list[str] = []
        if inputs is not None:
            other_ro.append("/workspace/inputs")
            covered_ro.append(PurePosixPath("/workspace/inputs"))
        for path in extra_items:
            cand = PurePosixPath(path)
            if any(cand == base or base in cand.parents for base in covered_ro):
                continue
            other_ro.append(path)
        for path in dict.fromkeys(other_ro):
            q_path = shlex.quote(path)
            steps.append(
                f"chown -R root:root {q_path} && chmod -R a+rX {q_path} "
                f"&& mount --bind {q_path} {q_path} && mount -o remount,bind,ro {q_path}"
            )

    if steps:
        _run(p, sid, " && ".join(steps))

    return normalized


def put_resource(
    p: SandboxProvider,
    sid: str,
    layout: Mapping[str, Any],
    *,
    root: ResourceRoot,
    relative_path: str,
    source: Path,
) -> str:
    if root not in _ALLOWED_RESOURCE_ROOTS:
        raise ValueError(f"invalid resource root {root!r}; expected one of {sorted(_ALLOWED_RESOURCE_ROOTS)}")
    clean_rel = _clean_relative_path(relative_path)
    readonly = layout.get("readonly", "permissions")
    if readonly not in {"permissions", "bind_mount"}:
        raise ValueError(f"unknown readonly mode: {readonly!r}")
    source_path = Path(source)
    if not source_path.is_file():
        raise FileNotFoundError(source_path)

    stage = f"/ldm/tmp/res-{uuid.uuid4().hex}"
    p.write(sid, stage, source_path)

    if readonly == "permissions":
        root_dir = f"/workspace/{root}"
        dest = f"{root_dir}/{clean_rel}"
        dirs = _ancestor_dirs(root_dir, str(PurePosixPath(dest).parent))
        q_stage = shlex.quote(stage)
        q_dest = shlex.quote(dest)
        q_parent = shlex.quote(dirs[-1])
        q_dirs = " ".join(shlex.quote(d) for d in dirs)
        q_dirs_rev = " ".join(shlex.quote(d) for d in reversed(dirs))
        q_dir_err = shlex.quote(f"target path is an existing directory: /workspace/{root}/{clean_rel}")
        cmd = (
            f"set -e; trap 'rm -f {q_stage}' EXIT; "
            f"if [ -d {q_dest} ]; then echo {q_dir_err} >&2; exit 1; fi; "
            f'for d in {q_dirs}; do if [ -d "$d" ]; then chmod u+w "$d"; fi; done; '
            f"mkdir -p {q_parent}; "
            f"mv -f {q_stage} {q_dest}; "
            f"chown root:root {q_dirs} {q_dest}; "
            f"chmod a+r,a-w {q_dest}; "
            f'for d in {q_dirs_rev}; do chmod a+rx,a-w "$d"; done'
        )
        _run(p, sid, cmd)
    else:
        slug = _ro_slug(f"/workspace/{root}")
        root_dir = f"/ldm/ro/{slug}"
        dest = f"{root_dir}/{clean_rel}"
        dirs = _ancestor_dirs(root_dir, str(PurePosixPath(dest).parent))
        q_stage = shlex.quote(stage)
        q_dest = shlex.quote(dest)
        q_parent = shlex.quote(dirs[-1])
        q_dirs = " ".join(shlex.quote(d) for d in dirs)
        q_dir_err = shlex.quote(f"target path is an existing directory: /workspace/{root}/{clean_rel}")
        cmd = (
            f"set -e; trap 'rm -f {q_stage}' EXIT; "
            f"if [ -d {q_dest} ]; then echo {q_dir_err} >&2; exit 1; fi; "
            f"mkdir -p {q_parent}; "
            f"mv -f {q_stage} {q_dest}; "
            f"chown root:root {q_dirs} {q_dest}; "
            f"chmod a+rx {q_dirs}; "
            f"chmod a+r {q_dest}"
        )
        _run(p, sid, cmd)

    return f"/workspace/{root}/{clean_rel}"


def agent_command(
    layout: Mapping[str, Any],
    script: str,
    *,
    cwd: str,
    env: Mapping[str, str] | None,
) -> str:
    command = f"cd {shlex.quote(cwd)} && {{ {script}\n}}"
    if env is not None:
        assignments = " ".join(f"{key}={shlex.quote(value)}" for key, value in env.items())
        exec_argv = f"env -i {assignments} bash -c {shlex.quote(command)}"
    else:
        exec_argv = f"bash -c {shlex.quote(command)}"
    user = layout.get("user", "root")
    if user != "root":
        q_user = shlex.quote(str(user))
        if env is None:
            home_setup = f"h=$(getent passwd {q_user} 2>/dev/null | cut -d: -f6 || true); "
            exec_argv = f'env "HOME=${{h:-$HOME}}" USER={q_user} LOGNAME={q_user} {exec_argv}'
        else:
            home_setup = ""
        return (
            f"uid=$(id -u {q_user}) && gid=$(id -g {q_user}) && {{ {home_setup}"
            f'exec setpriv --reuid="$uid" --regid="$gid" --init-groups --inh-caps=-all -- {exec_argv}; }}'
        )
    return exec_argv


def capture_env(p: SandboxProvider, sid: str, layout: Mapping[str, Any]) -> dict[str, str]:
    script = "python3 -c 'import os,json; print(json.dumps(dict(os.environ)))'"
    result = _run(p, sid, agent_command(layout, script, cwd="/workspace", env=None))
    env = json.loads(result.stdout)
    for name in ("SHLVL", "PWD", "OLDPWD", "_"):
        env.pop(name, None)
    return {str(k): str(v) for k, v in env.items()}


class TaskLayout:
    apply = staticmethod(apply)
    put_resource = staticmethod(put_resource)
    agent_command = staticmethod(agent_command)
    capture_env = staticmethod(capture_env)


__all__ = ["TaskLayout", "agent_command", "apply", "capture_env", "put_resource"]
