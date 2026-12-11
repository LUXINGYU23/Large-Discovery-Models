"""Run a committed snapshot on a configured remote compute target."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import uuid
from collections.abc import Iterable, Sequence
from pathlib import Path

SUPPORTED_DRIVERS = ("ssh", "delta_sandbox")
DEFAULT_CONFIG_PATH = Path("~/.config/ldm/remote.yaml")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\Z")
_SLOT_RE = re.compile(r"^[A-Za-z0-9_-]+\Z")
_VENV_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+\Z")
_EXTRA_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_UV_SYNC_SEGMENT_RE = re.compile(r"(?P<cmd>(?:^|[;&|\n]\s*)(?:\S*/)?uv\s+sync\b[^;&|\n]*)")
_UV_PIP_INSTALL_SEGMENT_RE = re.compile(
    r"(?P<cmd>(?:^|[;&|\n]\s*)(?:\S*/)?uv\s+pip\s+install\b[^;&|\n]*)"
)
_PROXY_ENV_KEYS = (
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
)


class _Interrupted(BaseException):
    """Raised by SIGINT/SIGTERM handlers to unwind into sandbox cleanup."""

    def __init__(self, signum: int) -> None:
        super().__init__(f"interrupted by signal {signum}")
        self.signum = signum


def load_config_file(path: str | Path) -> dict:
    """Load a JSON or YAML remote targets configuration file."""
    cfg_path = Path(path).expanduser()
    if not cfg_path.is_file():
        raise ValueError(f"remote config file not found: {cfg_path}")
    suffix = cfg_path.suffix.lower()
    text = cfg_path.read_text(encoding="utf-8")
    if suffix == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON in remote config {cfg_path}: {exc}") from exc
    elif suffix in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:
            raise ValueError(
                f"PyYAML is required to load {cfg_path}; install PyYAML or use a .json config"
            ) from exc
        try:
            data = yaml.safe_load(text)
        except Exception as exc:
            raise ValueError(f"invalid YAML in remote config {cfg_path}: {exc}") from exc
    else:
        raise ValueError(
            f"unsupported remote config extension {suffix!r} for {cfg_path}; "
            "use .yaml, .yml, or .json"
        )
    if not isinstance(data, dict):
        raise ValueError(f"remote config {cfg_path} must be a mapping")
    return data


def resolve_target(
    remote: str | None = None,
    config_path: str | Path | None = None,
    env: dict[str, str] | os._Environ[str] | None = None,
    default_config_path: str | Path | None = None,
) -> tuple[str, dict]:
    """Resolve target name and validated target configuration dictionary."""
    environ = os.environ if env is None else env
    effective_config: str | Path | None = (
        config_path if config_path is not None else (environ.get("LDM_REMOTE_CONFIG") or None)
    )
    if effective_config is None:
        fallback = DEFAULT_CONFIG_PATH if default_config_path is None else default_config_path
        if fallback:
            fallback_path = Path(fallback).expanduser()
            if fallback_path.is_file():
                effective_config = fallback_path

    if effective_config is None:
        raise ValueError(
            "no remote config found; pass --remote-config, set LDM_REMOTE_CONFIG, "
            "or create ~/.config/ldm/remote.yaml (see config/remote.example.yaml)"
        )

    cfg = load_config_file(effective_config)
    targets = cfg.get("targets")
    if not isinstance(targets, dict) or not targets:
        raise ValueError(
            f"remote config {effective_config} must define a non-empty targets mapping"
        )

    requested_remote = remote if remote is not None else (environ.get("LDM_REMOTE") or None)
    if requested_remote:
        target_name = requested_remote
    else:
        default_remote = cfg.get("default")
        if default_remote is not None and (
            not isinstance(default_remote, str) or not default_remote.strip()
        ):
            raise ValueError(
                f'remote config {effective_config} field "default" must be a non-empty string'
            )
        target_name = default_remote

    if not target_name:
        available = ", ".join(sorted(str(name) for name in targets))
        raise ValueError(
            f"no remote target specified in {effective_config}; pass --remote, "
            f'set LDM_REMOTE, or set "default" in config (available: {available})'
        )
    if target_name not in targets:
        available = ", ".join(sorted(str(name) for name in targets))
        raise ValueError(
            f"remote target {target_name!r} not found in {effective_config} "
            f"(available: {available})"
        )
    target = targets[target_name]
    if not isinstance(target, dict):
        raise ValueError(f"remote target {target_name!r} must be a mapping")
    driver = target.get("driver")
    if not isinstance(driver, str) or not driver.strip():
        raise ValueError(f'remote target {target_name!r} is missing required field "driver"')
    if driver not in SUPPORTED_DRIVERS:
        supported = ", ".join(SUPPORTED_DRIVERS)
        raise ValueError(
            f"unknown driver {driver!r} for target {target_name!r} (supported: {supported})"
        )
    return target_name, dict(target)


def _normalize_repo_rel_path(value: str | None, *, flag: str) -> str:
    """Validate and normalize a repository-relative path."""
    if value is None:
        return "."
    if not isinstance(value, str):
        raise ValueError(f"invalid {flag} path: {value!r}")
    raw = value.strip()
    if not raw or raw == ".":
        return "."
    if "\x00" in raw or "\\" in raw or raw.startswith("/") or Path(raw).is_absolute():
        raise ValueError(
            f"invalid {flag} path {value!r}: must be a relative path inside the repository"
        )
    parts = [part for part in raw.split("/") if part and part != "."]
    if any(part == ".." for part in parts):
        raise ValueError(
            f'invalid {flag} path {value!r}: must not contain ".." segments'
        )
    return "/".join(parts) if parts else "."


def normalize_project_path(project: str | None) -> str:
    """Validate and normalize a repository-relative project path."""
    return _normalize_repo_rel_path(project, flag="--project")


def normalize_workdir_path(workdir: str | None) -> str:
    """Validate and normalize a repository-relative working directory path."""
    return _normalize_repo_rel_path(workdir, flag="--workdir")


def normalize_extras(extras: Iterable[str] | None) -> list[str]:
    """Validate and deduplicate optional uv extra names."""
    if extras is None:
        return []
    result: list[str] = []
    seen: set[str] = set()
    for raw in extras:
        if not isinstance(raw, str):
            raise ValueError(f"invalid --extra name: {raw!r}")
        name = raw.strip()
        if not name or not _EXTRA_NAME_RE.fullmatch(name):
            raise ValueError(
                f"invalid --extra name {raw!r}: use letters, digits, '.', '_', or '-'"
            )
        if name not in seen:
            seen.add(name)
            result.append(name)
    return result


def normalize_extra_pythonpath(raw: object) -> list[str]:
    """Validate optional extra_pythonpath target config (string or list of strings)."""
    if raw is None:
        return []
    if isinstance(raw, str):
        if "\x00" in raw or "\n" in raw or "\r" in raw:
            raise ValueError(f"invalid extra_pythonpath entry: {raw!r}")
        return [part for part in (seg.strip() for seg in raw.split(":")) if part]
    if isinstance(raw, (list, tuple)) and all(isinstance(item, str) for item in raw):
        entries: list[str] = []
        for item in raw:
            if "\x00" in item or "\n" in item or "\r" in item or not item.strip():
                raise ValueError(f"invalid extra_pythonpath entry: {item!r}")
            entries.append(item.strip())
        return entries
    raise ValueError("target extra_pythonpath must be a string or list of non-empty strings")


def validate_venv_name(venv_name: object) -> str:
    """Validate a single-segment remote virtualenv directory name."""
    if not isinstance(venv_name, str) or not venv_name.strip():
        raise ValueError(f"invalid venv_name: {venv_name!r}")
    if "/" in venv_name or "\\" in venv_name or ".." in venv_name or venv_name == ".":
        raise ValueError(f'invalid venv_name {venv_name!r}: must not contain "/" or ".."')
    if not _VENV_NAME_RE.fullmatch(venv_name):
        raise ValueError(
            f"invalid venv_name {venv_name!r}: use only letters, digits, '.', '_', or '-'"
        )
    return venv_name


def build_ssh_argv(host: str, inner: list[str], command: str) -> list[str]:
    """Build SSH argv for either a direct host or a relay-to-inner hop."""
    remote_cmd = "bash -c " + shlex.quote(command)
    if inner:
        remote_cmd = shlex.join([*inner, remote_cmd])
    return [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=30",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=8",
        host,
        remote_cmd,
    ]


def run_ssh(relay: str, inner: list[str], command: str, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(build_ssh_argv(relay, inner, command), check=False, **kwargs)


def resolve_ssh_connection(target: dict) -> tuple[list[str], list[str]]:
    """Return (relays, inner) from conn_file, relays+inner, or direct host."""
    conn_file = target.get("conn_file")
    if conn_file:
        conn_path = Path(str(conn_file)).expanduser()
        if not conn_path.is_file():
            raise ValueError(f"SSH connection file not found: {conn_path}")
        try:
            conn = json.loads(conn_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON in SSH connection file {conn_path}: {exc}") from exc
        if not isinstance(conn, dict):
            raise ValueError(f"SSH connection file {conn_path} must be a JSON object")
        relays = conn.get("relays")
        if relays is None and conn.get("host"):
            relays = [conn["host"]]
        inner = list(conn.get("inner") or [])
    else:
        relays = target.get("relays")
        if relays is None and target.get("host"):
            relays = [target["host"]]
        inner = list(target.get("inner") or [])

    if (
        not isinstance(relays, list)
        or not relays
        or not all(isinstance(r, str) and r for r in relays)
    ):
        raise ValueError("ssh target requires conn_file, host, or non-empty relays list")
    if not all(isinstance(part, str) and part for part in inner):
        raise ValueError("ssh target inner command must be a list of non-empty strings")
    return relays, inner


def build_ssh_script(
    target: dict,
    sha: str,
    slot: str,
    threads: int,
    timeout: int,
    no_venv: bool,
    command: list[str],
    project: str = ".",
    workdir: str | None = None,
    extras: Sequence[str] = (),
) -> str:
    """Build the bash script executed on an SSH target."""
    work_root_raw = target.get("work_root")
    if not isinstance(work_root_raw, str) or not work_root_raw.strip():
        raise ValueError("ssh target requires a non-empty work_root")
    work_root = work_root_raw.rstrip("/") or "/"
    project_rel = normalize_project_path(project)
    workdir_rel = normalize_workdir_path(workdir)
    uv_extras = normalize_extras(extras)
    extra_pp = normalize_extra_pythonpath(target.get("extra_pythonpath"))

    raw_venv_name = target.get("venv_name")
    venv_name = validate_venv_name(
        "venv-py311" if raw_venv_name is None or raw_venv_name == "" else raw_venv_name
    )
    uv_bin = str(target.get("uv_bin") or "uv")
    python_bin = str(target.get("python") or "3.11")

    raw_groups = target.get("uv_groups")
    if raw_groups is None:
        uv_groups = ["dev"]
    elif isinstance(raw_groups, (list, tuple)) and all(
        isinstance(group, str) and group.strip() for group in raw_groups
    ):
        uv_groups = [group.strip() for group in raw_groups]
    else:
        raise ValueError("ssh target uv_groups must be a list of non-empty strings")

    nice = target.get("nice", 10)
    if nice is not None and isinstance(nice, bool):
        raise ValueError("ssh target nice must be an integer or null")
    cuda_visible = target.get("cuda_visible_devices", "")

    if project_rel == ".":
        env_dir_name = venv_name
        project_expr = '"$snapshot"'
    else:
        slug = project_rel.replace("/", "-")
        env_dir_name = f"{venv_name}--{slug}"
        project_expr = f'"$snapshot"/{shlex.quote(project_rel)}'

    q_wt = shlex.quote(f"{work_root}/wt")
    q_tmp = shlex.quote(f"{work_root}/tmp")
    q_cache = shlex.quote(f"{work_root}/cache")
    q_venv = shlex.quote(f"{work_root}/cache/{env_dir_name}")
    q_lock = shlex.quote(f"{work_root}/cache/{env_dir_name}.lock")
    q_npm = shlex.quote(f"{work_root}/cache/npm")

    group_flags = "".join(f" --group {shlex.quote(group)}" for group in uv_groups)
    extra_flags = "".join(f" --extra {shlex.quote(extra)}" for extra in uv_extras)
    venv = (
        ""
        if no_venv
        else f"""
export UV_SYSTEM_CERTS=1 UV_CONCURRENT_DOWNLOADS=1 UV_HTTP_RETRIES=8
export UV_PROJECT_ENVIRONMENT={q_venv}
(
  flock -x 8
  {shlex.quote(uv_bin)} sync --inexact --project {project_expr} --python {shlex.quote(python_bin)}{group_flags}{extra_flags} --no-install-project
) 8>{q_lock}
export PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"
"""
    )
    snapshot_glob = shlex.quote(f"{slot}-") + "[0-9a-f]" * 8 + "-??????"
    cuda_export = (
        "" if cuda_visible is None else f" CUDA_VISIBLE_DEVICES={shlex.quote(str(cuda_visible))}"
    )
    exec_prefix = f"timeout {timeout}" if nice is None else f"timeout {timeout} nice -n {int(nice)}"

    pp_tail = "".join(f":{shlex.quote(entry)}" for entry in extra_pp)
    pythonpath_lines = [f'export PYTHONPATH="$snapshot"{pp_tail}']
    for rel in reversed(list(dict.fromkeys(p for p in (project_rel, workdir_rel) if p != "."))):
        src_expr = f'"$snapshot"/{shlex.quote(f"{rel}/src")}'
        pythonpath_lines.append(
            f'if [ -d {src_expr} ]; then export PYTHONPATH={src_expr}:"$PYTHONPATH"; fi'
        )
    pythonpath_block = "\n".join(pythonpath_lines)
    cd_expr = '"$snapshot"' if workdir_rel == "." else f'"$snapshot"/{shlex.quote(workdir_rel)}'

    return f"""set -eu
finish() {{
  rc=$?
  [ -z "${{runtmp:-}}" ] || rm -rf "$runtmp" || echo "WARNING: failed to remove $runtmp" >&2
  echo REMOTE_RC=$rc
  exit "$rc"
}}
trap finish EXIT
echo HEAD={shlex.quote(sha)}
mkdir -p {q_wt} {q_tmp} {q_cache}
snapshot=$(mktemp -d {shlex.quote(f"{work_root}/wt/{slot}-{sha[:8]}-XXXXXX")})
exec 9>"$snapshot/.running"
flock -s 9
runtmp=$(mktemp -d {shlex.quote(f"{work_root}/tmp/{slot}-XXXXXX")})
tar -xf - -C "$snapshot"
# Never remove an active snapshot; keep at least the three newest for this slot.
(
  cd {q_wt}
  ls -1dt -- {snapshot_glob} 2>/dev/null | tail -n +4 | while IFS= read -r old; do
    [ -n "$old" ] || continue
    ( flock -n -x 8 && rm -rf -- "$old" ) </dev/null 8>"$old/.running" || true
  done
)
{venv}
export npm_config_cache={q_npm}
{pythonpath_block}
export LDM_PILOT_EVALUATION_COMMIT={shlex.quote(sha)}
export LDM_RL_COMMIT={shlex.quote(sha)}
export OMP_NUM_THREADS={threads} MKL_NUM_THREADS={threads} OPENBLAS_NUM_THREADS={threads}
export NUMEXPR_NUM_THREADS={threads} TORCH_NUM_THREADS={threads}{cuda_export} TMPDIR="$runtmp"
cd {cd_expr}
set +e
{exec_prefix} {shlex.join(command)}
rc=$?
set -e
exit "$rc"
"""


def run_ssh_target(
    target_name: str,
    target: dict,
    worktree: Path,
    sha: str,
    args: argparse.Namespace,
    command: list[str],
) -> int:
    """Execute the committed snapshot over SSH."""
    relays, inner = resolve_ssh_connection(target)
    script = build_ssh_script(
        target=target,
        sha=sha,
        slot=args.slot,
        threads=args.threads,
        timeout=args.timeout,
        no_venv=args.no_venv,
        command=command,
        project=getattr(args, "project", "."),
        workdir=getattr(args, "workdir", None),
        extras=getattr(args, "extras", ()),
    )

    for relay in relays:
        if run_ssh(relay, inner, "true").returncode == 0:
            break
    else:
        raise SystemExit(f"no SSH host or relay available for target {target_name}")

    with subprocess.Popen(
        ["git", "-C", str(worktree), "archive", sha],
        stdout=subprocess.PIPE,
    ) as source:
        result = run_ssh(relay, inner, script, stdin=source.stdout)
        if source.stdout is not None:
            source.stdout.close()
        arc_rc = source.wait()
    if arc_rc != 0 and result.returncode == 0:
        return arc_rc
    return result.returncode


def _parse_json_envelope(text: str | None) -> dict | None:
    raw = (text or "").strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _build_delta_cli_env(
    target: dict,
    base_env: dict[str, str] | os._Environ[str] | None = None,
) -> dict[str, str] | None:
    bypass_proxy = bool(target.get("bypass_proxy", False))
    no_proxy = target.get("no_proxy")
    if not bypass_proxy and not no_proxy:
        return None
    env = dict(os.environ if base_env is None else base_env)
    if bypass_proxy:
        for key in _PROXY_ENV_KEYS:
            env.pop(key, None)
    if no_proxy:
        if isinstance(no_proxy, str):
            entries = [no_proxy]
        elif isinstance(no_proxy, (list, tuple)) and all(isinstance(x, str) for x in no_proxy):
            entries = list(no_proxy)
        else:
            raise ValueError("delta_sandbox target no_proxy must be a string or list of strings")
        existing = env.get("no_proxy") or env.get("NO_PROXY") or ""
        value = ",".join(part for part in (existing, *entries) if part)
        env["no_proxy"] = env["NO_PROXY"] = value
    return env


def _run_delta_cli(
    cmd: list[str],
    env: dict[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess, dict | None]:
    kwargs: dict[str, object] = {"capture_output": True, "text": True}
    if env is not None:
        kwargs["env"] = env
    proc = subprocess.run(cmd, check=False, **kwargs)
    return proc, _parse_json_envelope(proc.stdout)


def _format_delta_error(action: str, proc: subprocess.CompletedProcess, envelope: dict | None) -> str:
    if isinstance(envelope, dict) and isinstance(envelope.get("error"), dict):
        err = envelope["error"]
        parts = [f"delta-cli {action} failed"]
        if err.get("type"):
            parts.append(f'type={err["type"]}')
        if err.get("message"):
            parts.append(str(err["message"]))
        if err.get("hint"):
            parts.append(f'hint={err["hint"]}')
        if err.get("request_id"):
            parts.append(f'request_id={err["request_id"]}')
        return ": ".join(parts[:2]) + (f' ({"; ".join(parts[2:])})' if len(parts) > 2 else "")
    detail = (proc.stderr or proc.stdout or "").strip()
    if len(detail) > 500:
        detail = detail[:500] + "..."
    return f'delta-cli {action} failed (rc={proc.returncode}): {detail or "no output"}'


def _is_sandbox_already_gone(envelope: dict | None) -> bool:
    if not isinstance(envelope, dict):
        return False
    data = envelope.get("data") if isinstance(envelope.get("data"), dict) else {}
    error = envelope.get("error") if isinstance(envelope.get("error"), dict) else {}
    details = error.get("details") if isinstance(error.get("details"), dict) else {}
    return (
        data.get("already_gone") is True
        or data.get("error_code") == "sandbox_already_gone"
        or data.get("error_code") == "already_gone"
        or error.get("code") == "sandbox_already_gone"
        or error.get("code") == "already_gone"
        or error.get("type") in ("sandbox_already_gone", "already_gone")
        or details.get("error_code") == "sandbox_already_gone"
        or details.get("error_code") == "already_gone"
        or "already_gone" in str(error.get("message") or "")
    )


def build_delta_create_argv(target: dict, idempotency_key: str | None = None) -> list[str]:
    """Build delta-cli sandbox create argv from target config."""
    image_name = target.get("image_name")
    if not isinstance(image_name, str) or not image_name.strip():
        raise ValueError("delta_sandbox target requires a non-empty image_name")
    cli_bin = os.path.expanduser(str(target.get("cli_bin") or "delta-cli"))
    cpu = target.get("cpu", 2)
    memory = target.get("memory", "8Gi")
    gpu = target.get("gpu", 0)
    gpu_mem = target.get("gpu_mem")
    gpu_type = target.get("gpu_type")
    max_life = target.get("max_life", 60)
    ready_timeout = target.get("ready_timeout", 600)
    shared_workspace = bool(target.get("shared_workspace", False))

    argv = [
        cli_bin,
        "sandbox",
        "create",
        "--image-name",
        image_name,
        "--cpu",
        str(cpu),
        "--memory",
        str(memory),
        "--gpu",
        str(gpu),
    ]
    if gpu_mem is not None:
        argv.extend(["--gpu-mem", str(gpu_mem)])
    if gpu_type:
        argv.extend(["--gpu-type", str(gpu_type)])
    argv.extend([
        "--max-life",
        str(max_life),
        "--ready-timeout",
        str(ready_timeout),
        f"--shared-workspace={str(shared_workspace).lower()}",
    ])
    if idempotency_key:
        argv.extend(["--idempotency-key", str(idempotency_key)])
    return argv


def _uv_sync_has_extra(segment: str, extra: str) -> bool:
    try:
        tokens = shlex.split(segment)
    except ValueError:
        tokens = segment.split()
    if "--all-extras" in tokens:
        return True
    for idx, tok in enumerate(tokens):
        if tok == "--extra" and idx + 1 < len(tokens) and tokens[idx + 1] == extra:
            return True
        if tok == f"--extra={extra}":
            return True
    return False


def _append_extras_to_editable(spec: str, extras: Sequence[str]) -> str:
    if "[" in spec and spec.endswith("]"):
        base, raw_existing = spec[:-1].split("[", 1)
        merged = [item.strip() for item in raw_existing.split(",") if item.strip()]
    else:
        base = spec
        merged = []
    for extra in extras:
        if extra not in merged:
            merged.append(extra)
    return f"{base}[{','.join(merged)}]"


def _inject_delta_setup_extras(setup_cmd: str, extras: Sequence[str], *, project: str = ".") -> str:
    if not extras:
        return setup_cmd

    def _patch_sync(match: re.Match[str]) -> str:
        seg = match.group("cmd")
        missing = [extra for extra in extras if not _uv_sync_has_extra(seg, extra)]
        if not missing:
            return seg
        stripped = seg.rstrip()
        trailing = seg[len(stripped):]
        extra_flags = "".join(f" --extra {shlex.quote(extra)}" for extra in missing)
        return f"{stripped}{extra_flags}{trailing}"

    updated, sync_count = _UV_SYNC_SEGMENT_RE.subn(_patch_sync, setup_cmd)
    if sync_count:
        return updated

    def _patch_pip(match: re.Match[str]) -> str:
        seg = match.group("cmd")
        leading_len = len(seg) - len(seg.lstrip(" \t;&|\n"))
        prefix = seg[:leading_len]
        body = seg[leading_len:]
        try:
            tokens = shlex.split(body)
        except ValueError:
            return seg
        editable_indices: list[int] = []
        for idx, tok in enumerate(tokens):
            if tok in ("-e", "--editable") and idx + 1 < len(tokens):
                editable_indices.append(idx + 1)
        if not editable_indices:
            return seg
        target_idx = editable_indices[-1]
        if project != "." and len(editable_indices) > 1:
            for idx in editable_indices:
                base = tokens[idx].split("[", 1)[0].rstrip("/")
                if base in (project, f"./{project}"):
                    target_idx = idx
                    break
        tokens[target_idx] = _append_extras_to_editable(tokens[target_idx], extras)
        return prefix + shlex.join(tokens)

    updated, _ = _UV_PIP_INSTALL_SEGMENT_RE.subn(_patch_pip, setup_cmd)
    return updated


def build_delta_remote_script(
    wd: str,
    sha: str,
    threads: int,
    no_venv: bool,
    command: list[str],
    target: dict,
    sandbox_id: str | None = None,
    *,
    project: str = ".",
    workdir: str | None = None,
    extras: Sequence[str] = (),
) -> str:
    """Build the command script executed inside a Delta sandbox."""
    repo_dir = f"{wd}/repo"
    archive_path = f"{wd}/snapshot.tar"
    project_rel = normalize_project_path(project)
    if workdir is not None:
        subdir = normalize_workdir_path(workdir)
    else:
        subdir = normalize_project_path(target.get("workdir_subdir", "."))
    uv_extras = normalize_extras(extras)
    extra_pp = normalize_extra_pythonpath(target.get("extra_pythonpath"))
    run_dir = repo_dir if subdir == "." else f"{repo_dir}/{subdir}"
    base_pythonpath = ":".join([repo_dir, *extra_pp])

    lines = [
        "set -eu",
        f"mkdir -p {shlex.quote(repo_dir)} && tar -xf {shlex.quote(archive_path)} -C {shlex.quote(repo_dir)}",
        f"export LDM_PILOT_EVALUATION_COMMIT={shlex.quote(sha)}",
        f"export LDM_RL_COMMIT={shlex.quote(sha)}",
        f"export PYTHONPATH={shlex.quote(base_pythonpath)}",
    ]
    if uv_extras:
        lines.append(f"export LDM_REMOTE_EXTRAS={shlex.quote(','.join(uv_extras))}")
    for rel in reversed(list(dict.fromkeys(p for p in (project_rel, subdir) if p != "."))):
        q_src = shlex.quote(f"{repo_dir}/{rel}/src")
        lines.append(f'if [ -d {q_src} ]; then export PYTHONPATH={q_src}:"$PYTHONPATH"; fi')
    lines.append(
        f"export OMP_NUM_THREADS={threads} MKL_NUM_THREADS={threads} "
        f"OPENBLAS_NUM_THREADS={threads} NUMEXPR_NUM_THREADS={threads} "
        f"TORCH_NUM_THREADS={threads}"
    )
    id_env = target.get("sandbox_id_env", "OPENSANDBOX_ID")
    if id_env is not None and id_env != "" and (
        not isinstance(id_env, str) or not _ENV_KEY_RE.fullmatch(id_env)
    ):
        raise ValueError(f"invalid sandbox_id_env: {id_env!r}")
    if sandbox_id is not None and id_env:
        lines.append(f"export {id_env}={shlex.quote(sandbox_id)}")
    env_vars = target.get("env")
    if env_vars is not None:
        if not isinstance(env_vars, dict):
            raise ValueError("delta_sandbox target env must be a mapping")
        for key, val in env_vars.items():
            if not isinstance(key, str) or not _ENV_KEY_RE.fullmatch(key):
                raise ValueError(f"invalid environment variable name: {key!r}")
            if val is None:
                lines.append(f"unset {key}")
            else:
                lines.append(f"export {key}={shlex.quote(str(val))}")

    setup_cmd = target.get("setup_cmd")
    if not no_venv and setup_cmd:
        lines.append(f"cd {shlex.quote(repo_dir)}")
        lines.append(_inject_delta_setup_extras(str(setup_cmd), uv_extras, project=project_rel))
    lines.append(f"cd {shlex.quote(run_dir)}")
    lines.append(shlex.join(command))
    return "\n".join(lines)


def resolve_delta_exit_code(envelope: dict | None, proc_returncode: int) -> int:
    """Map a delta-cli run-bg --format json envelope to a real exit code.

    Unknown or incomplete execution states are never mapped to 0.
    """
    if not isinstance(envelope, dict):
        return proc_returncode if proc_returncode != 0 else 1

    ok = envelope.get("ok") is True
    data = envelope.get("data") if isinstance(envelope.get("data"), dict) else {}
    error = envelope.get("error") if isinstance(envelope.get("error"), dict) else {}
    error_type = error.get("type")
    finished = data.get("finished") is True
    exit_code = data.get("exit_code")
    has_int_exit = isinstance(exit_code, int) and not isinstance(exit_code, bool)

    if ok and finished and has_int_exit and exit_code == 0:
        return 0
    if error_type == "command_failed":
        return exit_code if (has_int_exit and exit_code != 0) else 8
    if error_type == "timeout":
        return 124
    if error_type == "unknown_execution_state":
        return 13
    if ok:
        if finished and has_int_exit and exit_code != 0:
            return exit_code
        return 13
    return proc_returncode if proc_returncode != 0 else 1


def _collect_delta_output(
    cli_bin: str,
    sandbox_id: str,
    data: dict,
    rc: int,
    env: dict[str, str] | None = None,
) -> tuple[str, str, str | None]:
    stdout_tail = data.get("stdout_tail") if isinstance(data.get("stdout_tail"), str) else ""
    stderr_tail = data.get("stderr_tail") if isinstance(data.get("stderr_tail"), str) else ""
    stdout_size = data.get("stdout_size") if isinstance(data.get("stdout_size"), int) else 0
    stderr_size = data.get("stderr_size") if isinstance(data.get("stderr_size"), int) else 0
    log_file = data.get("log_file")

    stdout_truncated = stdout_size > len(stdout_tail.encode("utf-8"))
    stderr_truncated = stderr_size > len(stderr_tail.encode("utf-8"))
    truncated = stdout_truncated or stderr_truncated
    if truncated and not log_file:
        return (
            stdout_tail,
            stderr_tail,
            "ERROR: command output was truncated and no log_file was provided to read full output",
        )
    if log_file and (truncated or rc != 0):
        read_proc = None
        read_env = None
        read_exc: Exception | None = None
        try:
            read_proc, read_env = _run_delta_cli(
                [cli_bin, "sandbox", "read", sandbox_id, "--path", str(log_file)],
                env=env,
            )
        except Exception as exc:
            read_exc = exc
        if isinstance(read_env, dict) and read_env.get("ok") is True:
            read_data = (
                read_env.get("data") if isinstance(read_env.get("data"), dict) else {}
            )
            content = read_data.get("content")
            if isinstance(content, str):
                parsed = _parse_json_envelope(content)
                if parsed is not None and ("stdout" in parsed or "stderr" in parsed):
                    out = (
                        parsed.get("stdout")
                        if isinstance(parsed.get("stdout"), str)
                        else stdout_tail
                    )
                    err = (
                        parsed.get("stderr")
                        if isinstance(parsed.get("stderr"), str)
                        else stderr_tail
                    )
                    if (stdout_truncated and not isinstance(parsed.get("stdout"), str)) or (
                        stderr_truncated and not isinstance(parsed.get("stderr"), str)
                    ):
                        return (
                            out,
                            err,
                            f"ERROR: command output was truncated and full log {log_file} "
                            "did not contain the truncated stream",
                        )
                    return out, err, None
                return content, stderr_tail, None
        if truncated:
            if read_exc is not None:
                detail = str(read_exc)
            elif read_proc is not None and not (
                isinstance(read_env, dict) and read_env.get("ok") is True
            ):
                detail = _format_delta_error(f"sandbox read {log_file}", read_proc, read_env)
            else:
                detail = "empty or missing log content"
            return (
                stdout_tail,
                stderr_tail,
                f"ERROR: command output was truncated and reading full log {log_file} failed: "
                f"{detail}",
            )
    return stdout_tail, stderr_tail, None


def kill_sandbox(
    cli_bin: str,
    sandbox_id: str,
    env: dict[str, str] | None = None,
) -> bool:
    """Destroy a Delta sandbox; treat sandbox_already_gone as clean success."""
    manual_cmd = f"{cli_bin} sandbox kill {sandbox_id}"
    try:
        proc, envelope = _run_delta_cli([cli_bin, "sandbox", "kill", sandbox_id], env=env)
    except Exception as exc:
        print(
            f"ERROR: failed to destroy sandbox {sandbox_id}: {exc}; "
            f"reclaim manually with: {manual_cmd}",
            file=sys.stderr,
        )
        return False
    if envelope and (envelope.get("ok") is True or _is_sandbox_already_gone(envelope)):
        return True
    if proc.returncode == 0 and envelope is None:
        return True
    detail = _format_delta_error(f"sandbox kill {sandbox_id}", proc, envelope)
    print(
        f"ERROR: {detail}; sandbox {sandbox_id} may still be running; "
        f"reclaim manually with: {manual_cmd}",
        file=sys.stderr,
    )
    return False


def attach_delta(
    cli_bin: str,
    sandbox_id: str,
    execution_id: str,
    kill_on_finish: bool = False,
    env: dict[str, str] | None = None,
) -> int:
    """Follow Delta's SSE log stream and report only a confirmed exit code."""
    if not execution_id:
        raise ValueError("attach requires an execution ID")
    cmd = [cli_bin, "sandbox", "logs", sandbox_id, "--execution-id", execution_id, "--stream"]
    rc = 13
    seen: set[str] = set()
    complete: dict | None = None
    stdout_ends_line = True
    popen_kwargs: dict[str, object] = {"stdout": subprocess.PIPE, "text": True}
    if env is not None:
        popen_kwargs["env"] = env
    with subprocess.Popen(cmd, **popen_kwargs) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            if not line.startswith("data:"):
                continue
            event = _parse_json_envelope(line[5:])
            if not event:
                continue
            kind = event.get("type")
            if kind in ("stdout", "stderr") and isinstance(event.get("text"), str):
                stream = sys.stdout if kind == "stdout" else sys.stderr
                stream.write(event["text"])
                stream.flush()
                seen.add(kind)
                if kind == "stdout" and event["text"]:
                    stdout_ends_line = event["text"].endswith("\n")
            elif kind == "complete":
                complete = event
        stream_rc = proc.wait()
    if complete is not None:
        for kind in ("stdout", "stderr"):
            content = complete.get(kind)
            if kind not in seen and isinstance(content, str) and content:
                stream = sys.stdout if kind == "stdout" else sys.stderr
                stream.write(content)
                stream.flush()
                if kind == "stdout":
                    stdout_ends_line = content.endswith("\n")
        rc = resolve_delta_exit_code({"ok": True, "data": complete}, stream_rc)
        if stream_rc and rc == 0:
            rc = stream_rc
    elif stream_rc:
        rc = stream_rc
    exit_code = complete.get("exit_code") if complete else None
    finished = (
        stream_rc == 0
        and complete is not None
        and complete.get("finished") is True
        and isinstance(exit_code, int)
        and not isinstance(exit_code, bool)
    )
    if kill_on_finish and finished and not kill_sandbox(cli_bin, sandbox_id, env=env) and rc == 0:
        rc = 1
    if not stdout_ends_line:
        print()
    print(f"REMOTE_RC={rc}", flush=True)
    return rc


def run_delta_sandbox_target(
    target: dict,
    worktree: Path,
    sha: str,
    args: argparse.Namespace,
    command: list[str],
) -> int:
    """Execute the committed snapshot inside an ephemeral Delta sandbox."""
    idempotency_key = f"ldm-{sha[:8]}-{uuid.uuid4().hex[:16]}"
    create_cmd = build_delta_create_argv(target, idempotency_key=idempotency_key)
    cli_bin = create_cmd[0]
    cli_env = _build_delta_cli_env(target)
    # Validate environment names, workdir, project, extras, and extra_pythonpath before creating remote resources.
    build_delta_remote_script(
        "/workspace",
        sha,
        args.threads,
        args.no_venv,
        command,
        target,
        project=getattr(args, "project", "."),
        workdir=getattr(args, "workdir", None),
        extras=getattr(args, "extras", ()),
    )

    fd, tmp_name = tempfile.mkstemp(prefix=f"ldm-{sha[:8]}-", suffix=".tar")
    os.close(fd)
    tar_path = Path(tmp_name)
    sandbox_id: str | None = None
    sandbox_cleaned = False
    head_printed = False
    in_create = False
    pending_signal: int | None = None
    prev_handlers: dict[int, object] = {}
    is_main_thread = threading.current_thread() is threading.main_thread()

    def _handle_signal(signum: int, _frame: object) -> None:
        nonlocal pending_signal
        if in_create:
            # Defer unwinding until create finishes so we can capture and destroy sandbox_id.
            if pending_signal is None:
                pending_signal = signum
            return
        raise _Interrupted(signum)

    def _cleanup_sandbox() -> bool:
        nonlocal sandbox_cleaned
        if not sandbox_id or sandbox_cleaned:
            return True
        sandbox_cleaned = True
        if is_main_thread:
            for sig in prev_handlers:
                signal.signal(sig, signal.SIG_IGN)
        return kill_sandbox(cli_bin, sandbox_id, env=cli_env)

    if is_main_thread:
        for sig in (signal.SIGINT, signal.SIGTERM):
            prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_signal)

    try:
        try:
            with tar_path.open("wb") as out:
                arc = subprocess.run(
                    ["git", "-C", str(worktree), "archive", "--format=tar", sha],
                    stdout=out,
                    stderr=subprocess.PIPE,
                    check=False,
                )
            if arc.returncode != 0:
                msg = arc.stderr.decode("utf-8", errors="replace").strip()
                print(f"git archive failed (rc={arc.returncode}): {msg}", file=sys.stderr)
                return arc.returncode

            in_create = True
            try:
                proc, env = _run_delta_cli(create_cmd, env=cli_env)
                if pending_signal is not None and env is None:
                    # Child CLI may have been killed by a process-group signal; replay with
                    # the same idempotency key to recover any allocated sandbox_id.
                    proc, env = _run_delta_cli(create_cmd, env=cli_env)
            finally:
                in_create = False

            if (
                isinstance(env, dict)
                and isinstance(env.get("data"), dict)
                and env["data"].get("sandbox_id")
            ):
                sandbox_id = str(env["data"]["sandbox_id"])
            if pending_signal is not None:
                raise _Interrupted(pending_signal)
            if not isinstance(env, dict) or env.get("ok") is not True or not sandbox_id:
                print(_format_delta_error("sandbox create", proc, env), file=sys.stderr)
                return proc.returncode if proc.returncode != 0 else 1

            proc, env = _run_delta_cli(
                [cli_bin, "sandbox", "working-directory", sandbox_id],
                env=cli_env,
            )
            wd = (
                (env.get("data") or {}).get("path")
                if isinstance(env, dict) and env.get("ok") is True
                else None
            )
            if not isinstance(wd, str) or not wd.strip():
                print(_format_delta_error("sandbox working-directory", proc, env), file=sys.stderr)
                return proc.returncode if proc.returncode != 0 else 1
            wd = wd.rstrip("/") or "/"

            proc, env = _run_delta_cli(
                [
                    cli_bin,
                    "sandbox",
                    "write",
                    sandbox_id,
                    "--path",
                    "snapshot.tar",
                    "--source",
                    str(tar_path),
                ],
                env=cli_env,
            )
            if not isinstance(env, dict) or env.get("ok") is not True:
                print(_format_delta_error("sandbox write", proc, env), file=sys.stderr)
                return proc.returncode if proc.returncode != 0 else 1

            remote_script = build_delta_remote_script(
                wd,
                sha,
                args.threads,
                args.no_venv,
                command,
                target,
                sandbox_id,
                project=getattr(args, "project", "."),
                workdir=getattr(args, "workdir", None),
                extras=getattr(args, "extras", ()),
            )
            run_cmd = [
                cli_bin,
                "sandbox",
                "run-bg",
                sandbox_id,
                "--command",
                remote_script,
                "--timeout",
                str(args.timeout),
            ]
            if not getattr(args, "detach", False):
                run_cmd.extend(["--wait", "--cancel-on-timeout", "--format", "json"])
            proc, env = _run_delta_cli(run_cmd, env=cli_env)
            if getattr(args, "detach", False):
                data = env.get("data") if isinstance(env, dict) else None
                execution_id = data.get("execution_id") if isinstance(data, dict) else None
                if (
                    proc.returncode != 0
                    or not isinstance(env, dict)
                    or env.get("ok") is not True
                    or not execution_id
                ):
                    print(_format_delta_error("sandbox run-bg", proc, env), file=sys.stderr)
                    return proc.returncode or 1
                print(
                    f"HEAD={sha}\nSANDBOX_ID={sandbox_id}\nEXEC_ID={execution_id}",
                    flush=True,
                )
                sandbox_cleaned = True
                return 0
            print(f"HEAD={sha}", flush=True)
            head_printed = True
            cmd_rc = resolve_delta_exit_code(env, proc.returncode)
            rc = cmd_rc
            data = (
                env.get("data")
                if isinstance(env, dict) and isinstance(env.get("data"), dict)
                else {}
            )
            out_text, err_text, log_error = _collect_delta_output(
                cli_bin, sandbox_id, data, cmd_rc, env=cli_env
            )
            if out_text:
                sys.stdout.write(out_text)
                if not out_text.endswith("\n"):
                    sys.stdout.write("\n")
                sys.stdout.flush()
            if err_text:
                sys.stderr.write(err_text)
                if not err_text.endswith("\n"):
                    sys.stderr.write("\n")
                sys.stderr.flush()
            if log_error:
                print(log_error, file=sys.stderr)
                if rc == 0:
                    rc = 1
            error_type = (
                env["error"].get("type")
                if isinstance(env, dict) and isinstance(env.get("error"), dict)
                else None
            )
            if cmd_rc != 0 and (
                not err_text or error_type in ("timeout", "unknown_execution_state")
            ):
                print(_format_delta_error("sandbox run-bg", proc, env), file=sys.stderr)
            if not _cleanup_sandbox() and rc == 0:
                rc = 1
            print(f"REMOTE_RC={rc}", flush=True)
            return rc
        except _Interrupted as exc:
            print(f"Interrupted by signal {exc.signum}; destroying sandbox", file=sys.stderr)
            _cleanup_sandbox()
            rc = 128 + exc.signum
            if head_printed:
                print(f"REMOTE_RC={rc}", flush=True)
            return rc
    finally:
        try:
            _cleanup_sandbox()
        finally:
            tar_path.unlink(missing_ok=True)
            if is_main_thread:
                for sig, handler in prev_handlers.items():
                    signal.signal(sig, handler)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--worktree",
        default=".",
        help="git worktree to snapshot (default: current directory)",
    )
    parser.add_argument("--slot", help="snapshot slot name (default: worktree directory name)")
    parser.add_argument(
        "--remote",
        help="remote target name (overrides LDM_REMOTE and config default)",
    )
    parser.add_argument(
        "--remote-config",
        help="path to JSON or YAML remote target config (overrides LDM_REMOTE_CONFIG)",
    )
    parser.add_argument(
        "--project",
        default=".",
        help='repository-relative uv project path (default: ".")',
    )
    parser.add_argument(
        "--workdir",
        default=None,
        help='repository-relative working directory inside snapshot (default: "." for ssh, or target workdir_subdir for delta_sandbox)',
    )
    parser.add_argument(
        "--extra",
        dest="extras",
        action="append",
        default=[],
        help="optional uv extra to install during uv sync (repeatable)",
    )
    parser.add_argument("--no-venv", action="store_true", help="skip Python environment setup")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=5400)
    parser.add_argument("--max-life", type=int, help="Delta sandbox lifetime in minutes")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--detach", action="store_true", help="start a Delta command in the background")
    mode.add_argument(
        "--attach",
        metavar="SANDBOX_ID[:EXEC_ID]",
        help="follow a Delta background command",
    )
    mode.add_argument("--stop", metavar="SANDBOX_ID", help="destroy a Delta sandbox")
    parser.add_argument("--exec-id", help="execution ID to use with --attach")
    parser.add_argument(
        "--kill-on-finish",
        action="store_true",
        help="destroy the sandbox after --attach finishes",
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 1 <= args.threads <= 8 or args.timeout < 1:
        parser.error("threads must be 1..8 and timeout must be positive")
    if args.max_life is not None and args.max_life < 1:
        parser.error("--max-life must be positive")
    if args.exec_id and not args.attach:
        parser.error("--exec-id requires --attach")
    if args.kill_on_finish and not args.attach:
        parser.error("--kill-on-finish requires --attach")
    if (args.attach or args.stop) and args.command:
        parser.error("--attach and --stop do not accept a command")
    try:
        args.project = normalize_project_path(args.project)
        if args.workdir is not None:
            args.workdir = normalize_workdir_path(args.workdir)
        args.extras = normalize_extras(args.extras)
    except ValueError as exc:
        parser.error(str(exc))

    try:
        target_name, target = resolve_target(remote=args.remote, config_path=args.remote_config)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    driver = target["driver"]
    if driver != "delta_sandbox" and (
        args.detach or args.attach or args.stop or args.max_life is not None
    ):
        parser.error("--detach, --attach, --stop, and --max-life require delta_sandbox")
    if args.max_life is not None:
        target["max_life"] = args.max_life

    if driver == "delta_sandbox":
        cli_bin = os.path.expanduser(str(target.get("cli_bin") or "delta-cli"))
        try:
            cli_env = _build_delta_cli_env(target)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        if args.stop:
            if kill_sandbox(cli_bin, args.stop, env=cli_env):
                print(f"STOPPED={args.stop}")
                return 0
            return 1
        if args.attach:
            sandbox_id, sep, inline_id = args.attach.partition(":")
            if not sandbox_id or (sep and (not inline_id or args.exec_id)):
                parser.error("use --attach SANDBOX_ID[:EXEC_ID] with at most one execution ID")
            execution_id = args.exec_id or inline_id
            if not execution_id:
                parser.error(
                    "--attach requires an execution ID via SANDBOX_ID:EXEC_ID or --exec-id EXEC_ID"
                )
            return attach_delta(cli_bin, sandbox_id, execution_id, args.kill_on_finish, env=cli_env)

    worktree = Path(
        subprocess.check_output(
            ["git", "-C", args.worktree, "rev-parse", "--show-toplevel"],
            text=True,
        ).strip()
    )
    args.slot = args.slot or re.sub(r"[^A-Za-z0-9_-]", "-", worktree.name)
    if not args.slot or not _SLOT_RE.fullmatch(args.slot):
        parser.error("slot must contain only letters, digits, underscores, or hyphens")
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    command = command or ["python", "-m", "pytest", "-q"]
    sha = subprocess.check_output(
        ["git", "-C", str(worktree), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if subprocess.check_output(["git", "-C", str(worktree), "status", "--porcelain"]):
        print("WARNING: uncommitted changes are not included; testing HEAD", file=sys.stderr)

    try:
        if driver == "ssh":
            return run_ssh_target(target_name, target, worktree, sha, args, command)
        if driver == "delta_sandbox":
            return run_delta_sandbox_target(target, worktree, sha, args, command)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    raise SystemExit(f"unknown driver {driver!r} for target {target_name!r}")


if __name__ == "__main__":
    raise SystemExit(main())
