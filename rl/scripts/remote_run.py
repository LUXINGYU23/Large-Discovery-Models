"""Run a committed snapshot on a configured remote compute target."""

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
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_H20_TARGET = {
    'driver': 'ssh',
    'conn_file': '~/.config/swarm-ldm/h20_conn.json',
    'work_root': '/Aidata/shared/xingyulu/ldm-rl',
    'uv_bin': '/home/zsgpu/.local/bin/uv',
    'python': '/usr/bin/python3.12',
    'cuda_visible_devices': '',
}

SUPPORTED_DRIVERS = ('ssh', 'delta_sandbox')
_ENV_KEY_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')
RL_ONLY_ARCHIVE_PATHS = ('rl', 'ldm_tts', 'harnesses', 'pyproject.toml', 'README.md', 'LICENSE')


class _Interrupted(BaseException):
    """Raised by SIGINT/SIGTERM handlers to unwind into sandbox cleanup."""

    def __init__(self, signum):
        super().__init__(f'interrupted by signal {signum}')
        self.signum = signum


def load_config_file(path):
    """Load a JSON or YAML remote targets configuration file."""
    cfg_path = Path(path).expanduser()
    if not cfg_path.is_file():
        raise ValueError(f'remote config file not found: {cfg_path}')
    suffix = cfg_path.suffix.lower()
    text = cfg_path.read_text(encoding='utf-8')
    if suffix == '.json':
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f'invalid JSON in remote config {cfg_path}: {exc}') from exc
    elif suffix in ('.yaml', '.yml'):
        try:
            import yaml
        except ImportError as exc:
            raise ValueError(
                f'PyYAML is required to load {cfg_path}; install PyYAML or use a .json config'
            ) from exc
        try:
            data = yaml.safe_load(text)
        except Exception as exc:
            raise ValueError(f'invalid YAML in remote config {cfg_path}: {exc}') from exc
    else:
        raise ValueError(
            f'unsupported remote config extension {suffix!r} for {cfg_path}; use .yaml, .yml, or .json'
        )
    if not isinstance(data, dict):
        raise ValueError(f'remote config {cfg_path} must be a mapping')
    return data


def resolve_target(remote=None, config_path=None, env=None):
    """Resolve target name and validated target configuration dictionary."""
    environ = os.environ if env is None else env
    effective_config = config_path if config_path is not None else (environ.get('LDMRL_REMOTE_CONFIG') or None)
    requested_remote = remote if remote is not None else (environ.get('LDMRL_REMOTE') or None)

    if effective_config is None:
        target_name = requested_remote or 'h20'
        if target_name != 'h20':
            raise ValueError(
                f'unknown remote target {target_name!r} without config; '
                'pass --remote-config or set LDMRL_REMOTE_CONFIG'
            )
        return target_name, dict(DEFAULT_H20_TARGET)

    cfg = load_config_file(effective_config)
    targets = cfg.get('targets')
    if not isinstance(targets, dict) or not targets:
        raise ValueError(f'remote config {effective_config} must define a non-empty targets mapping')
    target_name = requested_remote or cfg.get('default') or 'h20'
    if target_name not in targets:
        available = ', '.join(sorted(str(name) for name in targets))
        raise ValueError(
            f'remote target {target_name!r} not found in {effective_config} (available: {available})'
        )
    target = targets[target_name]
    if not isinstance(target, dict):
        raise ValueError(f'remote target {target_name!r} must be a mapping')
    driver = target.get('driver')
    if not isinstance(driver, str) or not driver.strip():
        raise ValueError(f'remote target {target_name!r} is missing required field "driver"')
    if driver not in SUPPORTED_DRIVERS:
        supported = ', '.join(SUPPORTED_DRIVERS)
        raise ValueError(
            f'unknown driver {driver!r} for target {target_name!r} (supported: {supported})'
        )
    return target_name, dict(target)


def build_ssh_argv(host, inner, command):
    """Build SSH argv for either a direct host or a relay-to-inner hop."""
    remote_cmd = 'bash -c ' + shlex.quote(command)
    if inner:
        remote_cmd = shlex.join([*inner, remote_cmd])
    return [
        'ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=30',
        '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=8',
        host, remote_cmd,
    ]


def run_ssh(relay, inner, command, **kwargs):
    return subprocess.run(build_ssh_argv(relay, inner, command), check=False, **kwargs)


def resolve_ssh_connection(target):
    """Return (relays, inner) from conn_file, relays+inner, or direct host."""
    conn_file = target.get('conn_file')
    if conn_file:
        conn_path = Path(str(conn_file)).expanduser()
        if not conn_path.is_file():
            raise ValueError(f'SSH connection file not found: {conn_path}')
        conn = json.loads(conn_path.read_text(encoding='utf-8'))
        relays = conn.get('relays')
        if relays is None and conn.get('host'):
            relays = [conn['host']]
        inner = list(conn.get('inner') or [])
    else:
        relays = target.get('relays')
        if relays is None and target.get('host'):
            relays = [target['host']]
        inner = list(target.get('inner') or [])

    if not isinstance(relays, list) or not relays or not all(isinstance(r, str) and r for r in relays):
        raise ValueError('ssh target requires conn_file, host, or non-empty relays list')
    if not all(isinstance(part, str) and part for part in inner):
        raise ValueError('ssh target inner command must be a list of non-empty strings')
    return relays, inner


def upload(relay, inner, archive, dest):
    # A temporary directory avoids exposing a partially uploaded dependency cache.
    script = f'''set -eu
mkdir -p {shlex.quote(str(Path(dest).parent))}
if [ ! -d {shlex.quote(dest)} ]; then
  stage=$(mktemp -d {shlex.quote(dest)}.XXXXXX)
  trap 'rm -rf "$stage"' EXIT
  tar -xf - -C "$stage"
  mv -T "$stage" {shlex.quote(dest)} 2>/dev/null || [ -d {shlex.quote(dest)} ]
fi'''
    with subprocess.Popen(archive, stdout=subprocess.PIPE) as source:
        result = run_ssh(relay, inner, script, stdin=source.stdout)
        source.stdout.close()
        if source.wait() or result.returncode:
            raise SystemExit('archive upload failed')


def build_ssh_script(target, sha, slot, threads, timeout, no_venv, command, ds_path_remote, compressed=False):
    """Build the bash script executed on an SSH target."""
    work_root_raw = target.get('work_root')
    if not isinstance(work_root_raw, str) or not work_root_raw.strip():
        raise ValueError('ssh target requires a non-empty work_root')
    work_root = work_root_raw.rstrip('/') or '/'
    uv_bin = str(target.get('uv_bin') or 'uv')
    python_bin = str(target.get('python') or 'python3.12')
    nice = target['nice'] if 'nice' in target else 10
    cuda_visible = target['cuda_visible_devices'] if 'cuda_visible_devices' in target else ''

    q_wt = shlex.quote(f'{work_root}/wt')
    q_tmp = shlex.quote(f'{work_root}/tmp')
    q_cache = shlex.quote(f'{work_root}/cache')
    q_venv = shlex.quote(f'{work_root}/cache/venv-py312')
    q_lock = shlex.quote(f'{work_root}/cache/venv-py312.lock')
    q_npm = shlex.quote(f'{work_root}/cache/npm')

    venv = '' if no_venv else f'''
export UV_SYSTEM_CERTS=1 UV_CONCURRENT_DOWNLOADS=1 UV_HTTP_RETRIES=8
export UV_PROJECT_ENVIRONMENT={q_venv}
(
  flock -x 8
  {shlex.quote(uv_bin)} sync --inexact --project "$snapshot/rl" --python {shlex.quote(python_bin)} --group dev --no-install-project
) 8>{q_lock}
export PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"
export npm_config_cache={q_npm}
if [ -f "$snapshot/rl/tools/pi_normalize/package-lock.json" ]; then
  npm ci --prefix "$snapshot/rl/tools/pi_normalize" --no-audit --no-fund
fi
'''
    snapshot_glob = shlex.quote(f'{slot}-') + '[0-9a-f]' * 8 + '-??????'
    cuda_export = '' if cuda_visible is None else f' CUDA_VISIBLE_DEVICES={shlex.quote(str(cuda_visible))}'
    exec_prefix = f'timeout {timeout}' if nice is None else f'timeout {timeout} nice -n {int(nice)}'

    tar_extract = 'tar -xzf - -C "$snapshot"' if compressed else 'tar -xf - -C "$snapshot"'

    return f'''set -eu
mkdir -p {q_wt} {q_tmp} {q_cache}
finish() {{
  rc=$?
  [ -z "${{runtmp:-}}" ] || rm -rf "$runtmp" || echo "WARNING: failed to remove $runtmp" >&2
  echo REMOTE_RC=$rc
  exit "$rc"
}}
trap finish EXIT
snapshot=$(mktemp -d {shlex.quote(f'{work_root}/wt/{slot}-{sha[:8]}-XXXXXX')})
exec 9>"$snapshot/.running"
flock -s 9
runtmp=$(mktemp -d {shlex.quote(f'{work_root}/tmp/{slot}-XXXXXX')})
{tar_extract}
echo HEAD={sha}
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
export PYTHONPATH="$snapshot/rl/src:$snapshot:"{shlex.quote(ds_path_remote)}
export LDM_RL_COMMIT={shlex.quote(sha)}
export OMP_NUM_THREADS={threads} MKL_NUM_THREADS={threads} OPENBLAS_NUM_THREADS={threads}
export NUMEXPR_NUM_THREADS={threads} TORCH_NUM_THREADS={threads}{cuda_export} TMPDIR="$runtmp"
cd "$snapshot/rl"
set +e
{exec_prefix} {shlex.join(command)}
rc=$?
set -e
exit "$rc"'''


def run_ssh_target(target_name, target, worktree, sha, args, command):
    """Execute the committed snapshot over SSH."""
    relays, inner = resolve_ssh_connection(target)
    work_root_raw = target.get('work_root')
    if not isinstance(work_root_raw, str) or not work_root_raw.strip():
        raise ValueError(f'ssh target {target_name!r} requires a non-empty work_root')
    work_root = work_root_raw.rstrip('/') or '/'
    ds_cache_root = str(target.get('ds_cache_root') or f'{work_root}/cache/ds').rstrip('/') or '/'
    deps = dict(line.split('=', 1) for line in (ROOT / 'scripts/remote_deps.env').read_text().splitlines())

    for relay in relays:
        if run_ssh(relay, inner, 'true').returncode == 0:
            break
    else:
        raise SystemExit(f'no SSH host or relay available for target {target_name}')

    ds = f"{ds_cache_root}/{deps['DS_TAG']}"
    if not args.no_venv:
        if run_ssh(relay, inner, f'test -d {shlex.quote(ds)}').returncode:
            if not args.ds_path:
                raise SystemExit('Discovery Suite cache missing: set --ds-path or LDMRL_DS_PATH')
            ds_source = Path(args.ds_path).expanduser().resolve()
            upload(
                relay, inner,
                ['tar', '--exclude=__pycache__', '-cf', '-',
                 '-C', str(ds_source), 'discovery_suite', '-C', str(ds_source / 'tasks'), '.'],
                ds,
            )

    rl_only = bool(getattr(args, 'rl_only', False))
    script = build_ssh_script(
        target=target,
        sha=sha,
        slot=args.slot,
        threads=args.threads,
        timeout=args.timeout,
        no_venv=args.no_venv,
        command=command,
        ds_path_remote=ds,
        compressed=rl_only,
    )
    archive_cmd = ['git', '-C', str(worktree), 'archive']
    if rl_only:
        archive_cmd += ['--format=tar.gz', sha, '--', *RL_ONLY_ARCHIVE_PATHS]
    else:
        archive_cmd.append(sha)
    with subprocess.Popen(archive_cmd, stdout=subprocess.PIPE) as source:
        result = run_ssh(relay, inner, script, stdin=source.stdout)
        source.stdout.close()
        source.wait()
    return result.returncode


def _parse_json_envelope(text):
    raw = (text or '').strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _run_delta_cli(cmd):
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return proc, _parse_json_envelope(proc.stdout)


def _format_delta_error(action, proc, envelope):
    if isinstance(envelope, dict) and isinstance(envelope.get('error'), dict):
        err = envelope['error']
        parts = [f'delta-cli {action} failed']
        if err.get('type'):
            parts.append(f'type={err["type"]}')
        if err.get('message'):
            parts.append(str(err['message']))
        if err.get('hint'):
            parts.append(f'hint={err["hint"]}')
        if err.get('request_id'):
            parts.append(f'request_id={err["request_id"]}')
        return ': '.join(parts[:2]) + (f' ({"; ".join(parts[2:])})' if len(parts) > 2 else '')
    detail = (proc.stderr or proc.stdout or '').strip()
    if len(detail) > 500:
        detail = detail[:500] + '...'
    return f'delta-cli {action} failed (rc={proc.returncode}): {detail or "no output"}'


def _is_sandbox_already_gone(envelope):
    if not isinstance(envelope, dict):
        return False
    data = envelope.get('data') if isinstance(envelope.get('data'), dict) else {}
    error = envelope.get('error') if isinstance(envelope.get('error'), dict) else {}
    details = error.get('details') if isinstance(error.get('details'), dict) else {}
    return (
        data.get('already_gone') is True
        or data.get('error_code') == 'sandbox_already_gone'
        or data.get('error_code') == 'already_gone'
        or error.get('code') == 'sandbox_already_gone'
        or error.get('code') == 'already_gone'
        or error.get('type') in ('sandbox_already_gone', 'already_gone')
        or details.get('error_code') == 'sandbox_already_gone'
        or details.get('error_code') == 'already_gone'
        or 'already_gone' in str(error.get('message') or '')
    )


def build_delta_create_argv(target, idempotency_key=None):
    """Build delta-cli sandbox create argv from target config."""
    image_name = target.get('image_name')
    if not isinstance(image_name, str) or not image_name.strip():
        raise ValueError('delta_sandbox target requires a non-empty image_name')
    cli_bin = os.path.expanduser(str(target.get('cli_bin') or 'delta-cli'))
    cpu = target.get('cpu', 2)
    memory = target.get('memory', '8Gi')
    gpu = target.get('gpu', 0)
    gpu_mem = target.get('gpu_mem')
    gpu_type = target.get('gpu_type')
    max_life = target.get('max_life', 60)
    ready_timeout = target.get('ready_timeout', 600)
    shared_workspace = bool(target.get('shared_workspace', False))

    argv = [
        cli_bin, 'sandbox', 'create',
        '--image-name', image_name,
        '--cpu', str(cpu),
        '--memory', str(memory),
        '--gpu', str(gpu),
    ]
    if gpu_mem is not None:
        argv.extend(['--gpu-mem', str(gpu_mem)])
    if gpu_type:
        argv.extend(['--gpu-type', str(gpu_type)])
    argv.extend([
        '--max-life', str(max_life),
        '--ready-timeout', str(ready_timeout),
        f'--shared-workspace={str(shared_workspace).lower()}',
    ])
    if idempotency_key:
        argv.extend(['--idempotency-key', str(idempotency_key)])
    return argv


def build_delta_remote_script(wd, sha, threads, no_venv, command, target, sandbox_id=None):
    """Build the command script executed inside a Delta sandbox."""
    repo_dir = f'{wd}/repo'
    archive_path = f'{wd}/snapshot.tar'
    subdir = str(target.get('workdir_subdir') or '').strip('/') if 'workdir_subdir' in target else 'rl'
    run_dir = repo_dir if not subdir or subdir == '.' else f'{repo_dir}/{subdir}'

    lines = [
        'set -eu',
        f'mkdir -p {shlex.quote(repo_dir)} && tar -xf {shlex.quote(archive_path)} -C {shlex.quote(repo_dir)}',
    ]
    for rel in (
        'rl/tools/pi_normalize/node_modules',
        'harnesses/pi/node_modules',
        'harnesses/pi/dist',
    ):
        dst = f'{repo_dir}/{rel}'
        src = f'/opt/ldm-rl/{rel}'
        parent = dst.rsplit('/', 1)[0]
        lines.append(
            f'if [ -d {shlex.quote(parent)} ] && [ ! -e {shlex.quote(dst)} ] && [ -d {shlex.quote(src)} ]; '
            f'then ln -s {shlex.quote(src)} {shlex.quote(dst)}; fi'
        )
    lines.extend([
        f'export LDM_RL_COMMIT={shlex.quote(sha)}',
        f'export PYTHONPATH={shlex.quote(f"{repo_dir}/rl/src:{repo_dir}")}',
        (
            f'export OMP_NUM_THREADS={threads} MKL_NUM_THREADS={threads} '
            f'OPENBLAS_NUM_THREADS={threads} NUMEXPR_NUM_THREADS={threads} '
            f'TORCH_NUM_THREADS={threads}'
        ),
    ])
    id_env = target.get('sandbox_id_env', 'OPENSANDBOX_ID')
    if id_env is not None and id_env != '' and (
        not isinstance(id_env, str) or not _ENV_KEY_RE.fullmatch(id_env)
    ):
        raise ValueError(f'invalid sandbox_id_env: {id_env!r}')
    if sandbox_id is not None and id_env:
        lines.append(f'export {id_env}={shlex.quote(sandbox_id)}')
    env_vars = target.get('env')
    if env_vars is not None:
        if not isinstance(env_vars, dict):
            raise ValueError('delta_sandbox target env must be a mapping')
        for key, val in env_vars.items():
            if not isinstance(key, str) or not _ENV_KEY_RE.match(key):
                raise ValueError(f'invalid environment variable name: {key!r}')
            if val is None:
                lines.append(f'unset {key}')
            else:
                lines.append(f'export {key}={shlex.quote(str(val))}')

    setup_cmd = target.get('setup_cmd')
    if not no_venv and setup_cmd:
        lines.append(f'cd {shlex.quote(repo_dir)}')
        lines.append(str(setup_cmd))
    lines.append(f'cd {shlex.quote(run_dir)}')
    lines.append(shlex.join(command))
    return '\n'.join(lines)


def resolve_delta_exit_code(envelope, proc_returncode):
    """Map a delta-cli run-bg --format json envelope to a real exit code.

    Unknown or incomplete execution states are never mapped to 0.
    """
    if not isinstance(envelope, dict):
        return proc_returncode if proc_returncode != 0 else 1

    ok = envelope.get('ok') is True
    data = envelope.get('data') if isinstance(envelope.get('data'), dict) else {}
    error = envelope.get('error') if isinstance(envelope.get('error'), dict) else {}
    error_type = error.get('type')
    finished = data.get('finished') is True
    exit_code = data.get('exit_code')
    has_int_exit = isinstance(exit_code, int) and not isinstance(exit_code, bool)

    if ok and finished and has_int_exit and exit_code == 0:
        return 0
    if error_type == 'command_failed':
        return exit_code if (has_int_exit and exit_code != 0) else 8
    if error_type == 'timeout':
        return 124
    if error_type == 'unknown_execution_state':
        return 13
    if ok:
        # ok=True without finished=True and exit_code=0 is an unknown outcome.
        if finished and has_int_exit and exit_code != 0:
            return exit_code
        return 13
    return proc_returncode if proc_returncode != 0 else 1


def _collect_delta_output(cli_bin, sandbox_id, data, rc):
    stdout_tail = data.get('stdout_tail') if isinstance(data.get('stdout_tail'), str) else ''
    stderr_tail = data.get('stderr_tail') if isinstance(data.get('stderr_tail'), str) else ''
    stdout_size = data.get('stdout_size') if isinstance(data.get('stdout_size'), int) else 0
    stderr_size = data.get('stderr_size') if isinstance(data.get('stderr_size'), int) else 0
    log_file = data.get('log_file')

    truncated = (
        stdout_size > len(stdout_tail.encode('utf-8'))
        or stderr_size > len(stderr_tail.encode('utf-8'))
    )
    if log_file and (truncated or rc != 0):
        try:
            _, read_env = _run_delta_cli([cli_bin, 'sandbox', 'read', sandbox_id, '--path', str(log_file)])
        except Exception:
            read_env = None
        if isinstance(read_env, dict) and read_env.get('ok') is True:
            read_data = read_env.get('data') if isinstance(read_env.get('data'), dict) else {}
            content = read_data.get('content')
            if isinstance(content, str):
                parsed = _parse_json_envelope(content)
                if parsed is not None and ('stdout' in parsed or 'stderr' in parsed):
                    out = parsed.get('stdout') if isinstance(parsed.get('stdout'), str) else stdout_tail
                    err = parsed.get('stderr') if isinstance(parsed.get('stderr'), str) else stderr_tail
                    return out, err
                return content, stderr_tail
    return stdout_tail, stderr_tail


def kill_sandbox(cli_bin, sandbox_id):
    """Destroy a Delta sandbox; treat sandbox_already_gone as clean success."""
    manual_cmd = f'{cli_bin} sandbox kill {sandbox_id}'
    try:
        proc, env = _run_delta_cli([cli_bin, 'sandbox', 'kill', sandbox_id])
    except Exception as exc:
        print(
            f'ERROR: failed to destroy sandbox {sandbox_id}: {exc}; '
            f'reclaim manually with: {manual_cmd}',
            file=sys.stderr,
        )
        return False
    if env and (env.get('ok') is True or _is_sandbox_already_gone(env)):
        return True
    if proc.returncode == 0 and env is None:
        return True
    detail = _format_delta_error(f'sandbox kill {sandbox_id}', proc, env)
    print(
        f'ERROR: {detail}; sandbox {sandbox_id} may still be running; '
        f'reclaim manually with: {manual_cmd}',
        file=sys.stderr,
    )
    return False


def attach_delta(cli_bin, sandbox_id, execution_id, kill_on_finish=False):
    """Follow Delta's SSE log stream and report only a confirmed exit code."""
    if not execution_id:
        raise ValueError('attach requires an execution ID')
    cmd = [cli_bin, 'sandbox', 'logs', sandbox_id, '--execution-id', execution_id, '--stream']
    rc = 13
    seen = set()
    complete = None
    stdout_ends_line = True
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stdout:
            if not line.startswith('data:'):
                continue
            event = _parse_json_envelope(line[5:])
            if not event:
                continue
            kind = event.get('type')
            if kind in ('stdout', 'stderr') and isinstance(event.get('text'), str):
                stream = sys.stdout if kind == 'stdout' else sys.stderr
                stream.write(event['text'])
                stream.flush()
                seen.add(kind)
                if kind == 'stdout' and event['text']:
                    stdout_ends_line = event['text'].endswith('\n')
            elif kind == 'complete':
                complete = event
        stream_rc = proc.wait()
    if complete is not None:
        for kind in ('stdout', 'stderr'):
            content = complete.get(kind)
            if kind not in seen and isinstance(content, str) and content:
                stream = sys.stdout if kind == 'stdout' else sys.stderr
                stream.write(content)
                stream.flush()
                if kind == 'stdout':
                    stdout_ends_line = content.endswith('\n')
        rc = resolve_delta_exit_code({'ok': True, 'data': complete}, stream_rc)
        if stream_rc and rc == 0:
            rc = stream_rc
    elif stream_rc:
        rc = stream_rc
    exit_code = complete.get('exit_code') if complete else None
    finished = (stream_rc == 0 and complete is not None and complete.get('finished') is True
                and isinstance(exit_code, int) and not isinstance(exit_code, bool))
    if kill_on_finish and finished and not kill_sandbox(cli_bin, sandbox_id) and rc == 0:
        rc = 1
    if not stdout_ends_line:
        print()
    print(f'REMOTE_RC={rc}', flush=True)
    return rc


def run_delta_sandbox_target(target, worktree, sha, args, command):
    """Execute the committed snapshot inside an ephemeral Delta sandbox."""
    idempotency_key = f'ldmrl-{sha[:8]}-{uuid.uuid4().hex[:16]}'
    create_cmd = build_delta_create_argv(target, idempotency_key=idempotency_key)
    cli_bin = create_cmd[0]
    # Validate environment names before creating remote resources.
    build_delta_remote_script('/workspace', sha, args.threads, args.no_venv, command, target)

    fd, tmp_name = tempfile.mkstemp(prefix=f'ldmrl-{sha[:8]}-', suffix='.tar')
    os.close(fd)
    tar_path = Path(tmp_name)
    sandbox_id = None
    sandbox_cleaned = False
    head_printed = False
    in_create = False
    pending_signal = None
    prev_handlers = {}
    is_main_thread = threading.current_thread() is threading.main_thread()

    def _handle_signal(signum, _frame):
        nonlocal pending_signal
        if in_create:
            # Defer unwinding until create finishes so we can capture and destroy sandbox_id.
            if pending_signal is None:
                pending_signal = signum
            return
        raise _Interrupted(signum)

    def _cleanup_sandbox():
        nonlocal sandbox_cleaned
        if not sandbox_id or sandbox_cleaned:
            return True
        sandbox_cleaned = True
        if is_main_thread:
            for sig in prev_handlers:
                signal.signal(sig, signal.SIG_IGN)
        return kill_sandbox(cli_bin, sandbox_id)

    if is_main_thread:
        for sig in (signal.SIGINT, signal.SIGTERM):
            prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_signal)

    try:
        try:
            with tar_path.open('wb') as out:
                arc = subprocess.run(
                    ['git', '-C', str(worktree), 'archive', '--format=tar', sha],
                    stdout=out, stderr=subprocess.PIPE, check=False,
                )
            if arc.returncode != 0:
                msg = arc.stderr.decode('utf-8', errors='replace').strip()
                print(f'git archive failed (rc={arc.returncode}): {msg}', file=sys.stderr)
                return arc.returncode

            in_create = True
            try:
                proc, env = _run_delta_cli(create_cmd)
                if pending_signal is not None and env is None:
                    # Child CLI may have been killed by a process-group signal; replay with
                    # the same idempotency key to recover any allocated sandbox_id.
                    proc, env = _run_delta_cli(create_cmd)
            finally:
                in_create = False

            if isinstance(env, dict) and isinstance(env.get('data'), dict) and env['data'].get('sandbox_id'):
                sandbox_id = str(env['data']['sandbox_id'])
            if pending_signal is not None:
                raise _Interrupted(pending_signal)
            if not isinstance(env, dict) or env.get('ok') is not True or not sandbox_id:
                print(_format_delta_error('sandbox create', proc, env), file=sys.stderr)
                return proc.returncode if proc.returncode != 0 else 1

            proc, env = _run_delta_cli([cli_bin, 'sandbox', 'working-directory', sandbox_id])
            wd = (env.get('data') or {}).get('path') if isinstance(env, dict) and env.get('ok') is True else None
            if not isinstance(wd, str) or not wd.strip():
                print(_format_delta_error('sandbox working-directory', proc, env), file=sys.stderr)
                return proc.returncode if proc.returncode != 0 else 1
            wd = wd.rstrip('/') or '/'

            proc, env = _run_delta_cli([
                cli_bin, 'sandbox', 'write', sandbox_id,
                '--path', 'snapshot.tar',
                '--source', str(tar_path),
            ])
            if not isinstance(env, dict) or env.get('ok') is not True:
                print(_format_delta_error('sandbox write', proc, env), file=sys.stderr)
                return proc.returncode if proc.returncode != 0 else 1

            remote_script = build_delta_remote_script(
                wd, sha, args.threads, args.no_venv, command, target, sandbox_id
            )
            run_cmd = [
                cli_bin, 'sandbox', 'run-bg', sandbox_id,
                '--command', remote_script,
                '--timeout', str(args.timeout),
            ]
            if not getattr(args, 'detach', False):
                run_cmd.extend(['--wait', '--cancel-on-timeout', '--format', 'json'])
            proc, env = _run_delta_cli(run_cmd)
            if getattr(args, 'detach', False):
                data = env.get('data') if isinstance(env, dict) else None
                execution_id = data.get('execution_id') if isinstance(data, dict) else None
                if proc.returncode != 0 or not isinstance(env, dict) or env.get('ok') is not True or not execution_id:
                    print(_format_delta_error('sandbox run-bg', proc, env), file=sys.stderr)
                    return proc.returncode or 1
                print(f'HEAD={sha}\nSANDBOX_ID={sandbox_id}\nEXEC_ID={execution_id}', flush=True)
                sandbox_cleaned = True
                return 0
            print(f'HEAD={sha}', flush=True)
            head_printed = True
            rc = resolve_delta_exit_code(env, proc.returncode)
            data = env.get('data') if isinstance(env, dict) and isinstance(env.get('data'), dict) else {}
            out_text, err_text = _collect_delta_output(cli_bin, sandbox_id, data, rc)
            if out_text:
                sys.stdout.write(out_text)
                if not out_text.endswith('\n'):
                    sys.stdout.write('\n')
                sys.stdout.flush()
            if err_text:
                sys.stderr.write(err_text)
                if not err_text.endswith('\n'):
                    sys.stderr.write('\n')
                sys.stderr.flush()
            error_type = (
                env['error'].get('type')
                if isinstance(env, dict) and isinstance(env.get('error'), dict)
                else None
            )
            if rc != 0 and (not err_text or error_type in ('timeout', 'unknown_execution_state')):
                print(_format_delta_error('sandbox run-bg', proc, env), file=sys.stderr)
            if not _cleanup_sandbox() and rc == 0:
                rc = 1
            print(f'REMOTE_RC={rc}', flush=True)
            return rc
        except _Interrupted as exc:
            print(f'Interrupted by signal {exc.signum}; destroying sandbox', file=sys.stderr)
            _cleanup_sandbox()
            rc = 128 + exc.signum
            if head_printed:
                print(f'REMOTE_RC={rc}', flush=True)
            return rc
    finally:
        try:
            _cleanup_sandbox()
        finally:
            tar_path.unlink(missing_ok=True)
            if is_main_thread:
                for sig, handler in prev_handlers.items():
                    signal.signal(sig, handler)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worktree', default='.', help='git worktree to snapshot (default: current directory)')
    parser.add_argument('--slot')
    parser.add_argument('--remote', help='remote target name (overrides LDMRL_REMOTE and config default)')
    parser.add_argument('--remote-config', help='path to JSON or YAML remote target config (overrides LDMRL_REMOTE_CONFIG)')
    parser.add_argument('--ds-path', default=os.environ.get('LDMRL_DS_PATH'),
                        help='local Discovery Suite source if the remote cache is absent (or LDMRL_DS_PATH)')
    parser.add_argument('--no-venv', action='store_true', help='skip Python environment setup')
    parser.add_argument('--rl-only', action='store_true',
                        help='archive only rl/ldm_tts/harnesses with gzip compression for SSH targets')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--timeout', type=int, default=5400)
    parser.add_argument('--max-life', type=int, help='Delta sandbox lifetime in minutes')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--detach', action='store_true', help='start a Delta command in the background')
    mode.add_argument('--attach', metavar='SANDBOX_ID[:EXEC_ID]', help='follow a Delta background command')
    mode.add_argument('--stop', metavar='SANDBOX_ID', help='destroy a Delta sandbox')
    parser.add_argument('--exec-id', help='execution ID to use with --attach')
    parser.add_argument('--kill-on-finish', action='store_true', help='destroy the sandbox after --attach')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 1 <= args.threads <= 8 or args.timeout < 1:
        parser.error('threads must be 1..8 and timeout must be positive')
    if args.max_life is not None and args.max_life < 1:
        parser.error('--max-life must be positive')
    if args.exec_id and not args.attach:
        parser.error('--exec-id requires --attach')
    if args.kill_on_finish and not args.attach:
        parser.error('--kill-on-finish requires --attach')
    if (args.attach or args.stop) and args.command:
        parser.error('--attach and --stop do not accept a command')

    try:
        target_name, target = resolve_target(remote=args.remote, config_path=args.remote_config)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    driver = target['driver']
    if driver != 'delta_sandbox' and (args.detach or args.attach or args.stop or args.max_life is not None):
        parser.error('--detach, --attach, --stop, and --max-life require delta_sandbox')
    if args.max_life is not None:
        target['max_life'] = args.max_life
    cli_bin = os.path.expanduser(str(target.get('cli_bin') or 'delta-cli'))
    if args.stop:
        if kill_sandbox(cli_bin, args.stop):
            print(f'STOPPED={args.stop}')
            return 0
        return 1
    if args.attach:
        sandbox_id, sep, inline_id = args.attach.partition(':')
        if not sandbox_id or (sep and (not inline_id or args.exec_id)):
            parser.error('use --attach SANDBOX_ID[:EXEC_ID] with at most one execution ID')
        execution_id = args.exec_id or inline_id
        if not execution_id:
            parser.error('--attach requires an execution ID via SANDBOX_ID:EXEC_ID or --exec-id EXEC_ID')
        return attach_delta(cli_bin, sandbox_id, execution_id, args.kill_on_finish)

    worktree = Path(subprocess.check_output(
        ['git', '-C', args.worktree, 'rev-parse', '--show-toplevel'], text=True
    ).strip())
    args.slot = args.slot or worktree.name
    if not args.slot or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.slot):
        parser.error('slot must contain only letters, digits, underscores, or hyphens')
    command = args.command
    if command and command[0] == '--':
        command = command[1:]
    command = command or ['python', '-m', 'pytest', '-q']
    sha = subprocess.check_output(['git', '-C', str(worktree), 'rev-parse', 'HEAD'], text=True).strip()
    if subprocess.check_output(['git', '-C', str(worktree), 'status', '--porcelain']):
        print('WARNING: uncommitted changes are not included; testing HEAD', file=sys.stderr)

    try:
        if driver == 'ssh':
            return run_ssh_target(target_name, target, worktree, sha, args, command)
        if driver == 'delta_sandbox':
            return run_delta_sandbox_target(target, worktree, sha, args, command)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    raise SystemExit(f'unknown driver {driver!r} for target {target_name!r}')


if __name__ == '__main__':
    raise SystemExit(main())
