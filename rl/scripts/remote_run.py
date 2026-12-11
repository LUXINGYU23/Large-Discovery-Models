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
DEFAULT_H20_TARGET = {'driver': 'ssh', 'conn_file': '~/.config/swarm-ldm/h20_conn.json', 'work_root': '/Aidata/shared/xingyulu/ldm-rl',
                      'uv_bin': '/home/zsgpu/.local/bin/uv', 'python': '/usr/bin/python3.12', 'cuda_visible_devices': ''}
SUPPORTED_DRIVERS, _ENV_KEY_RE = ('ssh', 'delta_sandbox'), re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')
_is_int = lambda v: isinstance(v, int) and not isinstance(v, bool)
_dict = lambda obj, key: v if isinstance(obj, dict) and isinstance(v := obj.get(key), dict) else {}
_ok = lambda env: isinstance(env, dict) and env.get('ok') is True


class _Interrupted(BaseException):
    def __init__(self, signum):
        super().__init__(f'interrupted by signal {signum}')
        self.signum = signum

def _check(cond, msg):
    if not cond:
        raise ValueError(msg)

def load_config_file(path):
    _check((p := Path(path).expanduser()).is_file(), f'remote config file not found: {p}')
    suf, text = p.suffix.lower(), p.read_text(encoding='utf-8')
    _check(suf in ('.json', '.yaml', '.yml'), f'unsupported remote config extension {suf!r} for {p}; use .yaml, .yml, or .json')
    try:
        data = json.loads(text) if suf == '.json' else __import__('yaml').safe_load(text)
    except ImportError as exc:
        raise ValueError(f'PyYAML is required to load {p}; install PyYAML or use a .json config') from exc
    except Exception as exc:
        raise ValueError(f'invalid config in {p}: {exc}') from exc
    _check(isinstance(data, dict), f'remote config {p} must be a mapping')
    return data

def resolve_target(remote=None, config_path=None, env=None):
    env = os.environ if env is None else env
    if not (cfg_file := config_path if config_path is not None else (env.get('LDMRL_REMOTE_CONFIG') or None)):
        _check((name := (remote if remote is not None else (env.get('LDMRL_REMOTE') or None)) or 'h20') == 'h20', f'unknown remote target {name!r} without config; pass --remote-config or set LDMRL_REMOTE_CONFIG')
        return name, dict(DEFAULT_H20_TARGET)
    cfg, req = load_config_file(cfg_file), remote if remote is not None else (env.get('LDMRL_REMOTE') or None)
    _check(isinstance(targets := cfg.get('targets'), dict) and targets, f'remote config {cfg_file} must define a non-empty targets mapping')
    _check((name := req or cfg.get('default') or 'h20') in targets, f'remote target {name!r} not found in {cfg_file} (available: {", ".join(sorted(map(str, targets)))})')
    _check(isinstance(target := targets[name], dict), f'remote target {name!r} must be a mapping')
    _check(isinstance(drv := target.get('driver'), str) and drv.strip(), f'remote target {name!r} is missing required field "driver"')
    _check(drv in SUPPORTED_DRIVERS, f'unknown driver {drv!r} for target {name!r} (supported: {", ".join(SUPPORTED_DRIVERS)})')
    return name, dict(target)

build_ssh_argv = lambda host, inner, cmd: ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=30', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=8', host, shlex.join([*inner, 'bash -c ' + shlex.quote(cmd)]) if inner else 'bash -c ' + shlex.quote(cmd)]

def resolve_ssh_connection(target):
    src = target
    if conn_file := target.get('conn_file'):
        _check((cp := Path(str(conn_file)).expanduser()).is_file(), f'SSH connection file not found: {cp}')
        src = json.loads(cp.read_text(encoding='utf-8'))
    relays, inner = src['relays'] if src.get('relays') is not None else ([src['host']] if src.get('host') else None), list(src.get('inner') or [])
    _check(isinstance(relays, list) and relays and all(isinstance(r, str) and r for r in relays), 'ssh target requires conn_file, host, or non-empty relays list')
    _check(all(isinstance(p, str) and p for p in inner), 'ssh target inner command must be a list of non-empty strings')
    return relays, inner

def build_ssh_script(target, sha, slot, threads, timeout, no_venv, command, ds_path_remote):
    _check(isinstance(raw := target.get('work_root'), str) and raw.strip(), 'ssh target requires a non-empty work_root')
    wr, q, nice, cuda = raw.rstrip('/') or '/', shlex.quote, target.get('nice', 10), target.get('cuda_visible_devices', '')
    venv = '' if no_venv else (
        f'\nexport UV_SYSTEM_CERTS=1 UV_CONCURRENT_DOWNLOADS=1 UV_HTTP_RETRIES=8 UV_PROJECT_ENVIRONMENT={q(f"{wr}/cache/venv-py312")}\n'
        f'( flock -x 8; {q(str(target.get("uv_bin") or "uv"))} sync --inexact --project "$snapshot/rl" --python {q(str(target.get("python") or "python3.12"))} --group dev --no-install-project ) 8>{q(f"{wr}/cache/venv-py312.lock")}\nexport PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"\n')
    glob, cuda_exp, prefix = q(f'{slot}-') + '[0-9a-f]' * 8 + '-??????', '' if cuda is None else f' CUDA_VISIBLE_DEVICES={q(str(cuda))}', f'timeout {timeout}' + ('' if nice is None else f' nice -n {int(nice)}')
    return (f'set -eu\nmkdir -p {q(f"{wr}/wt")} {q(f"{wr}/tmp")} {q(f"{wr}/cache")}\n'
            'finish() { rc=$?; [ -z "${runtmp:-}" ] || rm -rf "$runtmp" || echo "WARNING: failed to remove $runtmp" >&2; echo REMOTE_RC=$rc; exit "$rc"; }\ntrap finish EXIT\n'
            f'snapshot=$(mktemp -d {q(f"{wr}/wt/{slot}-{sha[:8]}-XXXXXX")})\nexec 9>"$snapshot/.running"; flock -s 9\nruntmp=$(mktemp -d {q(f"{wr}/tmp/{slot}-XXXXXX")})\ntar -xf - -C "$snapshot"\necho HEAD={sha}\n'
            f'( cd {q(f"{wr}/wt")}; ls -1dt -- {glob} 2>/dev/null | tail -n +4 | while IFS= read -r old; do [ -n "$old" ] || continue; ( flock -n -x 8 && rm -rf -- "$old" ) </dev/null 8>"$old/.running" || true; done )\n'
            f'{venv}export npm_config_cache={q(f"{wr}/cache/npm")} PYTHONPATH="$snapshot/rl/src:$snapshot:"{q(ds_path_remote)} LDM_RL_COMMIT={q(sha)} OMP_NUM_THREADS={threads} MKL_NUM_THREADS={threads} OPENBLAS_NUM_THREADS={threads} NUMEXPR_NUM_THREADS={threads} TORCH_NUM_THREADS={threads}{cuda_exp} TMPDIR="$runtmp"\n'
            f'cd "$snapshot/rl"\nset +e; {prefix} {shlex.join(command)}; rc=$?; set -e; exit "$rc"')

def _pipe_ssh(relay, inner, src_cmd, script):
    with subprocess.Popen(src_cmd, stdout=subprocess.PIPE) as src:
        res = subprocess.run(build_ssh_argv(relay, inner, script), check=False, stdin=src.stdout)
        src.stdout.close()
        return src.wait(), res.returncode

def run_ssh_target(target_name, target, worktree, sha, args, command):
    relays, inner = resolve_ssh_connection(target)
    _check(isinstance(raw := target.get('work_root'), str) and raw.strip(), f'ssh target {target_name!r} requires a non-empty work_root')
    wr, q, deps = raw.rstrip('/') or '/', shlex.quote, dict(line.split('=', 1) for line in (ROOT / 'scripts/remote_deps.env').read_text().splitlines())
    if (relay := next((r for r in relays if subprocess.run(build_ssh_argv(r, inner, 'true'), check=False).returncode == 0), None)) is None:
        raise SystemExit(f'no SSH host or relay available for target {target_name}')
    ds = f"{str(target.get('ds_cache_root') or f'{wr}/cache/ds').rstrip('/') or '/'}/{deps['DS_TAG']}"
    if not args.no_venv and subprocess.run(build_ssh_argv(relay, inner, f'test -d {q(ds)}'), check=False).returncode:
        if not args.ds_path:
            raise SystemExit('Discovery Suite cache missing: set --ds-path or LDMRL_DS_PATH')
        ds_src = Path(args.ds_path).expanduser().resolve()
        up = f'set -eu\nmkdir -p {q(str(Path(ds).parent))}\nif [ ! -d {q(ds)} ]; then s=$(mktemp -d {q(ds)}.XXXXXX); trap \'rm -rf "$s"\' EXIT; tar -xf - -C "$s"; mv -T "$s" {q(ds)} 2>/dev/null || [ -d {q(ds)} ]; fi'
        if any(_pipe_ssh(relay, inner, ['tar', '--exclude=__pycache__', '-cf', '-', '-C', str(ds_src), 'discovery_suite', '-C', str(ds_src / 'tasks'), '.'], up)):
            raise SystemExit('archive upload failed')
    return _pipe_ssh(relay, inner, ['git', '-C', str(worktree), 'archive', sha], build_ssh_script(target, sha, args.slot, args.threads, args.timeout, args.no_venv, command, ds))[1]

def _parse_json_envelope(text):
    try:
        return p if (raw := (text or '').strip()) and isinstance(p := json.loads(raw), dict) else None
    except json.JSONDecodeError:
        return None

_run_delta_cli = lambda cmd: (p := subprocess.run(cmd, capture_output=True, text=True, check=False), _parse_json_envelope(p.stdout))

def _format_delta_error(action, proc, envelope):
    if err := _dict(envelope, 'error'):
        parts = [f'delta-cli {action} failed', *(fmt.format(err[k]) for k, fmt in (('type', 'type={}'), ('message', '{}'), ('hint', 'hint={}'), ('request_id', 'request_id={}')) if err.get(k))]
        return ': '.join(parts[:2]) + (f' ({"; ".join(parts[2:])})' if len(parts) > 2 else '')
    detail = (proc.stderr or proc.stdout or '').strip()
    return f'delta-cli {action} failed (rc={proc.returncode}): {(detail[:500] + "...") if len(detail) > 500 else (detail or "no output")}'

def _is_sandbox_already_gone(envelope):
    data, err = _dict(envelope, 'data'), _dict(envelope, 'error')
    codes = {data.get('error_code'), err.get('code'), err.get('type'), _dict(err, 'details').get('error_code')}
    return data.get('already_gone') is True or bool(codes & {'sandbox_already_gone', 'already_gone'}) or 'already_gone' in str(err.get('message') or '')

def build_delta_create_argv(target, idempotency_key=None):
    _check(isinstance(image := target.get('image_name'), str) and image.strip(), 'delta_sandbox target requires a non-empty image_name')
    opt = [item for fl, v in (('--gpu-mem', target.get('gpu_mem')), ('--gpu-type', target.get('gpu_type') or None)) if v is not None for item in (fl, str(v))]
    return [os.path.expanduser(str(target.get('cli_bin') or 'delta-cli')), 'sandbox', 'create', '--image-name', image,
            '--cpu', str(target.get('cpu', 2)), '--memory', str(target.get('memory', '8Gi')), '--gpu', str(target.get('gpu', 0)), *opt,
            '--max-life', str(target.get('max_life', 60)), '--ready-timeout', str(target.get('ready_timeout', 600)),
            f'--shared-workspace={str(bool(target.get("shared_workspace", False))).lower()}', *(['--idempotency-key', str(idempotency_key)] if idempotency_key else [])]

def build_delta_remote_script(wd, sha, threads, no_venv, command, target, sandbox_id=None):
    repo, q, sub = f'{wd}/repo', shlex.quote, str(target.get('workdir_subdir') or '').strip('/') if 'workdir_subdir' in target else 'rl'
    run_dir = repo if not sub or sub == '.' else f'{repo}/{sub}'
    lines = ['set -eu', f'mkdir -p {q(repo)} && tar -xf {q(f"{wd}/snapshot.tar")} -C {q(repo)}', f'export LDM_RL_COMMIT={q(sha)}', f'export PYTHONPATH={q(f"{repo}/rl/src:{repo}")}',
             f'export OMP_NUM_THREADS={threads} MKL_NUM_THREADS={threads} OPENBLAS_NUM_THREADS={threads} NUMEXPR_NUM_THREADS={threads} TORCH_NUM_THREADS={threads}']
    _check((id_env := target.get('sandbox_id_env', 'OPENSANDBOX_ID')) in (None, '') or (isinstance(id_env, str) and _ENV_KEY_RE.fullmatch(id_env)), f'invalid sandbox_id_env: {id_env!r}')
    if sandbox_id is not None and id_env:
        lines.append(f'export {id_env}={q(sandbox_id)}')
    if (env_vars := target.get('env')) is not None:
        _check(isinstance(env_vars, dict), 'delta_sandbox target env must be a mapping')
        for k, v in env_vars.items():
            _check(isinstance(k, str) and _ENV_KEY_RE.match(k), f'invalid environment variable name: {k!r}')
            lines.append(f'unset {k}' if v is None else f'export {k}={q(str(v))}')
    return '\n'.join([*lines, *([f'cd {q(repo)}', str(target['setup_cmd'])] if not no_venv and target.get('setup_cmd') else []), f'cd {q(run_dir)}', shlex.join(command)])

def resolve_delta_exit_code(envelope, proc_returncode):
    if not isinstance(envelope, dict):
        return proc_returncode or 1
    ok, data, etype = _ok(envelope), _dict(envelope, 'data'), _dict(envelope, 'error').get('type')
    code = data.get('exit_code')
    if ok and data.get('finished') is True and _is_int(code):
        return code
    if etype == 'command_failed':
        return code if (_is_int(code) and code != 0) else 8
    return {'timeout': 124, 'unknown_execution_state': 13}.get(etype, 13 if ok else (proc_returncode or 1))

def _collect_delta_output(cli_bin, sandbox_id, data, rc):
    out_t, err_t = (data.get(k) if isinstance(data.get(k), str) else '' for k in ('stdout_tail', 'stderr_tail'))
    if data.get('log_file') and (rc != 0 or any(isinstance(data.get(k), int) and data[k] > len(t.encode()) for k, t in (('stdout_size', out_t), ('stderr_size', err_t)))):
        try:
            _, env = _run_delta_cli([cli_bin, 'sandbox', 'read', sandbox_id, '--path', str(data['log_file'])])
        except Exception:
            env = None
        if _ok(env) and isinstance(content := _dict(env, 'data').get('content'), str):
            p = _parse_json_envelope(content)
            return ((p['stdout'] if isinstance(p.get('stdout'), str) else out_t, p['stderr'] if isinstance(p.get('stderr'), str) else err_t)
                    if p is not None and ('stdout' in p or 'stderr' in p) else (content, err_t))
    return out_t, err_t

def kill_sandbox(cli_bin, sandbox_id):
    manual = f'{cli_bin} sandbox kill {sandbox_id}'
    try:
        proc, env = _run_delta_cli([cli_bin, 'sandbox', 'kill', sandbox_id])
    except Exception as exc:
        print(f'ERROR: failed to destroy sandbox {sandbox_id}: {exc}; reclaim manually with: {manual}', file=sys.stderr)
        return False
    if _ok(env) or _is_sandbox_already_gone(env) or (proc.returncode == 0 and env is None):
        return True
    print(f'ERROR: {_format_delta_error(f"sandbox kill {sandbox_id}", proc, env)}; sandbox {sandbox_id} may still be running; reclaim manually with: {manual}', file=sys.stderr)
    return False

def attach_delta(cli_bin, sandbox_id, execution_id, kill_on_finish=False):
    _check(execution_id, 'attach requires an execution ID')
    seen, complete, ends_nl = set(), None, True
    def _emit(k, txt):
        nonlocal ends_nl
        print(txt, end='', file=sys.stdout if k == 'stdout' else sys.stderr, flush=True)
        ends_nl = txt.endswith('\n') if (k == 'stdout' and txt) else ends_nl
    with subprocess.Popen([cli_bin, 'sandbox', 'logs', sandbox_id, '--execution-id', execution_id, '--stream'], stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stdout:
            if line.startswith('data:') and (ev := _parse_json_envelope(line[5:])):
                if (k := ev.get('type')) in ('stdout', 'stderr') and isinstance(ev.get('text'), str):
                    seen.add(k)
                    _emit(k, ev['text'])
                elif k == 'complete':
                    complete = ev
        stream_rc = proc.wait()
    for k in (('stdout', 'stderr') if complete is not None else ()):
        if k not in seen and isinstance(txt := complete.get(k), str) and txt:
            _emit(k, txt)
    rc = (resolve_delta_exit_code({'ok': True, 'data': complete}, stream_rc) or stream_rc) if complete is not None else (stream_rc or 13)
    finished = stream_rc == 0 and complete is not None and complete.get('finished') is True and _is_int(complete.get('exit_code'))
    rc = 1 if (kill_on_finish and finished and not kill_sandbox(cli_bin, sandbox_id) and rc == 0) else rc
    print(('\n' if not ends_nl else '') + f'REMOTE_RC={rc}', flush=True)
    return rc

def run_delta_sandbox_target(target, worktree, sha, args, command):
    create_cmd = build_delta_create_argv(target, idempotency_key=f'ldmrl-{sha[:8]}-{uuid.uuid4().hex[:16]}')
    cli_bin, sandbox_id, pending_sig, tar_path, cleaned, head_printed, in_create = create_cmd[0], None, None, None, False, False, False
    build_delta_remote_script('/workspace', sha, args.threads, args.no_venv, command, target)
    is_main, prev = threading.current_thread() is threading.main_thread(), {}
    def _on_sig(signum, _frame):
        nonlocal pending_sig
        if not in_create:
            raise _Interrupted(signum)
        pending_sig = pending_sig or signum
    def _cleanup():
        nonlocal cleaned
        if not sandbox_id or cleaned:
            return True
        cleaned = True
        for sig in (prev if is_main else ()):
            signal.signal(sig, signal.SIG_IGN)
        return kill_sandbox(cli_bin, sandbox_id)
    _fail = lambda action, proc, env: (print(_format_delta_error(action, proc, env), file=sys.stderr), proc.returncode or 1)[1]
    for sig in ((signal.SIGINT, signal.SIGTERM) if is_main else ()):
        prev[sig] = signal.signal(sig, _on_sig)
    try:
        with tempfile.NamedTemporaryFile(prefix=f'ldmrl-{sha[:8]}-', suffix='.tar', delete=False) as tf:
            tar_path = Path(tf.name)
            arc = subprocess.run(['git', '-C', str(worktree), 'archive', '--format=tar', sha], stdout=tf, stderr=subprocess.PIPE, check=False)
        if arc.returncode:
            print(f'git archive failed (rc={arc.returncode}): {arc.stderr.decode("utf-8", errors="replace").strip()}', file=sys.stderr)
            return arc.returncode
        in_create = True
        try:
            proc, env = _run_delta_cli(create_cmd)
            if pending_sig is not None and env is None:
                proc, env = _run_delta_cli(create_cmd)
        finally:
            in_create = False
        sandbox_id = str(sid) if (sid := _dict(env, 'data').get('sandbox_id')) else None
        if pending_sig is not None:
            raise _Interrupted(pending_sig)
        if not (_ok(env) and sandbox_id):
            return _fail('sandbox create', proc, env)
        proc, env = _run_delta_cli([cli_bin, 'sandbox', 'working-directory', sandbox_id])
        if not (_ok(env) and isinstance(wd := _dict(env, 'data').get('path'), str) and wd.strip()):
            return _fail('sandbox working-directory', proc, env)
        proc, env = _run_delta_cli([cli_bin, 'sandbox', 'write', sandbox_id, '--path', 'snapshot.tar', '--source', str(tar_path)])
        if not _ok(env):
            return _fail('sandbox write', proc, env)
        script, detach = build_delta_remote_script(wd.rstrip('/') or '/', sha, args.threads, args.no_venv, command, target, sandbox_id), bool(getattr(args, 'detach', False))
        proc, env = _run_delta_cli([cli_bin, 'sandbox', 'run-bg', sandbox_id, '--command', script, '--timeout', str(args.timeout)] + ([] if detach else ['--wait', '--cancel-on-timeout', '--format', 'json']))
        if detach:
            if proc.returncode or not (_ok(env) and (eid := _dict(env, 'data').get('execution_id'))):
                return _fail('sandbox run-bg', proc, env)
            cleaned = True
            print(f'HEAD={sha}\nSANDBOX_ID={sandbox_id}\nEXEC_ID={eid}', flush=True)
            return 0
        print(f'HEAD={sha}', flush=True)
        head_printed, rc = True, resolve_delta_exit_code(env, proc.returncode)
        out_t, err_t = _collect_delta_output(cli_bin, sandbox_id, _dict(env, 'data'), rc)
        for s, txt in ((sys.stdout, out_t), (sys.stderr, err_t)):
            txt and print(txt, file=s, end='' if txt.endswith('\n') else '\n', flush=True)
        if rc != 0 and (not err_t or _dict(env, 'error').get('type') in ('timeout', 'unknown_execution_state')):
            print(_format_delta_error('sandbox run-bg', proc, env), file=sys.stderr)
        print(f'REMOTE_RC={(rc := 1 if (not _cleanup() and rc == 0) else rc)}', flush=True)
        return rc
    except _Interrupted as exc:
        print(f'Interrupted by signal {exc.signum}; destroying sandbox', file=sys.stderr)
        _cleanup()
        head_printed and print(f'REMOTE_RC={128 + exc.signum}', flush=True)
        return 128 + exc.signum
    finally:
        try:
            _cleanup()
        finally:
            tar_path and tar_path.unlink(missing_ok=True)
            for sig, h in (prev.items() if is_main else ()):
                signal.signal(sig, h)

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for fl, kw in (('--worktree', {'default': '.'}), ('--slot', {}), ('--remote', {}), ('--remote-config', {}), ('--exec-id', {}), ('--ds-path', {'default': os.environ.get('LDMRL_DS_PATH')}),
                   ('--no-venv', {'action': 'store_true'}), ('--kill-on-finish', {'action': 'store_true'}), ('--threads', {'type': int, 'default': 4}), ('--timeout', {'type': int, 'default': 5400}), ('--max-life', {'type': int}), ('command', {'nargs': argparse.REMAINDER})):
        p.add_argument(fl, **kw)
    m = p.add_mutually_exclusive_group()
    for fl, kw in (('--detach', {'action': 'store_true'}), ('--attach', {'metavar': 'SANDBOX_ID[:EXEC_ID]'}), ('--stop', {'metavar': 'SANDBOX_ID'})):
        m.add_argument(fl, **kw)
    args, err = p.parse_args(argv), lambda bad, msg: p.error(msg) if bad else None
    err(not 1 <= args.threads <= 8 or args.timeout < 1, 'threads must be 1..8 and timeout must be positive')
    err(args.max_life is not None and args.max_life < 1, '--max-life must be positive')
    err((args.exec_id or args.kill_on_finish) and not args.attach, '--exec-id and --kill-on-finish require --attach')
    err((args.attach or args.stop) and args.command, '--attach and --stop do not accept a command')
    try:
        name, target = resolve_target(remote=args.remote, config_path=args.remote_config)
        driver, cli = target['driver'], os.path.expanduser(str(target.get('cli_bin') or 'delta-cli'))
        err(driver != 'delta_sandbox' and (args.detach or args.attach or args.stop or args.max_life is not None), '--detach, --attach, --stop, and --max-life require delta_sandbox')
        if args.max_life is not None:
            target['max_life'] = args.max_life
        if args.stop:
            return 0 if (kill_sandbox(cli, args.stop) and (print(f'STOPPED={args.stop}') or True)) else 1
        if args.attach:
            sid, sep, inline = args.attach.partition(':')
            err(not sid or (sep and (not inline or args.exec_id)), 'use --attach SANDBOX_ID[:EXEC_ID] with at most one execution ID')
            err(not (eid := args.exec_id or inline), '--attach requires an execution ID via SANDBOX_ID:EXEC_ID or --exec-id EXEC_ID')
            return attach_delta(cli, sid, eid, args.kill_on_finish)
        git = lambda cwd, *a, **kw: subprocess.check_output(['git', '-C', str(cwd), *a], **kw)
        wt = Path(git(args.worktree, 'rev-parse', '--show-toplevel', text=True).strip())
        args.slot, cmd = args.slot or wt.name, (args.command[1:] if args.command and args.command[0] == '--' else args.command) or ['python', '-m', 'pytest', '-q']
        err(not args.slot or not re.fullmatch(r'[A-Za-z0-9_-]+', args.slot), 'slot must contain only letters, digits, underscores, or hyphens')
        sha = git(wt, 'rev-parse', 'HEAD', text=True).strip()
        git(wt, 'status', '--porcelain') and print('WARNING: uncommitted changes are not included; testing HEAD', file=sys.stderr)
        return run_ssh_target(name, target, wt, sha, args, cmd) if driver == 'ssh' else run_delta_sandbox_target(target, wt, sha, args, cmd)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

if __name__ == '__main__':
    raise SystemExit(main())
