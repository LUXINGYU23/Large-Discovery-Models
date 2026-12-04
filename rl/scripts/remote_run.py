"""Run a committed snapshot on the selected compute host."""

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOT = '/Aidata/shared/xingyulu/ldm-rl'


def run_ssh(relay, inner, command, **kwargs):
    return subprocess.run(
        ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=30',
         '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=8', relay,
         shlex.join([*inner, 'bash -c ' + shlex.quote(command)])], check=False, **kwargs
    )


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worktree', default='.', help='git worktree to snapshot (default: current directory)')
    parser.add_argument('--slot')
    parser.add_argument('--ds-path', default=os.environ.get('LDMRL_DS_PATH'),
                        help='local Discovery Suite source if the H20 cache is absent (or LDMRL_DS_PATH)')
    parser.add_argument('--no-venv', action='store_true', help='skip Python environment setup')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--timeout', type=int, default=5400)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    worktree = Path(subprocess.check_output(
        ['git', '-C', args.worktree, 'rev-parse', '--show-toplevel'], text=True
    ).strip())
    args.slot = args.slot or worktree.name
    if not 1 <= args.threads <= 8 or args.timeout < 1:
        parser.error('threads must be 1..8 and timeout must be positive')
    if not args.slot or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.slot):
        parser.error('slot must contain only letters, digits, underscores, or hyphens')
    if os.environ.get('LDMRL_REMOTE', 'h20') != 'h20':
        raise SystemExit('TODO(lead): configure H100 connection and paths')
    command = args.command
    if command and command[0] == '--':
        command = command[1:]
    command = command or ['python', '-m', 'pytest', '-q']
    sha = subprocess.check_output(['git', '-C', str(worktree), 'rev-parse', 'HEAD'], text=True).strip()
    if subprocess.check_output(['git', '-C', str(worktree), 'status', '--porcelain']):
        print('WARNING: uncommitted changes are not included; testing HEAD', file=sys.stderr)
    deps = dict(line.split('=', 1) for line in (ROOT / 'scripts/remote_deps.env').read_text().splitlines())
    conn = json.loads(Path('~/.config/swarm-ldm/h20_conn.json').expanduser().read_text())
    for relay in conn['relays']:
        if run_ssh(relay, conn['inner'], 'true').returncode == 0:
            break
    else:
        raise SystemExit('no H20 relay available')
    inner = conn['inner']
    ds = f"{HOT}/cache/ds/{deps['DS_TAG']}"
    if not args.no_venv:
        if run_ssh(relay, inner, f'test -d {shlex.quote(ds)}').returncode:
            if not args.ds_path:
                raise SystemExit('Discovery Suite cache missing: set --ds-path or LDMRL_DS_PATH')
            ds_source = Path(args.ds_path).expanduser().resolve()
            upload(relay, inner, ['tar', '--exclude=__pycache__', '-cf', '-',
                   '-C', str(ds_source), 'discovery_suite', '-C', str(ds_source / 'tasks'), '.'], ds)
    # Each invocation owns a distinct directory, including repeated runs of one commit.
    venv = '' if args.no_venv else f'''
export UV_SYSTEM_CERTS=1 UV_CONCURRENT_DOWNLOADS=1 UV_HTTP_RETRIES=8
export UV_PROJECT_ENVIRONMENT={HOT}/cache/venv-py312
(
  flock -x 8
  /home/zsgpu/.local/bin/uv sync --inexact --project "$snapshot/rl" --python /usr/bin/python3.12 --group dev --no-install-project
) 8>{HOT}/cache/venv-py312.lock
export PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"
'''
    snapshot_pattern = f"{HOT}/wt/{args.slot}-" + '[0-9a-f]' * 8 + '-??????'
    script = f'''set -eu
mkdir -p {HOT}/wt {HOT}/tmp {HOT}/cache
finish() {{
  rc=$?
  [ -z "${{runtmp:-}}" ] || rm -rf "$runtmp" || echo "WARNING: failed to remove $runtmp" >&2
  echo REMOTE_RC=$rc
  exit "$rc"
}}
trap finish EXIT
snapshot=$(mktemp -d {shlex.quote(f'{HOT}/wt/{args.slot}-{sha[:8]}-XXXXXX')})
exec 9>"$snapshot/.running"
flock -s 9
runtmp=$(mktemp -d {shlex.quote(f'{HOT}/tmp/{args.slot}-XXXXXX')})
tar -xf - -C "$snapshot"
echo HEAD={sha}
# Never remove an active snapshot; keep at least the three newest for this slot.
for old in $(ls -td {snapshot_pattern} 2>/dev/null | tail -n +4); do
  ( flock -n -x 8 && rm -rf "$old" ) 8>"$old/.running" || true
done
{venv}
export npm_config_cache={HOT}/cache/npm
export PYTHONPATH="$snapshot/rl/src:$snapshot:{ds}"
export LDM_RL_COMMIT={sha}
export OMP_NUM_THREADS={args.threads} MKL_NUM_THREADS={args.threads} OPENBLAS_NUM_THREADS={args.threads}
export NUMEXPR_NUM_THREADS={args.threads} TORCH_NUM_THREADS={args.threads} CUDA_VISIBLE_DEVICES="" TMPDIR="$runtmp"
cd "$snapshot/rl"
set +e
timeout {args.timeout} nice -n 10 {shlex.join(command)}
rc=$?
set -e
exit "$rc"'''
    with subprocess.Popen(['git', '-C', str(worktree), 'archive', sha], stdout=subprocess.PIPE) as source:
        result = run_ssh(relay, inner, script, stdin=source.stdout)
        source.stdout.close()
        source.wait()
    return result.returncode


if __name__ == '__main__':
    raise SystemExit(main())
