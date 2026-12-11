#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_runner="${script_dir}/../../scripts/remote_run.sh"

has_remote=0
has_project=0
has_workdir=0
skip_next=0

for arg in "$@"; do
  if [ "$skip_next" -eq 1 ]; then
    skip_next=0
    continue
  fi
  case "$arg" in
    --)
      break
      ;;
    --remote)
      has_remote=1
      skip_next=1
      ;;
    --remote=*)
      has_remote=1
      ;;
    --project)
      has_project=1
      skip_next=1
      ;;
    --project=*)
      has_project=1
      ;;
    --workdir)
      has_workdir=1
      skip_next=1
      ;;
    --workdir=*)
      has_workdir=1
      ;;
    --worktree|--slot|--remote-config|--threads|--timeout|--max-life|--attach|--stop|--exec-id|--extra)
      skip_next=1
      ;;
    --worktree=*|--slot=*|--remote-config=*|--threads=*|--timeout=*|--max-life=*|--attach=*|--stop=*|--exec-id=*|--extra=*|-h|--help|--no-venv|--detach|--kill-on-finish)
      ;;
    -*)
      ;;
    *)
      break
      ;;
  esac
done

defaults=()
if [ "$has_remote" -eq 0 ] && [ -z "${LDM_REMOTE:-}" ]; then
  defaults+=(--remote h20-rl)
fi
if [ "$has_project" -eq 0 ]; then
  defaults+=(--project rl)
fi
if [ "$has_workdir" -eq 0 ]; then
  defaults+=(--workdir rl)
fi

exec "$root_runner" "${defaults[@]}" "$@"
