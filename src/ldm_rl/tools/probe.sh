#!/bin/bash
# Run with /workspace/inputs mounted read-only in both execution environments.
set -uo pipefail
rc=0
inputs=${PROBE_INPUTS_DIR:-/workspace/inputs}

printf '%s\n' '=== shell ==='
printf 'shell=%s\nbash=%s\n' "$0" "$BASH_VERSION"
array=(one two)
printf 'bash_array=%s\n' "${array[1]}"
printf '%s\n' '=== environment ==='
env | LC_ALL=C sort | sed -E '/^(HOSTNAME|PWD|OLDPWD|SHLVL|_|TERM|SSH_[^=]*|PROBE_INPUTS_DIR)=/d'
printf '%s\n' '=== identity ==='
pwd
whoami
id -u
printf '%s\n' '=== python ==='
python -V || rc=1
PIP_DISABLE_PIP_VERSION_CHECK=1 python -m pip list --format=freeze || rc=1
python -c 'import numpy, scipy; print("imports=numpy,scipy:ok")' || rc=1
printf '%s\n' '=== inputs ==='
printf '%s\n' 'input_listing=names (directory metadata differs between filesystems)'
ls -1A "$inputs" | LC_ALL=C sort || rc=1
if [ -r "$inputs/state.json" ] && head -c 128 "$inputs/state.json"; then
    printf '\npublic_read=ok\n'
else
    printf 'public_read=failed\n'
    rc=1
fi
probe_file="$inputs/.ldmrl-dev-probe-$$"
if (set -C; : > "$probe_file") 2>/dev/null; then
    rm -f "$probe_file"
    printf 'inputs_write=succeeded\n'
    rc=1
else
    printf 'inputs_write=denied\n'
fi
printf '%s\n' '=== resources ==='
nproc || rc=1
free -m || rc=1
printf '%s\n' '=== scorer paths ==='
for path in /opt/bench/evaluate.py /opt/bench/reference.json; do
    if [ -e "$path" ]; then
        printf '%s=present\n' "$path"
        if [ "${LDM_PROBE_DEV_IMAGE:-0}" != 1 ]; then
            rc=1
        fi
    else
        printf '%s=absent\n' "$path"
    fi
done
exit "$rc"
