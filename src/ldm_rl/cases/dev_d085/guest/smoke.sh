#!/bin/sh
set -eu
python -c 'import numpy, scipy'
/bin/bash -c 'array=(one two); test "${array[1]}" = two'
printf '%s\n' ldmrl-dev-guest-ok > /workspace/research/proof.txt
