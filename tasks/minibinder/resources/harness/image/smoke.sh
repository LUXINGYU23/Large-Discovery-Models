#!/bin/sh
set -eu
python3 -c 'import json; assert len(json.loads("[1,2]")) == 2'
printf 'minibinder_guest_ok\n' > /workspace/research/proof.txt
