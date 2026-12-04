# ldm-rl

LDM post-training: episode environment (Harbor + Pi), TTS teacher sampling, trajectory rewards.

Layout (see the plan §9.4): `src/ldm_rl/{cases,profile,episode,proxy,snapshot,tts,reward,testing,tools}`, `tests/`, `scripts/`.

Tests never run on the control machine; use `scripts/remote_run.sh` (compute node).

## Running tests

Commit your changes, then run `scripts/remote_run.sh` to test the committed HEAD on H20.
Uncommitted changes are ignored. Each invocation creates a separate snapshot; the three
most recent snapshots per slot are retained, along with any still running. Use
`--slot NAME`, `--threads N` (1–8, default 4), and `--timeout SECONDS` as needed:

```sh
scripts/remote_run.sh -- python -m pytest -q tests/test_smoke_env.py
scripts/remote_run.sh -- node --experimental-strip-types --test tests/example.test.ts
scripts/remote_run.sh --worktree /path/to/sidecar --no-venv -- bash -c 'npm ci && npm test'
```

The Python environment is shared at `cache/venv-py312` under the remote project root
and synced to the snapshot's `pyproject.toml`; `--no-venv` skips this step. npm's
download cache is `cache/npm`. For Node dependencies, install packages
on H20 into a versioned directory under `cache/node/` (for example
`cache/node/pi-0.85.1`) and use its absolute paths from the command or test; snapshots
are separate from this cache. Set `LDMRL_REMOTE=h20` to select H20 (the default);
H100 configuration is pending.
