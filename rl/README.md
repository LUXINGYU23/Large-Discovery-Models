# LDM reinforcement learning

This directory contains the LDM post-training framework: teacher tree search,
episode sampling, trajectory export, and rewards. It uses `ldm_tts` and the Pi
harness in the parent LDM repository; both are taken from the same commit.

- `src/ldm_rl/`: cases, profiles, episodes, proxy, snapshots, TTS and rewards.
- `tests/`: framework tests; `scripts/`: remote execution and image builds.
- `docs/DELIVERY.md`: dependencies, operational commands and current limitations.

## Quick start

Use Python 3.12 and install the dependencies in `pyproject.toml` plus the
Discovery Suite. From this directory, make both the parent repository and
`src/` available on `PYTHONPATH`, then run `python -m ldm_rl.cli --help`.
For the provided d085 environment, build the sidecar with
`scripts/build_sidecar_image.sh`; its image tag is `ldm-pi-harness:ldmrl-`
followed by the first eight characters of the repository commit. See
[delivery](docs/DELIVERY.md) for the guest, agent images and pipeline commands.

## Tests on H20

Commit changes first: the runner archives the entire repository at `HEAD`,
ignores uncommitted changes, and runs commands from `rl/` in a separate H20
snapshot. It prints the commit and actual remote exit code.

```sh
scripts/remote_run.sh --threads 4 -- python -m pytest -q
scripts/remote_run.sh --threads 4 --timeout 5400 -- bash scripts/smoke_clean.sh
scripts/remote_run.sh --no-venv -- bash -c 'cd ../harnesses/pi && npm ci && npm test'
```

`--worktree /path/to/worktree` selects another worktree of this repository.
The runner uses the shared H20 Python 3.12 environment and Discovery Suite
cache identified by `scripts/remote_deps.env`. If that cache is absent, provide
a local Discovery Suite checkout with `--ds-path /path/to/discovery-suite` or
`LDMRL_DS_PATH`; it is uploaded to the H20 cache. `--no-venv` skips Python
setup. H20 connection settings are read from `~/.config/swarm-ldm/h20_conn.json`.
The runner retains recent snapshots and limits CPU threads; GPU is disabled.
