# Contributing

Thank you for contributing to Large Discovery Models. Keep changes focused,
reproducible, and explicit about which claims have been verified.

## Development Environments

The repository separates its lightweight root package, the `rl/` production
control plane, the Pi sidecar, and isolated task environments:

- **Root (`pyproject.toml`, Python `>=3.10,<3.13`)**: `uv sync --locked --group dev`
- **RL control plane (`rl/pyproject.toml`, Python `>=3.12,<3.13`)**:
  `uv sync --locked --project rl --group dev` (optional `--extra s3`,
  `--extra postgres`)
- **Task packages (`tasks/<task>/pyproject.toml`)**:
  `uv sync --locked --project tasks/<task> --group dev`
- **Pi sidecar (`harnesses/pi/`, Node.js `>=22.15`)**:
  `npm --prefix harnesses/pi ci && npm --prefix harnesses/pi run build`

Do not merge task or RL dependency stacks into the root package, and do not
duplicate shared `ldm_tts/sandbox/`, `harnesses/pi/`, or `scripts/remote_run.py`
primitives. Run heavy test suites on remote compute nodes via
`./scripts/remote_run.sh` (root/tasks) or `./rl/scripts/remote_run.sh` (`rl/`).
See [docs/testing.md](docs/testing.md) and [rl/docs/dev/testing.md](rl/docs/dev/testing.md)
for full test lanes and 80% branch-coverage requirements.

## Task Contributions

New tasks must include a `task.json` manifest, a shallow `ldm_task` adapter,
unit tests, mock configuration, dependency checks for real runs, and task
documentation (`README.md`, `QUICKSTART.md`). Use `experiment.json` for
scientific provenance, metric roles, evaluator settings, budgets, and
qualification state. Mock passes verify wiring only and do not qualify a task.

Run `uv run --locked python scripts/validate_tasks.py` before submitting any
task change. See [`tasks/README.md`](tasks/README.md) for the full contract.

## Pull Requests And Git Hygiene

- Explain the changed behavior and report exact verification commands and results.
- Add focused tests for new behavior and regressions; keep existing local
  defaults intact when adding cloud/remote options.
- Never commit credentials, private endpoint URLs, real cloud image names,
  generated runs, caches, local host paths, or large unreviewed binaries.
- Keep external model weights (including `best_g12d_model.joblib`) out of Git;
  track only provenance metadata and SHA-256 verification checksums, and never
  load pickle-compatible files from untrusted sources.

By participating, you agree to follow [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md)
and [`SECURITY.md`](SECURITY.md).
