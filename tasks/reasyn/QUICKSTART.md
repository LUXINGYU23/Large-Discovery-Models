# Quick Start

LDM Harness defaults to **MainHistoryForks 1+3**. Use
`--harness-research-strategy-config` with `config/research_strategies/` to
select another strategy; see the
[shared tree guide](../../docs/research-search-architecture.md).

See [README.md](README.md) for the scientific adaptation, prerequisites, and
aggregation contracts.

```bash
uv sync --project tasks/reasyn --group dev
tasks/reasyn/.venv/bin/python scripts/run_ldm_tts.py config/reasyn/mock.yaml
tasks/reasyn/.venv/bin/python scripts/run_ldm_tts.py config/reasyn/mock_tdc.yaml
tasks/reasyn/.venv/bin/python -m pytest tasks/reasyn/tests -q
```

Mock outputs are synthetic. Real runs require frozen AR/EB checkpoints,
converted chemistry indices, target files, and `--extra chemistry`
(`uv sync --project tasks/reasyn --group dev --extra chemistry`). Set
`REASYN_ROOT`, `REASYN_PYTHON`, and `LLM_BASE_URL` / `LLM_MODEL_NAME` /
`LLM_API_KEY`:

```bash
tasks/reasyn/.venv/bin/python tasks/reasyn/scripts/prepare_official_data.py --upstream-root "$REASYN_ROOT"
tasks/reasyn/.venv/bin/python scripts/check_task_dependencies.py config/reasyn/reconstruction_tiny.yaml
tasks/reasyn/.venv/bin/python scripts/run_ldm_tts.py config/reasyn/reconstruction_tiny.yaml
```

Persistent Harness runs support default local Linux Docker + `/dev/kvm` +
Gondolin (`docker build -f harnesses/pi/Dockerfile.pinned -t ldm-pi-harness:latest harnesses/pi`)
or unified cloud/remote sandboxes via `--harness-runtime-config` / YAML
`sandbox:` / `LDM_HARNESS_RUNTIME_CONFIG` (bare Node.js `>=22.15` sidecar; see
[`docs/cloud-sandbox.md`](../../docs/cloud-sandbox.md)):

```bash
tasks/reasyn/.venv/bin/python scripts/run_ldm_tts.py config/reasyn/tdc_ldm_harness_tiny.yaml
tasks/reasyn/.venv/bin/python scripts/run_ldm_tts.py config/reasyn/tdc_ldm_harness_compiled_tiny.yaml
# Set REASYN_RUNS_ROOT and REASYN_BO_TARGETS first; see README for pool semantics.
tasks/reasyn/.venv/bin/python scripts/run_pilot_evaluation.py config/pilot_evaluation/reasyn.yaml --dry-run
```

Resume with the original arguments plus `--resume-from RUN_DIRECTORY`. A real
end-to-end seed/campaign remains required before scientific qualification can
advance beyond `draft`.
