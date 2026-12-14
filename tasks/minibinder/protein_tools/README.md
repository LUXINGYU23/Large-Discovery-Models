# Protein design tools

These tools extend the existing Minibinder Agent and Hub. They generate candidates;
they do not submit experimental batches or add affinity observations to the GP.
Research branches and Pure Agent use the same host bridge. Runtime still owns
formal `compute.score` and laboratory requests.

## Interfaces

| Agent tool | Purpose |
|---|---|
| `list_design_tools()` | Installed/enabled backends and the session's attempt budget |
| `design_binder(backend, length, count, seed, round, request_id)` | Target-conditioned backbone or joint structure/sequence generation |
| `design_sequence(backend, artifact_id, count, seed, round, request_id, temperature?, fixed_positions?)` | Sequence design on a session-owned backbone |
| `tool_status(request_id)` | Poll using the returned `id`, not the submitted label or job ID |
| `get_artifact(artifact_id)` | Sequence, backbone type, residue mapping and provenance |

`request_id` is an Agent-provided stable label. Prefix it with the branch role;
retry the same label and arguments after transport errors. Hub maps it to a
session-scoped request. The resulting `id` is used for status queries. Each output
attempt has its own result, so a batch can partially succeed.

Backends: `rfd3`, `pxdesign`, `boltzgen`, `rfdiffusion`, `genie3`,
`freebindcraft`, `proteina_complexa`, `proteinmpnn`, `solublempnn`, `solublecaliby`.
Being in this catalog does **not** imply that weights are installed or native
execution has passed. Only explicitly installed routes are advertised as installed.
See the [real validation record](../../../docs/reports/minibinder/protein-design-tools-integration.md).

## Install and register

Each backend runs in a separate Python environment. Pin the upstream source,
native dependencies and weights. Do not place commands, Python code, local paths
or credentials in Agent tool arguments. An operator-owned profile defines them:

```json
{
  "backend": "proteinmpnn",
  "target": "the-configured-task-id",
  "target_pdb": "/absolute/target.pdb",
  "target_chain": "A",
  "python": "/absolute/proteinmpnn/bin/python",
  "source_root": "/absolute/ProteinMPNN",
  "gpu_pool": [2, 3],
  "cpu_threads": 2,
  "timeout_s": 3600,
  "version": "upstream-commit-and-protocol-version",
  "assets": {
    "checkpoint": "/absolute/vanilla/v_48_020.pt",
    "ca_checkpoint": "/absolute/ca/v_48_020.pt"
  },
  "parameters": {}
}
```

Validate before changing routes; this checks installed paths and records hashes:

```bash
python -m tasks.minibinder.protein_tools /absolute/profile.json \
  --manifest /absolute/installed-manifest.json
export LDM_HUB_TOKEN_FILE=/absolute/hub-token
python -m tasks.minibinder.protein_tools /absolute/profile.json \
  --manifest /absolute/installed-manifest.json --hub-url http://127.0.0.1:52412
```

Profiles require `checkpoint`, plus `inverse_checkpoint` and `molecules` for
BoltzGen; `model_config` for Genie3; `autoencoder` for Complexa. FreeBindCraft
instead declares `advanced_config`, `filters` and `parameters.af_params_dir`.
PXDesign additionally needs `parameters.ccd_dir`. Native protocols are implemented
in `worker.py` and `advanced.py`; unsupported installed environments must pass
a real one-output check before use in a campaign.

The route is `design.binder.<backend>` or `design.sequence.<backend>`, with provider
`local.protein_design`. Reapply after modifying profiles, assets or protocol versions.
Use disjoint GPU sets from resident folding workers; the existing design GPU lock
does not coordinate resident ESMFold processes. No worker changes global drivers.

## Enable a session

Add the following arguments to the existing research or Pure Agent runner config:

```yaml
args:
  protein-design-backends: [boltzgen, rfd3, rfdiffusion, pxdesign, genie3, proteina_complexa, proteinmpnn, solublempnn, solublecaliby]
  protein-design-budget: 64
```

`hub-url` must be explicit. The budget is a **session total of admitted output
attempts**, including failed attempts and physical cache hits. An idempotent
request retry does not charge twice. Polling and artifact reads do not spend this
budget. Hub still enforces existing ipSAE and laboratory budgets separately.
Neither enabled backends nor this budget may silently change when resuming.

Use a new session when adding tools to a previously pinned Harness manifest.
The same config reaches Pure Agent and the persistent research main/branch sessions.
The main Agent's formal computation decision is not bypassed by generator tools.

The provided `config/minibinder/research_protein_tools.yaml` uses the existing runner:

```bash
python -m ldm_tts.cli.runner config/minibinder/research_protein_tools.yaml \
  --set args.hub-url=http://127.0.0.1:52412 \
  --set args.target-construct=the-configured-task-id \
  --set args.agent-profile=/absolute/research-profile.json \
  --set args.candidates=/absolute/initial-candidates.json \
  --set args.features=/absolute/sequence-features.json \
  --set args.out-dir=/absolute/new-session
```

For a full campaign, that Hub must also have the task's existing scoring and assay
routes. The integration-check Hub deliberately has no laboratory routes; it cannot
be mistaken for a complete six-round campaign service.

## Artifacts and candidate admission

- Binder length is 40–100 residues; only the 20 standard amino acids are accepted.
- Target and binder are normalized to chains A/B with one-based residue mappings.
  Generated structures must preserve the task target sequence.
- RFD3/PXDesign/RFdiffusion are backbone sources. A backbone has no fabricated
  mature sequence; follow with a sequence designer.
- Genie3's current native output is a **Cα trace**. Only ProteinMPNN's CA checkpoint
  accepts it here. It is not a full-atom structure and cannot be passed to Caliby
  or SolubleMPNN. Folding/scoring the resulting sequence is a separate operation.
- ProteinMPNN/SolubleMPNN hold the target fixed. `fixed_positions` are one-based
  binder residues and require a parent with a sequence. Sequence redesign does
  not claim that old sidechains fit the new sequence.
- BoltzGen currently runs native generation plus inverse folding; this is not
  its complete downstream screening pipeline. Complexa's adapter requests native
  single-pass generation, not AF2 reward-guided optimization.
- FreeBindCraft only accepts outputs that pass the configured native filters.
  No accepted design within the attempt limit is a failed attempt, not permission
  to promote a rejected structure.

Candidate `artifact_refs` may contain `design:<id>` for an exact generated sequence
or `design-parent:<id>` for a declared parent. Host validation checks ownership and
sequence equality. Modified sequences must not claim the parent structure as their
own. Ordinary literature references remain separate evidence.

Hub persists the request, job, seed, parent, model/protocol version, artifact, native
log and physical execution. Its tool page displays design metadata. Design results
are not ipSAE observations, measured Kd values, or implicit GP training labels.

## Validation commands

```bash
python -m pytest tests/test_minibinder_protein_tools.py tests/test_hub_tool_requests.py
python -m tasks.minibinder.protein_tools.agent_acceptance \
  --profile /absolute/research-profile.json --hub-url http://127.0.0.1:52412 \
  --target the-configured-task-id --out-dir /absolute/new-check \
  --session-id protein-design-check
```

The second command uses the real configured LLM and native design workers, four
proposal branches and one candidate per branch. It incurs tool/model cost, but
does not request laboratory measurements. It is an interface acceptance check,
not a six-round experiment or a claim of binding success.
