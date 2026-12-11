# Pipeline runbook

Prepare a provider configuration and a deployment file, start the gateway with `python -m ldm_rl.gateway --deploy deploy.yaml`, and build the agent, scorer and sidecar images required by the case. The deployment's gateway URL must be reachable from the containers. On a single host, use the bridge gateway address as described in [deployment configuration](../config/deploy.md). Install the normalizer in every fresh code snapshot: `(cd tools/pi_normalize && npm ci)` from `rl/`.

For a TTS run, use:

```sh
python -m ldm_rl.cli pipeline --deploy deploy.yaml --cases path/to/case.yaml \
  --sampling tts --teacher provider/model --student provider/model --run-id example \
  --m 4 --reward all --through-stage reward
python -m ldm_rl.cli rewards collect --deploy deploy.yaml --run-id example
```

For a separate group, first add the provider and model to the configuration referenced by the deployment, restart the gateway to load it, and choose an existing snapshot ID from the index. For example, with an eligible `dev_d085/example/r1` snapshot and the deployment and case paths used above:

```sh
python -m ldm_rl.cli sample --deploy deploy.yaml --case path/to/case.yaml \
  --run-id example --snapshot dev_d085/example/r1 --group-id g1 --m 4 \
  --model-ref provider/model
python -m ldm_rl.cli close --deploy deploy.yaml --case path/to/case.yaml \
  --run-id example --snapshot dev_d085/example/r1 --group-id g1
for kind in qei_single qei_marginal measured; do
  python -m ldm_rl.cli reward --deploy deploy.yaml --case path/to/case.yaml \
    --run-id example --snapshot dev_d085/example/r1 --group-id g1 --type "$kind"
done
```

The provider configuration describes required fields and authentication; use the [onboarding guide](../providers/onboarding.md) to verify a new model. Use a run and group ID appropriate for the deployment and keep the gateway available throughout sampling. The sample command plans and executes the paths; group closure and rewards are separate operations unless run through the pipeline.

The pipeline runs the campaign, exports its four tables and eligible snapshots, samples paths across snapshot groups, and closes and rewards each ready group. To run training, provide `--train-cmd` and include the `train` stage. The command receives `LDM_RL_DATA_ROOT`, `LDM_RL_RUN_ID`, `LDM_RL_REWARDS`, `LDM_RL_EPISODES` and `LDM_RL_SNAPSHOTS` after the group completeness check. `LDM_RL_SNAPSHOTS` is a JSON mapping of case IDs to lists of snapshot IDs, e.g. `{"dev_d085": ["dev_d085/example/r1"]}`.

To resume, repeat the command or select the required inclusive stage range with `--from-stage` and `--through-stage`. Completed episode records are reused. Infrastructure failures `env_error`, `provider_error` and `throttled` receive one delayed retry; `prompt_too_long` does not. An all-infrastructure group has no rewards. An unresolved evaluator receipt needs investigation before closure can complete.

If a process is killed, its lease eventually expires and rerunning can recover it. A task already marked failed (for example because the normalizer dependency is missing) is different: fix the dependency, stop schedulers, run `python -m ldm_rl.cli queue rebuild --deploy deploy.yaml --run-id example`, then rerun the pipeline.

Stop schedulers before rebuilding shared state. For a lost index, run `python -m ldm_rl.cli index rebuild --deploy deploy.yaml --run-id example`; export snapshots with `python -m ldm_rl.cli index export --deploy deploy.yaml --table snapshots --output snapshots.jsonl`. For a lost queue, use `python -m ldm_rl.cli queue rebuild --deploy deploy.yaml --run-id example`. Preserve campaign records, episode records, group plans and receipts when cleaning temporary data. Multiple local schedulers can share the queue and data root; leases and heartbeats recover abandoned work. Cross-machine workers are not implemented; they require shared storage, a shared database and a reachable gateway.

## Preparation and artifacts

The framework uses Python 3.12, the dependencies in `rl/pyproject.toml`, the parent repository's `ldm_tts`, Node.js `>=22.15` (for `tools/pi_normalize` and bare-process sidecars), Discovery Suite (for `discovery_suite`-backed cases such as `dev_d085`), and the case's scorer and agent images. Local execution uses Docker/Harbor, the pinned Pi sidecar image, and a Gondolin guest cache (see the [sidecar runbook](sidecar.md)); cloud execution runs the sidecar as a controller process with remote task sandboxes (see the [cloud runbook](cloud.md)). For `dev_d085` the scorer image comes from the Discovery Bench environment and the agent image uses it as its base. The checked-in `dev_d313` case does not yet supply a complete image and guest build workflow. Keep provider keys in files read by the gateway, not in container environments or records.

The [clean smoke](../../README.md#start-with-a-fake-model) uses a disposable data root, a scripted fake provider and no real model calls. In a deployment, keep the campaign, snapshots, episode records, group plans, evaluator receipts and per-group rewards. Derived calls and collected rewards can be rebuilt from those sources. Do not change a run's model or configuration under the same run ID. r0 without an incumbent cannot provide measured attribution. The training stage invokes a command supplied by the training side; training implementation and its own resume behavior are outside this framework.

For data consumption, including visibility and student capture identifiers, see the [training contract](../data/contracts.md). High-concurrency load testing remains to be done.
