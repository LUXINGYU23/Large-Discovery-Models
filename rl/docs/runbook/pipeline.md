# Pipeline runbook

Prepare a provider configuration and a deployment file, start the gateway with `python -m ldm_rl.gateway --deploy deploy.yaml`, and build the agent, scorer and sidecar images required by the case. The deployment's gateway URL must be reachable from the containers.

For a TTS run, use:

```sh
python -m ldm_rl.cli pipeline --deploy deploy.yaml --cases path/to/case.yaml \
  --sampling tts --teacher provider/model --student provider/model --run-id example \
  --m 4 --reward all --through-stage reward
python -m ldm_rl.cli rewards collect --deploy deploy.yaml --run-id example
```

The pipeline runs the campaign, exports its four tables and eligible snapshots, samples paths across snapshot groups, and closes and rewards each ready group. To run training, provide `--train-cmd` and include the `train` stage. The command receives `LDM_RL_DATA_ROOT`, `LDM_RL_RUN_ID`, `LDM_RL_REWARDS`, `LDM_RL_EPISODES` and `LDM_RL_SNAPSHOTS` after the group completeness check.

To resume, repeat the command or select the required inclusive stage range with `--from-stage` and `--through-stage`. Completed episode records are reused. Infrastructure failures `env_error`, `provider_error` and `throttled` receive one delayed retry; `prompt_too_long` does not. An all-infrastructure group has no rewards. An unresolved evaluator receipt needs investigation before closure can complete.

Stop schedulers before rebuilding shared state. For a lost index, run `index rebuild --run-id example`; export snapshots with `index export --table snapshots --output snapshots.jsonl`. For a lost queue, use `queue rebuild --run-id example`. Preserve campaign records, episode records, group plans and receipts when cleaning temporary data. Multiple local schedulers can share the queue and data root; leases and heartbeats recover abandoned work. Cross-machine workers are not implemented; they require shared storage, a shared database and a reachable gateway.
