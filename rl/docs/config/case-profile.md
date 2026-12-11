# Cases and agent profiles

A case YAML identifies the task, candidate constraints, objective, evaluator and images. Its visible snapshot supplies the task, state and history to an episode; private snapshot content stays on the host. See the existing case files in `src/ldm_rl/cases/` for complete examples. To shorten a campaign, copy the case and set `campaign.rounds` (the default is 20); `campaign.leaves` controls leaf count.

The shared profile in `src/ldm_rl/profile/v1/` is version `v1.2`. `profile.yaml` identifies the pinned Pi version, tools, instructions, skills and first-message template; `limits.wall_time_sec`, `nudge.max`, `compaction` and `network` control execution. The referenced Markdown, settings and skills are part of the profile. Model context window, output limit and thinking level have moved to the selected provider's model entry in `providers.yaml`; select it using a provider/model reference. See [provider configuration](providers.md).

`--profile` applies to episodes only. Episodes use that profile's compaction
settings but always configure `network_mode = "allowlist"` with the allowed
hosts supplied by the runtime; `network: none` in the profile does not change
this. TTS uses the shared profile and takes compaction from its `settings.json`,
not the custom episode profile; its sidecar uses Docker `--network=none`.
The guest's network configuration is separate from the sidecar's Docker network.

Scoring defaults to the `local_docker` runner. An execution may select the
`sandbox` runner and a sandbox profile; `sandbox.scorer_profile` takes priority
over the execution profile. Provider image mappings apply to the scorer image.
Use one scorer runner per run, since different machines can produce slightly
different numerical results. Private scoring receipts record the runner and
resolved image in `scorer`; group closure records it when supplied in its snapshot.

A `ScorerInfraError` indicates a sandbox creation, transfer, or unknown execution
state, not a scoring verdict. Group closure preserves completed measurements and
retries only candidates marked `infra_error` or `not_started` on re-entry.
An `unknown` result remains unresolved and is never automatically retried.
