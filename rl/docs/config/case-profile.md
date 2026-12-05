# Cases and agent profiles

A case YAML identifies the task, candidate constraints, objective, evaluator and images. Its visible snapshot supplies the task, state and history to an episode; private snapshot content stays on the host. See the existing case files in `src/ldm_rl/cases/` for complete examples. To shorten a campaign, copy the case and set `campaign.rounds` (the default is 20); `campaign.leaves` controls leaf count.

The shared profile in `src/ldm_rl/profile/v1/` is version `v1.2`. `profile.yaml` identifies the pinned Pi version, tools, instructions, skills and first-message template; `limits.wall_time_sec`, `nudge.max`, `compaction` and `network` control execution. The referenced Markdown, settings and skills are part of the profile. Model context window, output limit and thinking level have moved to the selected provider's model entry in `providers.yaml`; select it using a provider/model reference. See [provider configuration](providers.md).

`--profile` applies to episodes only. Episodes use that profile's compaction
settings but always configure `network_mode = "allowlist"` with the allowed
hosts supplied by the runtime; `network: none` in the profile does not change
this. TTS uses the shared profile and takes compaction from its `settings.json`,
not the custom episode profile; its sidecar uses Docker `--network=none`.
The guest's network configuration is separate from the sidecar's Docker network.
