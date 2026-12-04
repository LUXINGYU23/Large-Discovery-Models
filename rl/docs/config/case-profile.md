# Cases and agent profiles

A case YAML identifies the task, candidate constraints, objective, evaluator and images. Its visible snapshot supplies the task, state and history to an episode; private snapshot content stays on the host. See the existing case files in `src/ldm_rl/cases/` for complete examples.

The shared profile in `src/ldm_rl/profile/v1/` is version `v1.2`. `profile.yaml` identifies the pinned Pi version, tools, instructions, skills and first-message template; `limits.wall_time_sec`, `nudge.max`, `compaction` and `network` control execution. The referenced Markdown, settings and skills are part of the profile. Model context window, output limit and thinking level have moved to the selected provider's model entry in `providers.yaml`; select it using a provider/model reference. See [provider configuration](providers.md).
