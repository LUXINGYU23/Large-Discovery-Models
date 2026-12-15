# Cases and agent profiles

A case YAML identifies the task, candidate constraints, objective, evaluator and images. Its visible snapshot supplies the task, state and history to an episode; private snapshot content stays on the host. `src/ldm_rl/cases/` bundles 39 cases: `d609`, `dev_d085`, `dev_d313`, and 36 Discovery-Bench `final_human` tasks in `src/ldm_rl/cases/db36/` (indexed by `registry.yaml`). CLI commands accept either a YAML path or a case-insensitive bundled ID (for example `d609`, `d815`, or `d910`); legacy persisted `cases/db50/<id>/case.yaml` and `cases/db87/<id>/case.yaml` paths resolve transparently to `cases/db36/` when resuming existing groups or campaigns. To shorten a campaign, copy the case directory and set `campaign.rounds` (default 10 for D609/DB36, 20 for `dev_d085`); `campaign.leaves` controls leaf count.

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
For Discovery-Bench (`db36`) cases, both `LocalDockerScorer` and
`SandboxScorerRunner` honor per-case resource limits: `SandboxScorerRunner`
requests `max(profile, case)` for `threads` and `memory_gb` and drops root
scorer containers (such as DAFoam `s4`) to UID/GID `65534:65534` with readable
input mounts and writable output directories (`resources=None` cases such as
`d609` and `dev_d085` keep their exact profile defaults).
Use one scorer runner per run, since different machines can produce slightly
different numerical results. Private scoring receipts record the runner and
resolved image in `scorer`; group closure records it when supplied in its snapshot.

A `ScorerInfraError` indicates a sandbox creation, transfer, or unknown execution
state, not a scoring verdict. Group closure preserves completed measurements and
retries only candidates marked `infra_error` or `not_started` on re-entry.
An `unknown` result remains unresolved and is never automatically retried.
