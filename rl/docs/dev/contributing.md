# Contributing

Work in a branch or isolated worktree, keep changes focused, and describe the observable behavior and validation in the commit or review. Do not commit keys, generated runs, local configuration, caches or credentials. Configuration examples contain placeholders; gateway processes read actual keys from files.

Test at the smallest useful layer first: unit tests for changes in isolation, protocol replay for provider and normalization changes, then the fake-model pipeline for integration. Use the [testing guide](testing.md) for the remote runner and the pinned Pi dependencies. Changes to the harness or provider behavior also require the relevant request comparisons and onboarding checks. Record the commit, environment and actual result; replay is not evidence of behavior at a live provider.

Keep interfaces and serialized data compatible where possible; document intentional contract changes and migrations in the [training contract](../data/contracts.md). Prefer existing Pi provider and parsing components over duplicate protocol implementations. Add validation for concrete supported contracts and failure modes rather than speculative integrity layers. Review resource limits and cleanup when running shared infrastructure. See [extending](extending.md).
