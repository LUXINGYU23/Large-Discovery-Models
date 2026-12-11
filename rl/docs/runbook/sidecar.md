# Pi sidecar runbook

The sidecar runs Pi either inside a Docker container with a local Gondolin guest
(default local mode) or as a bare Node.js process (`transport: process`) paired
with remote task sandboxes (protocol `0.5.0`; see [cloud runbook](cloud.md)).
The host authorizes each provider call and records the exchange. In local
Gondolin mode, the guest image must already be present in the configured cache.

## Build

From the repository root, invoke the remote build wrapper to build the pinned
sidecar image on a remote Docker host (default target `h20-rl`) from the shared
root `harnesses/pi/Dockerfile.pinned`:

```sh
rl/scripts/build_sidecar_image.sh
```

The wrapper delegates via `rl/scripts/remote_run.sh` (using a `dc-`-prefixed
slot) and builds `harnesses/pi/Dockerfile.pinned` directly—there is no
duplicate sidecar Dockerfile under `rl/`. The image is named
`ldm-pi-harness:ldmrl-<eight-character commit>`. The build checks that the
installed Pi coding agent is version 0.85.1. Build the `dev_d085` guest on a
remote Docker/KVM host using the repository's remote runner:

```sh
rl/scripts/remote_run.sh --slot dc-sidecar --threads 4 --timeout 3600 -- bash -c 'cd ../harnesses/pi && npm ci --no-audit --no-fund && cd ../../rl && bash scripts/build_guest.sh'
```

`GONDOLIN_CACHE_DIR` selects the guest cache (defaulting to
`${XDG_CACHE_HOME:-$HOME/.cache}/ldm-rl/gondolin` in `rl/scripts/build_guest.sh`).
For another task, use the Pi task guest builder with that task's recipe and
configure the resulting image and cache in the deployment.

## Initialize and provider routing

Protocol `0.5.0` extends the sidecar JSONL protocol with optional remote tool
execution while continuing to accept `0.4.0` frames when `toolBackend` is
omitted or `"gondolin"`. Because the `0.5.0` sidecar announces `"0.5.0"` in its
initial `ready` frame, a `0.5.0` sidecar image must be paired with the `0.5.0`
Python client; the `0.5.0` Python client remains backward-compatible with older
`0.4.0` sidecar images when `toolBackend` is `"gondolin"`. The `initialize`
frame adds two optional fields:

- `toolBackend`: `"gondolin"` (default, matching `0.4.0`) or `"remote"`.
- `remoteEnvironment`: optional object describing the remote sandbox environment
  (`provider`, `image`, `layout`), persisted in `manifest.json` and pinned in
  the initialization identity. RL callers normalize `layout` through
  `ldm_rl.sandbox.config.resolve_layout` so initial probes and cached
  `sandbox_env.json` resumes produce identical initialization digests.

When `toolBackend` is `"remote"`, `guestRuntime` must be omitted,
`alignment.builtinTools` must specify a subset of `read`, `bash`, `edit`, and
`write`, and `solPi` is rejected (RL campaigns also keep `toolExtensions`,
`mcpServers`, and `context7Enabled` disabled). Tool execution, workspace sync,
and submission artifact reads then run over bidirectional `tool_exec_request` /
`tool_exec_response` frames (`op` in `open`, `exec`, `read_file`, `write_file`,
`mkdir`, `access`, `stat`, `put_resource`, `sync`, `release`, and control op
`cancel`) with a 32 MiB per-frame payload cap. Overflow bash output (>50 KiB)
written to a sidecar temporary file is relocated via `write_file` to
`/tmp/<basename>` inside the remote sandbox and removed from the sidecar host.
Non-replay turns execute `open -> turn -> sync -> turn_committed.json -> release`,
recording `{sandbox_id, synced, sync?, error?}` in `tool_backend.json`; failed
syncs block commit and skip `release` so the remote sandbox remains available
for recovery resync (`sync` with `resumeSandboxId`), while replayed turns issue
zero tool RPCs. Infrastructure failures during `open` or `sync` report
`error.code = infra_error`.

The initialize frame's `api` names a Pi API. `wireApi: "responses"` is the
legacy alias for `openai-responses`; if both are sent they must agree. An
optional `piModel` supplies `reasoning`, `compat`, `thinkingLevelMap`, `input`,
`contextWindow`, and `maxTokens`. The sidecar supplies the model identity and
zero cost. The `piModel.contextWindow` value takes precedence over
`alignment.contextWindow`. Without `piModel` the existing model defaults apply.

`baseUrl` identifies the provider or gateway route. `providerRequestBody` is
allowed only for Responses and applies to ordinary Responses requests; leave it
absent when a gateway route sets the output cap. Empty overrides leave request
bytes unchanged. Set `alignment.gateway` to `true` to forward the recorded
request ID in `x-ldm-request-id` and give the sidecar a placeholder API key.
The gateway holds the actual provider key. Other initialization fields and
turn authorization are described in [the sidecar README](../../../harnesses/pi/README.md).

## Upgrading Pi

Update the pinned Pi dependencies together and update the Dockerfile's version
assertion. Rebuild the image and task guest, run the sidecar and Python harness
tests, and rerun diff A–E for every supported API using the provider fixtures.
Check the resulting requests, tool results, submission validation, compaction,
and continuation behavior before using the new image for sampling. Provider
reasoning replay (diff F) must also be checked for each teacher model.
