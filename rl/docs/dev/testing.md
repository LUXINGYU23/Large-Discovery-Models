# Testing with scripted models and replay

For repository-wide test lanes and contribution rules, see [docs/testing.md](../../../docs/testing.md) and [CONTRIBUTING.md](../../../CONTRIBUTING.md). Run RL tests on a configured remote target from the repository root. The runner archives **committed HEAD**; commit changes before running it. It prints `HEAD=<sha>` and `REMOTE_RC=<rc>` and exits with the remote exit code. Limit shared-host runs to four threads and avoid GPU use:

```sh
rl/scripts/remote_run.sh --slot dc-fake --threads 4 --timeout 1800 -- bash -c 'cd ../harnesses/pi && npm ci && cd ../../rl && python -m pytest -q tests/test_fake_model.py tests/test_fake_upstream.py'
```

The Pi integration tests use the pinned `@earendil-works/pi-ai` 0.85.1 dependency from `harnesses/pi/node_modules` to parse streamed responses. Running the full `rl/tests/` suite in a fresh snapshot also requires building `harnesses/pi` (`npm --prefix ../harnesses/pi run build`), installing `rl/tools/pi_normalize` (`npm --prefix tools/pi_normalize ci --no-audit --no-fund`), and supplying `discovery_suite` via `extra_pythonpath` (see [docs/testing.md](../../../docs/testing.md)).

## Remote execution targets

`rl/scripts/remote_run.sh` is a thin wrapper delegating to the repository's unified root runner `scripts/remote_run.sh` (`scripts/remote_run.py`); there is no separate `rl/scripts/remote_run.py`. By default the wrapper injects `--remote h20-rl` (when neither `--remote` nor `LDM_REMOTE` is set), `--project rl`, and `--workdir rl`. Configure remote targets in a local JSON or YAML file outside Git (see [remote.example.yaml](../../config/remote.example.yaml) and [docs/cloud-sandbox.md](../../../docs/cloud-sandbox.md); keep real target files untracked and secret-free):

- `--remote NAME` selects a target name (precedence: `--remote` > `LDM_REMOTE` >
  config `default`; `rl/scripts/remote_run.sh` defaults to `h20-rl` if neither
  `--remote` nor `LDM_REMOTE` is provided).
- `--remote-config PATH` sets the config file path (precedence:
  `--remote-config` > `LDM_REMOTE_CONFIG` > `~/.config/ldm/remote.yaml`). A
  config file is required.
- `--project REL` and `--workdir REL` select the `uv` project and working
  directory inside the archived snapshot (both default to `rl` via
  `rl/scripts/remote_run.sh`). The runner always exports `LDM_RL_COMMIT`
  (alongside `LDM_PILOT_EVALUATION_COMMIT`) and puts `<snapshot>`,
  `<snapshot>/<project>/src` (when present), and any target `extra_pythonpath`
  entries on `PYTHONPATH`.
- `--extra NAME` (repeatable) passes optional `uv` extras during `uv sync`
  (for example `--extra s3` to install `[s3]` and run
  `tests/test_storage_s3_config.py`).

Two drivers are supported:

- **`ssh`**: runs the archived `HEAD` snapshot over SSH using `conn_file`,
  `relays` + `inner`, or a direct `host`, with configurable `work_root`, `uv_bin`,
  `python`, `venv_name` (creating `${venv_name}--rl` under `${work_root}/cache`
  for `--project rl`), `extra_pythonpath` (optional list of read-only paths
  such as a Discovery Suite cache), `cuda_visible_devices` (defaults to `""`;
  set to `null` to allow GPU access), and `nice` (defaults to `10`).
- **`delta_sandbox`**: runs the archived `HEAD` snapshot inside an ephemeral cloud
  sandbox through `delta-cli` (`sandbox create`, `working-directory`, `write`,
  `run-bg --wait --cancel-on-timeout --format json`, optional `read` for full logs,
  and `sandbox kill` on normal exit, failure, timeout, or interrupt in synchronous mode),
  with optional `workdir_subdir` (overridable via `--workdir`), `setup_cmd`,
  and `env`. Unknown or incomplete execution states are always reported as
  non-zero exit codes.

Example invocation against a configured cloud CPU sandbox:

```sh
rl/scripts/remote_run.sh --remote delta-cpu --remote-config /path/to/remote.yaml --no-venv --timeout 300 -- python3 -m pytest -q tests/test_remote_run.py
```

For long-lived control sandboxes, set `max_life` in minutes in the target or pass
`--max-life MINUTES` to override it. The runner exports the sandbox ID as
`OPENSANDBOX_ID` before applying `env`. Set `sandbox_id_env` to another valid
environment variable name, or to `null` / `""` to disable injection. An entry
in `env` with the same name can override or unset it.

Use detached execution to leave a command and sandbox running after the launcher
exits. Save the printed `SANDBOX_ID` and `EXEC_ID` for reconnection:

```sh
rl/scripts/remote_run.sh --remote delta-cpu --remote-config /path/to/remote.yaml --max-life 1200 --detach --no-venv --timeout 72000 -- bash run-control.sh
rl/scripts/remote_run.sh --remote delta-cpu --remote-config /path/to/remote.yaml --attach SANDBOX_ID --exec-id EXEC_ID
rl/scripts/remote_run.sh --remote delta-cpu --remote-config /path/to/remote.yaml --stop SANDBOX_ID
```

`--attach SANDBOX_ID:EXEC_ID` is equivalent; an execution ID is required.
Attach streams output and reports the confirmed command exit code as `REMOTE_RC`;
an incomplete stream reports a nonzero result. Attach leaves the sandbox running
unless `--kill-on-finish` is supplied and the stream confirms the command has finished
with an exit code. An interrupted or incomplete stream leaves it running. Stop destroys
it, including when the command is still running. These options and `--max-life` apply
only to Delta targets.

**Capability boundaries**: cloud sandboxes without a Docker daemon or `/dev/kvm`
are well suited to pure Python unit tests and GPU training or inference runs. Tests
that require Harbor containers (Docker daemon) or Gondolin/TTS guests (`/dev/kvm`)
must continue to run on SSH hosts that provide Docker and KVM.

**Artifact persistence**: with `shared_workspace: false`, a synchronous Delta run
destroys the sandbox when the command finishes and its local filesystem is lost.
Detached sandboxes retain their local filesystem until stopped or expired.
For runs that produce checkpoints or other artifacts to keep, upload them to
external storage before the command exits, or set `shared_workspace: true` and
write outputs under `/workspace/{user_id}`.

## Scripted servers

The original Responses server is still available:

```sh
python -m ldm_rl.testing.fake_model --listen 127.0.0.1:9000 --script src/ldm_rl/testing/scripts/tool_then_text.yaml --record-dir /tmp/fake-requests
```

For any supported API, use the same script with the protocol-native upstream:

```sh
python -m ldm_rl.testing.fake_upstream --api anthropic-messages --listen 127.0.0.1:9000 --script src/ldm_rl/testing/scripts/tool_then_text.yaml --record-dir /tmp/upstream-requests
```

`--api` accepts `openai-responses`, `openai-completions`, `anthropic-messages`,
and `google-generative-ai`. Configure the client with the protocol's usual base
URL prefix (`/v1`, none, or `/v1beta` respectively). Responses and Chat use
`/v1`; Anthropic's client adds `/v1/messages`; Google's client appends its
model path to `/v1beta`. The server accepts arbitrary route prefixes. Requests
are numbered in arrival order; `.request.bin` stores the exact body and the
adjacent `.request.json` stores method, path including query, and headers. These
records can contain credentials: use placeholder keys and protect the directory.

A script has `turns` and optional `compaction`. Each turn can contain `text`,
`reasoning` (a string or a mapping with `summary` and/or `text`),
`function_calls` (each has `name` and `arguments`, an object or JSON string),
`usage` (`input`, `output`, `reasoning`, `cached`), `status: incomplete`,
`delay`, or `error` (`http_500`, `disconnect`, `context_overflow`,
`unauthorized`). Normal turns advance independently by route; compaction uses
its own response without advancing. A `routes` mapping selects route-specific
scripts, optionally with `default` as fallback. The checked-in script shows a
tool call followed by text.

## Fault injection

Pass `--faults faults.yaml` and optionally `--seed 0`. Sequence numbers are
one-based incoming HTTP requests, including failed attempts. Injected failures
at request start for 429, 5xx and reset occur before consuming a scripted turn, so a retry receives the same turn. A stream interruption occurs after the cursor advances, so the retry receives the next turn:

```yaml
first_byte_delay: 0.1
stream_delay: 0.05
http_429: {sequences: [1], retry_after: 2}
http_5xx: {probability: 0.05}
reset: {sequences: [4]}
stream_interrupt: {sequences: [6]}
```

Each fault accepts `sequences` and/or `probability` (0 to 1). Omit `retry_after`
to send a 429 without that header. `reset` closes before response headers;
`stream_interrupt` closes after the first stream chunk. Delays are in seconds;
stream delay applies between chunks. The in-process `FakeUpstream.requests`,
`inflight`, and `max_inflight` attributes support test assertions.

## Replay

Use `--replay-dir tests/fixtures/wire/<api>` instead of `--script`. Sorted `.bin`
files are returned in sequence without changing their bytes; exhaustion returns
400. An optional same-name `.json` supplies `status` and `headers` (defaults:
200 and `Content-Type: text/event-stream`). For example:

```sh
python -m ldm_rl.testing.fake_upstream --api google-generative-ai --listen 127.0.0.1:9000 --replay-dir tests/fixtures/wire/google-generative-ai
```

Anthropic and Google fixtures are hand-authored protocol examples, replay only,
not verified against the real providers. A replay demonstrates parsing of those
bytes; it does not establish a provider's actual behavior. Replace fixtures with
sanitized real responses when credentials are available. Only the approved
DeepSeek endpoint may be called for real verification; its key is read from a
file by the gateway, never placed in commands, logs, fixtures, or containers.
Record real call and token counts in the test report.

To capture new DeepSeek examples on a remote compute host, run the capture script through the remote runner, passing the key file path (the proxy child reads the file). Its `CAPTURE=` lines contain base64-encoded response bytes, HTTP status, and reported usage; treat the output as model data. The script sends six real requests and includes a deliberately oversized prompt. `--only overflow` limits it to two requests:

```sh
rl/scripts/remote_run.sh --slot dc-fake --threads 4 --timeout 1800 -- python src/ldm_rl/testing/scripts/capture_deepseek.py --key-file /path/to/deepseek_api_key
```

Keep the raw `.bin` bytes intact. Record capture date and provenance in the
fixture directory's README, and use a same-name `.json` for non-200 status and
response headers. Check that the reported status and stop reason match the
intended case before publishing a fixture.
