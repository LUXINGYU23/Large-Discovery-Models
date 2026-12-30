# Recording gateway

Start the single-process gateway with `python -m ldm_rl.gateway --deploy /path/to/deploy.yaml`. The deployment file supplies `data_root`, `providers`, `storage`, and `gateway.listen`, `gateway.url`, and `gateway.state_dir`. The advertised URL must be reachable by clients. Provider keys are read by the gateway from the configured key files; clients use placeholder keys except on a session route.

Register a route with `POST /_routes`, for example:

```json
{"route":"example","provider":"deepseek","model":"provider-model","record_prefix":"episodes/run/snapshot/group/p0-a0/raw/proxy","record":"full","output_cap":1024,"start_seq":1,"tags":{"run_id":"run","kind":"episode","task_id":"task"}}
```

Use the returned `base_url` as the client's provider base URL. Repeat registration with identical parameters to recover an existing route; changed parameters return 409. `record_prefix` is relative to `data_root`. Set `output_cap` to null for byte-preserving requests, including all student session routes. A session provider must have `retry.max: 0` and forwards the incoming authorization value.

`GET /_routes/<route>` reports calls, attempts, inflight requests, queued requests and accumulated queue time. `DELETE /_routes/<route>` stops new calls, waits for pending calls, synchronizes the recording tree to storage, and closes the route. Open and close events are persisted in `gateway.state_dir/routes.jsonl`; an open route survives a restart and resumes after its highest recorded sequence number. Use `GET /_status` to inspect provider limits and cooldown, and `GET /metrics` for Prometheus counters, gauges and histograms. Limits and cooldown apply across routes belonging to the same provider, in a single gateway process. In-memory counters reset on gateway restart; read the recording files for counts across restarts.

The gateway forwards native paths and streams, strips incoming credentials, and adds the configured provider credential. Requests can queue indefinitely until capacity becomes available. Retryable upstream errors are retried only before streaming a response; failed attempt bodies remain available for diagnosis. The gateway does not parse usage or choose another model. See [gateway records](../data/gateway-records.md) for on-disk details.

## Addressing and access

The gateway can serve a local deployment, a reachable host used by remote sandboxes, or a gateway running inside a cloud control sandbox. For local Docker clients, configure `gateway.url` to an address reachable from the container. For a reachable host, use that host's address. When cloud sandboxes cannot connect to one another directly, use `sandbox_expose` to publish the control sandbox's listening port. The public tunnel is HTTP; use a strong random access token and protect its file.

```yaml
gateway:
  listen: "0.0.0.0:8900"
  url: "http://reachable-host:8900"
  local_url: "http://127.0.0.1:8900"
  state_dir: "{data_root}/gateway/state"
  url_file: "{data_root}/gateway/url"
  access_token_file: /path/to/gateway-token
  advertise:
    mode: sandbox_expose
    provider: cloud
    sandbox_id_env: OPENSANDBOX_ID
    port: 8900
sandbox:
  providers:
    cloud: {type: delta_cli, cli_bin: delta-cli}
```

Create the token file before starting the gateway; its trimmed contents must be nonempty. The gateway exposes every endpoint under `/k/<token>` and returns 404 for requests without the correct prefix. The token is distinct from provider credentials. Route registrations return a `base_url` containing the prefix. Keep access logs from recording request URLs, since URLs contain the token. Gateway recording paths and route state do not include the prefix.

`advertise.mode: static` is the default and publishes `gateway.url`. With `sandbox_expose`, the gateway binds first, reads the sandbox ID from `sandbox_id_env` (default `OPENSANDBOX_ID`), calls the configured provider's `cli_bin` (or `advertise.cli_bin`, default `delta-cli`), and publishes the returned address. `sandbox_expose` requires an access token. If configured, `url_file` is atomically replaced after binding and retained on exit; it contains the public address without the token. Consumers must avoid using a stale file from an earlier run before the new gateway has started.

Python clients can use `resolve_gateway_url(deploy, wait_sec=...)` to prefer the first nonempty line of `url_file`, wait for publication, and otherwise fall back to `gateway.url`; it always returns a credential-free public URL (and rejects legacy `/k/<token>` paths). For administrative requests (`/_routes`, `/_status`, `/_providers/{provider}/resume`, `/metrics`), use `resolve_local_gateway_url(deploy)` (aliased as `resolve_admin_gateway_url(deploy)`), which prefers `gateway.local_url`, falls back to the public resolver, and appends the admin credential `/k/<token>` when `access_token_file` is configured. `read_access_token(deploy)` reads the same file. On hosts with an HTTP proxy, configure bypasses for the sandbox service and public tunnel when direct access is required.
