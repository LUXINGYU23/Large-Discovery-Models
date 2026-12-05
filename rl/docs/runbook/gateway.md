# Recording gateway

Start the single-process gateway with `python -m ldm_rl.gateway --deploy /path/to/deploy.yaml`. The deployment file supplies `data_root`, `providers`, `storage`, and `gateway.listen`, `gateway.url`, and `gateway.state_dir`. The advertised URL must be reachable by clients. Provider keys are read by the gateway from the configured key files; clients use placeholder keys except on a session route.

Register a route with `POST /_routes`, for example:

```json
{"route":"example","provider":"deepseek","model":"deepseek-v4-flash","record_prefix":"episodes/run/snapshot/group/p0-a0/raw/proxy","record":"full","output_cap":1024,"start_seq":1,"tags":{"run_id":"run","kind":"episode","task_id":"task"}}
```

Use the returned `base_url` as the client's provider base URL. Repeat registration with identical parameters to recover an existing route; changed parameters return 409. `record_prefix` is relative to `data_root`. Set `output_cap` to null for byte-preserving requests, including all student session routes. A session provider must have `retry.max: 0` and forwards the incoming authorization value.

`GET /_routes/<route>` reports calls, attempts, inflight requests, queued requests and accumulated queue time. `DELETE /_routes/<route>` stops new calls, waits for pending calls, synchronizes the recording tree to storage, and closes the route. Open and close events are persisted in `gateway.state_dir/routes.jsonl`; an open route survives a restart and resumes after its highest recorded sequence number. Use `GET /_status` to inspect provider limits and cooldown, and `GET /metrics` for Prometheus counters, gauges and histograms. Limits and cooldown apply across routes belonging to the same provider, in a single gateway process. In-memory counters reset on gateway restart; read the recording files for counts across restarts.

The gateway forwards native paths and streams, strips incoming credentials, and adds the configured provider credential. Requests can queue indefinitely until capacity becomes available. Retryable upstream errors are retried only before streaming a response; failed attempt bodies remain available for diagnosis. The gateway does not parse usage or choose another model. See [gateway records](../data/gateway-records.md) for on-disk details.
