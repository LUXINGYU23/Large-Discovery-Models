# Gateway records

Each registered route writes below its data-root-relative `record_prefix`. `index.jsonl` has one row per logical call, and `attempts.jsonl` has one row per upstream attempt. Sequence numbers begin at `start_seq` and resume after the greatest existing sequence following a restart. Timestamps are ISO 8601; durations are seconds.

With `record: full`, `<seq>.request.json` contains the exact bytes sent upstream and `<seq>.response.bin` contains the final attempt's response bytes, written while streaming. With `record: index`, these two bodies are omitted because the sidecar owns the corresponding raw data. Both modes retain `<seq>.a<attempt>.response.bin` for an unsuccessful response that was retried. Output cap rewriting, when configured, occurs before recording and sending; a null cap preserves the input bytes.

The index contains `seq`, `t_start`, `t_end`, `path`, `status`, `bytes_in`, `bytes_out`, `error`, `provider`, `model`, `api`, `attempts`, `queue_wait_sec`, `ttfb_sec`, `outcome`, `response_content_type`, `key_id`, and `client_request_id`. Queue time includes admission and retry waits. Outcomes describe transport: `ok`, `throttled`, `upstream_5xx`, `upstream_4xx`, `connect_error`, or `stream_broken`.

Attempts contain `seq`, `attempt`, `t_send`, `t_first_byte`, `t_end`, `status`, `error`, `retry_after_sec`, `bytes_out`, and `response_file`. The last is null for the final attempt. Neither file stores authentication headers. The route close operation synchronizes its local directory through the configured storage backend.
