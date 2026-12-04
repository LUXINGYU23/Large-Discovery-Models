# Call records

A call row is derived from one successful logical provider call. Raw request and response bytes remain the source of truth; failed attempts and their timing are recorded by the gateway separately. Rebuild derived rows from those bytes after changing the normalizer.

`call_id`, `node_id`, `seq`, and `rollout_id` identify the call and its trajectory. `kind` is `normal`, `compaction_history`, `compaction_turn_prefix`, or `other`; `is_action` includes normal calls and, when enabled, compaction calls. Classification uses the system prompt, last user text, and tool presence from the protocol-specific request view.

`request_path` and `response_path` are relative to the data root. `provider`, `api`, `model`, `served_model`, and `reasoning_visibility` identify the registered and served model and the expected visibility of its reasoning. `output.reasoning` contains visible thinking blocks; `output.reasoning_opaque` identifies signed or redacted thinking without plaintext. `output.text` joins text blocks. `output.tool_calls` contains `call_id`, `name`, and `arguments`: arguments are compact JSON strings produced from Pi's parsed objects. Older rows preserved the original argument strings, so whitespace may differ; compare parsed JSON or inspect the raw response for the original bytes.

`tool_results` pairs tool calls with results in the next dialogue request, skipping compaction requests; `tool_results_missing` indicates an unmatched call. `stop_reason` is `stop`, `length`, or `tool_use`; `length` indicates truncation. `usage.input_tokens` includes uncached input, cache reads, and cache writes. `output_tokens`, `cached_tokens`, `cache_write_tokens`, and `total_tokens` are reported separately. `attempts` and `queue_wait_sec` come from the logical call's gateway index entry; retries do not produce extra call rows. `normalizer` identifies the implementation and version.

For older records, request and response paths and usage fields retain their legacy form until rebuilt by a caller using the new interface. A call with a context overflow, exhausted rate limit, or provider error is excluded from `calls`; its gateway entry remains available for diagnosis.
