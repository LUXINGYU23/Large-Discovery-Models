# Frequently asked questions

**Why did the request body change?** A route with an output cap rewrites the configured JSON field before sending and recording the request. A null cap leaves request bytes untouched; student session routes use null. See [gateway](runbook/gateway.md).

**Where did a 429 go?** The gateway may wait and retry before returning a response. The logical call has one index row and each attempt has a row in `attempts.jsonl`; failed retries retain their response bytes. Exhausted 429s are classified as throttled. See [gateway records](data/gateway-records.md).

**How do throttled and timeout differ?** `throttled` is an infrastructure failure, including an exhausted 429 or a timeout with sufficient gateway queue time; it can be resampled once. `timeout` is a policy failure when the timeout does not meet that throttling criterion. The threshold is configured by `scheduler.throttle_ratio`. See [episode records](data/episode-record.md).

**Why is my provider's thinking value rejected?** The `thinking` field must be a string. Some YAML tools convert unquoted `off` to the boolean `false`; write `thinking: "off"` and check any tool that rewrites the provider file. The error identifies the provider and model. If Harbor exits unsuccessfully or produces no result, the episode record's `failure_detail` points to a log containing its exit code and stderr tail. See [provider configuration](config/providers.md) and [episode records](data/episode-record.md).

**What if the index or queue is lost?** Preserve stored source artifacts and the group task plans, stop writers, and rebuild the index or queue using the [pipeline runbook](runbook/pipeline.md) and [CLI reference](config/cli.md). Snapshot JSONL is an export of the index, not the index itself.

**What changes when I switch teachers?** Add and verify the provider/model configuration, create a new campaign/run, and keep its visibility and provenance with its exported data. Do not reuse a run identifier to silently change configuration. Filter training batches as described in the [contract](data/contracts.md). Provider results are in the [matrix](providers/matrix.md).

**Has this been load tested?** No high-concurrency soak result is available yet. Single-host integration results are not a capacity claim.

**Can I run without Docker or KVM on the controller?** A sandbox backend can run
TTS tools, episodes and scoring in task sandboxes, with the TTS sidecar as a
controller process. See the [cloud runbook](runbook/cloud.md) and
[sandbox configuration](config/sandbox.md) for image, runtime and network
requirements.
