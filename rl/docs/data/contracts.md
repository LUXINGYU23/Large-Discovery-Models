# Training data contract

This is the handoff for training consumers. Resolve documented artifact paths against the configured `data_root`; retain the data root and source records with each batch. A run identifies a campaign or sampling run, a snapshot identifies the case and source round, and a group contains the paths rewarded together. Do not mix paths from different groups when interpreting group rewards.

## What to read

- Teacher trajectories: `tts_export/<case>/<run>/{nodes,calls,leaves,rounds}.jsonl`, linked to the authoritative campaign under `campaigns/<case>/<run>/`. Read [teacher tables](tts-tables.md) for fields and weights.
- Sampled trajectories: each terminal `episodes/<run>/<snapshot>/<group>/p<i>-a<j>/record.json` points to its derived `calls.jsonl`; use the group plan and terminal attempts to choose paths, and retain status and failure. Consult [episode records](episode-record.md) and [calls](calls.md).
- Rewards: `groups/<run>/<snapshot>/<group>/rewards.jsonl` and `close.json` are the group-level records; `rewards/<run>.jsonl` is a derived collection. Match by episode ID and reward type, observe status and null values, and keep the group boundary. Private snapshots and closure receipts are host-side data, not agent-visible prompts. See [group rewards](rewards-groups.md).
- Snapshot discovery: export the `snapshots` table from the configured index when a JSONL listing is needed. Writers no longer maintain `snapshots/index.jsonl`; it is not the authoritative index. Snapshot files and metadata remain in the data root. See [layout](layout.md) and the [CLI reference](../config/cli.md).

## Changes from older exports

Current derived calls serialize `output.tool_calls[].arguments` as compact JSON from Pi's parsed arguments. The string may differ from an older row or the wire representation despite equal parsed JSON. Compare parsed values; use the raw response for byte-exact analysis. The legacy parser can retain the original strings, so distinguish older, unreconstructed rows. Paths in current derived calls and TTS tables are relative to the data root rather than absolute; join them to that root. Old exports are not automatically rewritten. Raw gateway and sidecar exchanges remain the source for byte-level comparisons.

## Reasoning visibility and batches

`reasoning_visibility` is the configured provider/model description of what form of reasoning is available: `plaintext`, `summary`, `encrypted`, or `none`. It is metadata, not proof that each response contains usable reasoning. It appears in campaign `run.json`, episode `record.json` versions, and derived calls. Inspect `output.reasoning` and `output.reasoning_opaque` as well as provenance and verification results before training. Split or filter data by teacher run and visibility; keep non-plaintext teacher runs in separate batches and do not treat a summary or opaque value as plaintext reasoning. The framework records this metadata but does not automatically enforce a training batch policy. See the [provider configuration](../config/providers.md) and [calls](calls.md).

## Student capture identity

For a session-authenticated student provider, the gateway forwards the episode's session identifier in the incoming authorization value; it disables output-cap rewriting and gateway retries. `spec.json` carries `rollout_id`, and `record.json` carries `capture.session_id` and, if configured, `capture.store_path`. The implementation requires the session ID and `rollout_id` to match. The scheduler creates a unique identifier for each planned path, persists it in the group plan, and reuses it for that path's retry; direct episode calls can supply their own matching ID. Join capture exchanges using the session ID and sequence, and use episode ID plus attempt to distinguish episode records. Coordinate the capture store's actual sequence and retry behavior with the training-side integration; identifier reuse across attempts means uniqueness per attempt must not be assumed. This contract does not assert token-ID or log-probability equivalence.
