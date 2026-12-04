# Group rewards

A group is stored at `groups/<run>/<snapshot>/<group>/`. `group.json` records its size and failure reward. `close.json` contains the selected candidates, receipts, and closure status. It can contain private evaluator details and must remain on the host side.

`rewards.jsonl` contains the group's reward rows, keyed by `(episode_id, type)`. A complete measured closure is checked for conservation before its rewards are written. Infrastructure failures are excluded, including `throttled`; they are not zero-reward policy failures. Incomplete groups and unresolved receipts are not ready for training.

Run `python -m ldm_rl.cli rewards collect --data-root <root> --run-id <run>` to rebuild `rewards/<run>.jsonl` from all group files. The run-level file is a derived training input, not the source of group rewards. Preserve the raw episode, campaign, and receipt data for rebuilding derived data.

In the current data contract, `tool_calls[].arguments` is a normalized JSON string. Paths in derived calls and TTS tables are relative to the data root; resolve them against that root. `snapshots/index.jsonl` is no longer maintained by writers: export the snapshots table from the index when a JSONL copy is needed.
