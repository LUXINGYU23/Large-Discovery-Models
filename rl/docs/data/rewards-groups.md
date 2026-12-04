# Group rewards

A group is stored at `groups/<run>/<snapshot>/<group>/`. `group.json` records the group size, failure reward and task plan. `close.json` records the candidate pool `C_t`, selected candidates `X_t`, receipts, measured utilities `Y_t`, selector settings and closure status. It can contain private evaluator details and must remain on the host side. A closure is `pending`, `complete` or `insufficient_budget`; unknown or pending receipts leave it unresolved. Scheduler group states include `sampling`, `ready`, `closing`, `closed` and `all_infra`.

`rewards.jsonl` contains the group's reward rows, keyed by `(episode_id, type)`. The types are `qei_single`, `qei_marginal` and `measured_attribution`. Statuses are `ok`, `gp_unavailable`, `single_path_degenerate`, `fully_covered`, `no_measurement`, `pending` and `episode_not_ok`. `gp_unavailable` and `pending` have null values; they are not zero rewards. A policy failure receives the configured failure reward. Infrastructure failures, including `throttled`, are excluded from rewards and can receive one retry; an all-infrastructure group is not rewarded.

For a complete measured closure, the implementation checks conservation: the sum of attribution rewards for successful measured positions equals the sum of measured improvements over the incumbent. Policy-failure penalties are excluded from this check. Duplicate submitted positions contribute according to their recorded attribution; keep the original episode submissions and receipts to audit the calculation.

Run `python -m ldm_rl.cli rewards collect --deploy deploy.yaml --run-id RUN` to rebuild `rewards/<run>.jsonl` from all group files. The run-level file is a derived training input, not the source of group rewards. Preserve raw episode, campaign and receipt data for rebuilding derived data.

In the current data contract, `tool_calls[].arguments` is a normalized JSON string. Paths in derived calls and TTS tables are relative to the data root; resolve them against that root. `snapshots/index.jsonl` is no longer maintained by writers: use `index export --table snapshots` to export the index table when a JSONL copy is needed.
