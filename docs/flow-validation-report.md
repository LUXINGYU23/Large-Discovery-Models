# Flow validation (pre-diff, dev black-box)

Development integration data only; not formal SFT data.

Known pre-diff limitation (lead decision D038): in this base, the Episode container runs as
root and permissions alone do not make `/workspace/inputs` read-only. The diff C fix belongs
to X1RUN; these results do not establish parity with the TTS read-only mount.

The task text used for this run predates the EPINT correction: it did not state that
`entrainment_gate` must be a three-element array. The separately reported
`unrepresentable` fractions were observed with that old description; the cause of
each individual rejection has not been established here.

Data root: `/Aidata/shared/xingyulu/ldm-rl/runs/flow-5b600bb`

## Artifacts

- campaign: `/Aidata/shared/xingyulu/ldm-rl/runs/flow-5b600bb/campaigns/dev_d085/flow`
- tts_export: `/Aidata/shared/xingyulu/ldm-rl/runs/flow-5b600bb/tts_export/dev_d085/flow`
- snapshots: `/Aidata/shared/xingyulu/ldm-rl/runs/flow-5b600bb/snapshots`
- episodes: `/Aidata/shared/xingyulu/ldm-rl/runs/flow-5b600bb/episodes`
- groups: `/Aidata/shared/xingyulu/ldm-rl/runs/flow-5b600bb/groups`
- rewards: `/Aidata/shared/xingyulu/ldm-rl/runs/flow-5b600bb/rewards/flow.jsonl`

## Campaign

- Configuration and execution metadata: {"base_url": "https://api.deepseek.com/v1", "case_id": "dev_d085", "case_version": "1", "code_commit": "5b600bb", "ended_at": "2026-12-04T07:32:12.904470+00:00", "guest": "same-source", "guest_image": "ldm/ldmrl-dev-d085:1c7cee895ef4", "k": 2, "model": "deepseek-v4-flash", "n": 4, "profile_version": "v1", "rounds": 3, "seed": 0, "selector": {"beta": 1.0, "k": 2, "name": "ucb_topk", "pool_size": 16, "seed": 0}, "sidecar_image": "sha256:273b0e0bbc4bab8a53a04820e4b03e84a314b6caf88c3515aac62cc6a493b04e", "started_at": "2026-12-04T07:26:10.447707+00:00", "thinking": "high", "threads": {"MKL_NUM_THREADS": "4", "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "TORCH_NUM_THREADS": "4"}}
- Full alignment and guest configuration are recorded in the campaign `run.json`.
- Successful exported calls and token usage: {"cache_fraction": 0.9236720776948796, "cached_tokens": 1729152, "calls": 80, "input_tokens": 1872041, "output_tokens": 126812, "reasoning_tokens": 95631, "total_tokens": 1998853}
- Provider attempts: {"count": 80, "http_statuses": {"200": 80}}; call kinds: {"normal": 80}; incomplete responses among exported calls: 0
- Main statuses: {"ok": 3}; leaf statuses: {"ok": 12}; admissions: {"accepted_fraction": 0.7272727272727273, "reasons": {"accepted": 32, "unrepresentable": 12}, "total": 44, "unrepresentable_fraction": 0.2727272727272727}
- Tree paths and 1/k check: {"leaves": 12, "leaves_reaching_root": 12, "main_calls_with_descendants": 16, "main_calls_without_descendants": 0, "max_weight_error": 0.0, "retained_leaves": 12}
- Reasoning text: {"calls_with_reasoning": 65, "calls_with_reasoning_in_request": 67}
- Campaign directory bytes: 41252324

Each row below is read from the four exported tables, campaign events and recorded files.
Main G is the difference in the last main response input plus output token count across rounds;
it is an estimate, especially when compaction occurs. Disk bytes cover that round’s branch,
main turn, input, GP and receipts, and exclude shared files. Selection/evaluation times use event
timestamps. Round and expansion start at campaign start or the preceding evaluation event;
Pi timestamps also give summed generation elapsed (including provider wait) and tool elapsed
across nodes. Parallel leaf times overlap; provider wait cannot be separated from generation.

| Round | Calls / input / output / reasoning / cached | Main G; max / median prefix | Compaction | Leaf status; admissions | Pool; selected | Disk bytes | Round / expansion / selection / evaluation seconds | Generation including wait / tools (summed node seconds; nodes timed) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 28 / 422941 / 46797 / 36086 / 372608 | 9600; 9580 / 5167.5 | 0 | {"ok": 4}; {"accepted": 9, "unrepresentable": 7} | 9; 2 | 13487595 | 125.2394745349884 / 123.94428515434265 / 0.002984285354614258 / 1.2922050952911377 | 257.7979998588562 / 15.817000150680542 (5/5) |
| 1 | 26 / 560241 / 46033 / 35009 / 522752 | 13646; 23228 / 20377 | 0 | {"ok": 4}; {"accepted": 11, "unrepresentable": 5} | 8; 2 | 14139676 | 122.49396705627441 / 121.19576811790466 / 0.004728555679321289 / 1.2934703826904297 | 244.29100012779236 / 15.38200068473816 (5/5) |
| 2 | 26 / 888859 / 33982 / 24536 / 833792 | 19359; 42583 / 40275 | 0 | {"ok": 4}; {"accepted": 12} | 8; 2 | 13243065 | 114.71182489395142 / 113.41359686851501 / 0.004899740219116211 / 1.2933282852172852 | 191.89100074768066 / 14.174998760223389 (5/5) |

## Snapshots and episodes

- Eligible snapshot index: [{"case_id": "dev_d085", "gp_available": true, "remaining_evaluations": 4, "round": 1, "snapshot_id": "dev_d085/flow/r1"}, {"case_id": "dev_d085", "gp_available": true, "remaining_evaluations": 2, "round": 2, "snapshot_id": "dev_d085/flow/r2"}]
- Episode statuses: {"ok": 8}; admissions: {"reasons": {"accepted": 20, "unrepresentable": 12}, "total": 32, "unrepresentable_fraction": 0.375}
- Episode provider attempts: {"count": 94, "errors": 0, "http_statuses": {"200": 94}, "truncated": 0}
- Episode call kinds: {"normal": 94}; usage: {"cache_fraction": 0.9432384414140405, "cached_tokens": 1689856, "calls": 94, "input_tokens": 1791547, "output_tokens": 110369, "reasoning_tokens": 86102, "total_tokens": 1901916}

| Episode | Status / failure | Calls, truncation, token and timing usage | Disk bytes |
| --- | --- | --- | --- |
| `episodes/flow/dev_d085/flow/r1/group/p0-a0` | ok / None | {"cached_tokens": 71552, "calls": 8, "input_tokens": 74773, "model_wait_sec": 57.011799999999994, "output_tokens": 10749, "tool_sec": 2.081, "total_tokens": 85522, "truncated": 0, "wall_sec": 86.180984740844}; token detail={"cache_fraction": 0.9569229534725101, "cached_tokens": 71552, "calls": 8, "input_tokens": 74773, "output_tokens": 10749, "reasoning_tokens": 7969, "total_tokens": 85522} | 3775719 |
| `episodes/flow/dev_d085/flow/r1/group/p1-a0` | ok / None | {"cached_tokens": 546816, "calls": 19, "input_tokens": 573012, "model_wait_sec": 178.738475, "output_tokens": 33053, "tool_sec": 2.6289999999999996, "total_tokens": 606065, "truncated": 0, "wall_sec": 205.66909988201223}; token detail={"cache_fraction": 0.9542836799229335, "cached_tokens": 546816, "calls": 19, "input_tokens": 573012, "output_tokens": 33053, "reasoning_tokens": 27956, "total_tokens": 606065} | 15364108 |
| `episodes/flow/dev_d085/flow/r1/group/p2-a0` | ok / None | {"cached_tokens": 49920, "calls": 7, "input_tokens": 53152, "model_wait_sec": 34.195742, "output_tokens": 6734, "tool_sec": 0.395, "total_tokens": 59886, "truncated": 0, "wall_sec": 59.090355361113325}; token detail={"cache_fraction": 0.9391932570740518, "cached_tokens": 49920, "calls": 7, "input_tokens": 53152, "output_tokens": 6734, "reasoning_tokens": 4456, "total_tokens": 59886} | 2515004 |
| `episodes/flow/dev_d085/flow/r1/group/p3-a0` | ok / None | {"cached_tokens": 78080, "calls": 10, "input_tokens": 84419, "model_wait_sec": 49.032581, "output_tokens": 10051, "tool_sec": 0.185, "total_tokens": 94470, "truncated": 0, "wall_sec": 75.15235973405652}; token detail={"cache_fraction": 0.9249102690152691, "cached_tokens": 78080, "calls": 10, "input_tokens": 84419, "output_tokens": 10051, "reasoning_tokens": 7445, "total_tokens": 94470} | 3899205 |
| `episodes/flow/dev_d085/flow/r2/group/p0-a0` | ok / None | {"cached_tokens": 91392, "calls": 10, "input_tokens": 99430, "model_wait_sec": 48.883482, "output_tokens": 9054, "tool_sec": 1.037, "total_tokens": 108484, "truncated": 0, "wall_sec": 74.90907339588739}; token detail={"cache_fraction": 0.9191592074826511, "cached_tokens": 91392, "calls": 10, "input_tokens": 99430, "output_tokens": 9054, "reasoning_tokens": 6829, "total_tokens": 108484} | 3771196 |
| `episodes/flow/dev_d085/flow/r2/group/p1-a0` | ok / None | {"cached_tokens": 363136, "calls": 16, "input_tokens": 385698, "model_wait_sec": 88.816801, "output_tokens": 16919, "tool_sec": 2.1540000000000004, "total_tokens": 402617, "truncated": 0, "wall_sec": 116.07000832818449}; token detail={"cache_fraction": 0.9415034560718489, "cached_tokens": 363136, "calls": 16, "input_tokens": 385698, "output_tokens": 16919, "reasoning_tokens": 13712, "total_tokens": 402617} | 9533352 |
| `episodes/flow/dev_d085/flow/r2/group/p2-a0` | ok / None | {"cached_tokens": 60544, "calls": 7, "input_tokens": 65210, "model_wait_sec": 40.171206, "output_tokens": 8525, "tool_sec": 1.1139999999999999, "total_tokens": 73735, "truncated": 0, "wall_sec": 65.8229193771258}; token detail={"cache_fraction": 0.9284465572764914, "cached_tokens": 60544, "calls": 7, "input_tokens": 65210, "output_tokens": 8525, "reasoning_tokens": 6156, "total_tokens": 73735} | 3144466 |
| `episodes/flow/dev_d085/flow/r2/group/p3-a0` | ok / None | {"cached_tokens": 428416, "calls": 17, "input_tokens": 455853, "model_wait_sec": 80.699675, "output_tokens": 15284, "tool_sec": 1.853, "total_tokens": 471137, "truncated": 0, "wall_sec": 106.95508806291036}; token detail={"cache_fraction": 0.9398117375557471, "cached_tokens": 428416, "calls": 17, "input_tokens": 455853, "output_tokens": 15284, "reasoning_tokens": 11579, "total_tokens": 471137} | 9909257 |

## Rewards and group closure

Variance is population variance within each snapshot group; fractions exclude null values.

- qei_single (all groups; fractions and statuses): {"all_zero_group_fraction": 0.0, "exact_zero_fraction": 0.0, "groups_complete": 2, "nonzero_fraction": 1.0, "rows": 8, "statuses": {"ok": 8}}
- qei_marginal (all groups; fractions and statuses): {"all_zero_group_fraction": 0.0, "exact_zero_fraction": 0.375, "groups_complete": 2, "nonzero_fraction": 0.625, "rows": 8, "statuses": {"fully_covered": 1, "ok": 7}}
- measured_attribution (all groups; fractions and statuses): {"all_zero_group_fraction": 0.0, "exact_zero_fraction": 0.5, "groups_complete": 2, "nonzero_fraction": 0.5, "rows": 8, "statuses": {"no_measurement": 4, "ok": 4}}
- `dev_d085/flow/r1` / measured_attribution: {"all_zero_group_fraction": 0.0, "exact_zero_fraction": 0.75, "group_id": "group", "groups_complete": 1, "nonzero_fraction": 0.25, "rows": 4, "snapshot_id": "dev_d085/flow/r1", "statuses": {"no_measurement": 3, "ok": 1}, "type": "measured_attribution", "variance_population": 3.7548560913295626e-08}
- `dev_d085/flow/r1` / qei_marginal: {"all_zero_group_fraction": 0.0, "exact_zero_fraction": 0.0, "group_id": "group", "groups_complete": 1, "nonzero_fraction": 1.0, "rows": 4, "snapshot_id": "dev_d085/flow/r1", "statuses": {"ok": 4}, "type": "qei_marginal", "variance_population": 4.924831671819071e-08}
- `dev_d085/flow/r1` / qei_single: {"all_zero_group_fraction": 0.0, "exact_zero_fraction": 0.0, "group_id": "group", "groups_complete": 1, "nonzero_fraction": 1.0, "rows": 4, "snapshot_id": "dev_d085/flow/r1", "statuses": {"ok": 4}, "type": "qei_single", "variance_population": 8.874586913332739e-08}
- `dev_d085/flow/r2` / measured_attribution: {"all_zero_group_fraction": 0.0, "exact_zero_fraction": 0.25, "group_id": "group", "groups_complete": 1, "nonzero_fraction": 0.75, "rows": 4, "snapshot_id": "dev_d085/flow/r2", "statuses": {"no_measurement": 1, "ok": 3}, "type": "measured_attribution", "variance_population": 2.0538949154590623e-05}
- `dev_d085/flow/r2` / qei_marginal: {"all_zero_group_fraction": 0.0, "exact_zero_fraction": 0.75, "group_id": "group", "groups_complete": 1, "nonzero_fraction": 0.25, "rows": 4, "snapshot_id": "dev_d085/flow/r2", "statuses": {"fully_covered": 1, "ok": 3}, "type": "qei_marginal", "variance_population": 3.799082014146111e-06}
- `dev_d085/flow/r2` / qei_single: {"all_zero_group_fraction": 0.0, "exact_zero_fraction": 0.0, "group_id": "group", "groups_complete": 1, "nonzero_fraction": 1.0, "rows": 4, "snapshot_id": "dev_d085/flow/r2", "statuses": {"ok": 4}, "type": "qei_single", "variance_population": 5.105855365460233e-06}
- `dev_d085/flow/r1`: status=complete, pool=7, k=2, pool/k=3.5, selected=2, measured=2, receipt statuses={"succeeded": 2}, conservation difference=0.0.
- `dev_d085/flow/r2`: status=complete, pool=11, k=2, pool/k=5.5, selected=2, measured=2, receipt statuses={"succeeded": 2}, conservation difference=0.0.

Unknown or pending evaluations are not retried automatically. Null values indicate
unavailable measurements; an empty list does not establish a passing criterion.
