# Data root and storage layout

All paths recorded for derived artifacts are relative to the data root, with forward slashes. Join them to `data_root` when reading. Raw records and completion files are the authoritative data; indexes, queues, calls tables, exports and run-level reward summaries can be regenerated.

| Path | Contents and completion point |
| --- | --- |
| `campaigns/<case>/<run>/` | Campaign records, sidecar turns, `run.json`, checkpoints, receipts and gateway records. Sync at each round and campaign end. |
| `tts_export/<case>/<run>/` | Derived nodes, calls, leaves and rounds JSONL tables. Sync after export. |
| `snapshots/<case>/<source>/r<k>/` | Visible and private snapshot files and `meta.json`. Sync after generation. |
| `episodes/<run>/<snapshot>/<group>/p<i>-a<j>/` | Spec, raw proxy and agent records, Harbor output, submission, calls and final `record.json`. Sync after the record is written. |
| `groups/<run>/<snapshot>/<group>/` | Group configuration, close result and per-group `rewards.jsonl`. Sync each write. |
| `rewards/<run>.jsonl` | Derived concatenation of group rewards. |
| `tasks/` | Locally generated Harbor tasks, not uploaded. |
| `index/ldmrl.sqlite` | Local derived index and queue, not uploaded. |
| `gateway/routes.jsonl` | Local gateway route events, not uploaded. |

The snapshot index is a database table; export it when a JSONL index is needed. Local storage uses these paths directly, and a tree copy to the same directory is a no-op. On S3, `put_tree` writes `<tree>/_tree.tar.zst` and writes requested lightweight `plain` files as individual objects. The archive contains the whole tree, including those plain files. `get_tree` downloads and extracts the archive; direct reads of lightweight files use their ordinary relative keys. Use `run.json` and `checkpoint.json` as plain campaign files, `spec.json`, `record.json`, and `calls.jsonl` as plain episode files, and all files for snapshots, group records and exported tables. S3 objects and local files contain the same bytes.
