# Teacher campaign tables

The campaign directory is the source of truth. Its sidecar turn records contain
request and response bytes; the gateway records an index of logical calls and
individual attempts without duplicating successful bodies. `export-tree` derives
`nodes.jsonl`, `calls.jsonl`, `leaves.jsonl`, and `rounds.jsonl` from durable leaf
batches. A batch without both `leaves.json` and `fork-plan.json` is omitted.
Paths in these tables are relative to the data root; join them to that root when
opening a file. This differs from older exports, which used absolute paths.

* `nodes` records the main and leaf nodes, their parent, round, role, selection
  rule, session and fork-source paths, turn, status, failure and resume flag.
* `calls` records each successful or truncated physical provider exchange, its
  node and sequence, kind and action flag, request and response paths, output,
  tool results and usage. Provider, API, model and reasoning visibility identify
  the teacher. `attempts` and `queue_wait_sec` come from the gateway logical-call
  index joined by the sidecar request ID. A retried call remains one row.
  `output.tool_calls[].arguments` is a normalized JSON string; it need not have
  the original byte representation. Consult the raw request and response files
  for exact bytes.
* `leaves` contains parent and role, outcome and resume flag, submitted files and
  admission decisions, call count and summed usage. Submission file paths are
  data-root relative.
* `rounds` contains the case and profile versions, input, GP and receipt paths,
  candidate pool with its leaf sources, selected candidates, selector and previous
  incumbent. Round t `receipts_path` points to `receipts/r{t+1}.jsonl`, the measurements of that round’s selection. `incumbent_before` is on the utility scale described in [group rewards](rewards-groups.md). A missing selection is distinct from an empty selection.

A leaf's prefix consists of the calls on its actual parent chain, ordered within
nodes. A physical call shared by k retained leaf paths has weight 1/k on each
path, so its aggregate weight remains one. `ldm_rl.tts.tree_weights.share_counts(nodes, calls, retained_leaf_ids)` returns the counts k
after filtering leaves; compute weights as 1/k; changing the retained set requires recomputing weights.

Snapshot exports materialize eligible round-start visible inputs, private GP,
receipts and incumbent, plus `meta.json`, under `snapshots/<case>/<run>/r<round>`.
Private files stay on the host and are not part of the agent's visible inputs.
The `snapshots` index table replaces the old append-only `snapshots/index.jsonl`;
export that table from the index when a JSONL index is needed. Snapshot metadata
and the campaign records are sufficient to rebuild the index. Completed tables
and snapshots are copied to the configured storage backend at export.
