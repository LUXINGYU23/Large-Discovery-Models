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
nodes. If an indexed HTTP 200 exchange is missing its request/response artifact
or fails response normalization (`ReplayError`), `export-tree` marks that node
`infra_failure` / `normalize_error`, emits zero partial calls for it, clears
affected leaf admissions and pool eligibility, and propagates failure along
actual `parent_id` links so no retained leaf inherits an incomplete prefix
(later-round leaves forked directly from an intact earlier ancestor remain
eligible). A physical call shared by k retained leaf paths has weight 1/k on each
path, so its aggregate weight remains one. `ldm_rl.tts.tree_weights.share_counts(nodes, calls, retained_leaf_ids)` returns the counts k
after filtering leaves; compute weights as 1/k; changing the retained set requires recomputing weights.

Snapshot exports materialize eligible round-start visible inputs, private GP,
receipts and incumbent, plus `meta.json`, under `snapshots/<case>/<run>/r<round>`.
Private files stay on the host and are not part of the agent's visible inputs.
The `snapshots` index table replaces the old append-only `snapshots/index.jsonl`;
export that table from the index when a JSONL index is needed. Snapshot metadata
and the campaign records are sufficient to rebuild the index. Completed tables
and snapshots are copied to the configured storage backend at export.

## Remote tool backend records

The four exported tables (`nodes.jsonl`, `calls.jsonl`, `leaves.jsonl`, and
`rounds.jsonl`) keep the same schema and add no new columns when a campaign runs
with the remote sandbox tool backend (`tool_backend: remote`) or bare-process
sidecar (`sidecar.transport: process`). Execution-backend provenance is stored
alongside the campaign and turn artifacts:

* `run.json` records `tool_backend` (`"gondolin"` or `"remote"`), `sidecar`
  (`{"transport": "docker", "image": <image_id>}` or
  `{"transport": "process", "node": <version>, "harness_dir": <path>, "code_commit": <commit>}`),
  and `sandbox` (`{"provider": ..., "profile": ..., "image": ..., "layout": ...}`
  in remote mode, or `null` in Gondolin mode). In `process` mode,
  `sidecar_image` is `null`.
* `sandbox_env.json` at the campaign root stores the environment captured once
  from a probe sandbox on initial start (`alignment.guestEnv`) and reused on
  resume so initialization identity remains stable.
* `.../sessions/<profile>/turns/<turn_id>/tool_backend.json` records the turn's
  remote sandbox metadata (`sandbox_id`, `image`, `layout`, `opened_at`,
  `reseeded`, `synced`, and `sync: {files, bytes, skipped}` or `error`). A turn
  with `synced: false` is classified as `infra_failure` / `env_error`.
* `.../sessions/<profile>/turns/<turn_id>/tool_rpc.jsonl` appends one JSON line
  per remote tool RPC (`t`, `op`, `path` or `command`, `exit_code`, `bytes_in`,
  `bytes_out`, `duration_sec`, `sandbox_id`, `error`) without duplicating full
  tool output bodies, which remain in the subsequent provider request artifact.

When resuming a `process`-mode campaign from storage (for example after control
host migration), restore the campaign directory to the same fixed mount root
path (or canonical symlink) so both the sidecar initialization manifest and the
Pi session `cwd` match the original `sessionId` and inherited history.
