# Storage, index and queue backends

The local backend uses `data_root` as its storage root and SQLite as its index and queue. It requires no additional packages. The database is local working state, not a source of truth. Run processes sharing that database on the same machine. PostgreSQL permits independent workers to share leases; S3-compatible object storage makes completed trees available to those workers.

Install the optional dependencies with `pip install '.[s3,postgres]'` from `rl/`. For PostgreSQL, create a database and a user allowed to create tables and indexes. Supply a PostgreSQL URL in `database.url` and optionally a `password_file` containing the password. For S3, create a bucket and set `storage` to `backend: s3` with `endpoint_url`, `bucket`, `prefix`, `region`, `access_key_file`, and `secret_key_file`. Credential files contain only their respective values and remain on the host. The S3 account needs object read, write, list and delete permissions in that prefix.

To switch, stop writers, copy completed data to the new storage backend as described below, change the deployment configuration, then rebuild the index and queue from the stored artifacts and the task plan. The queue rebuild requires the original task plan: a task with no completed artifact cannot be inferred from completion files. The library entry points are `rebuild_index(storage, index, run_id)` and `rebuild_queue(storage, queue, run_id, tasks)`. Rebuild into an empty queue; existing task IDs are deliberately left unchanged. Rebuilding the index is repeatable and upserts rows; remove stale rows separately when source artifacts have been removed.

`SqliteIndex(path)` and `SqliteQueue(path)` share a database file; either queue constructor also accepts its corresponding index object. `PostgresIndex(url, password_file)` and `PostgresQueue(url, password_file)` share the PostgreSQL database. Tables are created on first use. `LocalStorage(data_root)` and `S3Storage(endpoint_url, bucket, prefix, region, access_key_file, secret_key_file)` implement the same operations. A completed local working tree must be uploaded using `put_tree`; use `get_tree` before accessing a tree removed from local disk.

For disposable development services on a Docker host, run `rl/scripts/dev_services.sh start` from the repository root; `stop` removes only its two named containers and leaves their data directories. `LDMRL_SERVICES_DIR`, `LDMRL_PG_PORT`, and `LDMRL_S3_PORT` select the host directory and loopback ports; `LDMRL_POSTGRES_IMAGE` and `LDMRL_S3_IMAGE` override the image names. The script uses fixed development credentials and is not a production deployment. Create an S3 bucket before use. Container images must be available to Docker.

## Migrating local trees to S3

Upload each artifact tree individually, exposing the same plain objects used by
publishers. For an existing snapshot, from `rl/` with the S3 configuration set
in `deploy.yaml` (use the deployment's actual root and snapshot ID):

```sh
python - <<'PYMIGRATE'
from pathlib import Path
from ldm_rl.scheduler.runtime import open_deployment

ctx, _ = open_deployment(Path("deploy.yaml"))
root = ctx.data_root
snapshot_id = "dev_d085/old-run/r1"
folder = root / "snapshots" / snapshot_id
ctx.storage.put_tree("snapshots/" + snapshot_id, folder,
                     plain=tuple(p.relative_to(folder).as_posix()
                                 for p in folder.rglob("*") if p.is_file()))
PYMIGRATE
python -m ldm_rl.cli index rebuild --deploy deploy.yaml --run-id old-run
```

For a full migration, similarly upload each episode directory with
`plain=("spec.json", "record.json", "calls.jsonl")`, each group directory
with `plain=("group.json", "close.json", "rewards.jsonl")`, and each campaign
directory with `plain=("run.json", "checkpoint.json", "task.json")`. Preserve
`group.json` and campaign `task.json`: these are the queue plans, including
unfinished work. Upload any other needed artifact trees as well. Snapshot
publishers expose all snapshot files as plain objects; a bare `put_tree` only
uploads the archive and cannot be discovered by index rebuild. Existing archived
snapshots can be downloaded with `get_tree` and re-uploaded as above.

The CLI `index rebuild --run-id RUN` first deletes episodes, groups, rewards,
and campaigns for that run and **all** snapshot index rows across runs, then
scans all stored snapshot metadata and the target run's artifacts. Index-only
rows without source files disappear. `queue rebuild --run-id RUN` first deletes
the target run's task rows and restores them from the stored plans. The library
functions instead upsert and do not perform these CLI deletions.

## S3 credentials and compatibility

Use exactly one credential mode: `access_key_file` and `secret_key_file` for separate files; `access_key_env` and `secret_key_env` for environment variable names, with optional `session_token_env`; or `credentials_file` for a JSON file containing `access_key_id`, `access_key_secret`, and optional `security_token` and `expiration`. With an expiration, credentials are reloaded as they approach expiry. With no mode, boto3 uses its default credential chain. Paths support `~`.

For virtual-hosted-style S3-compatible object stores, set `addressing_style: virtual` and the appropriate region and endpoint. `bypass_proxy: true` adds the endpoint host to both proxy exclusion variables. The client uses S3 V4 signing and compatible checksum settings. Lists use literal key prefixes; delete operations report failures. `get_tree` extracts over an existing destination rather than clearing it first, so use an empty destination when stale files matter.
