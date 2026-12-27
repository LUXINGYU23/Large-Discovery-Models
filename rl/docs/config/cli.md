# Command line

Commands use `python -m ldm_rl.cli` and a deployment file passed as `--deploy`. The deployment supplies the data root, providers, gateway, storage, database and scheduler settings. Provider references have the form `provider/model`. `--case` / `--cases` accept either a `case.yaml` path, a case directory containing `case.yaml`, or a bundled case ID (`d609`, `dev_d085`, or any of the 36 `db36` IDs such as `d815` or `d910`); legacy persisted `cases/db50/<id>/case.yaml` and `cases/db87/<id>/case.yaml` plan paths resolve automatically to `cases/db36/`. Set `LDM_CASES_DIRS` (`os.pathsep`-separated paths) to resolve external materialized case IDs without passing full paths.

- `pipeline [--cases CASE...] [--cases-file FILE]... --sampling tts|sequential --teacher REF --student REF --reward qei_single|qei_marginal|measured|all` plans campaigns and episode groups (at least one case via `--cases` or `--cases-file` is required). `--cases-file` takes one manifest file per occurrence, may be repeated, and reads one case path/ID per line (ignoring blank lines and `#` comments). `--run-id`, `--group-id`, `--m`, `--seed`, `--n-mc`, `--failure-reward`, `--scorer-parallel`, `--profile`, `--capture-store-path`, `--student-rounds`, `--gpus` and `--train-cmd` configure the run. Scheduled close tasks use bounded scorer parallelism capped by `scheduler.slots.scorer`; standalone `close` uses `--scorer-parallel`.
- `--from-stage` and `--through-stage` select inclusive stages in order: `campaign`, `export`, `sample`, `reward`, `train`. The training stage requires `--train-cmd`; it checks that every non-infrastructure episode has a terminal reward before running the command.
- `campaign --case CASE --teacher REF --run-id RUN` runs or resumes a campaign. `export-tree --run-dir DIR --output DIR` and `export-snapshots --run-dir DIR --output DATA_ROOT` export its data.
- `sample --case CASE --run-id RUN --snapshot ID --model-ref REF --m M` plans one group; it also accepts `--group-id`, `--seed`, `--profile`, `--capture-store-path`, `--failure-reward`, `--reward`, `--n-mc` and `--scorer-parallel`.
- `close`, `reward --type TYPE`, and `next-snapshot --from-snapshot ID` operate on a group identified by `--case`, `--run-id`, `--group-id` and the snapshot. They accept `--m`, `--failure-reward`, `--seed`, `--n-mc` and `--scorer-parallel`; `close` uses the scorer parallelism and `reward` uses the Monte Carlo settings. `campaign` accepts `--seed`.
- `rebuild-calls EPISODES_ROOT` regenerates call rows from gateway records; it refuses to overwrite `calls.jsonl` if any recorded exchange hits a `replay_error` or fewer proxy entries exist than recorded `usage.calls`. `rewards collect --run-id RUN` rebuilds the run-level reward input from group files.
- `index rebuild --run-id RUN` rebuilds index rows from stored artifacts; `index export --table TABLE [--output FILE]` exports JSONL. `queue rebuild --run-id RUN` rebuilds planned tasks from saved group plans and completion files.
- `sandbox reap --deploy DEPLOY` reaps sandbox ledger entries whose owner processes have exited and prints the killed IDs and count as JSON. It checks entries from the current host and legacy entries without a host. `--all-hosts` also checks entries from other hosts against the local PID namespace, so use it only when those hosts are no longer running. The command does not require the gateway or database to be running. The ledger defaults to `data_root/sandbox/ledger.jsonl` and can be set with `sandbox.ledger`.

Old endpoint and API flags are replaced by `--teacher REF`, `--student REF`, or `--model-ref REF` plus `--deploy`. Configure model API, limits and authentication in the provider file, and configure gateway and resources in the deployment file. Real keys belong in the configured key files and are read by the gateway.

| Earlier option | Current configuration |
| --- | --- |
| `--teacher-endpoint` / `--teacher-model` | `--teacher provider/model`; endpoint and model metadata come from the provider file. |
| `--student-endpoint` / `--student-model` / `--student-api` | `--student provider/model`; the API comes from the provider file. |
| `sample --endpoint` / `--model` / `--api` | `sample --model-ref provider/model`. |
| `--student-recording-endpoint` / `--student-capture-direct` | Configure the capture service as a session-authenticated provider and select it with `--student`. |
| `--data-root` | Set `data_root` in the deployment file and pass `--deploy`. |

`--profile` selects the episode profile only; TTS uses the shared profile. See [case and profile configuration](case-profile.md) for compaction and network behavior.
