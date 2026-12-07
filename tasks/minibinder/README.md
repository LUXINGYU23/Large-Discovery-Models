# Minibinder assay contract and sequence models

The task connects a candidate panel to the shared asynchronous LDM controller and Experiment Service. The default schedule uses three rounds of qualitative supernatant assays followed by three rounds of quantitative purified-sample affinity assays, with 32 distinct sequences per round. A sequence can have any integer length from 40 to 100 and use any of the 20 standard amino acids. The construct identifies the assay under a fixed task. The model takes the sequence as its design variable. Structural and novelty checks are upstream panel responsibilities.

## Model selection over a candidate panel

The model-enabled mock uses the same runner, Experiment Service and typed receipts as the fixed-panel run. From the repository root of a Linux environment with the task dependencies installed, run the following command.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 scripts/run_ldm_tts.py config/minibinder/model_mock.yaml \
  --set "args.out-dir=$PWD/runs/minibinder-model-mock"
```

`args.schedule` points to a JSON array of `{"assay":"supernatant_binding","quota":32}` entries in round order. [The six-round schedule](../../config/minibinder/six_round_schedule.json) provides the current experiment configuration. The selector ranks eligible sequences for the assigned assay, using earlier rounds' valid observations. The campaign waits for the current round to settle before starting the next. Any submitted sequence occupies one slot, including a sequence later marked as a QC failure. Panel sequences and IDs are unique across rounds. With `args.model-config`, each round may supply more candidates than its quota. With fixed-order dispatch, each round supplies exactly its quota.

`args.model-config` points to a JSON settings file. `model` accepts `independent`, `calibrated`, or `shared`.

| Model | How it uses feedback |
| --- | --- |
| `independent` | A Bernoulli GP classifier for supernatant labels and a separate GP regressor for affinity |
| `calibrated` | The same classifier and an affinity GP with a regularized compute-score mean. Calibration starts after two distinct scores have paired exact affinity feedback. Missing scores use the calibrated intercept. |
| `shared` | A shared latent sequence GP plus observation-source residual GPs. The three `transfer` loadings are in supernatant, affinity and compute order. Their values and signs specify the prior correlation. |

All variants use Bernoulli likelihood for valid supernatant labels, and Gaussian or interval likelihood for purified affinity on the \(pK_D\) scale. Pending, expression failure, QC failure and unquantifiable results remain in the experiment history and do not become training labels. At each round boundary the selector ranks by posterior mean plus `beta` times posterior standard deviation on the scheduled output's latent scale. The default `beta` is 1. A zero-affinity-history round can use transfer in the shared model. The other variants use their affinity prior until quantitative measurements become available.

`kernel` accepts `kmer` (cosine similarity of normalized k-mer counts), `embedding_rbf` (RBF on frozen embeddings), `kmer_tk` or `embedding_tk` (add a Hamming exponential term only within the same explicitly aligned scaffold). The last two use the global kernel alone when a scaffold alignment is unavailable.

`args.features` accepts JSON with a `source` string and a `sequences` object keyed by canonical sequence. Each entry can carry a finite `compute_score`, an `embedding` vector, or the pair `scaffold_id` and `alignment`. Use one embedding dimension and one frozen model/version throughout a panel. Use `-` for alignment gaps and a common column map within each scaffold. Omit unavailable scores. The embedding kernels require vectors for all candidates. The bundled mock generates synthetic sequences, embeddings and optional scores. Its hash-based measurements serve to check the workflow.

`summary.json` reports each round separately, including first-round affinity cold start, exact and censored counts, and the best exact affinity where available. The `decisions` table in `controller.sqlite3` records the assigned assay, posterior scores and training counts. For a later comparison, use the same panel, seeds, assay schedule and budget across configurations and report the first quantitative round separately. Real compute scoring and the reference oracle enter once the simulation integration is available.

## 1. Start the service and issue requests

Run these examples from the repository root on H20 with Python 3.12 and the shared runner dependencies. The automatic dry run uses a deterministic mock oracle.

```bash
python3 scripts/run_ldm_tts.py config/minibinder/mock.yaml \
  --set "args.out-dir=$PWD/runs/minibinder-dry"
```

For mock HTTP receipts, set the same absolute `RUN_DIR`, `CAMPAIGN_ID` and `MINIBINDER_TOKEN` in the service and runner shells. Use a fresh directory for a new campaign. Start the service in one shell.

```bash
export RUN_DIR=/Aidata/shared/ldm/antibody-poc/runs/minibinder-manual-mock
export CAMPAIGN_ID=minibinder-wp01
python3 -m tasks.minibinder serve --run-dir "$RUN_DIR" --backend mock
```

Start the runner in the other shell after the service writes `endpoints.json`.

```bash
python3 scripts/run_ldm_tts.py config/minibinder/mock.yaml \
  --set "args.out-dir=$RUN_DIR" --set "args.campaign-id=$CAMPAIGN_ID" \
  --set args.backend=mock --set args.embedded=false \
  --set args.wait-seconds=null
```

Both service listeners bind to loopback. On restart the service reuses the stored ports by default. Resume an interrupted campaign with the same arguments and run directory. For a real lab panel, set the backend to `wet` in both commands and supply the runner with an explicit `args.target-construct` and `args.candidates` JSON path. Export `MINIBINDER_TOKEN` in both shells. The candidate file is an array of objects containing `sequence`, `round` and an optional `candidate_id`.

## 2. List requests and submit one receipt

Once the runner issues requests, fetch the pending list for the active round. Match the lab report to the `sample_id` in that list. The Experiment Service can show `RUNNING` while waiting for a lab result.

```bash
LAB_URL=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["lab_url"])' "$RUN_DIR/endpoints.json")
ROUND=1
curl --fail-with-body -sS -H "Authorization: Bearer $MINIBINDER_TOKEN" \
  "$LAB_URL/v1/lab-requests?campaign_id=$CAMPAIGN_ID&round=$ROUND"
```

Save one receipt object as `receipt.json` and submit it. The examples below use mock IDs. Set both IDs to the values returned for your pending sample and use that sample's assay.

```bash
curl --fail-with-body -sS -H "Authorization: Bearer $MINIBINDER_TOKEN" \
  -H 'Content-Type: application/json' --data-binary @receipt.json \
  "$LAB_URL/v1/lab-results"
```

### Complete JSON receipts

The examples show a valid supernatant negative, an exact affinity, an affinity bound, and a QC failure, in that order. Use one object for `curl`. Save the array as `receipts.json` for batch import. Submit each receipt once its sample has been issued.

```json
[
  {
    "experiment_id": "minibinder-wp01.d000002.s0",
    "sample_id": "minibinder-wp01.d000002.s0",
    "assay": "supernatant_binding",
    "outcome": "valid",
    "measurement": {"binding_detected": false},
    "report_ref": "reports/round-01.pdf"
  },
  {
    "experiment_id": "minibinder-wp01.d000098.s0",
    "sample_id": "minibinder-wp01.d000098.s0",
    "assay": "purified_affinity",
    "outcome": "valid",
    "measurement": {"kd": {"value": 12.4, "unit": "nM", "relation": "eq"}},
    "report_ref": "reports/round-04.pdf"
  },
  {
    "experiment_id": "minibinder-wp01.d000128.s0",
    "sample_id": "minibinder-wp01.d000128.s0",
    "assay": "purified_affinity",
    "outcome": "valid",
    "measurement": {"kd": {"value": 12.4, "unit": "nM", "relation": "gt"}},
    "report_ref": "reports/round-04.pdf"
  },
  {
    "experiment_id": "minibinder-wp01.d000097.s0",
    "sample_id": "minibinder-wp01.d000097.s0",
    "assay": "purified_affinity",
    "outcome": "qc_failed",
    "reason": "Reference control outside the accepted range",
    "report_ref": "reports/round-04.pdf"
  }
]
```

The third example means `K_D > 12.4 nM`. The supported bound operators are `lt`, `le`, `gt` and `ge`. A two-sided interval uses `{"kd":{"lower":10,"upper":20,"unit":"nM","relation":"interval"}}` as its measurement. An `expression_failed` or `not_quantifiable` receipt uses the same shape as the QC failure, with its own outcome and reason.

Optional `report_ref` holds a report identifier or path. Optional `details` holds additional fields such as lot, expression and purity. The service assigns the source from the run configuration. New receipts return HTTP 201 after durable storage. Identical resends return HTTP 200 and the original receipt time. An unknown experiment returns 404, a mismatched sample or assay returns 422, and a conflicting terminal receipt returns 409.

## 3. Preflight and import a batch

Use a JSON array of receipt objects or a CSV with one sample per row. Leave measurement columns empty for failures. `details_json` optionally holds the same object as `details` in JSON. The following CSV expresses the same four examples.

```csv
experiment_id,sample_id,assay,outcome,binding_detected,kd_value,kd_unit,kd_relation,kd_lower,kd_upper,reason,report_ref,details_json
minibinder-wp01.d000002.s0,minibinder-wp01.d000002.s0,supernatant_binding,valid,false,,,,,,,reports/round-01.pdf,
minibinder-wp01.d000098.s0,minibinder-wp01.d000098.s0,purified_affinity,valid,,12.4,nM,eq,,,,reports/round-04.pdf,
minibinder-wp01.d000128.s0,minibinder-wp01.d000128.s0,purified_affinity,valid,,12.4,nM,gt,,,,reports/round-04.pdf,
minibinder-wp01.d000097.s0,minibinder-wp01.d000097.s0,purified_affinity,qc_failed,,,,,,,Reference control outside the accepted range,reports/round-04.pdf,
```

Choose the CSV or JSON pair of commands. Preflight checks each receipt against the live run without writing it.

```bash
python3 -m tasks.minibinder import-results --run-dir "$RUN_DIR" --check-only receipts.csv
python3 -m tasks.minibinder import-results --run-dir "$RUN_DIR" receipts.csv

python3 -m tasks.minibinder import-results --run-dir "$RUN_DIR" --check-only receipts.json
python3 -m tasks.minibinder import-results --run-dir "$RUN_DIR" receipts.json
```

The importer prints the CSV line number or JSON array item number with each result. A nonzero exit means at least one row was rejected. Successful rows in an actual import are already stored. Fix the rejected rows, run preflight again, then replay the file. Previously accepted, identical rows return `duplicate`. If the new receipt conflicts with an existing terminal record, reconcile the source report and stored receipt before proceeding. The service preserves the first accepted record.

## 4. Generate, download and read the snapshot

On H20, generate a point-in-time HTML file for the campaign.

```bash
python3 -m tasks.minibinder dashboard --run-dir "$RUN_DIR" --campaign-id "$CAMPAIGN_ID"
```

From your local shell, use the same absolute H20 `RUN_DIR`. Set `H20_SSH_HOST` to your SSH login in `user@host` form and `H20_SSH_PORT` to your project SSH port.

```bash
scp -P "$H20_SSH_PORT" "$H20_SSH_HOST:$RUN_DIR/dashboard.html" ./minibinder-dashboard.html
```

In PowerShell, set the corresponding local variables and delimit the host variable before the colon.

```powershell
scp -P $H20_SSH_PORT "${H20_SSH_HOST}:$RUN_DIR/dashboard.html" .\minibinder-dashboard.html
```

Open the downloaded file in a browser. **Receipt saved** means the lab service has stored the return. **Ingested** means the LDM controller has added it to its observation history. A QC failure is included in `Ingested` and counted separately under `Non-valid`. A valid negative enters the numeric history as `binding_detected=0`. Exact affinity enters numeric history in molar units, while bounds and failures stay in typed receipt metadata.

Run the HTTP and restart acceptance checks with `python3 -m unittest -v tasks.minibinder.tests.test_procedure`. The tests use `curl` and preserve their run directories when `MINIBINDER_ACCEPTANCE_DIR` is set.

## Optional live dashboard on H20

Set `--dashboard-port` to enable the dashboard for that runner session. The H20 local range is `52306–52356`. The gateway forwards each port to its local port plus 400, so local `52306` maps to public `52706`. Set `DASHBOARD_HOST` to the name or IP covered by your certificate and `TLS_CERT` and `TLS_KEY` to absolute paths on H20.

Dashboard authentication is optional. An unset or empty `MINIBINDER_DASHBOARD_PASSWORD` lets anyone with network access view the dashboard and submit receipts for a manual session. If you want a login, choose a password when starting the runner and sign in as `operator`. The runner reads the password from its environment. It is never written to the run directory. The browser uses the same login for viewing, form submissions and batch imports.

```bash
# Optional, in the launch shell. Press Enter for passwordless access.
read -rsp 'Choose a dashboard password: ' MINIBINDER_DASHBOARD_PASSWORD
echo
export MINIBINDER_DASHBOARD_PASSWORD
```

```bash
python3 scripts/run_ldm_tts.py config/minibinder/mock.yaml \
  --set "args.out-dir=$RUN_DIR" --set "args.campaign-id=$CAMPAIGN_ID" \
  --set args.backend=mock --set args.embedded=true --set args.wait-seconds=null \
  --set args.dashboard-port=52306 --set args.dashboard-bind=172.24.169.117 \
  --set "args.dashboard-public-host=$DASHBOARD_HOST" \
  --set "args.dashboard-tls-cert=$TLS_CERT" --set "args.dashboard-tls-key=$TLS_KEY"
```

The runner prints the session ID, local address and public HTTPS URL and saves them in `dashboard.json`. Use a certificate trusted by the operators' browsers for routine access. The runner keeps the dashboard available after the last result until the process is stopped. For a separately launched lab service, use `args.embedded=false` and start that service first.

Select a round, assay or status to filter the live table. Open a pending sample to enter a receipt. The browser updates progress every five seconds and distinguishes stored receipts from observations ingested by LDM. Dry oracle results appear with their own source.

Use the current-round CSV or JSON template to get the pending IDs. Complete the outcome and measurement fields, then paste the text or upload the file. The preview resolves each `sample_id` or `experiment_id` within the current session. When both are present, they must agree. Click confirm to submit the acceptable rows. The server rechecks each row at submission and reports saved, duplicate or rejected. Correct rejected rows and preview again. The same typed measurements and receipt rules apply to browser, CLI and `curl` submissions.

Run `python3 -m unittest -v tasks.minibinder.tests.test_live_dashboard` to check dashboard HTTPS authentication, manual submission, CSV preview and commit, ID mismatches and restart persistence.

### Stop or resume a session

The runner owns the live dashboard. Stop a foreground runner with `Ctrl+C` in its launch terminal. Closing the browser leaves the session running.

For a background session, find the process listening on its H20 dashboard port, then verify that the process is for your run directory before sending `SIGTERM`.

```bash
DASHBOARD_PORT=52306
ss -ltnp "sport = :$DASHBOARD_PORT"
read -rp 'Runner PID: ' RUNNER_PID
ps -p "$RUNNER_PID" -o pid,args
```

Once the command line shows the intended run directory, stop the verified process and check that the listener is gone.

```bash
if [[ "$RUNNER_PID" =~ ^[1-9][0-9]*$ ]]; then kill -TERM "$RUNNER_PID"; fi
ss -ltnp "sport = :$DASHBOARD_PORT"
```

Stopping the runner closes the dashboard and the LDM session. With `args.embedded=true`, it also stops the embedded lab and Experiment Service listeners. A separately started `python3 -m tasks.minibinder serve` process has its own lifecycle. Stop it in its own launch terminal or send `SIGTERM` to that service's verified PID when you want to close those listeners too.

Keep the run directory to retain saved receipts and observation history. Restart with the same campaign ID, run directory and task arguments to resume. To resume LDM without a live dashboard, omit `args.dashboard-port` from the runner command.

## 5. Standalone feedback & CRO module (`tasks.minibinder.feedback`)

`tasks/minibinder/feedback/` is a pure-stdlib subpackage (zero `numpy`/`scipy`/`ldm_tts` runtime dependencies); see [feedback/README.md](feedback/README.md) for the full architecture, `OracleConfig` schema, WP02 provider contracts, and CRO runbook:
- **Independently deployable over HTTP**: `run-oracle`, `reconcile-cro`, `export-cro`, and `import-cro` communicate with WP01 strictly via HTTP (`/v1/info`, `/v1/lab-requests`, `/v1/lab-results`, `/v1/lab-results:validate`) with server-enforced `X-Minibinder-Expected-Backend` (`mock` for oracle, `wet` for CRO), accepting either a local `--run-dir` or remote `--lab-url` / URL.
- **Runner-embedded fast cache**: `SimulationTools` (`fast_cache.py`) is embedded inside `campaign.run()` when `--fast-provider MODULE:FACTORY` (requiring `--model-config` or `--mock-agent`) is supplied. The factory returns `(evaluate, config_id)`, where `evaluate(spec, *, job_id)` returns `FastResult(compute_score, artifact_ref, elapsed_s, execution_id)` or `None`. `simulation.sqlite3` caches by `(target_construct_id, sequence, config_id)` and deduplicates `actual_executions` transactionally by durable `execution_id` across crash recovery.

Run the hidden reference oracle in a separate process with its own `0700` `--state-dir` (single-instance lock + provider-bound `0600` private WP02 score cache) and config file:

```bash
python3 -m tasks.minibinder.feedback run-oracle \
  --run-dir "$RUN_DIR" --campaign-id "$CAMPAIGN_ID" \
  --provider tasks.minibinder.repro.synthetic_mf.world:reference_provider \
  --oracle-config /private/path/oracle-config.json \
  --state-dir /private/path/oracle-state
```

`run-oracle` enforces `expected_backend=mock` on every request and fails loud (non-zero exit with `experiment_id`) on permanent HTTP rejections or exhausted provider retries so campaigns never silently stall.

## 6. CRO 96-well reconciliation, handoff, and multi-campaign import

Before dispatching a wet round to WP01 (since issued requests cannot be cancelled), resolve cross-method and prior-round duplicates from each method's ordered backup shortlist with `reconcile-cro`:

```bash
python3 -m tasks.minibinder.feedback reconcile-cro \
  --round 1 \
  --panel ldm ldm-shortlist.json \
  --panel pure pure-shortlist.json \
  --panel method3 m3-shortlist.json \
  --out-dir "$HANDOFF_DIR/reconciled"
```

This atomically publishes `$HANDOFF_DIR/reconciled/round-1/{ldm.json,pure.json,method3.json,reconcile-report.json}` after validating each method's panel rows and `candidate_id` uniqueness. Launch each wet runner against the shared `$HANDOFF_DIR/reconciled` root with its explicit `--panel-method` (independent of `--campaign-id`):

```bash
python3 scripts/run_ldm_tts.py config/minibinder/mock.yaml \
  --set "args.out-dir=$RUN_LDM" --set "args.campaign-id=camp-ldm" \
  --set args.backend=wet --set args.embedded=false \
  --set "args.target-construct=TL1A-human-v1" --set args.per-round=32 \
  --set "args.candidates=$HANDOFF_DIR/reconciled" --set args.panel-method=ldm \
  --set args.wait-seconds=null
```

After Round 1 settles, publish Round 2 into the same `--out-dir "$HANDOFF_DIR/reconciled"`; `reconcile-cro` automatically excludes sequences frozen in prior `round-<k>/reconcile-report.json` files under that root (in addition to any `--prior-manifest` plates), and the same running wet runner processes automatically pick up `round-2/<method>.json`.

After dispatching the reconciled 32-candidate panels, export the 96-well plate (`A01–H12`) atomically as a whole directory bundle (concurrent conflicting exports cannot mix `plate.csv` and `manifest.json`):

```bash
python3 -m tasks.minibinder.feedback export-cro \
  --round 1 --plate-id PLATE-R1 \
  --campaign ldm camp-ldm "$RUN_LDM" \
  --campaign pure camp-pure "$RUN_PURE" \
  --campaign method3 camp-m3 "$RUN_M3" \
  --out-dir "$HANDOFF_DIR/round-01"
```

This atomically writes `plate.csv` (for the CRO) and `manifest.json` (frozen well-to-experiment routing; conflicting re-exports refuse to overwrite). When the CRO returns a CSV report, preflight first and then commit across all three campaigns using the matching column map (`config/minibinder/cro_supernatant_map.json` or `config/minibinder/cro_affinity_map.json`) and optional `--audit-out`:

```bash
python3 -m tasks.minibinder.feedback import-cro \
  --manifest "$HANDOFF_DIR/round-01/manifest.json" \
  --campaign ldm camp-ldm "$RUN_LDM" \
  --campaign pure camp-pure "$RUN_PURE" \
  --campaign method3 camp-m3 "$RUN_M3" \
  --column-map config/minibinder/cro_supernatant_map.json \
  --report-ref reports/PLATE-R1.pdf \
  --check-only cro-round-01.csv

python3 -m tasks.minibinder.feedback import-cro \
  --manifest "$HANDOFF_DIR/round-01/manifest.json" \
  --campaign ldm camp-ldm "$RUN_LDM" \
  --campaign pure camp-pure "$RUN_PURE" \
  --campaign method3 camp-m3 "$RUN_M3" \
  --column-map config/minibinder/cro_supernatant_map.json \
  --report-ref reports/PLATE-R1.pdf \
  --audit-out "$HANDOFF_DIR/round-01/import-audit.json" \
  cro-round-01.csv
```

All four commands are also exposed under `python3 -m tasks.minibinder {run-oracle,reconcile-cro,export-cro,import-cro}`. Each imported receipt stores `details.cro` (`schema_version: "cro_v1"`, `plate_id`, `well`, `cro_sample_id`, `target_construct_id`, `assay_protocol`, plus any mapped batch, control, expression, kinetics, or `curve_ref` fields). Partial plate returns leave missing wells pending, and replaying the same CSV after an interruption returns `duplicate` for already-stored rows.
