# Minibinder assay contract and sequence models

## LDM Hub

The independent [LDM Hub](../../docs/ldm-hub.md) is the current live dashboard and
evaluation router. Start it outside the repository, then connect runners with
`--hub-url`, or create sessions from its UI/CLI. Computation and assay requests
share the experiment API. Hub supports arbitrary batch sizes, optional shared
measurements, and platform-controlled mock providers. The six-round/32-slot
examples below are reproducible legacy presets, not platform limits.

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

## Independent dashboard and experiment handoff

Use [LDM Hub](../../docs/ldm-hub.md) for current session monitoring and evaluations.
The runner no longer starts a live dashboard with `--dashboard-port`.
The Hub stays alive independently, accepts multiple registered sessions, and can
create or stop sessions from installed presets. External runners use `--hub-url`.

```bash
ldm-hub serve --data-dir /path/outside/repo/hub --port 52400
ldm-hub sessions create run-a --preset mock-ldm --rounds 2 --quota 4
```

Install the `[hub]` extra in a virtual environment on the **LDM execution device**.
Administrators SSH into that device and run `ldm-hub` there; their desktop only
opens the public dashboard and enters the configured credential. See the Hub
guide for listen address, public origin, credentials and port configuration.
Mock availability is part of the versioned route configuration, with no dedicated
dashboard toggle. Apply a suitable configuration before creating a mock-scored run.
The live preset leaves real computation unconfigured. Stopping a session preserves
accepted experiment requests and their eventual results.

`export-cro` and `import-cro` are compatibility command names for the Hub API;
use the new Hub arguments, not the old per-service campaign/manifest arguments:

```bash
python -m tasks.minibinder export-cro --batch-id batch-a --experiment-id run-a.d000001.s0 --plate96 --preview
python -m tasks.minibinder import-cro results.csv --batch-id batch-a --check-only
python -m tasks.minibinder import-cro results.csv --batch-id batch-a --commit
```

Batches have arbitrary size. Optional 96-well layouts span multiple plates.
Deduplication shares one measurement among compatible requests without topping up
shortlists. Per-candidate `conditions` and optional `repeat_id` can be included in
candidate-panel JSON. Requests with undeclared conditions are not merged.

The feedback contracts and CRO column parsers are reused by the Hub. The old
`run-oracle`, local fast cache and CRO Python helpers remain for isolated WP03
regression/reproduction; they are not the Hub execution or handoff path.
`reconcile-cro` is a legacy fixed 3-by-32 reproduction command, not a prerequisite
for Hub export. See [feedback/README.md](feedback/README.md).
