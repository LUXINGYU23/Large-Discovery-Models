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

### Offline structure scoring

The [Changjiang Cup](https://aiprotein.sjtu.edu.cn/) describes ESMFold2 with
one seed, one sample, no templates and target-only MSA, followed by ipSAE. Keep the event's
prediction and scoring settings with each run. Supply explicit cutoffs from the
relevant protocol. The example below uses exploratory cutoffs.

Run from the repository root with a pinned copy of
[DunbrackLab ipSAE](https://github.com/DunbrackLab/IPSAE) that supports your
predictor:

```sh
python -m tasks.minibinder.core.structure_scoring \\
  --model boltz2 --model-version YOUR_MODEL_VERSION \\
  --structure model.cif --pae pae_model.npz --plddt plddt_model.npz --ipsae-script /path/to/ipsae.py \\
  --binder-chain B --target-chain A --pae-cutoff 10 --distance-cutoff 15
```

Select the chain IDs from the actual model. Score each pose separately.
Use native Boltz2 NPZ and CIF/PDB, AF3 full confidence JSON and CIF, or
AF2 JSON and PDB. For ESMFold2, prefer the native run directory shown below. Explicit inputs
can also use matched AF2-format JSON/PDB or the existing ESMFold2 converter’s
JSON paired with the original mmCIF. The branch's Boltz2 predictor entry point
is `tasks/antibody/tools/complex_screening/boltz.py`.

The report includes both directional ipSAE values, the upstream pair
maximum, LIS, pDockQ, pDockQ2 and per-chain Cα contact residue counts. Input hashes identify the exact artifacts
and scoring script. Compare model ranks on the same candidate panel and
retain the individual model reports. The scores describe structural
confidence and interface geometry. Experimental affinity is reported
separately by the assay workflow.

### Structure prediction followed by protein–protein affinity

Run the existing native predictor for one candidate–target complex, then pass
its successful run directory to the scorer. ESMFold2 uses the existing native
PAE converter with residue-order checks. Boltz2 reads all poses from its run
manifest and scores each pose individually.

```sh
python -m tasks.antibody.tools.complex_screening.esmfold2 \\
  --input complex.json --out esm-run --model-dir /path/to/esmfold2 --gpu 0

python -m tasks.minibinder.core.structure_scoring \\
  --model esmfold2 --model-version YOUR_MODEL_VERSION --prediction-run esm-run \\
  --binder-chain B --target-chain A --pae-cutoff 10 --distance-cutoff 15 \\
  --ipsae-script /path/to/ipsae.py \\
  --prodigy /path/to/prodigy --prodigy-version 2.5.1 --temperature-c 25
```

For Boltz2, use the existing `complex_screening.boltz` predictor and pass its
output directory with `--model boltz2`. For AlphaFold2/3, use the explicit
`--structure` and `--pae` arguments with the same PRODIGY flags.

[PRODIGY](https://github.com/haddocking/prodigy) is installed separately as
`prodigy-prot`. Its output provides per-pose predicted ΔG in kcal/mol and
predicted Kd in mol/L at the supplied temperature. Use identical chain pairs
and temperatures across the panel and preserve the relation between poses,
candidates and assay conditions. Treat these estimates as a computational
baseline and compare them with Carterra measurements before using them for
affinity decisions. Boltz2's own affinity head is specific to protein–small
molecule complexes.

### Target-only MSA and independent structure predictors

The competition screenshot specifies ESMFold2 with one seed, one sample, no
templates and MSA on the target only. To run that input policy, add the
following flags to the ESMFold2 command above:

```sh
--target-chain A --target-msa /path/to/target.a3m
```

Use a local A3M with the exact target construct in its first row. The runner
records its depth, chain ID and SHA-256. Keep the A3M, its database provenance
and all scoring settings with the run. Use the same target alignment and
query-only binder for cross-model comparisons. An exploratory homolog
alignment should be identified separately from any organizer-provided MSA.

For official AlphaFold 3, generate a native job with
`python -m tasks.minibinder.core.af3_input`, using `--name`, `--target`,
`--binder`, `--seed` and optional `--target-msa`. This emits one seed, disables
templates and paired MSA, and keeps the binder query-only. Run AlphaFold 3
with `--num_diffusion_samples=1` when matching the one-sample protocol. Score its
native mmCIF and full confidence JSON with `--model af3`.

For Protenix, use its native atom-confidence JSON with `--model protenix`
and pass the matching mmCIF. The scorer checks token-to-atom alignment through
the existing Protenix converter before calculating the same metrics.

When an experimental complex is available, add
`--dockq /path/to/DockQ --reference reference.pdb --reference-target-chain A
--reference-binder-chain D` for reference-based validation. The result
records the fixed chain mapping and reference hash, DockQ, interface RMSD,
ligand RMSD, native and non-native contact fractions, F1 and clashes.

### Cross-seed and cross-model pose agreement

For one candidate and target construct, pass a JSON array of objects with
`name`, `structure`, `target_chain`, and `binder_chain` to
`python -m tasks.minibinder.core.pose_agreement /path/to/poses.json`.
Relative structure paths resolve beside the manifest. Use one observed
target and binder sequence across all structures. The output reports
pairwise binder Cα RMSD after target alignment and Cα contact Jaccard.
An absent Jaccard value indicates that neither pose has a contact at
the chosen cutoff. Use geometry agreement alongside the individual ipSAE
reports. A reproducible pose can still disagree with experimental structure.

### Optional campaign feature export

Run `python -m tasks.minibinder.core.export_features` with `--panel`,
`--scores`, `--metric ipTM` or `--metric ipSAE`, and `--source`. The panel
uses the campaign candidate JSON format with explicit IDs. The score CSV
contains `candidate_id` and the selected score column for a single target
construct, predictor version and inference protocol. Record these in
`--source`. Save stdout and pass it as `args.features` with a model config.
Rows without a score leave that sequence's compute feature missing. The
exporter rejects duplicate IDs, duplicate canonical sequences and score IDs
outside the panel. Treat compute scores as optional model features while the
target-specific assay validation is pending.
